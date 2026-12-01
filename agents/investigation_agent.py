# In plain words: this file is step 2 of an investigation ("Web Investigation"). From the details found in step 1 it
# plans up to 7 web searches (company, scam reports, domain, email, recruiter, phone, similar scams) and runs them at
# the same time through the You.com Search API. Each result becomes an Evidence item that records what it mentions,
# how relevant it is and how reliable its source is. It also asks the You.com Answer API for a short cited overview,
# and checks each domain's name and its public registration record (RDAP). Links from the message are never opened.
# agents/pipeline.py calls run(). With no search key and demo mode switched on, it uses clearly labelled fake
# ("synthetic") evidence instead, for demonstrations only.

"""Web Investigation Agent.

Plans targeted searches from the extracted entities, runs them in parallel through the You.com Search API,
and converts raw results into structured `Evidence` (with source URL, timestamp, relevance, reliability and
which entities each source actually mentions). In parallel it asks the You.com Answer API for a cited brief —
the brief text is an AI interpretation, while its citations become evidence. Also runs domain intelligence.

It never fabricates search results. Synthetic demonstration evidence is only produced when the user
explicitly enables demo mode AND no live search provider is configured — and it is labelled as such.
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from config import settings
from schemas import AIBrief, Evidence, ExtractedEntities, InvestigationFindings
from services.domain_service import analyze_domain, is_free_email_domain
from services.search_service import SearchService
from utils.helpers import company_slugs, compact, domain_label, normalize_host, registrable_domain, utc_now_iso

# Words that mark a search result as talking about scams or fraud. LEGIT_NEGATION catches phrases such as
# "not a scam", so those results are not flagged.
SCAM_WORDS = re.compile(r"\b(scam|scams|scammer|fraud|fraudulent|fake|phishing|complaint|complaints|warning|"
                        r"beware|cheat(?:ed|ing)?|ripoff|rip-off|stolen|extort\w*|impersonat\w*)\b", re.I)
LEGIT_NEGATION = re.compile(r"\b(not a scam|is legit|legitimate company|genuine company|no complaints)\b", re.I)

# Rough source-quality lists: government sites, major news outlets and well-known company or reference sites count
# as high reliability; social media, forums and blogs as low. Anything else is medium.
HIGH_RELIABILITY = ("gov", "gov.in", "nic.in", "ftc.gov", "cybercrime.gov.in", "reuters.com", "bbc.co.uk", "bbc.com",
                    "thehindu.com", "indianexpress.com", "ndtv.com", "economictimes.indiatimes.com",
                    "timesofindia.indiatimes.com", "hindustantimes.com", "linkedin.com", "wikipedia.org",
                    "crunchbase.com", "mca.gov.in", "zaubacorp.com", "bloomberg.com", "forbes.com")
LOW_RELIABILITY = ("reddit.com", "quora.com", "facebook.com", "instagram.com", "x.com", "twitter.com", "youtube.com",
                   "pinterest.com", "medium.com", "blogspot.com", "wordpress.com", "tiktok.com")


# Remove quote marks (they would break the "exact phrase" search syntax) and cap the value at 80 characters.
def _clean_query_value(value: str) -> str:
    return re.sub(r"[\"“”]", "", value or "").strip()[:80]


# Query planning: decide which web searches to run, in priority order. Each search carries a purpose label that
# later steps rely on (for example, "Company legitimacy" results are preferred when looking for the official site).
# Only the first settings.max_search_queries searches are kept.
def plan_queries(e: ExtractedEntities) -> list[tuple[str, str]]:
    """Return a list of (purpose, query)."""
    q: list[tuple[str, str]] = []
    company = _clean_query_value(e.company_name or "")
    # Look for the company's own website and for scam reports about it.
    if company:
        q.append(("Company legitimacy", f'"{company}" official website'))
        q.append(("Scam reports", f'"{company}" scam OR fraud OR complaint OR fake'))
    # Up to two website domains, skipping reserved demo endings (.example, .test, .invalid) that have no real sites.
    for d in e.domains[:2]:
        if not d.endswith((".example", ".test", ".invalid")):
            q.append(("Domain reputation", f'"{d}"'))
    # Up to two email addresses. A free webmail address (such as Gmail) is searched as the full address; any other
    # email domain is searched with the company name (or alone if none is known), to see whether the two are linked.
    for addr in e.email_addresses[:2]:
        dom = addr.split("@", 1)[1].lower()
        if is_free_email_domain(dom):
            q.append(("Email address reports", f'"{_clean_query_value(addr)}"'))
        elif company:
            q.append(("Email domain relationship", f'"{dom}" "{company}"'))
        else:
            q.append(("Email domain relationship", f'"{dom}"'))
    # The recruiter's name with the company name and "linkedin", or with "recruiter" if no company is known.
    if e.recruiter_name:
        name = _clean_query_value(e.recruiter_name)
        q.append(("Recruiter verification", f'"{name}" "{company}" linkedin' if company else f'"{name}" recruiter'))
    # The first phone number, together with scam words.
    for phone in e.phone_numbers[:1]:
        q.append(("Phone number reports", f'"{_clean_query_value(phone)}" scam OR fraud'))
    # For payment requests or job offers, search for the general scam pattern, using the fee type named in the message
    # (for example "onboarding fee"), or "registration fee" if none is named.
    if e.payment_request or e.detected_input_type == "Job Offer":
        fee = "registration fee"
        if e.payment_quote:
            m = re.search(r"\b(onboarding|registration|verification|training|processing|security|joining|laptop)\b", e.payment_quote, re.I)
            if m:
                fee = f"{m.group(1).lower()} fee"
        q.append(("Similar fraud patterns", f'fake job offer "{fee}" scam'))
    return q[: settings.max_search_queries]


# Label a source High, Medium or Low reliability by its domain, using the lists above (any .gov or .nic.in is High).
def _reliability(source_domain: str) -> str:
    reg = registrable_domain(source_domain)
    if source_domain.endswith((".gov", ".gov.in", ".nic.in")) or any(reg == d or source_domain.endswith("." + d) for d in HIGH_RELIABILITY):
        return "High"
    if any(reg == d or source_domain.endswith("." + d) for d in LOW_RELIABILITY):
        return "Low"
    return "Medium"


# List which of the extracted details (company, domains, emails, phones, recruiter) a piece of text mentions.
# Matching is loose: spaces and punctuation are ignored for the company and domain names, and phone numbers match on
# their last 10 digits.
def _mentions(text: str, e: ExtractedEntities) -> list[str]:
    low, flat = text.lower(), compact(text)
    found = []
    if e.company_name and (e.company_name.lower() in low or compact(e.company_name) in flat):
        found.append(e.company_name)
    for d in e.domains:
        label = compact(domain_label(d))
        if d in low or (len(label) >= 6 and label in flat):
            found.append(d)
    for addr in e.email_addresses:
        if addr.lower() in low:
            found.append(addr)
    for phone in e.phone_numbers:
        digits = re.sub(r"\D", "", phone)
        if digits[-10:] and digits[-10:] in re.sub(r"\D", "", text):
            found.append(phone)
    if e.recruiter_name and e.recruiter_name.lower() in low:
        found.append(e.recruiter_name)
    return found


# Build one plain-language question for the You.com Answer API from the extracted details.
def plan_brief_query(e: ExtractedEntities) -> str | None:
    """Question for the You.com Answer API (max 400 chars). Only built from extracted entities."""
    parts = []
    if e.company_name:
        parts.append(f'Is "{_clean_query_value(e.company_name)}" a legitimate company?')
    contacts = [f'"{_clean_query_value(x)}"' for x in (e.email_addresses[:1] + e.domains[:1] + e.phone_numbers[:1])]
    if contacts:
        parts.append(f"Are there scam, fraud or impersonation reports involving {', '.join(contacts)}?")
    elif e.company_name:
        parts.append("Are there scam or fraud reports about it?")
    if e.payment_request and e.company_name:
        parts.append("Does it charge job candidates onboarding or verification fees?")
    return " ".join(parts)[:400] if parts else None


# Turn one raw search result into an Evidence item, noting which details it mentions and whether it uses scam words.
# Relevance is High when it mentions a detail from the message (a general scam-pattern result must also use scam
# words); Medium when it only mentions a detail, or is a scam-pattern result that uses scam words; otherwise Low.
def _to_evidence(idx: int, raw: dict, purpose: str, query: str, e: ExtractedEntities, retrieved_at: str) -> Evidence:
    text = f"{raw.get('title', '')} {raw.get('snippet', '')}"
    source_domain = normalize_host(raw.get("url", "")) or ""
    mentions = _mentions(text + " " + raw.get("url", ""), e)
    scam_signal = bool(SCAM_WORDS.search(text)) and not LEGIT_NEGATION.search(text)
    if mentions and (scam_signal or purpose != "Similar fraud patterns"):
        relevance = "High"
    elif mentions or (purpose == "Similar fraud patterns" and scam_signal):
        relevance = "Medium"
    else:
        relevance = "Low"
    return Evidence(id=f"E{idx}", title=raw.get("title") or source_domain or "Untitled", url=raw.get("url", ""),
                    snippet=raw.get("snippet", ""), source_domain=source_domain, source_type="Search result",
                    provider=raw.get("provider", ""), query=query, query_purpose=purpose, relevance=relevance,
                    reliability=_reliability(source_domain), retrieved_at=retrieved_at, mentions=mentions,
                    scam_signal=scam_signal)


# Demo-only fake evidence, used only when there is no search key and the user has switched demo mode on.
def synthetic_evidence(e: ExtractedEntities, start_idx: int = 1) -> list[Evidence]:
    """Clearly-labelled SYNTHETIC records for offline demos. Never presented as real web findings."""
    now = utc_now_iso()
    items: list[Evidence] = []
    company = e.company_name
    tag = "SYNTHETIC DEMO DATA — not a real search result."
    # Up to three fake records: a company profile on a made-up ".example" website, a forum-style report about a fee
    # request from the first contact detail, and an advisory about fee scams (only when a payment is requested).
    if company:
        slug = sorted(company_slugs(company), key=len)[0] if company_slugs(company) else compact(company)[:12]
        official = f"{slug}tech.example"
        items.append(Evidence(
            id="", title=f"[SYNTHETIC] {company} — corporate profile (demo record)", source_domain=official,
            snippet=f"{tag} Demo profile lists {company} with official website {official} and careers contact careers@{official}.",
            source_type="Synthetic demo data", provider="Synthetic (not real)", query_purpose="Company legitimacy",
            query=f'"{company}" official website', relevance="High", reliability="Low", retrieved_at=now,
            mentions=[company], is_synthetic=True))
    contact = (e.email_addresses or e.phone_numbers or e.domains or [None])[0]
    if contact:
        amount = e.payment_amount or "an upfront fee"
        items.append(Evidence(
            id="", title=f"[SYNTHETIC] Community report: '{company or contact} fee request' (demo record)",
            snippet=f"{tag} Demo forum post: a user reports being asked to pay {amount} by {contact} after being "
                    f"'shortlisted' for a {e.job_title or 'job'} role, then losing contact. Possible scam.",
            source_type="Synthetic demo data", provider="Synthetic (not real)", query_purpose="Scam reports",
            query=f'"{company or contact}" scam', relevance="High", reliability="Low", retrieved_at=now,
            mentions=[m for m in (company, contact) if m], scam_signal=True, is_synthetic=True))
    if e.payment_request:
        items.append(Evidence(
            id="", title="[SYNTHETIC] Advisory: job offers that demand upfront fees (demo record)",
            snippet=f"{tag} Demo advisory describing recruitment scams that ask candidates for registration, "
                    "onboarding or verification fees before joining.",
            source_type="Synthetic demo data", provider="Synthetic (not real)", query_purpose="Similar fraud patterns",
            query='fake job offer "onboarding fee" scam', relevance="Medium", reliability="Low", retrieved_at=now,
            scam_signal=True, is_synthetic=True))
    # Number them S1, S2, ... so they cannot be confused with real search results (E...) or Answer citations (Y...).
    for offset, item in enumerate(items):
        item.id = f"S{start_idx + offset}"
    return items


# Entry point called by agents/pipeline.py. Plans the searches, runs them with the domain checks and the Answer
# request, and gathers everything into InvestigationFindings (evidence, search log, domain reports, brief, notes).
def run(e: ExtractedEntities, search: Optional[SearchService] = None, use_synthetic: bool = False) -> InvestigationFindings:
    search = search or SearchService()
    findings = InvestigationFindings(search_available=search.available, search_provider=search.provider)
    queries = plan_queries(e)

    # Domain targets: submitted website domains + non-free email domains (analysed, never fetched).
    domain_targets: list[tuple[str, str]] = [(d, "website") for d in e.domains[:3]]
    # Add up to two email domains, skipping any that belong to a website already on the list.
    for d in e.email_domains[:2]:
        if registrable_domain(d) not in {registrable_domain(x) for x, _ in domain_targets}:
            domain_targets.append((d, "email"))

    # The Answer brief is requested only when the You.com Answer API is configured.
    brief_query = plan_brief_query(e) if search.answer_available else None
    # Parallel searches: the web searches, domain checks and the Answer request all start at once in a pool of up to
    # 9 worker threads, so they run side by side instead of one after another.
    with ThreadPoolExecutor(max_workers=9) as pool:
        search_futures = [(p, q, pool.submit(search.search, q, p)) for p, q in queries] if search.available else []
        domain_futures = [pool.submit(analyze_domain, d, e.company_name, role) for d, role in domain_targets]
        brief_future = pool.submit(search.answer, brief_query) if brief_query else None

        # Collect search results in the planned order: at most 5 per search, skipping any web page already seen.
        # Evidence is numbered E1, E2, ...
        idx, seen_urls = 1, set()
        for purpose, query, fut in search_futures:
            results, log_entry = fut.result()
            findings.queries.append(log_entry)
            for raw in results[:5]:
                if raw["url"] in seen_urls:
                    continue
                seen_urls.add(raw["url"])
                findings.evidence.append(_to_evidence(idx, raw, purpose, query, e, log_entry.executed_at))
                idx += 1
        # Wait for the domain checks, then the Answer brief; the pages it cites are added as extra evidence.
        findings.domain_reports = [f.result() for f in domain_futures]
        if brief_future:
            brief, brief_log = brief_future.result()
            findings.queries.append(brief_log)
            if brief:
                findings.ai_brief = _brief_to_findings(brief, brief_query, brief_log.executed_at, findings, seen_urls, e)

    # Fallback when there is no search key: log each planned search as "skipped" and explain what could not be
    # checked. Only then, and only if demo mode is on, use the labelled synthetic evidence instead.
    if not search.available:
        findings.queries = [search.search(q, p)[1] for p, q in queries]  # logged as "skipped"
        findings.notes.append("Live web investigation unavailable: no YDC_API_KEY (You.com) configured. "
                              "Company presence, public reports and recruiter identity could not be checked online.")
        if use_synthetic:
            findings.synthetic_mode = True
            findings.evidence = synthetic_evidence(e)
            findings.notes.append("Synthetic demonstration evidence is enabled. Items marked [SYNTHETIC] are NOT real "
                                  "web findings and exist only to demonstrate the workflow.")
    elif not findings.evidence:
        findings.notes.append("Searches ran but returned no results. Absence of information is not evidence of fraud.")
    errors = [q for q in findings.queries if q.status == "error"]
    if errors:
        findings.notes.append(f"{len(errors)} search request(s) failed — results may be incomplete.")

    # Put the most relevant evidence first (scam-flagged items first within each level) and keep at most 25 items.
    rank = {"High": 0, "Medium": 1, "Low": 2}
    findings.evidence.sort(key=lambda ev: (rank[ev.relevance], not ev.scam_signal))
    findings.evidence = findings.evidence[:25]
    return findings


def _brief_to_findings(brief: dict, query: str, retrieved_at: str, findings: InvestigationFindings,
                       seen_urls: set, e: ExtractedEntities) -> AIBrief:
    """Turn You.com Answer citations into evidence and rewrite [[1, 2]] markers to evidence ids."""
    # Each numbered citation becomes evidence: reuse the existing ID if a search already found the same page,
    # otherwise add it as a new item Y1, Y2, ... (by citation number), judged by the same rules as search results.
    existing = {ev.url: ev.id for ev in findings.evidence}
    id_for_citation: dict[int, str] = {}
    for n, cite in enumerate(brief["citations"], 1):
        url = cite["url"]
        if url in existing:
            id_for_citation[n] = existing[url]
            continue
        raw = {"title": cite.get("title") or (normalize_host(url) or url), "url": url,
               "snippet": " … ".join(cite.get("excerpts") or [])[:600], "provider": "You.com Answer"}
        ev = _to_evidence(0, raw, "You.com Answer citation", query, e, retrieved_at)
        ev.id, ev.source_type = f"Y{n}", "You.com Answer citation"
        findings.evidence.append(ev)
        existing[url] = ev.id
        seen_urls.add(url)
        id_for_citation[n] = ev.id

    # Replace a citation marker such as [[1, 2]] with the matching evidence IDs, or remove it if none match.
    def _swap(m: re.Match) -> str:
        nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
        ids = [id_for_citation[n] for n in nums if n in id_for_citation]
        return f"[{', '.join(dict.fromkeys(ids))}]" if ids else ""

    # Keep the brief's own text, capped at 3,000 characters. It is AI interpretation and is never used for the score.
    answer = re.sub(r"\[\[([\d,\s]+)\]\]", _swap, brief["answer"])
    return AIBrief(query=query, answer=answer[:3000], evidence_ids=list(dict.fromkeys(id_for_citation.values())),
                   retrieved_at=retrieved_at)
