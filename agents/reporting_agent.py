# In plain words: this file turns a finished investigation into a written report. pipeline.py calls
# classify_facts() to sort what is known into four lists (verified facts, the sender's unverified claims, AI or
# rule-based interpretations, and missing information) and then build_markdown() to write the Markdown report.
# When the user clicks "Download PDF", app.py calls pdf_bytes(); the PDF itself is drawn by agents/pdf_report.py.
# Free text from the message, the web or an AI model is escaped with _md() / _cell() so it shows as plain words
# and cannot add links, images or HTML to the report.

"""Reporting Agent: fact classification + Markdown and PDF investigation reports."""
from __future__ import annotations

import logging
import re
import threading

from schemas import FactClassification, Investigation
from utils.helpers import pretty_ts, safe_http_url, truncate

log = logging.getLogger("scamsentry.report")

# --------------------------------------------------------------------------- #
# Fact classification — verified facts vs claims vs AI interpretation vs missing
# --------------------------------------------------------------------------- #
# Sorts the case into four lists so the report never mixes proof with claims. "Verified" here means something
# ScamSentry checked itself (passed identity checks, domain records, what the message says), not the sender's word.
def classify_facts(inv: Investigation) -> FactClassification:
    e, f, v, r = inv.entities, inv.findings, inv.verification, inv.risk
    fc = FactClassification()

    # Verified facts, part 1: identity checks that passed. If a check passed only because of demo (synthetic)
    # evidence, it goes to the interpretations list with a [SYNTHETIC] tag instead, so demo data is never a "fact".
    ev_by_id = f.evidence_by_id()
    for c in v.checks:
        if c.status == "Verified":
            synthetic = c.evidence_ids and all(ev_by_id[i].is_synthetic for i in c.evidence_ids if i in ev_by_id)
            if synthetic:
                fc.ai_interpretations.append(f"[SYNTHETIC] {c.label} appears verified only because of demo data.")
            else:
                fc.verified_facts.append(f"{c.label}: {c.explanation}")
    # Verified facts, part 2: what the message itself asks for, and what the domain checks showed.
    if e.payment_request:
        fc.verified_facts.append(f"The submitted message requests a payment{' of ' + e.payment_amount if e.payment_amount else ''} "
                                 "(fact about the message content).")
    for rep in f.domain_reports:
        if rep.is_reserved_tld:
            fc.verified_facts.append(f"{rep.domain} uses a reserved name (.{rep.tld}) that cannot be a registered public website.")
        if rep.rdap_status == "ok" and rep.registration_date:
            fc.verified_facts.append(f"{rep.registrable_domain} registration date per RDAP: {rep.registration_date}"
                                     + (f" (registrar: {rep.registrar})" if rep.registrar else "") + ".")
        if rep.is_free_email_provider and rep.role == "email":
            fc.verified_facts.append(f"{rep.domain} is a public free-email provider.")
    # Count only real (non-demo) web sources. The wording makes clear they were found, not that they are true.
    real_ev = [x for x in f.evidence if not x.is_synthetic]
    if real_ev:
        fc.verified_facts.append(f"{len(real_ev)} public web source(s) were retrieved via {f.search_provider} "
                                 "(their content is reported as found, not endorsed).")

    # Unverified claims: what the sender says about themselves. Recruiter, email and website claims are listed
    # unless the matching identity check came back "Verified".
    if e.company_name:
        fc.unverified_claims.append(f"The sender represents '{e.company_name}' (an online presence for the company, even if "
                                    "found, does not prove who sent the message).")
    if e.recruiter_name and (v.get("recruiter_verification") is None or v.get("recruiter_verification").status != "Verified"):
        fc.unverified_claims.append(f"'{e.recruiter_name}' is a recruiter for the company.")
    if e.job_title:
        fc.unverified_claims.append(f"A '{e.job_title}' role is available" + (f" with salary {e.salary}." if e.salary else "."))
    for addr in e.email_addresses:
        if v.get("email_verification") is None or v.get("email_verification").status != "Verified":
            fc.unverified_claims.append(f"{addr} is an official company contact.")
    for d in e.domains:
        if v.get("domain_verification") is None or v.get("domain_verification").status != "Verified":
            fc.unverified_claims.append(f"{d} is the company's website.")
    if e.payment_request and re.search(r"refund", e.payment_quote or "", re.I):
        fc.unverified_claims.append("The requested fee is refundable.")

    # Interpretations: the risk level and summary, plus a note for each place an AI model or demo data was involved.
    fc.ai_interpretations.append(f"Risk level '{r.risk_level}' with {r.confidence.lower()} confidence — rule-based interpretation "
                                 f"of {len(r.risk_indicators)} indicator(s), not a statistical probability.")
    fc.ai_interpretations.append(f"Executive summary — {r.summary_source}.")
    if "LLM" in e.extraction_method:
        fc.ai_interpretations.append("Entity extraction used an LLM; every extracted value was checked to appear verbatim in the input.")
    if f.ai_brief:
        fc.ai_interpretations.append("The You.com Answer brief is an AI-generated summary; its citations are real sources "
                                     f"({', '.join(f.ai_brief.evidence_ids) or 'none'}).")
    if f.synthetic_mode:
        fc.ai_interpretations.append("Items marked [SYNTHETIC] are demonstration data, not real web findings.")

    # Missing information: details the message did not include or the investigation could not find.
    if not e.company_name:
        fc.missing_information.append("Company name")
    if not e.recruiter_name:
        fc.missing_information.append("Recruiter / sender name")
    if not e.phone_numbers:
        fc.missing_information.append("Phone number")
    if not e.domains:
        fc.missing_information.append("Website")
    if not v.official_domain:
        fc.missing_information.append("Independently discoverable official company website")
    if not f.search_available:
        fc.missing_information.append("Live web evidence (no search API configured)")
    if not any(rep.rdap_status == "ok" for rep in f.domain_reports):
        fc.missing_information.append("Domain registration records")
    return fc


# --------------------------------------------------------------------------- #
# Markdown
# --------------------------------------------------------------------------- #
# The characters that can make Markdown do something here: backslash, square brackets (links and images) and
# angle brackets (autolinks and raw HTML). A backslash in front of one makes it show as a plain character.
_MD_ACTIVE = re.compile(r"([\\\[\]<>])")


# Makes untrusted text harmless: escapes those characters and turns line breaks into spaces.
def _md(text: object) -> str:
    """Untrusted text as inert inline Markdown: no links, images, autolinks or raw HTML, and no line breaks that
    could start a new block. Applied to everything that comes from the message, the web or a model."""
    return _MD_ACTIVE.sub(r"\\\1", "" if text is None else str(text)).replace("\r", " ").replace("\n", " ")


# The same for a table cell, plus escaping "|" (which would start a new column) and showing a dash when empty.
def _cell(text: object) -> str:
    return _md(text or "—").replace("|", "\\|")


# Makes a clickable Markdown link like <https://example.com> for http/https addresses only (anything else gives "").
# "<", ">" and spaces are percent-encoded so the address cannot break out of the angle brackets.
def _link(url: str) -> str:
    safe = safe_http_url(url)
    return f"<{safe.replace('<', '%3C').replace('>', '%3E').replace(' ', '%20')}>" if safe else ""


# Writes the full Markdown report: a header, numbered sections 1 to 11, then the information classification.
# Each line is added to the list L, and the lines are joined with newlines at the end.
def build_markdown(inv: Investigation) -> str:
    e, f, v, r, g = inv.entities, inv.findings, inv.verification, inv.risk, inv.graph
    L: list[str] = []
    add = L.append
    # Header: case ID, time, status and which services were used, then the disclaimer as a quote.
    add("# ScamSentry AI — Investigation Report")
    add(f"**Investigation ID:** {inv.investigation_id}  ")
    add(f"**Generated:** {pretty_ts(inv.created_at)}  ")
    add(f"**Status:** {inv.status}  ")
    add(f"**Capabilities:** LLM — {inv.capabilities.get('llm', 'n/a')}; Web search — {inv.capabilities.get('search', 'n/a')}")
    add("")
    add(f"> {r.disclaimer}")
    if f.synthetic_mode:
        add(">")
        add("> **SYNTHETIC DEMONSTRATION EVIDENCE.** Items marked [SYNTHETIC] are NOT real web findings. "
            "This report demonstrates the workflow only.")
    add("")

    add("## 1. Executive Summary")
    add(f"**Overall risk:** {r.risk_level} · **Confidence:** {r.confidence} · **Rule-based score:** {r.score}/100")
    add("")
    # The summary may have been written by an AI model, so it is escaped like any other untrusted text.
    add(_md(r.summary))
    add("")
    add(f"_Source of summary: {r.summary_source}._")
    add("")

    # The original message goes inside a ```text code block, where Markdown is shown as typed rather than acted on.
    # Any ``` in the message becomes ''' so it cannot close the code block early.
    add("## 2. Original Submitted Content")
    add(f"Input type selected: **{inv.input_type}** · detected: **{e.detected_input_type}**")
    add("")
    add("```text")
    add(inv.input_text.replace("```", "'''"))
    add("```")
    add("")

    # Section 3: a table of the details found in the message. Each value goes through _cell() as it is untrusted.
    add("## 3. Extracted Entities")
    add(f"_Method: {e.extraction_method}. All values below are claims taken from the submitted content._")
    add("")
    add("| Entity | Value |")
    add("|---|---|")
    rows = [("Company", e.company_name), ("Recruiter", e.recruiter_name), ("Email address(es)", ", ".join(e.email_addresses)),
            ("Phone number(s)", ", ".join(e.phone_numbers)), ("Website(s)", ", ".join(e.website_urls)),
            ("Job title", e.job_title), ("Salary offered", e.salary),
            ("Payment request", f"Yes — {e.payment_amount or 'amount unspecified'}" if e.payment_request else "No"),
            ("Monetary amounts", ", ".join(e.monetary_amounts))]
    for k, val in rows:
        add(f"| {k} | {_cell(val)} |")
    if e.suspicious_statements:
        add("")
        add("**Suspicious statements (verbatim):**")
        for s in e.suspicious_statements:
            add(f"- \"{_md(s)}\"")
    add("")

    # Helper for sections 4 to 6: a heading, then the matching identity check (status, basis, explanation and
    # evidence IDs) if there is one, then any extra lines passed in.
    def check_section(title: str, key: str, extra: list[str] | None = None):
        c = v.get(key)
        add(title)
        if c:
            add(f"**Status:** {c.status} · _Basis: {c.basis}_")
            add("")
            add(_md(c.explanation) + (f" (evidence: {', '.join(c.evidence_ids)})" if c.evidence_ids else ""))
        for line in extra or []:
            add(line)
        add("")

    # Section 4 also names the official domain found from independent evidence (not from the sender's own link).
    check_section("## 4. Company Verification", "company_verification",
                  [f"\nDiscoverable official domain: **{v.official_domain}** (corroborated: {'yes' if v.official_domain_corroborated else 'no'})"]
                  if v.official_domain else ["\nNo independently discoverable official domain was identified."])
    # Section 5 lists each website or official domain with the warning signs in the name itself ("lexical flags")
    # and its registration date and age, or the reason registration data is missing.
    web_lines = []
    for rep in [x for x in f.domain_reports if x.role in ("website", "official")]:
        web_lines.append(f"\n**{rep.domain}** ({rep.role})")
        web_lines += [f"- {flag}" for flag in rep.lexical_flags] or ["- No lexical red flags detected."]
        web_lines.append(f"- Registration: {rep.registration_date + f' ({rep.age_days} days old)' if rep.registration_date else rep.rdap_message}")
    web_lines.append("\n_Safety: submitted URLs were analysed as text only and were never visited by ScamSentry._")
    check_section("## 5. Website Investigation", "domain_verification", web_lines)
    check_section("## 6. Email Investigation", "email_verification")

    # Section 7: a summary table of the risk indicators, then each one with its explanation, then signals that
    # lower the risk.
    add("## 7. Identified Risk Indicators")
    if r.risk_indicators:
        add("| # | Indicator | Severity | Confidence | Basis | Evidence |")
        add("|---|---|---|---|---|---|")
        for i, ind in enumerate(r.risk_indicators, 1):
            add(f"| {i} | {_cell(ind.indicator)} | {ind.severity} | {ind.confidence} | {ind.basis} | {_cell(', '.join(ind.evidence_ids))} |")
        add("")
        for i, ind in enumerate(r.risk_indicators, 1):
            add(f"{i}. **{_md(ind.indicator)}** — {_md(ind.explanation)}")
    else:
        add("No risk indicators were identified.")
    if r.positive_signals:
        add("")
        add("**Signals reducing risk:**")
        for p in r.positive_signals:
            add(f"- {_md(p.indicator)} — {_md(p.explanation)}")
    add("")

    # Section 8: the optional You.com Answer brief (AI-written, quoted line by line), then each web source with a
    # safe link, its details and a shortened snippet, then any notes and the log of searches that were run.
    add("## 8. Evidence Collected")
    if f.ai_brief:
        add("### You.com Answer brief (AI-generated interpretation, cited)")
        add(f"_Question asked: {_md(f.ai_brief.query)}_")
        add("")
        for line in f.ai_brief.answer.splitlines():
            add(f"> {_md(line)}" if line.strip() else ">")
        add("")
        add(f"Citations: {', '.join(f.ai_brief.evidence_ids) or 'none'} (listed below).")
        add("")
        add("### Sources")
    if not f.evidence:
        add("No external evidence was collected.")
    for x in f.evidence:
        tag = " **[SYNTHETIC — NOT REAL]**" if x.is_synthetic else ""
        link = _link(x.url) or "(no URL — synthetic record)"
        add(f"- **[{x.id}] {_cell(x.title)}**{tag}  ")
        add(f"  {link} · {x.provider} · purpose: {x.query_purpose} · relevance: {x.relevance} · "
            f"reliability: {x.reliability} · retrieved {pretty_ts(x.retrieved_at)}  ")
        add(f"  > Source text: {_md(truncate(x.snippet, 320))}")
    for note in f.notes:
        add(f"\n_Note: {_md(note)}_")
    if f.queries:
        add("")
        add("**Search log**")
        add("")
        add("| Purpose | Query | Provider | Status | Results |")
        add("|---|---|---|---|---|")
        for q in f.queries:
            add(f"| {q.purpose} | {_cell(q.query)} | {q.provider} | {q.status} | {q.result_count} |")
    add("")

    # Section 9: graph totals, then one table row per relationship, using node labels instead of internal IDs.
    add("## 9. Relationship Graph")
    add(f"{g.stats.get('nodes', 0)} entities · {g.stats.get('edges', 0)} relationships "
        f"({g.stats.get('verified', 0)} verified, {g.stats.get('claimed', 0)} claimed/unverified, "
        f"{g.stats.get('suspected', 0)} suspected). The interactive graph is available in the dashboard and as an HTML export.")
    add("")
    labels = {n.id: n.label for n in g.nodes}
    add("| From | Relationship | To | Status | Evidence |")
    add("|---|---|---|---|---|")
    for ed in g.edges:
        add(f"| {_cell(labels.get(ed.source))} | {_cell(ed.label)} | {_cell(labels.get(ed.target))} | {ed.status} | "
            f"{_cell(', '.join(ed.evidence_ids))} |")
    add("")

    # Sections 10 and 11: the score details and the recommended actions.
    add("## 10. Risk Assessment")
    add(f"- **Risk level:** {r.risk_level}")
    add(f"- **Confidence:** {r.confidence}")
    add(f"- **Rule-based score:** {r.score}/100")
    add(f"- **Methodology:** {r.methodology}")
    add("")

    add("## 11. Recommended Actions")
    for rec in r.recommendations:
        add(f"- {_md(rec)}")
    add("")

    # Finally the four lists from classify_facts() ("None." when a list is empty) and a closing note.
    fc = inv.facts
    add("## Information Classification")
    for title, items in (("Verified facts", fc.verified_facts), ("Unverified claims", fc.unverified_claims),
                         ("AI-generated / rule-based interpretations", fc.ai_interpretations),
                         ("Missing information", fc.missing_information)):
        add(f"**{title}**")
        add("")
        for it in items or ["None."]:
            add(f"- {_md(it)}")
        add("")
    add("---")
    add("_Generated by ScamSentry AI. External web content is treated as untrusted data and quoted, not endorsed. "
        "This report does not accuse any person or organisation of fraud._")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# PDF — rendered from the Investigation model in the case-file style (agents/pdf_report.py)
# --------------------------------------------------------------------------- #
# Finished PDFs are kept in memory by case ID, so downloading the same case again is instant. At most 32 are kept.
# The lock stops two downloads that happen at the same moment from changing the cache at the same time.
_PDF_CACHE: dict[str, bytes] = {}
_PDF_CACHE_MAX = 32
_PDF_LOCK = threading.Lock()


# Hands the work to agents/pdf_report.py. The import is inside the function, so that module (and the fpdf
# library it uses) is only loaded the first time a PDF is requested.
def build_pdf(inv: Investigation) -> bytes:
    from agents.pdf_report import build_pdf as _build_pdf
    return _build_pdf(inv)


def pdf_bytes(inv: Investigation) -> bytes:
    """The case PDF for download. Successful builds are cached per case (bounded), so repeat downloads are instant.
    Never raises: if the renderer fails, the error is logged and a one-page PDF points to the Markdown report."""
    # Return the stored copy if this case's PDF was built before.
    with _PDF_LOCK:
        cached = _PDF_CACHE.get(inv.investigation_id)
    if cached is not None:
        return cached
    # Build it. If anything goes wrong, log the details and return a simple one-page PDF so the download still works.
    try:
        data = build_pdf(inv)
    except Exception as exc:  # keep the download usable
        log.exception("PDF build failed for %s", inv.investigation_id)
        return _fallback_pdf(inv.investigation_id, type(exc).__name__)
    # Store the new PDF. If more than 32 are stored, remove the oldest (a dict keeps the order items were added in).
    with _PDF_LOCK:
        _PDF_CACHE[inv.investigation_id] = data
        while len(_PDF_CACHE) > _PDF_CACHE_MAX:
            del _PDF_CACHE[next(iter(_PDF_CACHE))]
    return data


# A plain one-page PDF in a built-in font, used when the full report cannot be built. It shows only the case ID
# and the error type (no details) and points the user to the Markdown report.
def _fallback_pdf(case_id: str, error_name: str) -> bytes:
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 7, f"ScamSentry AI could not build the PDF for {case_id} ({error_name}). "
                         "Download the Markdown report instead.")
    return bytes(pdf.output())
