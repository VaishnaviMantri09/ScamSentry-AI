# In plain words: this file is step 3 of an investigation ("Identity Verification"). It asks whether the company,
# email, website and recruiter in the message really belong together. First it looks for the company's official
# website in the search evidence (the sender's own link does not count on its own), then compares each detail with
# it. Each check gets a status such as Verified, Inconsistent, Unverified or Not enough information, with a plain
# explanation and evidence IDs. agents/pipeline.py calls run(), and risk_agent.py turns these statuses into points.
# Note: risk_agent.py looks for certain words in these explanations ("free webmail", "reserved"), so changing that
# wording would change the score.

"""Identity Verification Agent.

Compares the extracted claims with the collected evidence. Uses only four identity statuses —
Verified / Inconsistent / Unverified / Not enough information — and never treats an unverified or
missing identity as proof of fraud.
"""
from __future__ import annotations

from typing import Optional

from schemas import Evidence, ExtractedEntities, InvestigationFindings, VerificationCheck, VerificationResult
from services.domain_service import analyze_domain, is_free_email_domain
from utils.helpers import company_slugs, compact, domain_label, registrable_domain

# Social networks, job boards, directories and review sites. A page on one of these can mention a company without
# being the company's own website, so they are never picked as the official domain.
AGGREGATORS = ("linkedin.com", "facebook.com", "instagram.com", "x.com", "twitter.com", "youtube.com", "glassdoor.com",
               "glassdoor.co.in", "indeed.com", "naukri.com", "ambitionbox.com", "crunchbase.com", "zaubacorp.com",
               "wikipedia.org", "justdial.com", "reddit.com", "quora.com", "medium.com", "bloomberg.com",
               "zoominfo.com", "tofler.in", "economictimes.indiatimes.com", "google.com", "scamadviser.com",
               "trustpilot.com", "mouthshut.com", "consumercomplaints.in", "apollo.io", "rocketreach.co")


# True if the domain (or a subdomain of it) is one of the sites listed above.
def _is_aggregator(domain: str) -> bool:
    reg = registrable_domain(domain)
    return any(reg == a or domain.endswith("." + a) for a in AGGREGATORS)


# Official-domain discovery: among the search results, pick a site whose name matches the company name, skipping
# the sites listed above and any result that uses scam words.
def find_official_domain(e: ExtractedEntities, findings: InvestigationFindings) -> tuple[Optional[str], Optional[Evidence]]:
    """A discoverable website whose domain matches the company name (not a social/aggregator site)."""
    if not e.company_name:
        return None, None
    slugs = company_slugs(e.company_name)
    if not slugs:
        return None, None
    # When several sites match, prefer results from these searches, in this order.
    preferred = ("Company legitimacy", "Email domain relationship", "Recruiter verification", "Domain reputation")
    candidates = []
    for ev in findings.evidence:
        sd = ev.source_domain
        if not sd or _is_aggregator(sd) or ev.scam_signal:
            continue
        label = compact(domain_label(sd))
        # Loose match: a compact form of the company name (such as "apexglobal") appears in the site's name, or the
        # site's name (5 or more characters) appears in it.
        if any(s in label or (len(label) >= 5 and label in s) for s in slugs):
            candidates.append(ev)
    if not candidates:
        return None, None
    candidates.sort(key=lambda ev: preferred.index(ev.query_purpose) if ev.query_purpose in preferred else 99)
    best = candidates[0]
    return registrable_domain(best.source_domain), best


# Entry point called by agents/pipeline.py. Runs the seven checks below in order and returns them together.
def run(e: ExtractedEntities, findings: InvestigationFindings) -> VerificationResult:
    result = VerificationResult()
    # There is something to check against if live search ran, or if demo evidence is standing in for it.
    has_evidence_source = findings.search_available or findings.synthetic_mode
    ev_by_id = findings.evidence_by_id()

    official, official_ev = find_official_domain(e, findings)
    # The domains the sender supplied (links and email domains), reduced to their main registered domain.
    submitted_regs = {registrable_domain(d) for d in e.domains} | {registrable_domain(d) for d in e.email_domains}
    corroborated = False
    if official:
        result.official_domain = official
        result.official_domain_evidence = official_ev.id if official_ev else None
        # Corroboration: the official domain is confirmed if another source mentions it or, failing that, if the
        # registry (RDAP) shows it is at least a year old. It is looked up here if step 2 did not check it already.
        others = [ev for ev in findings.evidence if registrable_domain(ev.source_domain) != official]
        corroborated = any(official in f"{ev.snippet} {ev.url}".lower() for ev in others)
        if not corroborated and not (official_ev and official_ev.is_synthetic):
            report = findings.domain_report(official) or analyze_domain(official, e.company_name, role="official")
            if report not in findings.domain_reports:
                findings.domain_reports.append(report)
            corroborated = bool(report.age_days and report.age_days >= 365)
        if official_ev and official_ev.is_synthetic:
            corroborated = True  # synthetic demo record stands in for an independent registry listing
        result.official_domain_corroborated = corroborated
    # Self-referential: the "official" site found is one the sender supplied, so on its own it proves little.
    self_referential = bool(official and official in submitted_regs)
    oid = [official_ev.id] if official_ev else []

    # 1 — Company
    # Verified needs an official site that is corroborated or is not the sender's own link. If the only match is the
    # sender's own link, the company stays Unverified until something independent backs it up.
    if not e.company_name:
        c = VerificationCheck(key="company_verification", label="Company identity", status="Not enough information",
                              explanation="No company name was found in the submitted content.")
    elif not has_evidence_source:
        c = VerificationCheck(key="company_verification", label="Company identity", status="Not enough information",
                              explanation=f"'{e.company_name}' is claimed in the message, but live search is unavailable, "
                                          "so its online presence could not be checked.")
    elif official and (corroborated or not self_referential):
        c = VerificationCheck(key="company_verification", label="Company identity", status="Verified", basis="Source fact",
                              evidence_ids=oid,
                              explanation=f"A discoverable website matching '{e.company_name}' was found: {official}. "
                                          "This confirms an online presence — not that this message came from the company.")
    elif official and self_referential:
        c = VerificationCheck(key="company_verification", label="Company identity", status="Unverified", basis="Source fact",
                              evidence_ids=oid,
                              explanation=f"The only website matching the company name is the one supplied in the message "
                                          f"({official}). Independent corroboration is needed.")
    else:
        mentioned = [ev.id for ev in findings.evidence if e.company_name in ev.mentions][:4]
        c = VerificationCheck(key="company_verification", label="Company identity", status="Unverified",
                              basis="Source fact", evidence_ids=mentioned,
                              explanation=("Search results mention the company name, but no official website could be identified."
                                           if mentioned else
                                           "No discoverable official website or public records matching the company were found. "
                                           "Absence of information is not proof of fraud."))
    result.checks.append(c)

    # 2 — Email
    # Compare the first email address with the official domain: the same domain is Verified; free webmail or another
    # domain is Inconsistent. If no official domain was found, the email can only be Unverified.
    if not e.email_addresses:
        c = VerificationCheck(key="email_verification", label="Email domain", status="Not enough information",
                              explanation="No email address was found in the submitted content.")
    else:
        addr = e.email_addresses[0]
        dom = addr.split("@", 1)[1].lower()
        free = is_free_email_domain(dom)
        if official and registrable_domain(dom) == official:
            c = VerificationCheck(key="email_verification", label="Email domain", status="Verified", basis="Source fact",
                                  evidence_ids=oid, explanation=f"{addr} uses the company's discoverable domain ({official}).")
        elif official and free:
            c = VerificationCheck(key="email_verification", label="Email domain", status="Inconsistent", basis="Source fact",
                                  evidence_ids=oid,
                                  explanation=f"{addr} uses free webmail ({dom}), while the company's discoverable domain is {official}.")
        elif official:
            c = VerificationCheck(key="email_verification", label="Email domain", status="Inconsistent", basis="Source fact",
                                  evidence_ids=oid,
                                  explanation=f"The email domain {dom} differs from the company's discoverable domain {official}.")
        elif free:
            c = VerificationCheck(key="email_verification", label="Email domain", status="Unverified",
                                  basis="Deterministic analysis",
                                  explanation=f"{addr} uses a free webmail provider ({dom}), so it cannot be tied to "
                                              f"{e.company_name or 'any organisation'}. A free address alone does not prove fraud.")
        elif registrable_domain(dom) in {registrable_domain(d) for d in e.domains}:
            c = VerificationCheck(key="email_verification", label="Email domain", status="Unverified",
                                  explanation=f"The email domain matches the website in the message ({dom}), but neither has "
                                              "been independently linked to the company.")
        else:
            c = VerificationCheck(key="email_verification", label="Email domain", status="Unverified",
                                  explanation=f"The email domain {dom} could not be linked to the company through independent sources.")
    result.checks.append(c)

    # 3 — Website / domain
    # Check the first website link. A reserved name such as ".example" can never be a real site (Inconsistent).
    # Otherwise compare it with the official domain; if there is none, note a registration under 180 days old.
    if not e.domains:
        c = VerificationCheck(key="domain_verification", label="Website domain", status="Not enough information",
                              explanation="No website URL was found in the submitted content.")
    else:
        d = e.domains[0]
        report = findings.domain_report(d)
        if report and report.is_reserved_tld:
            c = VerificationCheck(key="domain_verification", label="Website domain", status="Inconsistent",
                                  basis="Deterministic analysis",
                                  explanation=f"{d} uses the reserved '.{report.tld}' name (RFC 2606), which cannot host a "
                                              "real public website — the link cannot belong to an operating company site.")
        elif official and registrable_domain(d) == official:
            c = VerificationCheck(key="domain_verification", label="Website domain", status="Verified" if corroborated else "Unverified",
                                  basis="Source fact", evidence_ids=oid,
                                  explanation=f"{d} matches the company's discoverable domain."
                                  + ("" if corroborated else " It has not been independently corroborated."))
        elif official:
            c = VerificationCheck(key="domain_verification", label="Website domain", status="Inconsistent", basis="Source fact",
                                  evidence_ids=oid,
                                  explanation=f"{d} differs from the company's discoverable domain {official}.")
        elif report and report.age_days is not None and report.age_days < 180:
            c = VerificationCheck(key="domain_verification", label="Website domain", status="Unverified", basis="Domain registry (RDAP)",
                                  explanation=f"{d} was registered only {report.age_days} days ago ({report.registration_date}) "
                                              "and could not be linked to the company.")
        else:
            c = VerificationCheck(key="domain_verification", label="Website domain", status="Unverified",
                                  explanation=f"{d} could not be linked to the company through independent sources.")
    result.checks.append(c)

    # 4 — Recruiter
    # Verified only if a public source mentions the recruiter together with the company (or the recruiter alone when
    # no company is known). Even then it shows a link between them, not who sent the message.
    if not e.recruiter_name:
        c = VerificationCheck(key="recruiter_verification", label="Recruiter identity", status="Not enough information",
                              explanation="No recruiter name was found in the submitted content.")
    elif not has_evidence_source:
        c = VerificationCheck(key="recruiter_verification", label="Recruiter identity", status="Not enough information",
                              explanation=f"'{e.recruiter_name}' could not be checked because live search is unavailable.")
    else:
        both = [ev.id for ev in findings.evidence
                if e.recruiter_name in ev.mentions and (not e.company_name or e.company_name in ev.mentions)]
        if both:
            c = VerificationCheck(key="recruiter_verification", label="Recruiter identity", status="Verified", basis="Source fact",
                                  evidence_ids=both[:3],
                                  explanation=f"Public source(s) mention {e.recruiter_name} together with "
                                              f"{e.company_name or 'the organisation'}. This suggests an association but does "
                                              "not prove this message was sent by that person.")
        else:
            c = VerificationCheck(key="recruiter_verification", label="Recruiter identity", status="Unverified", basis="Source fact",
                                  explanation=f"No public source linking {e.recruiter_name} to "
                                              f"{e.company_name or 'the organisation'} was found.")
    result.checks.append(c)

    # 5 — Payment request (message content fact)
    # This simply records whether step 1 found a request for money; it is a fact about the message, not a web check.
    if e.payment_request:
        c = VerificationCheck(key="payment_request", label="Payment request", status="Detected", basis="Message content",
                              explanation=f"The message asks for a payment{' of ' + e.payment_amount if e.payment_amount else ''}: "
                                          f"\"{e.payment_quote or ''}\"")
    else:
        c = VerificationCheck(key="payment_request", label="Payment request", status="Not detected", basis="Message content",
                              explanation="No request for payment was detected in the submitted content.")
    result.checks.append(c)

    # 6 — Public reports
    # Scam reports are results that use scam words and mention a detail from this message. The general scam-pattern
    # search is left out, because it describes scams in general rather than these details.
    report_evs = [ev for ev in findings.evidence
                  if ev.scam_signal and ev.mentions and ev.query_purpose != "Similar fraud patterns"]
    reports = [ev.id for ev in report_evs]
    company = (e.company_name or "").strip().lower()
    # A report naming a contact detail from this message (email, phone, domain) is strong evidence. A report naming
    # only the company is weak when that company's official domain is independently corroborated: for established
    # brands these are almost always warnings about impersonators, not evidence against the company itself.
    contact_reports = [ev.id for ev in report_evs if any(m.strip().lower() != company for m in ev.mentions)]
    # "Established" means the company's official domain is corroborated and is not the sender's own link.
    established = result.official_domain_corroborated and not self_referential
    # "Reports found" (a heavy warning sign in risk_agent.py) when a report names a contact detail or the company is
    # not established. "Needs review" (a light one) when only an established company's name appears.
    if reports and (contact_reports or not established):
        c = VerificationCheck(key="public_reports", label="Public reports", status="Reports found", basis="Source fact",
                              evidence_ids=(contact_reports + [i for i in reports if i not in contact_reports])[:5],
                              explanation=f"{len(reports)} source(s) mention these entities alongside scam/fraud terms. "
                                          "Review them — mentions can include questions or denials.")
    elif reports:
        c = VerificationCheck(key="public_reports", label="Public reports", status="Needs review", basis="Source fact",
                              evidence_ids=reports[:5],
                              explanation=f"{len(reports)} source(s) mention '{e.company_name}' alongside scam or fraud "
                                          "terms, but none mention the contact details in this message. The company's "
                                          f"official domain ({official}) is independently corroborated, so these are most "
                                          "likely warnings about impersonators rather than evidence against the company. "
                                          f"Make sure any contact really comes from {official}.")
    elif not has_evidence_source:
        c = VerificationCheck(key="public_reports", label="Public reports", status="Not enough information",
                              explanation="Public reports could not be searched because live search is unavailable.")
    else:
        c = VerificationCheck(key="public_reports", label="Public reports", status="None found", basis="Source fact",
                              explanation="No public reports specifically mentioning these entities were found. "
                                          "This does not establish legitimacy.")
    result.checks.append(c)

    # 7 — Overall identity consistency
    # Sum up the four identity checks: any Inconsistent makes the whole Inconsistent. At least one Verified, with the
    # rest lacking information, is Consistent. Nothing checkable is Not enough information; anything else Needs review.
    identity = [ch for ch in result.checks if ch.key in ("company_verification", "email_verification",
                                                          "domain_verification", "recruiter_verification")]
    statuses = {ch.status for ch in identity}
    if "Inconsistent" in statuses:
        status, expl = "Inconsistent", "At least one identity element contradicts the available evidence."
    elif statuses <= {"Verified", "Not enough information"} and "Verified" in statuses:
        status, expl = "Consistent", "The identity elements that could be checked are consistent with public evidence."
    elif statuses == {"Not enough information"}:
        status, expl = "Not enough information", "There was not enough information to assess identity consistency."
    else:
        status, expl = "Needs review", "Some identity elements could not be verified. Verify independently before acting."
    result.checks.append(VerificationCheck(key="identity_consistency", label="Identity consistency", status=status,
                                           explanation=expl, basis="Deterministic analysis",
                                           evidence_ids=sorted({i for ch in identity for i in ch.evidence_ids})))
    # Keep only evidence ids that exist
    for ch in result.checks:
        ch.evidence_ids = [i for i in ch.evidence_ids if i in ev_by_id]
    return result
