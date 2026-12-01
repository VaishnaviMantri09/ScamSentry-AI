# In plain words: this file checks a website or email domain name for warning signs, such as a reserved name
# like ".example", a top-level domain (the last part, like .xyz) often seen in scams, free webmail, or the
# company's name with extra words added. It can also ask RDAP (the public domain-registration lookup) when
# the domain was registered and by which registrar. Important: it never opens the link the user submitted.
# It reads the name as text and only contacts the fixed RDAP service at rdap.org (plus the registry's own
# RDAP server that rdap.org redirects to, HTTPS only). Called by agents/investigation_agent.py and
# agents/verification_agent.py; the graph also uses is_free_email_domain().

"""Domain intelligence.

SSRF safety: we NEVER request the submitted URL. We only analyse the hostname string and (optionally)
query the public RDAP bootstrap service at a fixed, trusted host (rdap.org) for registration data.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote, urljoin

import requests

from config import settings
from schemas import DomainReport
from utils.helpers import company_slugs, compact, domain_label, is_public_hostname, redact, registrable_domain

log = logging.getLogger("scamsentry.domain")

# Safety limits for RDAP lookups: a reply over 512 KB is rejected, and at most 3 redirects are followed.
RDAP_MAX_BYTES = 512 * 1024  # real RDAP domain records are a few KB
RDAP_MAX_REDIRECTS = 3

# Public webmail services. They are not looked up in RDAP, and the identity checks note when a company's
# recruiter writes from one of them.
FREE_EMAIL_PROVIDERS = {
    "gmail.com", "googlemail.com", "yahoo.com", "yahoo.in", "yahoo.co.in", "ymail.com", "outlook.com",
    "hotmail.com", "live.com", "msn.com", "aol.com", "icloud.com", "me.com", "mail.com", "gmx.com",
    "gmx.net", "proton.me", "protonmail.com", "zoho.com", "zohomail.in", "rediffmail.com", "yandex.com",
    "yandex.ru", "tutanota.com", "mail.ru", "inbox.com", "qq.com", "163.com",
}
# IANA-reserved names (RFC 2606 / RFC 6761) — cannot be registered as real public websites.
RESERVED_TLDS = {"example", "test", "invalid", "localhost", "local"}
RESERVED_DOMAINS = {"example.com", "example.net", "example.org"}
# TLDs frequently abused in phishing/scam campaigns (heuristic only — many legitimate sites use them).
ABUSED_TLDS = {"xyz", "top", "club", "online", "site", "icu", "buzz", "live", "work", "click", "link", "shop",
               "rest", "fit", "monster", "cyou", "sbs", "cfd", "tk", "ml", "ga", "cf", "gq", "pw", "loan", "win"}
# Recruitment words that, added to a company name in a domain (for example "globex-careers.com"), make a
# common look-alike pattern. Used by the look-alike check in analyze_domain().
RECRUITMENT_BAIT_WORDS = ("career", "careers", "jobs", "job", "hr", "hiring", "recruit", "recruitment",
                          "onboard", "onboarding", "offer", "verify", "verification", "secure", "official", "apply")


# True if the domain is one of the public webmail services listed above.
def is_free_email_domain(domain: str) -> bool:
    return (domain or "").lower() in FREE_EMAIL_PROVIDERS


# Builds a DomainReport for one domain: basic facts, warning flags based only on the name, then (if allowed)
# an RDAP registration lookup. `role` says where the domain came from: "website", "email" or "official".
def analyze_domain(domain: str, company_name: Optional[str] = None, role: str = "website",
                   do_rdap: bool = True) -> DomainReport:
    domain = (domain or "").lower()
    reg = registrable_domain(domain)
    tld = domain.rsplit(".", 1)[-1] if "." in domain else ""
    report = DomainReport(domain=domain, registrable_domain=reg, role=role, tld=tld,
                          valid_syntax=is_public_hostname(domain))
    report.is_reserved_tld = tld in RESERVED_TLDS or reg in RESERVED_DOMAINS
    report.is_free_email_provider = is_free_email_domain(reg)

    # Warning flags from the name alone. Each one is a hint, not proof.
    flags: list[str] = []
    if not report.valid_syntax:
        flags.append("Hostname is not a valid public domain name")
    if report.is_reserved_tld:
        flags.append(f"Uses reserved name '.{tld}' (RFC 2606) — cannot be a real, publicly registered website")
    if tld in ABUSED_TLDS:
        flags.append(f"Uses '.{tld}', a TLD frequently seen in scam campaigns (heuristic, not proof)")
    if domain.startswith("xn--") or ".xn--" in domain:
        flags.append("Internationalised (punycode) domain — can be used for look-alike spoofing")
    label = domain_label(domain)
    # Look-alike check: if the domain contains the company's name, flag it when recruitment words or hyphens
    # are added (for example "globex-careers.com").
    if company_name and not report.is_free_email_provider:
        slugs = company_slugs(company_name)
        report.references_company = any(s in compact(domain) for s in slugs)
        if report.references_company:
            bait = [w for w in RECRUITMENT_BAIT_WORDS if re.search(rf"(^|[-.]){w}([-.]|$)", domain)]
            if bait or "-" in label:
                flags.append("Combines the company name with extra words/hyphens "
                             f"({', '.join(bait) if bait else 'hyphenated'}) — a common look-alike pattern")
    if sum(c.isdigit() for c in label) >= 3:
        flags.append("Contains several digits in the domain name")
    if len(label) > 25:
        flags.append("Unusually long domain name")
    if domain.count(".") >= 3:
        flags.append("Deeply nested subdomains")
    report.lexical_flags = flags

    # RDAP is skipped when it is turned off (or the caller asks to skip it), for reserved or invalid names
    # (they cannot be registered), and for well-known webmail providers.
    if not do_rdap or not settings.rdap_enabled:
        report.rdap_message = "Registration lookup disabled."
    elif report.is_reserved_tld or not report.valid_syntax:
        report.rdap_message = "Skipped: reserved or invalid domain cannot have a registration record."
    elif report.is_free_email_provider:
        report.rdap_message = "Skipped: well-known public email provider."
    else:
        _rdap_lookup(report)
    return report


# Raised when an RDAP redirect points to an address that is not HTTPS; that address is never requested.
class _NonHttpsRedirect(Exception):
    pass


def _rdap_get(url: str) -> tuple[int, Optional[dict]]:
    """GET an RDAP record. rdap.org answers with a redirect to the registry's own RDAP server, so redirects are
    followed by hand: every hop must be HTTPS before it is requested, and the body is capped at RDAP_MAX_BYTES."""
    headers = {"Accept": "application/rdap+json, application/json"}
    # Each request uses a timeout of 8 seconds, or SCAMSENTRY_HTTP_TIMEOUT if that is lower.
    timeout = min(settings.http_timeout, 8)
    # One loop per request: the first request plus up to RDAP_MAX_REDIRECTS redirects.
    for _ in range(RDAP_MAX_REDIRECTS + 1):
        with requests.get(url, timeout=timeout, headers=headers, stream=True, allow_redirects=False) as resp:
            if resp.is_redirect:
                url = urljoin(url, resp.headers["location"])
                if not url.startswith("https://"):
                    raise _NonHttpsRedirect(url)
                continue
            if resp.status_code != 200:
                return resp.status_code, None
            # Read the reply in pieces and stop as soon as it passes the size cap.
            body = bytearray()
            for chunk in resp.iter_content(chunk_size=16384):
                body += chunk
                if len(body) > RDAP_MAX_BYTES:
                    raise ValueError(f"RDAP response larger than {RDAP_MAX_BYTES} bytes")
            data = json.loads(bytes(body))
            return 200, data if isinstance(data, dict) else None
    # Still being redirected after the allowed number of hops: give up.
    raise ValueError("Too many RDAP redirects")


def _rdap_lookup(report: DomainReport) -> None:
    """Query the RDAP bootstrap (fixed trusted host) for registration date/registrar."""
    # quote() escapes the domain so it can only act as plain text in the URL, not change its path.
    url = settings.RDAP_URL + quote(report.registrable_domain, safe="")
    try:
        status, data = _rdap_get(url)
        # 404 means RDAP has no record. As the message says, that alone does not prove the domain is unregistered.
        if status == 404:
            report.rdap_status = "not_found"
            report.rdap_message = ("No RDAP registration record found — the domain may be unregistered, "
                                   "or its registry may not support RDAP.")
            return
        if status != 200 or data is None:
            report.rdap_status, report.rdap_message = "unavailable", f"RDAP lookup returned HTTP {status}."
            return
        # Registration date: taken from the "registration" event. The domain's age in days is counted from it.
        for event in data.get("events", []):
            if event.get("eventAction") == "registration" and event.get("eventDate"):
                report.registration_date = event["eventDate"][:10]
                created = datetime.fromisoformat(event["eventDate"].replace("Z", "+00:00"))
                if created.tzinfo is None:
                    created = created.replace(tzinfo=timezone.utc)
                report.age_days = (datetime.now(timezone.utc) - created).days
        # Registrar name: the "fn" (full name) field in the vCard (a contact-card format) of the registrar entity.
        for ent in data.get("entities", []):
            if "registrar" in (ent.get("roles") or []):
                vcard = (ent.get("vcardArray") or [None, []])[1]
                for item in vcard:
                    if isinstance(item, list) and item and item[0] == "fn":
                        report.registrar = str(item[3])[:80]
        report.rdap_status = "ok"
        report.rdap_message = "Registration data retrieved from RDAP."
    # Any failure marks the lookup "unavailable". Only the error type is shown or logged, not its details.
    except _NonHttpsRedirect:
        report.rdap_status, report.rdap_message = "unavailable", "Refused non-HTTPS redirect."
    except Exception as exc:
        report.rdap_status = "unavailable"
        report.rdap_message = f"RDAP lookup failed: {redact(type(exc).__name__, settings.secret_values())}"
        log.info("RDAP failed for %s: %s", report.registrable_domain, type(exc).__name__)
