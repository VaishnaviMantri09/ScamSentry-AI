# In plain words: this file is a toolbox of small text and domain-name functions used all over the app. It cleans
# submitted text before the investigation uses it, turns links into plain domain names (and refuses private or internal
# ones), blanks out API keys in error messages, hides personal details in history previews, and makes timestamps
# and case IDs. Nothing here touches the network or the database: each function only works on the values it is given.
# Used by: app.py (cleaning, previews), the agents (domain matching, IDs), the services (redaction, domain checks)
# and the UI/reports (safe links, short text).

"""Small, dependency-free helpers: sanitisation, domain normalisation, redaction, formatting."""
from __future__ import annotations

import ipaddress
import re
import secrets
import unicodedata
from datetime import datetime, timezone
from typing import Iterable, Optional
from urllib.parse import urlsplit

# Control characters + zero-width + bidi override characters (used to disguise text/links).
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
# What an ordinary public hostname looks like: parts made of letters, digits and hyphens, separated by dots, at most
# 253 characters, ending in a last part that starts with a letter (such as "com"). It expects lower-case input.
_HOST_RE = re.compile(r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}$")
# Name endings meant for private networks or internal use (such as .local or .internal), not for public websites,
# so names ending in them are refused.
_PRIVATE_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home", ".corp", ".intranet", ".arpa")

# Second-level registries where the registrable domain has three labels.
# For example, the part a company owns in careers.apexglobal.co.in is apexglobal.co.in, not co.in.
# This is a short hand-picked list, not the full official list of such endings.
_MULTI_LABEL_SUFFIXES = {
    "co.uk", "org.uk", "ac.uk", "gov.uk", "co.in", "org.in", "net.in", "firm.in", "gen.in", "ind.in",
    "ac.in", "gov.in", "nic.in", "res.in", "edu.in", "com.au", "net.au", "org.au", "co.nz", "co.jp",
    "com.br", "com.sg", "com.my", "co.za", "com.mx", "com.cn", "com.hk", "com.pk", "com.ng", "co.ke",
}

# Common filler words in company names. They are ignored when comparing a company name with a domain name, so
# "Apex Global Technologies Pvt Ltd" can still match apexglobal.com.
GENERIC_COMPANY_WORDS = {
    "technologies", "technology", "tech", "solutions", "services", "systems", "software", "pvt", "private",
    "ltd", "limited", "inc", "llc", "llp", "corp", "corporation", "company", "co", "group", "the", "and",
    "india", "international", "consulting", "consultants", "infotech", "enterprises", "labs", "holdings",
}


# --------------------------------------------------------------------------- #
# Time / ids
# --------------------------------------------------------------------------- #
# The current time in UTC as standard ISO text without fractions of a second, e.g. "2026-12-01T09:30:00+00:00".
# Used to time-stamp cases, searches and evidence.
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# Turns that ISO text into a readable form such as "01 Dec 2026, 09:30 UTC". Text it cannot read is returned
# unchanged, and an empty value becomes a dash.
def pretty_ts(iso: str) -> str:
    try:
        dt = datetime.fromisoformat(iso)
        return dt.strftime("%d %b %Y, %H:%M UTC")
    except (TypeError, ValueError):
        return iso or "—"


# A new case ID: "INV-", today's UTC date, then 6 random characters from 0-9 and A-F, e.g. "INV-20261201-A1B2C3".
def new_investigation_id() -> str:
    return f"INV-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(3).upper()}"


# --------------------------------------------------------------------------- #
# Text safety
# --------------------------------------------------------------------------- #
# Cleans submitted text before the investigation uses it (app.py calls this just before a run starts). Scam
# messages can hide invisible characters, or characters that make text display in a different order than it is
# stored, so a word or link can look different from what it really is. NFKC normalisation turns look-alike forms
# (such as full-width letters) into plain ones so later pattern matching sees ordinary text. Line endings are
# unified, runs of blank lines are reduced to one, and the text is cut to max_chars; the True/False tells the
# caller whether it was cut.
def sanitize_text(text: str, max_chars: int = 8000) -> tuple[str, bool]:
    """Normalise unicode, strip control/bidi characters, collapse blank lines. Returns (text, truncated)."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _CONTROL_CHARS.sub("", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    truncated = len(text) > max_chars
    return (text[:max_chars], truncated)


# Removes secrets from error text before it is shown or logged. Every known secret (the API keys from
# settings.secret_values()) is replaced with "***", and anything that looks like key=..., api_key=... or token=...
# (as in a web address) is masked too.
def redact(message: str, secret_values: Iterable[str]) -> str:
    message = str(message or "")
    for s in secret_values:
        if s:
            message = message.replace(s, "***")
    return re.sub(r"(api_key|key|token)=([^&\s'\"]+)", r"\1=***", message, flags=re.I)


# Hides personal details in the history list preview. An email keeps only its first character and its domain
# (j***@example.com); a long run of digits, such as a phone number, keeps only its start and its last two digits.
def mask_pii(text: str) -> str:
    """Mask emails / long digit runs for previews (history list)."""
    def _mask_email(m: re.Match) -> str:
        user, domain = m.group(1), m.group(2)
        return f"{user[:1]}***@{domain}"

    text = re.sub(r"([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+\.[A-Za-z]{2,})", _mask_email, text)
    return re.sub(r"(\+?\d[\d\s-]{3})[\d\s-]{4,}(\d{2})", r"\1****\2", text)


# Shortens text to at most n characters, ending with an ellipsis character when something was cut.
def truncate(text: str, n: int) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


# Returns the link only if it starts with http:// or https://, otherwise an empty string. A "javascript:" link,
# for example, could run code in the browser when clicked.
def safe_http_url(url: str) -> str:
    """Only allow http(s) links to be rendered as clickable (prevents javascript:/data: links)."""
    url = (url or "").strip()
    return url if re.match(r"^https?://", url, re.I) else ""


# --------------------------------------------------------------------------- #
# Domains (SSRF-aware: we only analyse names, we never fetch submitted URLs)
# --------------------------------------------------------------------------- #
# SSRF (server-side request forgery) means tricking a server into contacting an address an attacker chose, such as
# a machine on its own private network. This app never opens submitted links; it only reads the names as text.
# On top of that, IP addresses and internal names are refused here, so only ordinary public names are investigated.
#
# is_public_hostname: True only for a normal public name such as example.com. Raw IP addresses, "localhost",
# private-network endings and badly formed names all give False.
def is_public_hostname(host: str) -> bool:
    if not host:
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False  # raw IPs are never treated as investigable public hostnames
    except ValueError:
        pass
    if host == "localhost" or host.endswith(_PRIVATE_SUFFIXES):
        return False
    return bool(_HOST_RE.match(host))


# Example: "https://WWW.Example.com/jobs" becomes "example.com". Steps: trim punctuation left over from a sentence,
# add "http://" if missing so the address parser can read a bare domain, keep only the hostname, lower-case it,
# convert international letters to their ASCII "xn--" form (IDNA), drop a leading "www.", then check it is public.
def normalize_host(value: str) -> Optional[str]:
    """Turn a URL or bare domain into a normalised hostname, or None if invalid / non-public."""
    v = (value or "").strip().strip(".,;:!?)(]['\"<>")
    if not v:
        return None
    if "://" not in v:
        v = "http://" + v
    try:
        host = urlsplit(v).hostname
    except ValueError:
        return None
    if not host:
        return None
    host = host.rstrip(".").lower()
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return None
    if host.startswith("www."):
        host = host[4:]
    return host if is_public_hostname(host) else None


# The part of a hostname that someone actually registers and owns: careers.apexglobal.com -> apexglobal.com.
# For endings in _MULTI_LABEL_SUFFIXES (such as co.uk) it keeps three parts instead of two.
# domain_label (below) then takes just the name part of that, without the ending.
def registrable_domain(host: str) -> str:
    labels = (host or "").lower().split(".")
    if len(labels) >= 3 and ".".join(labels[-2:]) in _MULTI_LABEL_SUFFIXES:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def domain_label(host: str) -> str:
    """'careers.apexglobal.co.in' -> 'apexglobal'."""
    return registrable_domain(host).split(".")[0]


# compact: lower-case and keep only letters and digits ("Apex Global" -> "apexglobal"), so names and domains can be
# compared. company_tokens: the lower-case words of a company name, ignoring one-character words.
def compact(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def company_tokens(name: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", (name or "").lower()) if len(t) >= 2]


# Squeezed-together spellings of a company name, with and without the filler words, to look for inside domain
# names. For "Apex Global Technologies Pvt Ltd" this gives "apexglobaltechnologiespvtltd" and "apexglobal".
# A first real word of 6 or more characters also counts on its own. Spellings shorter than 5 characters are dropped.
def company_slugs(name: str) -> set[str]:
    """Compact forms of a company name used for fuzzy domain matching (min length 5)."""
    tokens = company_tokens(name)
    core = [t for t in tokens if t not in GENERIC_COMPANY_WORDS]
    slugs = {"".join(tokens), "".join(core)}
    if len(core) >= 2:
        slugs.add("".join(core[:2]))
    if core and len(core[0]) >= 6:
        slugs.add(core[0])
    return {s for s in slugs if len(s) >= 5}


# Removes repeats while keeping the original order. Two items count as the same if they differ only in capitals or
# surrounding spaces; the first spelling is kept, and empty items are dropped.
def dedupe(items: Iterable[str]) -> list[str]:
    seen, out = set(), []
    for item in items:
        key = (item or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item.strip())
    return out
