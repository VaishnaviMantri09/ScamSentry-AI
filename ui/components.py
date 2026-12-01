# In plain words: this file builds the pieces of HTML that app.py shows (the verdict, the marked-up message, the
# score table, evidence cards, the Method page tables and more). Each function returns HTML as text; app.py then
# displays it. The key safety rule: any value that came from outside (the user's message, web results, AI output)
# goes through t(), which escapes it so the browser shows it as plain text and it can never act as code.
# Colours and shapes for each status come from ui/tokens.py; the styles live in assets/app.css.
# agents/pdf_report.py reuses message_marks() and number_indicators(), so the PDF marks the same words.

"""UI components for the "Editorial case file" design.

Every function returns an HTML string for `st.markdown(..., unsafe_allow_html=True)`. All untrusted values
(submitted text, extracted entities, web snippets, model output) pass through `t()`, which HTML-escapes them and
neutralises `$` so Streamlit's Markdown never treats them as math. Links go through `safe_http_url`.

Typography encodes provenance: mono (`ss-data`, `ss-specimen`) = verbatim evidence, serif roman = ScamSentry's
findings, serif italic + label = AI-generated text.
"""
from __future__ import annotations

import html
import re
from typing import Iterable, Optional

from agents.risk_agent import CONTENT_RULES
from schemas import (AIBrief, DomainReport, Evidence, ExtractedEntities, FactClassification, Investigation,
                     RelatedInvestigation, RiskAssessment, RiskIndicator, VerificationCheck)
from ui.tokens import CHECK_STATUS, CONFIDENCE_BARS, INPUT_LABELS, RISK, RISK_GLYPH, SEVERITY, STEP, SYSTEM
from utils.helpers import pretty_ts, safe_http_url, truncate


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
# The most important safety helper here. `$` is replaced because Streamlit's Markdown would otherwise read text
# between two `$` signs as a maths formula.
def t(value: object) -> str:
    """Escape untrusted text for HTML and stop `$` from triggering Markdown math."""
    return html.escape("" if value is None else str(value), quote=True).replace("$", "&#36;")


def compact(markup: str) -> str:
    """Strip lines so Markdown never treats indented HTML as a code block, and drop blank lines (which would
    end the HTML block)."""
    return "\n".join(ln.strip() for ln in markup.strip().splitlines() if ln.strip())


# Puts HTML inside <div class="ss ...">. The component styles in assets/app.css are written for elements inside "ss".
def wrap(inner: str, cls: str = "") -> str:
    return f'<div class="ss {cls}">{inner}</div>'


# The small status shapes, drawn as SVG (a text format for drawings) in a 10 by 10 box: dot, triangle, diamond,
# ring (empty circle), and a dashed ring for a step that is running. currentColor makes each shape take the colour
# of the text around it.
_GLYPHS = {
    "dot": '<circle cx="5" cy="5" r="4.2" fill="currentColor"/>',
    "tri": '<polygon points="5,0.6 9.7,9.3 0.3,9.3" fill="currentColor"/>',
    "dia": '<polygon points="5,0.3 9.7,5 5,9.7 0.3,5" fill="currentColor"/>',
    "ring": '<circle cx="5" cy="5" r="3.9" fill="none" stroke="currentColor" stroke-width="1.5"/>',
    "run": '<circle cx="5" cy="5" r="3.9" fill="none" stroke="currentColor" stroke-width="1.5" stroke-dasharray="3 2.2"/>',
}


# One shape as inline SVG. aria-hidden hides it from screen readers, because the word next to it says the same.
# Unknown shape names fall back to the ring.
def glyph(shape: str) -> str:
    return (f'<svg class="ss-g" viewBox="0 0 10 10" width="9" height="9" aria-hidden="true" focusable="false">'
            f'{_GLYPHS.get(shape, _GLYPHS["ring"])}</svg>')


def mark(text: str, tone: str, shape: str, extra: str = "") -> str:
    """Status mark: glyph + text, both in the tone colour."""
    return f'<span class="ss-mark t-{tone} {extra}">{glyph(shape)}<span>{t(text)}</span></span>'


# Mark for an identity-check status. Unknown statuses get a neutral grey ring.
def check_mark(status: str) -> str:
    tone, shape = CHECK_STATUS.get(status, ("ink2", "ring"))
    return mark(status, tone, shape)


# Shape for an indicator's severity. Signals that lower the risk always get a green dot. The title attribute gives
# a hover tooltip such as "High severity".
def severity_glyph(ind: RiskIndicator, positive: bool = False) -> str:
    tone, shape = ("ok", "dot") if positive else SEVERITY.get(ind.severity, ("ink2", "ring"))
    return f'<span class="t-{tone}" title="{t("Reduces risk" if positive else ind.severity + " severity")}">{glyph(shape)}</span>'


# Mark for a risk level. A missing level is shown as Insufficient Evidence.
def risk_mark(level: Optional[str]) -> str:
    level = level or "Insufficient Evidence"
    tone = RISK.get(level, ("info", ""))[0]
    return mark(level, tone, RISK_GLYPH.get(level, "ring"))


# Turns evidence IDs into links that jump to that source on the page (#ev-<ID>). If `known` is given, IDs not in
# this case are dropped. If no IDs are left, a dash is shown.
def ev_links(ids: Iterable[str], known: Optional[set[str]] = None) -> str:
    ids = [i for i in ids if not known or i in known]
    if not ids:
        return '<span class="t-ink2">—</span>'
    return ", ".join(f'<a class="ss-evlink" href="#ev-{t(i)}">{t(i)}</a>' for i in ids)


# The small uppercase label placed above a block (for example "Verdict" or "Sources").
def label(text: str, extra: str = "") -> str:
    return f'<p class="ss-label {extra}">{t(text)}</p>'


# A notice box. body_html is inserted as it is (not escaped), so callers must escape outside text with t() first.
# "danger" uses role="alert" so screen readers announce it at once; the others use the gentler role="status".
def alert(kind: str, title: str, body_html: str) -> str:
    """kind: info | warn | danger | synthetic."""
    role = "alert" if kind == "danger" else "status"
    return wrap(f'<div class="ss-alert a-{kind}" role="{role}"><p class="ss-label">{t(title)}</p>'
                f'<p class="ss-alert-body">{body_html}</p></div>')


# A row of headline numbers, each with a caption (for example "12 Cases").
def figures_line(items: list[tuple[object, str]]) -> str:
    cells = "".join(f'<div class="ss-fig"><b>{t(v)}</b><span>{t(k)}</span></div>' for v, k in items)
    return wrap(f'<div class="ss-figures">{cells}</div>')


# What a section shows when it has nothing to list, with an optional hint underneath.
def empty_state(text: str, hint: str = "") -> str:
    return wrap(f'<div class="ss-empty"><p class="ss-empty-text">{t(text)}</p>'
                + (f'<p class="ss-empty-hint">{t(hint)}</p>' if hint else "") + "</div>")


# A thin dividing line. With an anchor it also gets an id, so in-page links can jump to it.
def rule(anchor: str = "", cls: str = "") -> str:
    id_attr = f' id="{t(anchor)}"' if anchor else ""
    return wrap(f'<div class="ss-rule {cls}"{id_attr}></div>')


# --------------------------------------------------------------------------- #
# Chrome
# --------------------------------------------------------------------------- #
# The "ScamSentry AI" logo text. It links to "?" (the app's address with no options), so clicking it reloads the
# start page.
def wordmark(small: bool = False) -> str:
    # Visible text is the accessible name ("ScamSentry AI"); the space keeps it two words for screen readers.
    return wrap(f'<a class="ss-wordmark{" is-small" if small else ""}" href="?" target="_self">'
                'Scam<i>Sentry</i> <small>AI</small></a>')


# Page heading: small label, title and optional intro. display=True uses the extra-large title style.
def page_title(eyebrow: str, title: str, intro: str = "", display: bool = False) -> str:
    cls = "ss-display" if display else "ss-h1"
    return wrap(label(eyebrow) + f'<h1 class="{cls}">{t(title)}</h1>'
                + (f'<p class="ss-intro">{t(intro)}</p>' if intro else ""), "ss-pagehead")


# The heading in the left-hand column of each case-file section.
def section_head(lbl: str, title: str, sub: str = "") -> str:
    return wrap(label(lbl) + f'<h2 class="ss-h2">{t(title)}</h2>'
                + (f'<p class="ss-sub">{t(sub)}</p>' if sub else ""), "ss-sechead")


# Sidebar list of services and their state. An unknown state is drawn like "off".
def system_panel(rows: list[tuple[str, str, str]]) -> str:
    """rows: (name, value text, state in SYSTEM)."""
    out = "".join(f'<div class="ss-sysrow"><span>{t(n)}</span>{mark(v, *SYSTEM.get(s, SYSTEM["off"]))}</div>'
                  for n, v, s in rows)
    return wrap(label("System") + f'<div class="ss-sys">{out}</div>')


# The fixed safety promises listed in the sidebar.
def safety_list() -> str:
    items = ["Links you paste are never opened. Only their names are analysed.",
             "Web content is treated as untrusted data, quoted with its source.",
             "Every finding states its basis and sources.",
             "Unverified does not mean fraudulent. No accusations.",
             "API keys stay on the server and are redacted from errors."]
    return wrap(label("Safety") + '<ul class="ss-safety">' + "".join(f"<li>{t(i)}</li>" for i in items) + "</ul>")


# --------------------------------------------------------------------------- #
# Investigate (S1)
# --------------------------------------------------------------------------- #
# The one-line note under the text box. It mentions history only when history is on.
def helper_line(history_on: bool) -> str:
    text = "Links you paste are never opened."
    if history_on:
        text += " Cases are saved to this app's local history."
    return wrap(f'<p class="ss-helper">{t(text)}</p>')


# The red error line under the text box. The message is escaped first; only then are `...` parts wrapped in a
# styled span, so no outside HTML can get through.
def field_error(message: str) -> str:
    # validate_input messages may contain `code` spans — render them as mono data.
    body = re.sub(r"`([^`]+)`", r'<span class="ss-data">\1</span>', t(message))
    return wrap(f'<p class="ss-field-error t-accent" role="alert">{glyph("tri")} {body}</p>')


# The six numbered steps (Read, Search, Verify, Score, Map, Report) shown under the form before a run.
def what_happens_next() -> str:
    steps = ["Read", "Search", "Verify", "Score", "Map", "Report"]
    items = "".join(f'<li><span class="n">{i:02d}</span>{s}</li>' for i, s in enumerate(steps, 1))
    return wrap(f'<div class="ss-next">{label("What happens next")}<ol>{items}</ol></div>')


# Redrawn after every step update. "Step X of Y" uses the running step if there is one, otherwise the number of
# finished steps. aria-live="polite" lets screen readers announce changes without interrupting.
def case_log(state: list[dict], input_label: str, current: Optional[int], elapsed: float) -> str:
    """Live pipeline progress. state items: agent, msg, status, ms."""
    total = len(state)
    finished = sum(1 for s in state if s["status"] in ("completed", "degraded", "failed"))
    step_no = min(total, (current + 1) if current is not None else max(1, finished))
    head = f"Investigating · {input_label} · step {step_no} of {total} · {elapsed:.0f} s"
    rows = []
    for i, s in enumerate(state, 1):
        tone, shape = STEP.get(s["status"], STEP["waiting"])
        msg = s.get("msg") or ""
        if s["status"] == "running":
            msg = (msg + "…") if msg else "Working…"
        ms = f'{s["ms"] / 1000:.1f} s' if s.get("ms") is not None else ""
        rows.append(f'<li class="st-{s["status"]}"><span class="n">{i:02d}</span>'
                    f'<span class="agent">{t(s["agent"])}</span>'
                    f'<span class="msg t-{tone}">{glyph(shape)}<span>{t(msg)}</span></span>'
                    f'<span class="ms">{ms}</span></li>')
    return wrap(f'<div class="ss-log" aria-live="polite">{label(head)}<ol>{"".join(rows)}</ol></div>')


# The "Recent cases" list on the Investigate page: a heading, then one row per risk level (date, case ID,
# company, level).
def recent_head() -> str:
    return wrap(label("Recent cases · newest per risk level"), "ss-recent-head")


def recent_row(row: dict) -> str:
    return wrap(f'<div class="ss-recent"><span class="ss-data t-ink2">{t(pretty_ts(row["created_at"]))}</span>'
                f'<span class="ss-data">{t(row["investigation_id"])}</span>'
                f'<span>{t(row["company_name"] or "Company not identified")}</span>'
                f'{risk_mark(row["risk_level"])}</div>')


def recent_empty_row(level: str) -> str:
    """Placeholder for a risk level with no saved cases yet, so all five levels are always listed."""
    return wrap(f'<div class="ss-recent"><span class="ss-data t-ink3">—</span><span></span>'
                f'<span class="t-ink2">No {t(level.lower().replace(" ", "-"))} cases yet</span>'
                f'{risk_mark(level)}</div>')


# --------------------------------------------------------------------------- #
# Case file (S2)
# --------------------------------------------------------------------------- #
# The small line at the top of a case: case ID, date and input type.
def case_meta(inv: Investigation) -> str:
    return wrap(f'<p class="ss-casemeta"><span class="ss-data">{t(inv.investigation_id)}</span> · '
                f'{t(pretty_ts(inv.created_at))} · {t(INPUT_LABELS.get(inv.input_type, inv.input_type))}</p>')


# Chooses the label above the summary. An AI-written summary is labelled "AI interpretation" plus the provider
# named in brackets in summary_source. Anything else is labelled "Rule-based summary".
def _summary_label(r: RiskAssessment) -> tuple[bool, str]:
    if r.summary_source.startswith("AI"):
        m = re.search(r"\(([^)]+)\)", r.summary_source)
        return True, "AI interpretation" + (f" · {m.group(1)}" if m else "")
    return False, "Rule-based summary"


# The verdict at the top of the case file: risk level and its meaning, confidence, the rule-based score, the first
# recommended step, the summary (in italics if AI wrote it) and the disclaimer. Critical Risk is shown as light text
# on a dark red block for extra emphasis.
def verdict_block(inv: Investigation) -> str:
    r = inv.risk
    tone, meaning = RISK.get(r.risk_level, ("info", ""))
    # Confidence meter: three small bars, of which 1 (Low), 2 (Medium) or 3 (High) are filled.
    bars = CONFIDENCE_BARS.get(r.confidence, 1)
    meter = '<span class="ss-conf" aria-hidden="true">' + "".join(
        f'<i class="{"on" if k < bars else ""}"></i>' for k in range(3)) + "</span>"
    ai, src = _summary_label(r)
    n = len(r.risk_indicators)
    # First action sits right under the verdict so it is visible on the first phone screen.
    first = (f'<div class="ss-firststep"><p class="ss-label">First step</p><p>{t(r.recommendations[0])}</p></div>'
             if r.recommendations else "")
    return wrap(f"""
    <section class="ss-verdict" aria-labelledby="verdict-level">
      {label("Verdict")}
      <p id="verdict-level" class="ss-verdict-level t-{tone}{' is-filled' if tone == 'critical' else ''}">{t(r.risk_level)}</p>
      <p class="ss-verdict-meaning">{t(meaning)}</p>
      <p class="ss-verdict-facts"><span class="ss-confwrap">Confidence {meter} {t(r.confidence)}</span>
        <span class="sep">·</span><span>Rule-based score <b class="ss-num">{r.score}</b> / 100</span>
        <span class="sep">·</span><span>{n} indicator{'s' if n != 1 else ''}</span></p>
      {first}
      <div class="ss-summary">
        {label(src, 't-ink2')}
        <p class="ss-lede{' is-ai' if ai else ''}">{t(r.summary)}</p>
      </div>
      <p class="ss-caption">{t(r.disclaimer)}</p>
    </section>""")


# "Seen before" box: up to five earlier cases that share details with this message, and what matched. Each case ID
# links to ?case=<ID>, which app.py opens when the page loads.
def seen_before(related: list[RelatedInvestigation]) -> str:
    rows = "".join(
        f'<li><a class="ss-data" href="?case={t(x.investigation_id)}" target="_self">{t(x.investigation_id)}</a>'
        f'<span class="t-ink2">{t(pretty_ts(x.created_at))}</span>'
        f'<span>{t(x.company_name or "Company not identified")}</span>{risk_mark(x.risk_level)}'
        f'<span class="ss-matched">Matched on <span class="ss-data">{t(", ".join(x.matched_on))}</span></span></li>'
        for x in related[:5])
    n = len(related)
    return wrap(f'<div class="ss-seen">{label("Seen before")}'
                f'<p class="ss-seen-title">Details from this message appear in {n} earlier case{"s" if n != 1 else ""}.</p>'
                f'<ul>{rows}</ul></div>')


# The in-page contents links for the case file: (anchor, link text). The anchors match the sections in app.py.
CONTENTS = [("what-to-do", "What to do"), ("message", "The message"), ("why", "Why"), ("identity", "Identity"),
            ("network", "Network"), ("facts", "Facts"), ("evidence", "Evidence"), ("report", "Report")]


def contents_line() -> str:
    links = "".join(f'<a href="#{a}" target="_self">{t(n)}</a>' for a, n in CONTENTS)
    return wrap(f'<nav class="ss-contents" aria-label="Case contents">{label("Contents")}{links}</nav>')


# Finds web addresses ending in .gov.in, .co.in, .in, .com, .org or .net, and the number 1930 (India's cybercrime
# helpline), so action_list can show them in the mono "data" style. It runs on text that is already escaped.
_DATA_TOKEN = re.compile(r"(\b(?:[a-z0-9-]+\.)+(?:gov\.in|co\.in|in|com|org|net)\b|\b1930\b)", re.I)
_DATA_REPL = r'<span class="ss-data">\1</span>'


# The numbered "What to do now" list of recommendations.
def action_list(recs: list[str]) -> str:
    if not recs:
        return empty_state("No specific actions for this case.")
    items = "".join(f'<li><span class="n">{i}</span><p>{_DATA_TOKEN.sub(_DATA_REPL, t(rec))}</p></li>'
                    for i, rec in enumerate(recs, 1))
    return wrap(f'<ol class="ss-actions">{items}</ol>')


# ---- Annotated message --------------------------------------------------------- #
# Numbers the risk indicators 1, 2, 3... from the largest weight down. The marked message, its footnotes, the score
# table and the PDF all use these numbers.
def number_indicators(r: RiskAssessment) -> list[tuple[int, RiskIndicator]]:
    ordered = sorted(r.risk_indicators, key=lambda i: -i.weight)
    return list(enumerate(ordered, 1))


# Reverse lookup from an indicator name (for example "Urgency or pressure tactics") back to the message-content
# category that produces it ("Urgency / pressure"), built from the rules in agents/risk_agent.py.
_NAME_TO_CATEGORY = {v[0]: k for k, v in CONTENT_RULES.items()}
# Verbs that start a payment demand, so the mark can begin at "pay" rather than at the start of the sentence.
_PAY_VERB = re.compile(r"\b(pay|paying|deposit|transfer|send|remit|submit)\b", re.I)


# Shortens the payment quote to the part from the first payment verb up to the amount (for example from "pay" up to
# "₹2,000"). If that cannot be found, the whole quote is used.
def _payment_phrase(quote: str, amount: Optional[str]) -> str:
    if amount and amount in quote:
        end = quote.index(amount) + len(amount)
        m = _PAY_VERB.search(quote, 0, end)
        if m:
            return quote[m.start():end]
    return quote


# Finds where a piece of text appears in the message: exact match first, then ignoring upper/lower case.
# Returns (start, end) positions, or None if it is not there.
def _find(text: str, needle: Optional[str]) -> Optional[tuple[int, int]]:
    if not needle or not needle.strip():
        return None
    i = text.find(needle)
    if i < 0:
        i = text.lower().find(needle.lower())
    return (i, i + len(needle)) if i >= 0 else None


# For each indicator it picks the words to mark: the payment phrase, the first sentence tagged with that warning
# sign, or the email address or link that the explanation mentions. Only text really in the message is marked.
def message_marks(inv: Investigation, numbered: list[tuple[int, RiskIndicator]]) -> list[dict]:
    """Map indicators to verbatim substrings of the submitted text. Overlapping targets share one mark."""
    text, e = inv.input_text, inv.entities
    signals = e.signals_by_category()
    spans: list[dict] = []

    # Adds one mark. If it overlaps a mark that already exists, the indicator number is added to that mark instead.
    def add(rng: Optional[tuple[int, int]], n: int) -> None:
        if not rng:
            return
        s, en = rng
        for sp in spans:
            if s < sp["end"] and en > sp["start"]:
                if n not in sp["notes"]:
                    sp["notes"].append(n)
                return
        spans.append({"start": s, "end": en, "notes": [n]})

    for n, ind in numbered:
        name, expl = ind.indicator, ind.explanation.lower()
        targets: list[str] = []
        if name == "Upfront payment request" and e.payment_quote:
            targets = [_payment_phrase(e.payment_quote, e.payment_amount)]
        elif name in _NAME_TO_CATEGORY:
            sents = signals.get(_NAME_TO_CATEGORY[name], [])[:1]
            # For a refund promise, mark just the word "refund..." (refund, refundable...), not the whole sentence.
            if _NAME_TO_CATEGORY[name] == "Refund promise" and sents:
                m = re.search(r"refund\w*", sents[0], re.I)
                targets = [m.group(0)] if m else sents
            else:
                targets = sents
        elif "email" in name.lower() or "webmail" in name.lower():
            # Email indicators: mark the addresses named in the explanation, or else the first email address.
            targets = [x for x in e.email_addresses if x.lower() in expl] or e.email_addresses[:1]
        elif any(k in name.lower() for k in ("domain", "website", "registered")):
            # Domain or website indicators: mark only links or domains that the explanation mentions.
            targets = [u for u in dict.fromkeys(e.website_urls + e.domains) if u.lower() in expl]
        # dict.fromkeys removes repeated targets but keeps their order.
        for target in dict.fromkeys(targets):
            add(_find(text, target), n)
    return sorted(spans, key=lambda sp: sp["start"])


# Escapes one piece of the message and keeps its line breaks.
def _seg(text: str) -> str:
    return t(text).replace("\n", "<br>")


# The submitted message with the marked words underlined and numbered footnotes that link to the score table.
# The message is cut into plain and marked pieces, and every piece is escaped. --d is a delay per mark, so for a new
# case the "red pen" animation draws the marks one after another (skipped if the user prefers reduced motion).
def annotated_message(inv: Investigation, numbered: list[tuple[int, RiskIndicator]], animate: bool = False) -> str:
    text = inv.input_text
    spans = message_marks(inv, numbered)
    by_n = dict(numbered)
    out, pos = [], 0
    for k, sp in enumerate(spans):
        out.append(_seg(text[pos:sp["start"]]))
        refs = ",".join(f'<a href="#ind-{n}" target="_self" aria-label="Indicator {n}">{n}</a>' for n in sp["notes"])
        out.append(f'<span class="ss-hit" style="--d:{0.15 + k * 0.32:.2f}s">{_seg(text[sp["start"]:sp["end"]])}</span>'
                   f'<sup class="ss-fn" style="--d:{0.5 + k * 0.32:.2f}s">{refs}</sup>')
        pos = sp["end"]
    out.append(_seg(text[pos:]))

    # Notes under the message: each indicator that marks some words, in the order it first appears in the text.
    noted = list(dict.fromkeys(n for sp in spans for n in sp["notes"]))
    notes = "".join(
        f'<li style="--d:{0.55 + i * 0.25:.2f}s"><span class="n">{n}</span><div><p class="ss-note-title">{t(by_n[n].indicator)}'
        f'<span class="ss-w">+{by_n[n].weight}</span></p></div></li>'
        for i, n in enumerate(noted))
    caption = (f"Marked: {len(noted)} of {len(numbered)} indicators point to specific words in the message."
               if numbered else "No risk indicators point to specific words in this message.")
    return wrap(f"""
    <figure class="ss-figure{' ss-anim' if animate and spans else ''}">
      <div class="ss-fighead">{label("Submitted text · " + INPUT_LABELS.get(inv.input_type, inv.input_type))}{label("Fig. 1")}</div>
      <p class="ss-specimen">{''.join(out)}</p>
      {f'<ol class="ss-notes">{notes}</ol>' if notes else ''}
      <figcaption>{t(caption)}</figcaption>
    </figure>""")


# "Found in the text": the company, contacts, job details and payment request taken from the message, with "Not
# found" for anything missing. The label names the extraction method (rules alone, or a model plus rules).
def entity_list(e: ExtractedEntities) -> str:
    pay = (f"{e.payment_amount or 'Amount not stated'} requested" if e.payment_request else "None requested")
    rows = [("Company", e.company_name), ("Recruiter", e.recruiter_name), ("Email", ", ".join(e.email_addresses)),
            ("Phone", ", ".join(e.phone_numbers)), ("Website", ", ".join(e.website_urls)), ("Job title", e.job_title),
            ("Salary", e.salary), ("Payment", pay)]
    items = "".join(f'<dt>{t(k)}</dt><dd class="{"ss-data" if v else "t-ink2"}">{t(v) if v else "Not found"}</dd>'
                    for k, v in rows)
    return wrap(f'<div class="ss-found">{label("Found in the text · " + e.extraction_method)}<dl class="ss-dl">{items}</dl></div>')


# ---- Score ledger --------------------------------------------------------------- #
# One row of the score table: the weight (with a real minus sign for negatives), the indicator with an expandable
# explanation, its basis and evidence links. Numbered rows get id="ind-N" so footnotes in the message can jump here.
def _ledger_row(n: Optional[int], ind: RiskIndicator, known: set[str], positive: bool = False) -> str:
    w = f"{'+' if ind.weight > 0 else '−' if ind.weight < 0 else ''}{abs(ind.weight)}"
    num = f'<span class="ss-n">{n}</span>' if n else '<span class="ss-n"></span>'
    rid = f' id="ind-{n}"' if n else ""
    return (f'<tr{rid} class="{"is-pos" if positive else ""}"><td class="w">{w}</td>'
            f'<td class="ind"><details><summary>{num}{severity_glyph(ind, positive)}<span class="name">{t(ind.indicator)}</span></summary>'
            f'<p>{t(ind.explanation)}</p><p class="meta">Confidence {t(ind.confidence)}</p></details></td>'
            f'<td class="basis">{t(ind.basis)}</td><td class="ev">{ev_links(ind.evidence_ids, known)}</td></tr>')


# The "Why this verdict" table: risk indicators, then the signals that lower the risk, then the final score. If the
# plain sum of the weights differs from the score, the footer shows the sum and notes it was capped to 0-100.
def score_ledger(numbered: list[tuple[int, RiskIndicator]], r: RiskAssessment, known: set[str]) -> str:
    if not numbered and not r.positive_signals:
        return empty_state("No risk indicators were identified in the available information.",
                           "Absence of warning signs is not proof that the message is genuine.")
    body = "".join(_ledger_row(n, ind, known) for n, ind in numbered)
    pos = "".join(_ledger_row(None, p, known, positive=True) for p in r.positive_signals)
    raw = sum(i.weight for _, i in numbered) + sum(p.weight for p in r.positive_signals)
    total_note = "Rule-based score (0–100)" if raw == r.score else f"Rule-based score (sum {raw}, capped to 0–100)"
    return wrap(f"""
    <div class="ss-cq"><table class="ss-ledger">
      <caption class="sr-only">How the rule-based score was calculated</caption>
      <thead><tr><th scope="col" class="w">Weight</th><th scope="col">Indicator</th><th scope="col">Basis</th><th scope="col">Evidence</th></tr></thead>
      <tbody>{body}{pos}</tbody>
      <tfoot><tr><td class="w">{r.score}</td><td colspan="3">{t(total_note)}</td></tr></tfoot>
    </table></div>
    <p class="ss-caption">Select an indicator to read why it was raised. Weights are summed and capped at 0–100.
    Critical Risk also requires evidence from outside the message. The score is not a probability.</p>""")


# Identity checks: one block per check with its status mark, explanation, basis and evidence links.
def check_rows(checks: list[VerificationCheck], known: set[str]) -> str:
    if not checks:
        return empty_state("No identity checks were run.")
    rows = "".join(
        f'<div class="ss-check"><p class="ss-check-k">{t(c.label)}</p><div class="ss-check-v">{check_mark(c.status)}'
        f'<p>{t(c.explanation)}</p><p class="meta">Basis: {t(c.basis)}'
        + (f' · Evidence {ev_links(c.evidence_ids, known)}' if c.evidence_ids else "") + "</p></div></div>"
        for c in checks)
    return wrap(f'<div class="ss-cq"><div class="ss-checks">{rows}</div></div>')


# Four boxes that keep things apart: verified facts, the sender's claims, interpretations (in italics, as AI text)
# and missing information. An empty box says "None."
def facts_grid(fc: FactClassification) -> str:
    blocks = [("Verified facts", fc.verified_facts, ""), ("Sender's claims", fc.unverified_claims, ""),
              ("Interpretations", fc.ai_interpretations, "is-ai"), ("Missing information", fc.missing_information, "")]
    cells = "".join(f'<div class="ss-factcell">{label(title)}<ul class="{cls}">'
                    + "".join(f"<li>{t(x)}</li>" for x in (items or ["None."])) + "</ul></div>"
                    for title, items, cls in blocks)
    return wrap(f'<div class="ss-cq"><div class="ss-facts">{cells}</div></div>')


# ---- Evidence ------------------------------------------------------------------- #
# One evidence card: ID, title, warning flags, details and a short quoted excerpt. The title is a link only for a
# plain http/https address (safe_http_url blocks others, such as javascript: links). It opens in a new tab, and
# rel="noopener noreferrer nofollow" stops that page from controlling this one or seeing where the visit came from.
def evidence_item(x: Evidence) -> str:
    url = safe_http_url(x.url)
    title = (f'<a href="{t(url)}" target="_blank" rel="noopener noreferrer nofollow">{t(x.title)}'
             f'<span class="ss-ext" aria-hidden="true">↗</span><span class="sr-only"> (opens in new tab)</span></a>'
             if url else t(x.title))
    flags = []
    if x.is_synthetic:
        flags.append(mark("Synthetic: not a real source", "warn", "dia"))
    if x.scam_signal:
        flags.append(mark("Mentions scam or fraud terms", "accent", "tri"))
    meta = " · ".join(t(p) for p in [x.source_domain or x.provider, x.query_purpose, pretty_ts(x.retrieved_at),
                                      f"Relevance {x.relevance}", f"Reliability {x.reliability}"] if p)
    snippet = (f'<div class="ss-snip">{label("Source text")}<p class="ss-specimen">{t(truncate(x.snippet, 420))}</p></div>'
               if x.snippet else "")
    return (f'<article class="ss-ev" id="ev-{t(x.id)}"><p class="ss-ev-title"><span class="ss-data ss-evid">{t(x.id)}</span>{title}</p>'
            f'<p class="ss-ev-meta">{" ".join(flags)}{" · " if flags else ""}{meta}</p>{snippet}</article>')


def evidence_list(items: list[Evidence]) -> str:
    return wrap(f'<div class="ss-evlist">{"".join(evidence_item(x) for x in items)}</div>')


# The You.com cited brief, labelled and styled as AI interpretation. Citations become links only for evidence with
# a safe http/https address. The answer is split into paragraphs at blank lines.
def ai_brief(brief: AIBrief, ev_map: dict[str, Evidence]) -> str:
    cites = " ".join(
        f'<a class="ss-cite" href="{t(safe_http_url(ev_map[i].url))}" target="_blank" rel="noopener noreferrer nofollow">'
        f'{t(i)} {t(truncate(ev_map[i].source_domain or ev_map[i].title, 32))}<span aria-hidden="true">↗</span></a>'
        for i in brief.evidence_ids if i in ev_map and safe_http_url(ev_map[i].url))
    paras = "".join(f'<p class="ss-lede is-ai">{t(p.strip())}</p>' for p in re.split(r"\n\s*\n", brief.answer) if p.strip())
    return wrap(f"""
    <div class="ss-brief">
      {label("AI interpretation · " + brief.provider, "t-ink2")}
      <p class="ss-ev-meta">Asked: <span class="ss-data">{t(brief.query)}</span></p>
      {paras}
      {f'<p class="ss-cites">{label("Cited sources")}{cites}</p>' if cites else ''}
      <p class="ss-caption">This is an AI interpretation of the cited sources. It does not change the rule-based score.
      Each citation is listed under Sources with its verbatim excerpt.</p>
    </div>""")


# The Domains tab: for each domain, its role, registration date and age (from RDAP, the public domain-registration
# lookup), the registrar, and warning signs found in the name itself ("lexical flags").
def domain_records(reports: list[DomainReport]) -> str:
    if not reports:
        return empty_state("No domains were found to analyse.")
    out = []
    for rep in reports:
        flags = "".join(f"<li>{t(f)}</li>" for f in rep.lexical_flags) or "<li>No lexical red flags.</li>"
        reg = (f"Registered {rep.registration_date} ({rep.age_days} days ago)" if rep.registration_date
               else (rep.rdap_message or "Registration data not available"))
        if rep.registrar:
            reg += f" · Registrar {rep.registrar}"
        extra = " · free email provider" if rep.is_free_email_provider else ""
        out.append(f'<div class="ss-domain"><p class="ss-ev-title"><span class="ss-data">{t(rep.domain)}</span></p>'
                   f'<p class="ss-ev-meta">Role: {t(rep.role)}{t(extra)} · {t(reg)}</p><ul class="ss-flags">{flags}</ul></div>')
    return wrap("".join(out) + '<p class="ss-caption">Domains are analysed as text and through the public RDAP '
                'registry. Submitted links are never visited.</p>')


# Analyst details: which model, search, cited-answer and history settings the case ran with.
def capabilities(caps: dict[str, str]) -> str:
    names = {"llm": "Model", "search": "Search", "answer": "Cited answer", "history": "History"}
    items = "".join(f"<dt>{t(names.get(k, k))}</dt><dd>{t(v)}</dd>" for k, v in caps.items())
    return wrap(f'<dl class="ss-dl">{items}</dl>')


# --------------------------------------------------------------------------- #
# Method (S4)
# --------------------------------------------------------------------------- #
# The six steps explained on the Method page, as (step label, headline, description).
def steps_rows() -> str:
    steps = [
        ("01 · Read", "Every name, number and link, checked against your text.",
         "The Input Intelligence Agent extracts the company, recruiter, email addresses, phone numbers, links, salary and "
         "any payment demand, and tags pressure tactics such as urgency, secrecy and refund promises. An AI model helps, "
         "but anything it returns that isn't in your text word for word is thrown away."),
        ("02 · Search", "Live web searches and one cited answer.",
         "The Web Investigation Agent runs up to seven You.com searches at once (the company, scam reports about it, the "
         "domain, the email address, the recruiter, the phone number and similar fraud patterns) and asks You.com Answer "
         "for a cited brief. Every source keeps its URL and the time it was retrieved."),
        ("03 · Verify", "The sender's own link never counts as proof.",
         "The Identity Verification Agent finds the company's official domain on its own, then checks the email, website "
         "and recruiter against it. Domain age comes from the public RDAP registry."),
        ("04 · Score", "A verdict you can audit line by line.",
         "The Risk Assessment Agent adds up weighted indicators. The message alone can reach High Risk; Critical Risk "
         "needs evidence from outside it. Insufficient Evidence is an allowed answer."),
        ("05 · Map", "See how the scam connects.",
         "The Scam Network Graph draws the company, people, emails, domains and phone numbers. Colour shows status, "
         "shape shows the type, and anything seen in an earlier case is linked across cases."),
        ("06 · Report", "Facts, claims and interpretations, kept apart.",
         "The Reporting Agent writes the case up as Markdown or PDF, separating what was verified from what the sender "
         "claimed, what was interpreted, and what is still unknown."),
    ]
    rows = "".join(f'<li class="ss-step"><p class="ss-label">{t(a)}</p><div><h3 class="ss-h3">{t(b)}</h3>'
                   f'<p>{t(c)}</p></div></li>' for a, b, c in steps)
    return wrap(f'<ol class="ss-steps">{rows}</ol>')


# The weights and level rules shown on the Method page. They are a hand-kept copy of the rules in
# agents/risk_agent.py: if a weight changes there, change it here too, as nothing checks that they match.
WEIGHTS_UP = [("+35", "Upfront payment request"), ("+25", "Public scam reports mention these entities"),
              ("+20", "Email domain does not match the company"), ("+20", "Website differs from the official domain"),
              ("+20", "Domain registered in the last 90 days (+10 if under a year)"),
              ("+20", "Request for sensitive personal or financial data"),
              ("+12", "Free webmail used for corporate recruitment"), ("+12", "Website link cannot be a real public site"),
              ("+10", "Entities seen in previous investigations"), ("+10", "Unrealistic earnings promise"),
              ("+8", "Unsolicited selection, urgency, off-platform contact, secrecy, or a fee framed as refundable (each)"),
              ("+6", "Suspicious domain characteristics"), ("+5", "Company could not be found online"),
              ("+5", "Company name appears in scam or impersonation warnings (established company, none of this "
                     "message's contact details matched)"),
              ("+5", "Matches a publicly documented scam pattern")]
WEIGHTS_DOWN = [("−15", "Email matches the company's discoverable domain"),
                ("−10", "Website matches the company's discoverable domain"),
                ("−5", "Company has a discoverable online presence"),
                ("−5", "Recruiter linked to the company in public sources"),
                ("−5", "Domain registered more than five years ago")]
LEVELS = [("Critical Risk", "Score 70 or more and a high-severity indicator from a source outside the message."),
          ("High Risk", "Score 40 or more."), ("Moderate Risk", "Score 20 or more."), ("Low Risk", "Score under 20."),
          ("Insufficient Evidence", "Nothing was found to judge either way.")]


# Three tables for the Method page: what raises the score, what lowers it, and the rule for each level. The
# captions are hidden on screen (sr-only) but read out by screen readers.
def weights_table() -> str:
    def rows(items):
        return "".join(f'<tr><td class="w">{t(w)}</td><td>{t(n)}</td></tr>' for w, n in items)
    levels = "".join(f'<tr><td>{risk_mark(lv)}</td><td>{t(d)}</td></tr>' for lv, d in LEVELS)
    return wrap(f"""
    <table class="ss-ledger ss-weights"><caption class="sr-only">Indicators that raise the score</caption>
      <thead><tr><th scope="col" class="w">Weight</th><th scope="col">Raises the score</th></tr></thead><tbody>{rows(WEIGHTS_UP)}</tbody></table>
    <table class="ss-ledger ss-weights"><caption class="sr-only">Signals that lower the score</caption>
      <thead><tr><th scope="col" class="w">Weight</th><th scope="col">Lowers the score</th></tr></thead><tbody>{rows(WEIGHTS_DOWN)}</tbody></table>
    <table class="ss-ledger ss-levels"><caption class="sr-only">Risk levels</caption>
      <thead><tr><th scope="col">Level</th><th scope="col">Rule</th></tr></thead><tbody>{levels}</tbody></table>
    <p class="ss-caption">Weights are summed and capped at 0–100. The score is a rule-based indicator, not a
    statistically validated probability.</p>""")


# What the four main identity-check statuses mean, each with its shape and word.
def status_meanings() -> str:
    items = [("Verified", "Independent sources support the claim."),
             ("Inconsistent", "The evidence contradicts the claim."),
             ("Unverified", "The claim could not be confirmed. This is not proof of fraud."),
             ("Not enough information", "There was nothing to check against.")]
    rows = "".join(f'<div class="ss-check"><div class="ss-check-k">{check_mark(s)}</div><div class="ss-check-v"><p>{t(d)}</p></div></div>'
                   for s, d in items)
    return wrap(f'<div class="ss-checks">{rows}</div>')


# Small shared helpers: an escaped bullet list, and label-plus-description rows.
def bullet_list(items: list[str]) -> str:
    return wrap('<ul class="ss-bullets">' + "".join(f"<li>{t(i)}</li>" for i in items) + "</ul>")


def definition_rows(items: list[tuple[str, str]]) -> str:
    rows = "".join(f'<div class="ss-check"><p class="ss-check-k">{t(k)}</p><div class="ss-check-v"><p>{t(v)}</p></div></div>'
                   for k, v in items)
    return wrap(f'<div class="ss-checks">{rows}</div>')


# The key for the network graph: node colour = status, line style = kind of link, shape = entity type.
# It describes the drawing made by services/graph_service.py.
def graph_legend() -> str:
    status = [("Verified", "ok"), ("Unverified", "warn"), ("Risk", "accent"), ("Neutral", "ink2")]
    lines = [("Verified connection", "ok", "solid"), ("Claimed / unverified", "ink2", "dashed"),
             ("Suspected / risk", "accent", "dashed"), ("Supported by source", "info", "dotted"),
             ("Seen in history", "warn", "solid")]
    s = "".join(f'<li>{mark(n, tone, "dot")}</li>' for n, tone in status)
    ln = "".join(f'<li><span class="ss-line t-{tone}" style="border-top-style:{style}"></span>{t(n)}</li>' for n, tone, style in lines)
    shapes = ("Company: hexagon · Recruiter: circle · Email and phone: diamond · Website: square · "
              "Official domain: star · Payment request: triangle · Earlier case: box")
    return wrap(f'<div class="ss-legend">{label("Node colour = status")}<ul>{s}</ul>{label("Line = relationship")}'
                f'<ul>{ln}</ul>{label("Shape = entity type")}<p class="ss-sub">{t(shapes)}</p></div>')
