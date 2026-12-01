# In plain words: this is the file you run (`streamlit run app.py`). It draws every screen and connects the buttons
# to the work. Streamlit re-runs this whole file from top to bottom after every click or edit, so anything that must
# survive between runs is kept in session state (Streamlit's per-browser memory, st.session_state).
# The investigation itself is done by agents/pipeline.py. The HTML pieces come from ui/components.py (which escapes
# all outside text), the styles from assets/app.css, and saved cases from database/db.py (a local SQLite file).
# Screens: Investigate (the form, then the case file), History, Method, and a sidebar showing which services are on.

"""ScamSentry AI — Streamlit frontend.

Design system: "Editorial case file". Components: ui/components.py. Styles: assets/app.css.
Screens: Investigate (S1) → Case file (S2) · History (S3) · Method (S4) · sidebar System panel (S5).
"""
from __future__ import annotations

import math
import secrets
import time
from pathlib import Path

import streamlit as st

# The folder this file is in, used to find the assets/ folder (styles and icon).
BASE_DIR = Path(__file__).resolve().parent
# The browser-tab title, icon and wide layout are set first, before the rest of the app is imported or drawn.
# That is why the imports below come after code; `noqa: E402` tells the linter (code checker) this is on purpose.
st.set_page_config(page_title="ScamSentry AI · Investigate suspicious messages",
                   page_icon=str(BASE_DIR / "assets" / "favicon-180.png"), layout="wide",
                   initial_sidebar_state="auto")

import pandas as pd  # noqa: E402

from agents.input_agent import validate_input  # noqa: E402
from agents.pipeline import STEPS, run_investigation  # noqa: E402
from agents.reporting_agent import pdf_bytes  # noqa: E402
from config import settings, setup_logging  # noqa: E402
from database import db  # noqa: E402
from schemas import INPUT_TYPES, Investigation  # noqa: E402
from services.graph_service import render_graph_html  # noqa: E402
from services.llm_service import LLMService, blocked_status  # noqa: E402
from ui import components as ui  # noqa: E402
from ui.tokens import INPUT_LABELS, RISK_ORDER  # noqa: E402
from utils.helpers import mask_pii, pretty_ts, sanitize_text, truncate  # noqa: E402
from utils.rate_limit import SlidingWindowLimiter  # noqa: E402

# Send the app's log messages to the terminal (stderr) at the level from the settings. Safe to repeat on every rerun.
setup_logging(settings.log_level)

# The built-in example behind the "Try the sample offer" button. Its link ends in `.example`, a reserved name that
# can never be a real website.
SAMPLE = ("Congratulations! You have been shortlisted for the AI Engineer position at Apex Global Technologies. "
          "Your salary will be ₹12 LPA. To secure your position, pay a refundable onboarding and verification fee of "
          "₹2,000. Contact our recruiter at hr.apexglobal@gmail.com and visit apexglobal-careers.example.")
# Hint text shown in the empty text box; it changes with the chosen input type.
PLACEHOLDERS = {
    "Job Offer": "Paste the full job offer, recruiter message or offer letter…",
    "Suspicious Message": "Paste the SMS, WhatsApp, email or social media message…",
    "Website URL": "For example careers-company-verify.xyz. The address is analysed as text and never visited.",
    "Company Name": "For example Apex Global Technologies",
    "Email Address": "For example hr.recruiter@gmail.com",
}
# The three pages in the header's page switcher.
NAV = ["Investigate", "History", "Method"]


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
# Shorthand used throughout this file: show HTML built by ui/components.py. compact() removes indentation and blank
# lines so Markdown does not turn the HTML into a code block. unsafe_allow_html lets Streamlit show HTML at all;
# this is acceptable because the components escape every outside value with ui.t().
def H(markup: str) -> None:
    st.markdown(ui.compact(markup), unsafe_allow_html=True)


# Shows the network graph page inside a frame. Newer Streamlit has st.iframe; older versions use components.html.
def embed_html(markup: str, height: int) -> None:
    """Embed the self-built graph page (all untrusted values are JSON-escaped and rendered via textContent)."""
    if hasattr(st, "iframe"):
        st.iframe(markup, height=height)
    else:  # older Streamlit
        import streamlit.components.v1 as components
        components.html(markup, height=height, scrolling=False)


# Reads the stylesheet (assets/app.css) and adds it to the page. Called on every rerun, as the page is rebuilt.
def inject_css() -> None:
    css = (BASE_DIR / "assets" / "app.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# Used as `with section(...):`, so whatever is drawn inside the block lands in the right-hand content column.
def section(anchor: str, lbl: str, title: str, sub: str = ""):
    """Case-file section pattern: hairline, then label column (1/4) + content column (3/4). Returns the content column."""
    H(ui.rule(anchor, "sec"))
    left, right = st.columns([1, 3], gap="large")
    with left:
        H(ui.section_head(lbl, title, sub))
    return right


# --------------------------------------------------------------------------- #
# State, callbacks, URL sync
# --------------------------------------------------------------------------- #
# Gives each session-state key a starting value the first time a browser session opens. setdefault never overwrites
# a value that is already there, so calling this on every rerun is safe.
def init_state() -> None:
    # nav: chosen page. view: "investigate" (the form) or "case" (a case file). current_inv: the case on screen.
    # synthetic: the demo-evidence switch. qp_applied: whether the URL options were read yet. fresh_case: ID of a case
    # that has just finished, so its marks animate once. netview: "Graph" or "Table" in the Network section.
    defaults = {"nav": "Investigate", "view": "investigate", "input_type": "Job Offer", "input_text": "",
                "current_inv": None, "synthetic": False, "qp_applied": False, "fresh_case": None,
                "netview": "Graph"}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    if st.session_state.nav not in NAV:  # sessions from the previous UI
        st.session_state.nav = "Investigate"


# Button callbacks. Streamlit runs a callback before the next rerun, so the page is redrawn with the new values.
# Changing session_state.input_text or input_type also changes the widget that uses that key.
def load_example() -> None:
    st.session_state.input_text = SAMPLE
    st.session_state.input_type = "Job Offer"


def clear_input() -> None:
    st.session_state.input_text = ""


# Leaves the case file and shows the form again. The case itself stays in session state.
def new_investigation() -> None:
    st.session_state.view = "investigate"


# Switches to the Investigate page with the form showing (used by the empty History page).
def go_investigate() -> None:
    st.session_state.nav, st.session_state.view = "Investigate", "investigate"


# Loads a saved case from history and shows it (without the first-time animation). If the case no longer exists,
# a toast (a short pop-up message) is queued instead; main() shows it on the next run.
def open_investigation(inv_id: str) -> None:
    inv = db.get_investigation(inv_id)
    if inv:
        st.session_state.current_inv = inv
        st.session_state.view, st.session_state.nav, st.session_state.fresh_case = "case", "Investigate", None
    else:
        st.session_state.toast = f"Case {inv_id} could not be opened. It may have been deleted."


# Runs a past case again: puts its text back in the form and queues it as "pending". On the next run the Investigate
# page finds the pending item and starts it. The stored type is reused only if it is still a valid input type.
def reinvestigate(row: dict) -> None:
    st.session_state.input_text = row["input_text"]
    if row["input_type"] in INPUT_TYPES:
        st.session_state.input_type = row["input_type"]
    st.session_state.pending = {"text": row["input_text"], "type": st.session_state.input_type}
    st.session_state.nav, st.session_state.view = "Investigate", "investigate"


# Reading the URL lets a link such as ?case=INV-... (used by "Seen before") open that case directly. It happens only
# once per session, so the address bar never overrides what the user clicks later.
def apply_query_params() -> None:
    """Restore the screen from the URL once per session (?case=INV-… or ?view=history|method)."""
    if st.session_state.qp_applied:
        return
    st.session_state.qp_applied = True
    qp = st.query_params
    case_id = qp.get("case")
    if case_id and db.enabled():
        inv = db.get_investigation(case_id)
        if inv:
            st.session_state.current_inv = inv
            st.session_state.view, st.session_state.nav = "case", "Investigate"
            return
        st.session_state.toast = "That case link could not be opened. The case may have been deleted."
    view = (qp.get("view") or "").lower()
    if view in ("history", "method"):
        st.session_state.nav = view.title()


# The other direction: keeps the address bar in step with the screen, so the current case or page can be bookmarked
# or shared. The URL is only rewritten when it differs from what it should be.
def sync_query_params(page: str) -> None:
    inv = st.session_state.current_inv
    if page == "Investigate" and st.session_state.view == "case" and isinstance(inv, Investigation):
        want = {"case": inv.investigation_id}
    elif page == "Investigate":
        want = {}
    else:
        want = {"view": page.lower()}
    if dict(st.query_params) != want:
        st.query_params.from_dict(want)


# Rate limiting: a cap on how many investigations can start per minute, as each one makes many paid API calls.
# There are two limiters: one shared by everyone on this server and one per browser session. Each uses a sliding
# 60-second window (only starts within the last 60 seconds count). The limits come from the settings.
@st.cache_resource
def _limiters() -> tuple[SlidingWindowLimiter, SlidingWindowLimiter]:
    """Shared by every session of this server process (st.cache_resource), so the global limit is real."""
    return (SlidingWindowLimiter(settings.rate_limit_global, 60), SlidingWindowLimiter(settings.rate_limit_session, 60))


def rate_limit_message() -> str | None:
    """Count one investigation against the limits. Returns a message when it must not run now."""
    global_limit, session_limit = _limiters()
    # acquire() records one start and returns 0 if it is allowed, or the seconds to wait if the limit is reached.
    # The server-wide limiter uses one shared key, "all".
    wait = global_limit.acquire("all")
    if wait:
        return f"This server is handling many investigations right now. Try again in {math.ceil(wait)} seconds."
    # Each browser session gets a random ID, kept in session state, so its own starts are counted separately.
    # Note: a start that passes the server-wide check but fails this one has already been counted server-wide.
    key = st.session_state.setdefault("rate_key", secrets.token_hex(8))
    wait = session_limit.acquire(key)
    if wait:
        return (f"You have started several investigations in the last minute. Try again in {math.ceil(wait)} "
                "seconds.")
    return None


# --------------------------------------------------------------------------- #
# Chrome
# --------------------------------------------------------------------------- #
# Top bar: the logo on the left and the page switcher on the right. The switcher is linked to session_state.nav by
# key="nav". Returns the chosen page name.
def render_header() -> str:
    left, right = st.columns([2, 3], vertical_alignment="center")
    with left:
        H(ui.wordmark())
    with right:
        page = st.segmented_control("Navigation", NAV, key="nav", required=True, label_visibility="collapsed")
    H(ui.rule(cls="top"))
    return page or "Investigate"


# Sidebar: the "System" panel (which services are live), setup hints, the synthetic demo switch, the safety notes and
# the version number.
def render_sidebar() -> None:
    with st.sidebar:
        H(ui.wordmark(small=True))
        # Model row: no model configured -> rule-based fallback; refused for this key or region -> blocked;
        # otherwise the model's name.
        if not settings.llm_available:
            model = ("Rule-based fallback", "missing")
        elif blocked_status():
            model = (blocked_status(), "blocked")
        else:
            model = (LLMService().model, "on")
        H(ui.system_panel([
            ("You.com Search", *(("Live", "on") if settings.search_provider else ("Not configured", "missing"))),
            ("You.com Answer", *(("Live", "on") if settings.answer_available else ("Not configured", "missing"))),
            ("Model", *model),
            ("Domain registry", *(("On", "on") if settings.rdap_enabled else ("Off", "off"))),
            ("History", *(("On", "on") if db.enabled() else ("Off", "off"))),
        ]))
        if not settings.you_api_key:
            st.caption("Add `YDC_API_KEY` to `.env`. One You.com key powers search, cited answers and the model.")
        elif blocked_status():
            st.caption("The You.com model isn't available for this key or region, so extraction and the summary are "
                       "rule-based. Search and cited answers still work.")
        H(ui.wrap(ui.label("Demo mode"), "ss-sidelabel"))
        # The demo switch is disabled while live search is configured, so only real evidence is used then.
        st.toggle("Synthetic demo evidence", key="synthetic", disabled=bool(settings.search_provider),
                  help="Only when no search API is configured: adds clearly labelled SYNTHETIC records so the full "
                       "workflow can be shown offline. Never presented as real findings.")
        if settings.search_provider:
            st.caption("Off while live search is configured, so only real evidence is used.")
        H(ui.safety_list())
        st.caption(f"Version {settings.VERSION}")


# --------------------------------------------------------------------------- #
# S1 · Investigate
# --------------------------------------------------------------------------- #
# The Investigate page. If a case is open, it shows the case file. Otherwise it shows the form. Starting a run takes
# two passes: pressing Investigate checks the input, stores it as "pending" and reruns; the next pass picks it up,
# greys out the form and runs the investigation underneath it.
def page_investigate() -> None:
    inv = st.session_state.current_inv
    if st.session_state.view == "case" and isinstance(inv, Investigation):
        render_case(inv)
        return

    pending = st.session_state.pop("pending", None)  # popped so an interrupted run can't restart by itself
    # The rate limit is checked only when a run is about to start. If it says wait, the run is dropped and a
    # "Please wait" note is shown.
    limited = rate_limit_message() if pending is not None else None
    if limited:
        pending = None
    busy = pending is not None
    H(ui.page_title("New investigation", "What do you want to check?", display=True))
    if limited:
        H(ui.alert("warn", "Please wait", ui.t(limited)))
    st.segmented_control("Input type", INPUT_TYPES, key="input_type", required=True, format_func=INPUT_LABELS.get,
                         disabled=busy, label_visibility="collapsed")
    # A form batches its widgets: typing in the box does not rerun the page; only pressing a form button does.
    with st.form("investigate_form", border=False, enter_to_submit=False):
        st.text_area("Content to investigate", key="input_text", height=200, disabled=busy,
                     placeholder=PLACEHOLDERS.get(st.session_state.input_type, ""), max_chars=settings.max_input_chars)
        H(ui.helper_line(db.enabled()))
        # An empty placeholder, filled below with an error message if the input is not valid.
        error_slot = st.empty()
        c1, c2, c3, _ = st.columns([1.25, 1.6, 0.7, 2.6], vertical_alignment="center")
        go = c1.form_submit_button("Investigating…" if busy else "Investigate", type="primary", disabled=busy,
                                   width="stretch")
        c2.form_submit_button("Try the sample offer", type="tertiary", on_click=load_example, disabled=busy)
        c3.form_submit_button("Clear", type="tertiary", on_click=clear_input, disabled=busy)

    # Check the input (for example empty, too short, a non-public website or a malformed email). Errors appear under
    # the box; valid input is queued as "pending" and the page reruns to start the run.
    if go:
        text, input_type = st.session_state.input_text, st.session_state.input_type
        error = validate_input(text, input_type)
        if error:
            error_slot.markdown(ui.compact(ui.field_error(error)), unsafe_allow_html=True)
        else:
            st.session_state.pending = {"text": text, "type": input_type}
            st.rerun()

    # During a run, the live progress log replaces everything below the form.
    if busy:
        run_pending(pending)
        return
    H(ui.what_happens_next())
    render_recent()


# Runs one investigation and shows live progress. The text is cleaned first (Unicode normalised, control and
# invisible characters removed, cut to the maximum length). Afterwards the new case is opened and the page reruns.
def run_pending(p: dict) -> None:
    clean, truncated = sanitize_text(p["text"], settings.max_input_chars)
    if truncated:
        H(ui.alert("warn", "Caution", f"Input truncated to {settings.max_input_chars:,} characters."))
    slot = st.empty()
    # One row per pipeline step for the progress log ("Agent" is dropped from the names to keep them short).
    state = [{"agent": a.replace(" Agent", ""), "msg": "", "status": "waiting", "ms": None} for a, _ in STEPS]
    started, step_started = time.perf_counter(), {}
    label = INPUT_LABELS.get(p["type"], p["type"])

    # draw() repaints the log in the same placeholder (slot). progress() is called by the pipeline when each step
    # starts and ends; it records the status and how long the step took, in milliseconds.
    def draw(current=None) -> None:
        slot.markdown(ui.compact(ui.case_log(state, label, current, time.perf_counter() - started)),
                      unsafe_allow_html=True)

    def progress(i: int, agent: str, status: str, msg: str) -> None:
        if status == "running":
            step_started[i] = time.perf_counter()
            state[i].update(status="running", msg=msg)
        else:
            state[i].update(status=status, msg=msg,
                            ms=int((time.perf_counter() - step_started.get(i, started)) * 1000))
        draw(i)

    draw()
    inv = run_investigation(clean, p["type"], st.session_state.synthetic, progress)
    # Open the finished case. fresh_case marks it as new so its marks animate once; the toast confirms the save
    # (only when history is on).
    st.session_state.current_inv = inv
    st.session_state.view, st.session_state.fresh_case = "case", inv.investigation_id
    st.session_state.toast = f"Case {inv.investigation_id} saved to history" if db.enabled() else None
    st.rerun()


# "Recent cases" under the form: the newest saved case for each risk level, with an Open button. Levels with no case
# yet get a placeholder row. Nothing is shown if history is off; a hint is shown if there are no cases at all.
def render_recent() -> None:
    if not db.enabled():
        return
    latest = db.latest_per_level()
    if not latest:
        H(ui.wrap('<p class="ss-helper" style="margin-top:22px">New here? Try the sample offer to see a full case.</p>'))
        return
    H(ui.recent_head())
    for level in RISK_ORDER:  # always all five levels, Critical first
        row = latest.get(level)
        c1, c2 = st.columns([6, 1], vertical_alignment="center")
        with c1:
            H(ui.recent_row(row) if row else ui.recent_empty_row(level))
        if row:
            c2.button("Open", key=f"recent_{row['investigation_id']}", type="tertiary",
                      on_click=open_investigation, args=(row["investigation_id"],))


# --------------------------------------------------------------------------- #
# S2 · Case file
# --------------------------------------------------------------------------- #
# The case file screen: the verdict, notices, then the sections (what to do, the message, why, identity, network,
# facts, evidence, report) and a collapsed "Analyst details" panel. It only displays a finished case.
def render_case(inv: Investigation) -> None:
    # Short names: entities, findings, verification, risk and graph.
    e, f, v, r, g = inv.entities, inv.findings, inv.verification, inv.risk, inv.graph
    # Indicators are numbered by weight, largest first. The same numbers link the marked words in the message to the
    # rows of the score table. `known` holds the evidence IDs in this case; links to other IDs are left out.
    numbered = ui.number_indicators(r)
    ev_map = f.evidence_by_id()
    known = set(ev_map)
    animate = st.session_state.fresh_case == inv.investigation_id
    st.session_state.fresh_case = None  # the red pen draws once, never on reruns

    c1, c2 = st.columns([1, 2], vertical_alignment="center")
    c1.button("← New investigation", type="tertiary", on_click=new_investigation, key="new_case")
    with c2:
        H(ui.case_meta(inv))

    H(ui.verdict_block(inv))
    # Notices under the verdict: synthetic demo data or no live search, problems recorded during the run, a rule-based
    # summary because the model was refused, and earlier cases that share details with this one.
    if f.synthetic_mode:
        H(ui.alert("synthetic", "Synthetic data", "Items marked SYNTHETIC are not real web findings. They exist only "
                   "to demonstrate the workflow offline."))
    elif not f.search_available:
        H(ui.alert("info", "Note", "Live web investigation unavailable: no You.com API key (<span class='ss-data'>"
                   "YDC_API_KEY</span>) is configured. Results use message content and domain analysis only. "
                   "Absence of web evidence is not proof of fraud."))
    for w in inv.warnings:
        H(ui.alert("danger", "Problem", ui.t(w)))
    if blocked_status() and r.summary_source.startswith("Rule"):
        H(ui.alert("info", "Note", "The You.com model isn't available for this key or region, so extraction and the "
                   "summary are rule-based. You.com Search and Answer still ran."))
    if f.related_investigations:
        H(ui.seen_before(f.related_investigations))
    H(ui.contents_line())

    with section("what-to-do", "What to do now", "Before you reply"):
        H(ui.action_list(r.recommendations))

    with section("message", "The message", "What we marked"):
        H(ui.annotated_message(inv, numbered, animate=animate))
        H(ui.entity_list(e))
        for note in e.notes:
            st.caption(note)

    n_ind = len(numbered)
    with section("why", "Why this verdict",
                 f"{n_ind} indicator{'s' if n_ind != 1 else ''}, score {r.score}" if n_ind else "No indicators"):
        H(ui.score_ledger(numbered, r, known))

    # Title for the identity section, for example "2 verified, 1 inconsistent".
    counts = {s: sum(c.status == s for c in v.checks) for s in ("Verified", "Inconsistent", "Unverified")}
    title = ", ".join(f"{n} {s.lower()}" for s, n in counts.items() if n) or "Nothing could be confirmed"
    with section("identity", "Identity checks", title):
        H(ui.check_rows(v.checks, known))

    stats = g.stats
    with section("network", "Network", f"{stats.get('nodes', 0)} entities, {stats.get('edges', 0)} links",
                 f"{stats.get('verified', 0)} verified · {stats.get('claimed', 0)} claimed · "
                 f"{stats.get('suspected', 0)} suspected"):
        render_network(g, f, ev_map)

    with section("facts", "Facts and claims", "Kept apart", "What is verified, what is claimed, what is "
                 "interpretation, and what is missing."):
        H(ui.facts_grid(inv.facts))

    n_ev = len(f.evidence)
    with section("evidence", "Evidence", f"{n_ev} source{'s' if n_ev != 1 else ''}" if n_ev else "No web sources",
                 f"Provider: {f.search_provider or 'none'}"):
        render_evidence(f, ev_map)

    with section("report", "Report", "Take it with you", "The PDF is the easiest to share."):
        render_downloads(inv)

    # For analysts: counts, the services this case used, the per-step log and the case ID.
    H(ui.rule(cls="sec"))
    with st.expander("Analyst details"):
        H(ui.figures_line([(len(r.risk_indicators), "Indicators"), (e.entity_count(), "Entities"),
                           (n_ev, "Sources"), (len(f.domain_reports), "Domain checks")]))
        H(ui.capabilities(inv.capabilities))
        st.dataframe(pd.DataFrame([s.model_dump() for s in inv.steps]), hide_index=True, width="stretch")
        st.code(inv.investigation_id, language=None)


# Network section: an interactive graph, or a table of links plus a tool to inspect one entity. If the graph cannot
# be drawn, a notice is shown and the table appears instead, so the case file still works.
def render_network(g, f, ev_map) -> None:
    if not g.nodes:
        H(ui.empty_state("No entities were found to map."))
        return
    view = st.segmented_control("Network view", ["Graph", "Table"], key="netview", required=True,
                                label_visibility="collapsed")
    if view == "Graph":
        try:
            embed_html(render_graph_html(g, f.evidence, height=560), height=566)
            return
        except Exception as exc:  # graph failure must not break the case file
            H(ui.alert("danger", "Problem", f"The network graph could not be rendered ({ui.t(type(exc).__name__)}). "
                       "The table view has the same information."))
    # Table view (also the fallback): one row per link between two entities.
    labels = {n.id: n for n in g.nodes}
    rel = pd.DataFrame([{"From": labels[ed.source].label, "Relationship": ed.label, "To": labels[ed.target].label,
                         "Status": ed.status, "Basis": truncate(ed.explanation, 140),
                         "Evidence": ", ".join(ed.evidence_ids)} for ed in g.edges])
    st.dataframe(rel, hide_index=True, width="stretch")
    # Inspect one entity: its details and the sources attached to it or to any of its links.
    pick = st.selectbox("Inspect an entity", [n.id for n in g.nodes],
                        format_func=lambda i: f"{labels[i].type} · {labels[i].label}")
    node = labels[pick]
    rows = [("Type", node.type), ("Status", node.status), *node.details.items()]
    H(ui.definition_rows([(k, str(val)) for k, val in rows if val]))
    # Collect source IDs from the entity and its links. dict.fromkeys removes repeats but keeps the order; IDs that are
    # not in this case are dropped.
    linked = node.evidence_ids + [i for ed in g.edges if pick in (ed.source, ed.target) for i in ed.evidence_ids]
    linked = [i for i in dict.fromkeys(linked) if i in ev_map]
    if linked:
        H(ui.evidence_list([ev_map[i] for i in linked]))
    else:
        st.caption("No external source is attached. This entity was extracted from the submitted text.")


# Evidence section in four tabs: the sources found, the You.com cited brief, the log of searches run, and the domain
# checks.
def render_evidence(f, ev_map) -> None:
    tabs = st.tabs([f"Sources ({len(f.evidence)})", "You.com brief", f"Search log ({len(f.queries)})",
                    f"Domains ({len(f.domain_reports)})"])
    with tabs[0]:
        if f.evidence:
            H(ui.evidence_list(f.evidence))
        elif not f.search_available:
            H(ui.empty_state("No external evidence was collected.",
                             "Add a You.com key (YDC_API_KEY) for live web investigation, or turn on Synthetic demo "
                             "evidence in the sidebar to preview the workflow with clearly labelled demo data."))
        else:
            H(ui.empty_state("The searches returned no results.", "Absence of information is not evidence of fraud."))
        for note in f.notes:
            st.caption(note)
    with tabs[1]:
        if f.ai_brief and f.ai_brief.answer:
            H(ui.ai_brief(f.ai_brief, ev_map))
        else:
            H(ui.empty_state("No cited answer for this case."))
    with tabs[2]:
        if f.queries:
            st.dataframe(pd.DataFrame([{"Purpose": q.purpose, "Query": q.query, "Status": q.status,
                                        "Results": q.result_count, "Message": q.message} for q in f.queries]),
                         hide_index=True, width="stretch")
        else:
            H(ui.empty_state("No searches were run.", "There were no searchable entities, or search is off."))
    with tabs[3]:
        H(ui.domain_records(f.domain_reports))


# Report section: download buttons (PDF, Markdown, network graph page, raw JSON data) and a report preview.
# on_click="ignore" means pressing a download button does not rerun the page.
def render_downloads(inv: Investigation) -> None:
    fname = inv.investigation_id
    c1, c2, c3, c4 = st.columns(4)
    # PDF and graph HTML are generated only when clicked (Streamlit runs the callable on its own thread),
    # so opening a case never waits on them.
    c1.download_button("Download PDF", lambda: pdf_bytes(inv), file_name=f"{fname}.pdf", mime="application/pdf",
                       width="stretch", on_click="ignore", key="dl_pdf")
    c2.download_button("Markdown", inv.report_markdown, file_name=f"{fname}.md", mime="text/markdown",
                       width="stretch", on_click="ignore", key="dl_md")
    c3.download_button("Graph HTML", lambda: render_graph_html(inv.graph, inv.findings.evidence, height=760),
                       file_name=f"{fname}-network.html", mime="text/html", width="stretch", on_click="ignore",
                       disabled=not inv.graph.nodes, key="dl_graph")
    c4.download_button("JSON", inv.model_dump_json(indent=2), file_name=f"{fname}.json", mime="application/json",
                       width="stretch", on_click="ignore", key="dl_json")
    st.caption("The PDF is not tagged for screen readers. The Markdown report is the accessible alternative.")
    with st.expander("Preview report"):
        # `$` is escaped so Streamlit's Markdown does not treat amounts such as $500 as a maths formula.
        st.markdown(inv.report_markdown.replace("$", "\\$"))


# --------------------------------------------------------------------------- #
# S3 · History
# --------------------------------------------------------------------------- #
# A pop-up dialog that asks for confirmation before a case is deleted. Shown values are escaped with ui.t().
# After deleting, the case is closed if it was open on screen, and the page reruns so the list refreshes.
@st.dialog("Delete this case?")
def confirm_delete(row: dict) -> None:
    H(ui.wrap(f'<p class="ss-casemeta" style="text-align:left"><span class="ss-data">{ui.t(row["investigation_id"])}'
              f'</span> · {ui.t(row["company_name"] or "Company not identified")} · {ui.t(pretty_ts(row["created_at"]))}</p>'
              '<p style="margin:12px 0 18px">This removes the stored message and results from this app\'s history. '
              "It can't be undone.</p>"))
    c1, c2 = st.columns(2)
    if c1.button("Cancel", width="stretch", key="dlg_cancel"):
        st.rerun()
    if c2.button("Delete case", width="stretch", key="dlg_delete"):
        error = db.delete_investigation(row["investigation_id"])
        if error:
            H(ui.alert("danger", "Problem", ui.t(error)))
            return
        cur = st.session_state.current_inv
        if isinstance(cur, Investigation) and cur.investigation_id == row["investigation_id"]:
            st.session_state.current_inv, st.session_state.view = None, "investigate"
        st.session_state.toast = "Case deleted"
        st.rerun()


# History page: headline figures, a search box and filters, a table of saved cases (personal details masked), and
# Open / Re-investigate / Delete buttons for the selected row.
def page_history() -> None:
    H(ui.page_title("History", "Past investigations",
                    "Cases are stored in this app's local history. Previews hide personal details."))
    if not db.enabled():
        H(ui.alert("info", "Note", "Investigation history is turned off (<span class='ss-data'>SCAMSENTRY_HISTORY=off"
                   "</span>). Remove that setting to keep cases on this machine."))
        return
    rows = db.list_investigations()
    if not rows:
        H(ui.empty_state("No investigations yet.", "Cases appear here after you run one."))
        st.button("Start an investigation", type="tertiary", on_click=go_investigate, key="hist_start")
        return

    # Headline figures: number of cases, how many were High or Critical Risk, and how many different companies.
    high = sum(1 for r in rows if r["risk_level"] in ("High Risk", "Critical Risk"))
    companies = len({(r["company_name"] or "").lower() for r in rows if r["company_name"]})
    H(ui.figures_line([(len(rows), "Cases"), (high, "High or critical"), (companies, "Companies")]))

    c1, c2, c3 = st.columns([3, 1.3, 1.3], vertical_alignment="bottom")
    query = c1.text_input("Search", placeholder="Company, case ID or text…", key="hist_q").strip().lower()
    risk = c2.selectbox("Verdict", ["All"] + RISK_ORDER, key="hist_risk")
    kind = c3.selectbox("Type", ["All"] + INPUT_TYPES, key="hist_type",
                        format_func=lambda x: x if x == "All" else INPUT_LABELS.get(x, x))
    # Keep rows that match the chosen verdict and type and whose case ID, company or text contains the search text
    # (ignoring upper/lower case).
    shown = [r for r in rows
             if (risk == "All" or r["risk_level"] == risk) and (kind == "All" or r["input_type"] == kind)
             and (not query or query in " ".join(str(r[k] or "") for k in
                                                 ("investigation_id", "company_name", "input_text")).lower())]
    if not shown:
        H(ui.empty_state(f'No cases match "{query}".' if query else "No cases match these filters.",
                         "Clear the search or set the filters to All."))
        return

    # Previews pass through mask_pii, which hides most of each email address and the middle of long numbers.
    df = pd.DataFrame([{"Date": pretty_ts(r["created_at"]), "Case": r["investigation_id"],
                        "Company": r["company_name"] or "—", "Type": INPUT_LABELS.get(r["input_type"], r["input_type"]),
                        "Verdict": r["risk_level"], "Confidence": r["confidence"], "Score": r["risk_score"],
                        "Preview (personal details hidden)": truncate(mask_pii(r["input_text"]), 90)} for r in shown])
    # The table's key changes with the filters, so a row selected under old filters is cleared when they change.
    event = st.dataframe(df, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                         key=f"hist_table_{abs(hash((query, risk, kind)))}",
                         column_config={"Score": st.column_config.NumberColumn("Score", format="%d")})
    # The selected row number refers to the filtered list (`shown`), so the case is looked up there.
    selected = event.selection.rows if event and event.selection else []
    picked = shown[selected[0]] if selected else None

    c1, c2, c3, c4 = st.columns([2.6, 1.2, 1.4, 1], vertical_alignment="center")
    with c1:
        H(ui.wrap(f'<p class="ss-helper">Selected: <span class="ss-data">{ui.t(picked["investigation_id"])}</span></p>'
                  if picked else '<p class="ss-helper">Select a row to open, re-run or delete a case.</p>'))
    c2.button("Open case", type="primary", width="stretch", disabled=not picked, key="hist_open",
              on_click=open_investigation, args=(picked["investigation_id"],) if picked else None)
    c3.button("Re-investigate", width="stretch", disabled=not picked, key="hist_rerun",
              on_click=reinvestigate, args=(picked,) if picked else None)
    # "Delete..." only opens the confirmation dialog; nothing is removed until the user confirms there.
    if c4.button("Delete…", type="tertiary", disabled=not picked, key="hist_delete"):
        confirm_delete(picked)


# --------------------------------------------------------------------------- #
# S4 · Method
# --------------------------------------------------------------------------- #
# Method page: how verdicts are made (the steps, score weights, status meanings, ground rules, the AI services used,
# how to read the graph and known limitations). It is fixed text, apart from the model names from the settings.
def page_method() -> None:
    H(ui.page_title("Method", "How ScamSentry decides",
                    "Every verdict is built from rules you can read, evidence you can open, and checks that say "
                    "plainly when there is not enough information."))
    with section("steps", "The steps", "Six agents, one case file"):
        H(ui.steps_rows())
    with section("score", "How the score works", "Weights you can check"):
        H(ui.weights_table())
    with section("statuses", "What the statuses mean", "Shape and word, never colour alone"):
        H(ui.status_meanings())
    with section("rules", "Ground rules", "What ScamSentry will not do"):
        H(ui.bullet_list([
            "Submitted links are never fetched or opened. Only their names are analysed.",
            "Web content is untrusted data: it is quoted with its source, never followed.",
            "A Gmail address, a missing website or an unverified identity is never treated as proof of fraud.",
            "Insufficient Evidence is a valid conclusion.",
            "Risk scores are rule-based and explainable, not statistical probabilities of fraud.",
            "Synthetic demo data is always labelled and never presented as real evidence.",
        ]))
    # The model description depends on which provider is set up: Claude (Anthropic) or the You.com Inference Router.
    claude = settings.llm_provider == "anthropic"
    model_row = (
        ("Claude (Anthropic)", f"Model reasoning ({settings.anthropic_model}) for entity extraction and the summary, "
                               "called without tools so only the submitted content is used. If the call fails, both "
                               "steps fall back to rules.")
        if claude else
        ("Inference Router", f"Model reasoning ({settings.you_model}) for entity extraction and the summary, called "
                             "without web tools so only the submitted content is used. If the router is "
                             "unavailable for your key or region, both steps fall back to rules.")
    )
    with section("youcom", "Powered by You.com" + (" and Claude" if claude else ""),
                 "Search and cited answers from You.com" if claude else "One key, three APIs"):
        H(ui.definition_rows([
            ("Search API", "Live web and news results for every investigation query: company, scam reports, domains, "
                           "emails and recruiters."),
            ("Answer API", "A cited brief on the company's legitimacy and scam reports. Its citations become evidence; "
                           "its text is labelled as AI interpretation."),
            model_row,
        ]))
    with section("legend", "Reading the network", "Colour, line and shape"):
        H(ui.graph_legend())
    with section("limits", "Known limitations", "What to keep in mind"):
        H(ui.bullet_list([
            "Without a You.com key, company presence, public reports and recruiter identity cannot be checked.",
            "Finding the official domain is heuristic, so companies with generic names may be missed.",
            "Registration data (RDAP) coverage varies by registry; some country domains return nothing.",
            "Without a model (Claude or the You.com router), extraction uses rules that can miss unusual phrasing.",
            "Search results reflect what the provider returned at the time. Snippets are quoted, not verified.",
        ]))


# --------------------------------------------------------------------------- #
# Runs on every rerun: prepare state, load the styles, prepare the history database, then draw the sidebar, the
# header and the chosen page.
def main() -> None:
    init_state()
    # Streamlit drops a widget's value whenever the widget is not rendered (e.g. the input form while a case is
    # open). Re-saving the keys at the top of every run keeps the user's text and choices across screens.
    for key in ("input_text", "input_type", "netview"):
        st.session_state[key] = st.session_state[key]
    inject_css()
    # Create the history tables if needed. A database error is shown as a banner instead of stopping the app.
    db_error = db.init_db()
    apply_query_params()
    render_sidebar()
    page = render_header()
    sync_query_params(page)  # before the heavy content, so the address bar updates immediately
    # Callbacks queue a toast (short pop-up message) in session state; it is shown once here and then removed.
    toast = st.session_state.pop("toast", None)
    if toast:
        st.toast(toast)
    if db_error:
        H(ui.alert("danger", "Problem", ui.t(db_error)))
    if page == "History":
        page_history()
    elif page == "Method":
        page_method()
    else:
        page_investigate()


# Streamlit runs this file top to bottom on every rerun, so main() is called each time.
main()
