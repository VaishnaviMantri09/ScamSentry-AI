# In plain words: this file runs one whole investigation from start to finish. app.py calls run_investigation()
# with the cleaned-up text, and this file runs the six steps in order: pull out the details, search the web, check
# the sender's identity, score the risk, draw the network graph and write the report.
# Each step is wrapped so that if it crashes, the error is logged, a short warning is added and the remaining steps
# still run with an empty result. At the end the case is saved to the SQLite history (if history is on) and handed
# back to the app to display.

"""Orchestrator: runs the agent workflow and isolates failures so one agent can't crash the rest.

USER INPUT → Input Intelligence → Web Investigation → Identity Verification → Risk Assessment
          → Scam Network Graph → Investigation Report → History
"""
from __future__ import annotations

import logging
import time
from typing import Callable, Optional

from agents import input_agent, investigation_agent, reporting_agent, risk_agent, verification_agent
from database import db
from schemas import (ExtractedEntities, GraphData, Investigation, InvestigationFindings, RiskAssessment, StepLog,
                     VerificationResult)
from services.graph_service import build_graph
from services.llm_service import LLMService
from services.search_service import SearchService
from utils.helpers import new_investigation_id, utc_now_iso

log = logging.getLogger("scamsentry.pipeline")

# The six steps in running order, as (name, what it is doing). app.py imports this list to build the progress
# tracker the user sees while the investigation runs.
STEPS = [
    ("Input Intelligence Agent", "Understanding content & extracting entities"),
    ("Web Investigation Agent", "Searching the web & analysing domains"),
    ("Identity Verification Agent", "Cross-checking company, email, website & recruiter"),
    ("Risk Assessment Agent", "Scoring explainable risk indicators"),
    ("Scam Network Graph", "Mapping entity relationships"),
    ("Reporting Agent", "Compiling the investigation report"),
]

# The shape of the optional progress callback from the app. It is called when each step starts and when it ends.
ProgressFn = Callable[[int, str, str, str], None]  # (step_index, agent, status, message)


# Runs one investigation and returns the finished case (an Investigation object holding every result).
# `use_synthetic` adds clearly labelled demo evidence when live search is not set up; `progress` lets the app
# update its screen as each step starts and finishes.
def run_investigation(text: str, input_type: str, use_synthetic: bool = False,
                      progress: Optional[ProgressFn] = None) -> Investigation:
    # Create the AI-model and web-search helpers once, then start the case record. "capabilities" notes which
    # services are switched on, so the report can say what was used.
    llm, search = LLMService(), SearchService()
    inv = Investigation(investigation_id=new_investigation_id(), created_at=utc_now_iso(), input_type=input_type,
                        input_text=text,
                        capabilities={"llm": llm.label, "search": search.provider or "Not configured",
                                      "answer": "You.com Answer" if search.answer_available else "Not configured",
                                      "history": "On" if db.enabled() else "Off"})

    # step() runs one stage safely: it tells the app the stage has started, times it, and records the outcome.
    # If the stage raises an error, the full details go to the log, the user sees a short warning naming only the
    # error type, the stage is marked "failed", and `fallback` (an empty result) is returned so later stages can run.
    def step(index: int, fn, fallback, ok_msg: Callable = lambda r: "done"):
        agent = STEPS[index][0]
        if progress:
            progress(index, agent, "running", STEPS[index][1])
        start = time.perf_counter()
        try:
            result = fn()
            status, message = "completed", ok_msg(result)
        except Exception as exc:  # isolate failures — keep the investigation going
            log.exception("%s failed", agent)
            result, status = fallback, "failed"
            message = f"{agent} failed ({type(exc).__name__}); continued with partial results."
            inv.warnings.append(message)
        ms = int((time.perf_counter() - start) * 1000)
        inv.steps.append(StepLog(agent=agent, status=status, duration_ms=ms, message=message))
        if progress:
            progress(index, agent, status, message)
        return result

    # Step 1: pull out names, email addresses, phone numbers, links, payment requests and so on from the text.
    inv.entities = step(0, lambda: input_agent.run(text, input_type, llm),
                        ExtractedEntities(selected_input_type=input_type),
                        lambda r: f"{r.entity_count()} entities · {r.extraction_method}")
    # If the AI extraction could not be used and the regex-only fallback ran instead, show this step as "degraded".
    if inv.entities.notes and "fallback" in " ".join(inv.entities.notes):
        inv.steps[-1].status = "degraded"

    # Step 2: search the web and look up domain registrations. The success message counts the sources and searches,
    # or says that live search was unavailable.
    inv.findings = step(1, lambda: investigation_agent.run(inv.entities, search, use_synthetic),
                        InvestigationFindings(),
                        lambda r: (f"{len(r.evidence)} sources from {len([q for q in r.queries if q.status == 'ok'])} searches · "
                                   f"{len(r.domain_reports)} domain checks") if r.search_available else
                                  (f"Live search unavailable · {len(r.domain_reports)} domain checks"
                                   + (f" · {len(r.evidence)} SYNTHETIC demo records" if r.synthetic_mode else "")))
    # Without live search, mark the step "degraded" (unless it already failed) so the user knows evidence is limited.
    if not inv.findings.search_available:
        inv.steps[-1].status = "degraded" if inv.steps[-1].status == "completed" else inv.steps[-1].status
    # Look in the saved history for earlier cases that share an email, phone, domain or company name.
    # This is an extra, so if it fails we only log it and carry on.
    try:
        inv.findings.related_investigations = db.find_related(inv.entities, inv.investigation_id)
    except Exception:
        log.exception("history correlation failed")

    # Step 3: check the sender's identity claims (company, email, website, recruiter and more) against the evidence.
    inv.verification = step(2, lambda: verification_agent.run(inv.entities, inv.findings), VerificationResult(),
                            lambda r: f"{sum(c.status == 'Verified' for c in r.checks)} verified · "
                                      f"{sum(c.status == 'Inconsistent' for c in r.checks)} inconsistent · "
                                      f"{sum(c.status in ('Unverified', 'Not enough information') for c in r.checks)} unresolved")
    # Step 4: work out the rule-based risk score and level. An AI model, if there is one, can only write the summary.
    inv.risk = step(3, lambda: risk_agent.run(inv.entities, inv.findings, inv.verification, llm), RiskAssessment(),
                    lambda r: f"{r.risk_level} · {len(r.risk_indicators)} indicators · confidence {r.confidence}")
    # Step 5: build the network graph showing how the entities (company, people, emails, websites and so on) connect.
    inv.graph = step(4, lambda: build_graph(inv.entities, inv.findings, inv.verification), GraphData(),
                     lambda r: f"{r.stats.get('nodes', 0)} entities · {r.stats.get('edges', 0)} relationships")

    # Step 6: sort what was found into facts, claims, interpretations and missing information, then write the
    # Markdown report. The status is set first because the report prints it.
    def _report():
        inv.facts = reporting_agent.classify_facts(inv)
        inv.status = "Completed with warnings" if inv.warnings else "Completed"
        inv.report_markdown = reporting_agent.build_markdown(inv)
        return inv.report_markdown

    step(5, _report, "", lambda r: f"{len(r.splitlines())} lines")
    # If the report step itself failed, its warning was added after the status was set, so update the status again.
    if inv.warnings:
        inv.status = "Completed with warnings"
    # The model label can change during the run (a model was picked automatically, or the service refused this
    # region). If it did, record the new label and rebuild the report so it names what was really used.
    if inv.capabilities.get("llm") != llm.label:
        inv.capabilities["llm"] = llm.label  # model auto-selected from /v1/models, or router refused this region
        inv.report_markdown = reporting_agent.build_markdown(inv)

    # Save the case to the history database. If saving fails, db.save_investigation returns an error message
    # (it does not raise), and that message is added to the warnings.
    err = db.save_investigation(inv)
    if err:
        inv.warnings.append(err)
    return inv
