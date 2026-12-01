# In plain words: this file describes the shape of every piece of data in an investigation, like blank forms that
# each step fills in. Step 1 fills in what the message contains, step 2 the web evidence, step 3 the identity
# checks, step 4 the risk score, step 5 the network graph, and `Investigation` at the bottom holds the whole case file.
# Almost every other module imports these classes; the database stores a finished Investigation as JSON text.
# The classes are Pydantic models: Python classes that check each field's type when an object is created and can be
# turned into JSON and back. `Field(default_factory=list)` simply gives every new object its own empty list.
# This file only defines data; it does no analysis itself.

"""Pydantic data contracts passed between the agents of the investigation pipeline."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# The kinds of submission a user can choose in the form.
INPUT_TYPES = ["Job Offer", "Suspicious Message", "Website URL", "Company Name", "Email Address"]

# Short names for "one of these exact words only" (a Literal type). Any other value is rejected when an object
# is created.
Level3 = Literal["Low", "Medium", "High"]
Severity = Literal["Low", "Medium", "High", "Critical"]


# --------------------------------------------------------------------------- #
# Step 1 — Input Intelligence Agent
# --------------------------------------------------------------------------- #
# One warning sign found in the message: the sentence itself and the kind of warning sign it is
# (for example "Upfront payment request").
class ContentSignal(BaseModel):
    category: str
    text: str


# Everything step 1 pulled out of the submitted text: names, contact details, links and their domains, job details,
# any payment demand, and the warning signs. "selected" is the type the user picked; "detected" is the type the app
# works out from the text itself. extraction_method and notes record how the values were found (regex only, or
# with an AI model too).
class ExtractedEntities(BaseModel):
    selected_input_type: str = "Suspicious Message"
    detected_input_type: str = "Suspicious Message"
    company_name: Optional[str] = None
    recruiter_name: Optional[str] = None
    email_addresses: list[str] = Field(default_factory=list)
    phone_numbers: list[str] = Field(default_factory=list)
    website_urls: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    email_domains: list[str] = Field(default_factory=list)
    job_title: Optional[str] = None
    salary: Optional[str] = None
    payment_request: bool = False
    payment_amount: Optional[str] = None
    payment_quote: Optional[str] = None
    monetary_amounts: list[str] = Field(default_factory=list)
    suspicious_statements: list[str] = Field(default_factory=list)
    content_signals: list[ContentSignal] = Field(default_factory=list)
    extraction_method: str = "Deterministic (regex)"
    notes: list[str] = Field(default_factory=list)

    # How many things were found in total (a payment demand counts as one). Shown in the step summary.
    def entity_count(self) -> int:
        count = sum(1 for v in (self.company_name, self.recruiter_name, self.job_title) if v)
        count += len(self.email_addresses) + len(self.phone_numbers) + len(self.website_urls)
        count += 1 if self.payment_request else 0
        return count

    # Groups the warning-sign sentences by kind, listing each sentence only once per kind.
    def signals_by_category(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for s in self.content_signals:
            grouped.setdefault(s.category, [])
            if s.text not in grouped[s.category]:
                grouped[s.category].append(s.text)
        return grouped


# --------------------------------------------------------------------------- #
# Step 2 — Web Investigation Agent
# --------------------------------------------------------------------------- #
# One piece of evidence: a single web page found by a search ("E1", "E2"...) or cited by the You.com Answer brief
# ("Y1"...). relevance = how closely it relates to this case; reliability = how trustworthy the website is in general;
# mentions = which extracted names or contacts appear in it; scam_signal = it uses scam or fraud language.
# is_synthetic marks a clearly labelled demo record that is not a real search result.
class Evidence(BaseModel):
    id: str
    title: str
    url: str = ""
    snippet: str = ""
    source_domain: str = ""
    source_type: str = "Search result"
    provider: str = ""
    query: str = ""
    query_purpose: str = ""
    relevance: Level3 = "Low"
    reliability: Level3 = "Medium"
    retrieved_at: str = ""
    mentions: list[str] = Field(default_factory=list)
    scam_signal: bool = False
    is_synthetic: bool = False


# A log line for one web search: what was asked, why, and how it went (results, none, error, or skipped, for
# example when search is not available).
class SearchQueryLog(BaseModel):
    query: str
    purpose: str
    provider: str
    status: Literal["ok", "no_results", "error", "skipped"]
    result_count: int = 0
    message: str = ""
    executed_at: str = ""


# What was learned about one domain name. role says where it came from (a website link, an email address, or the
# official site). Some facts come from the name alone (reserved ending, free email provider, whether it contains
# the company name, suspicious-looking features in lexical_flags). Registration date, age and registrar come from
# the public RDAP registry when that lookup succeeds; rdap_status says how the lookup went.
class DomainReport(BaseModel):
    domain: str
    registrable_domain: str
    role: str = "website"  # website | email | official
    tld: str = ""
    valid_syntax: bool = True
    is_reserved_tld: bool = False
    is_free_email_provider: bool = False
    references_company: bool = False
    lexical_flags: list[str] = Field(default_factory=list)
    rdap_status: str = "skipped"  # ok | not_found | unavailable | skipped
    rdap_message: str = ""
    registration_date: Optional[str] = None
    age_days: Optional[int] = None
    registrar: Optional[str] = None


# An earlier case from local history that shares something with this one; matched_on lists what is shared
# (for example an email address or the company name).
class RelatedInvestigation(BaseModel):
    investigation_id: str
    created_at: str
    company_name: Optional[str] = None
    risk_level: Optional[str] = None
    matched_on: list[str] = Field(default_factory=list)


# The short written overview from the You.com Answer API. Its text is labelled as AI interpretation and never
# changes the score; the pages it cites are stored separately as Evidence items.
class AIBrief(BaseModel):
    """Cited answer from the You.com Answer API — an AI interpretation whose citations are real sources."""
    provider: str = "You.com Answer API"
    query: str = ""
    answer: str = ""  # citation markers rewritten to evidence ids, e.g. [Y1, E3]
    evidence_ids: list[str] = Field(default_factory=list)
    retrieved_at: str = ""


# Everything step 2 gathered: whether live search was available, the searches run, the evidence, the domain
# reports, the Answer brief, matching earlier cases and any notes. synthetic_mode means live search was not
# available and the user switched on labelled demo records instead.
class InvestigationFindings(BaseModel):
    search_available: bool = False
    search_provider: Optional[str] = None
    synthetic_mode: bool = False
    ai_brief: Optional[AIBrief] = None
    queries: list[SearchQueryLog] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    domain_reports: list[DomainReport] = Field(default_factory=list)
    related_investigations: list[RelatedInvestigation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    # Look-up helpers: evidence by its ID, and the report for a domain (matched by full name or registrable domain).
    def evidence_by_id(self) -> dict[str, Evidence]:
        return {e.id: e for e in self.evidence}

    def domain_report(self, domain: str) -> Optional[DomainReport]:
        for r in self.domain_reports:
            if r.domain == domain or r.registrable_domain == domain:
                return r
        return None


# --------------------------------------------------------------------------- #
# Step 3 — Identity Verification Agent
# --------------------------------------------------------------------------- #
# One identity check, such as "does the email domain belong to the company?". key is the internal name, label is
# what the user sees, status is the outcome (for example Verified, Inconsistent, Unverified), and basis says what
# kind of information the outcome rests on. evidence_ids point to the Evidence items behind it.
class VerificationCheck(BaseModel):
    key: str
    label: str
    status: str
    explanation: str
    evidence_ids: list[str] = Field(default_factory=list)
    basis: str = "Deterministic analysis"


# All of step 3's checks, plus the company's official website domain if one was found in the web evidence (never
# taken from the sender's own link), the evidence item it came from, and whether it is corroborated (mentioned by
# another source, or registered for at least a year).
class VerificationResult(BaseModel):
    checks: list[VerificationCheck] = Field(default_factory=list)
    official_domain: Optional[str] = None
    official_domain_evidence: Optional[str] = None
    official_domain_corroborated: bool = False

    # Returns the check with this key, or None if there is no such check.
    def get(self, key: str) -> Optional[VerificationCheck]:
        return next((c for c in self.checks if c.key == key), None)


# --------------------------------------------------------------------------- #
# Step 4 — Risk Assessment Agent
# --------------------------------------------------------------------------- #
# One scoring rule that fired. weight is the number of points it adds to the score; good signs use the same shape
# with a negative weight. basis says where the finding comes from (for example the message itself, a web source or
# the domain registry), and evidence_ids point to the Evidence behind it.
class RiskIndicator(BaseModel):
    indicator: str
    severity: Severity
    explanation: str
    evidence_ids: list[str] = Field(default_factory=list)
    basis: str = "Message content"
    confidence: Level3 = "Medium"
    weight: int = 0


# The verdict from step 4: risk level, confidence, the 0-100 score, the warning signs (risk_indicators) and good
# signs (positive_signals) that produced it, and the recommended next steps. The summary is a template or AI-written
# text, and summary_source says which. The disclaimer below is fixed wording shown on screen and in the reports.
class RiskAssessment(BaseModel):
    risk_level: str = "Insufficient Evidence"
    confidence: Level3 = "Low"
    score: int = 0
    summary: str = ""
    summary_source: str = "Rule-based template"
    risk_indicators: list[RiskIndicator] = Field(default_factory=list)
    positive_signals: list[RiskIndicator] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    methodology: str = ""
    disclaimer: str = (
        "This is an explainable, rule-based risk assessment built from the indicators listed. "
        "It is not a statistically validated probability of fraud and is not a legal determination."
    )


# --------------------------------------------------------------------------- #
# Step 5 — Scam network graph
# --------------------------------------------------------------------------- #
# The network graph is made of nodes (things such as the company, a person, an email address, a domain, a web source
# or an earlier case) and edges (links between two nodes). Status sets the colour or line style on screen, and the
# evidence_ids show what backs it up. GraphData holds the full set plus simple counts in stats.
class GraphNode(BaseModel):
    id: str
    label: str
    type: str
    status: str = "neutral"  # verified | unverified | risk | neutral
    details: dict[str, str] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    source: str
    target: str
    label: str
    status: str = "claimed"  # verified | claimed | suspected | evidence | history
    explanation: str = ""
    evidence_ids: list[str] = Field(default_factory=list)


class GraphData(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    stats: dict[str, int] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Whole investigation
# --------------------------------------------------------------------------- #
# A record of how one pipeline step went: completed, degraded (it ran but with less to work with, for example no
# live search) or failed (it hit an error and the case carried on without its result), with how long it took.
class StepLog(BaseModel):
    agent: str
    status: Literal["completed", "degraded", "failed"]
    duration_ms: int = 0
    message: str = ""


# The report keeps four kinds of statement apart: facts backed by sources, claims made only by the sender, things
# an AI wrote, and information that is missing.
class FactClassification(BaseModel):
    verified_facts: list[str] = Field(default_factory=list)
    unverified_claims: list[str] = Field(default_factory=list)
    ai_interpretations: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)


# The whole case file: the submitted text plus the results of every step, the step logs, any warnings for the user,
# which services were available for this run (capabilities) and the finished Markdown report. This is the object
# saved to and reloaded from the SQLite history.
class Investigation(BaseModel):
    investigation_id: str
    created_at: str
    status: str = "Completed"
    input_type: str
    input_text: str
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)
    findings: InvestigationFindings = Field(default_factory=InvestigationFindings)
    verification: VerificationResult = Field(default_factory=VerificationResult)
    risk: RiskAssessment = Field(default_factory=RiskAssessment)
    graph: GraphData = Field(default_factory=GraphData)
    facts: FactClassification = Field(default_factory=FactClassification)
    capabilities: dict[str, str] = Field(default_factory=dict)
    steps: list[StepLog] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    report_markdown: str = ""
