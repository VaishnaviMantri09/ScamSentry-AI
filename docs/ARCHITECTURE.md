# Architecture

ScamSentry AI is a single Streamlit process. There is no separate backend, no REST API and no build step: `app.py`
renders the UI and calls the investigation pipeline in-process.

## Layers

```
app.py                     UI: state, navigation, screens, downloads, rate limiting
  │
  ├─ ui/                   HTML components (escaped), status → colour/glyph tokens
  │
  ├─ agents/pipeline.py    orchestrator: runs the six steps in order, isolates failures, saves the case
  │    ├─ input_agent           validate + extract entities (regex; optional LLM, verified verbatim)
  │    ├─ investigation_agent   plan queries → parallel search + Answer brief + domain analysis → Evidence
  │    ├─ verification_agent    identity checks against independently found evidence
  │    ├─ risk_agent            weighted indicators → level, confidence, recommendations, summary
  │    ├─ services/graph_service  entity graph (NetworkX) and its HTML viewer
  │    └─ reporting_agent       fact classification, Markdown; pdf_report renders the PDF
  │
  ├─ services/             external I/O: llm_service, search_service, domain_service (RDAP)
  ├─ database/db.py        SQLite history
  ├─ schemas.py            Pydantic models shared by every layer
  ├─ config.py             settings from the environment (validated), logging setup
  └─ utils/                pure helpers: sanitisation, hostnames, redaction, rate limiter
```

Dependencies point downward. Agents never import Streamlit. The one exception to strict layering is
`agents/pdf_report.py`, which reuses `ui.components.message_marks` so the PDF marks the same words as the screen
(imported inside the function to avoid an import cycle).

## One investigation, step by step

1. **Validate** (`input_agent.validate_input`): empty, too short, non-public website, malformed email → user error.
2. **Rate limit** (`app.rate_limit_message`): per-session and per-server sliding windows.
3. **Sanitise** (`utils.helpers.sanitize_text`): NFKC normalisation, strip control/zero-width/bidi characters,
   truncate to 8 000 characters.
4. **Input Intelligence**: regex extraction always runs. If a model is configured, its JSON is validated with a
   lenient Pydantic schema, then every value must appear verbatim in the input and stay under a per-field length cap
   (`LLM_MAX_LEN`); anything else is discarded and counted in a note.
5. **Web Investigation**: `plan_queries` builds up to 7 queries from the entities. Searches, the Answer brief and
   domain analyses run in a thread pool. Results become `Evidence` with relevance, reliability, mentions and a
   scam-signal flag. Answer citations become evidence `Y1…` and their markers are rewritten to evidence IDs.
6. **History correlation** (`db.find_related`): earlier cases sharing an email, phone, domain or company name.
7. **Identity Verification**: finds an official domain from evidence (not from the sender's link), then checks
   company, email, website, recruiter, payment request and public reports. Statuses: Verified, Inconsistent,
   Unverified, Not enough information (plus Detected / Reports found / Needs review / None found for content checks).
8. **Risk Assessment**: fixed weights per indicator, capped 0–100. Critical Risk needs score ≥ 70 *and* a high-severity
   indicator from outside the message. The model may write the narrative summary, which is shown only if it states
   the rule-based level and names no other one.
9. **Network graph**: nodes and edges only for relationships that are claimed in the message, backed by a specific
   evidence item, or matched in history.
10. **Report**: fact classification and Markdown; the PDF is rendered on demand when downloaded.
11. **Save** to SQLite (if history is on).

Each step runs inside `pipeline.step()`: an exception is logged with its traceback, the step is marked `failed`, a
warning naming only the exception type is shown to the user, and the pipeline continues with an empty result.

## Data model

`schemas.Investigation` is the whole case: `entities` (ExtractedEntities), `findings` (evidence, queries, domain
reports, Answer brief, related cases), `verification`, `risk`, `graph`, `facts`, `steps`, `warnings`,
`capabilities` and the Markdown report. It is stored as JSON in SQLite (`results_json`), alongside a few columns
used for listing and the entity JSON used for cross-case matching.

## Trust boundaries

| Input | Trusted? | Handling |
|---|---|---|
| Submitted text | No | Sanitised; rendered only through `ui.components.t()` (HTML escape + `$` neutralised); inside a code block in Markdown. |
| Web results, Answer text | No | Stored as data, escaped on render, Markdown-neutralised in reports, never followed or executed. |
| Model output | No | Extraction: verbatim + length checks. Summary: verdict-consistency check. Never used for the score. |
| Submitted URLs | No | Parsed as text only. Never fetched. IPs and internal hostnames rejected. |
| RDAP responses | Partly (fixed host, registry redirects) | HTTPS required on every hop, 3 redirects max, 512 KB cap, timeout. |
| Environment / `.env` | Yes | Validated at startup. Secrets redacted from all error text. |

## External calls

| Call | Module | Timeout | Retries / fallback |
|---|---|---|---|
| You.com Search | `services/search_service.py` | `SCAMSENTRY_HTTP_TIMEOUT` | None; failure logged per query, investigation continues. 1-hour cache (max 500 entries). |
| You.com Answer | `services/search_service.py` | max(HTTP timeout, 30 s) | None; brief omitted. |
| You.com Inference Router | `services/llm_service.py` | `SCAMSENTRY_LLM_TIMEOUT` | Retries once without optional params, once with another model from `/v1/models`; region/credit refusals disable the router until restart. Rule-based fallback. |
| Anthropic Claude | `services/llm_service.py` | `SCAMSENTRY_LLM_TIMEOUT` | SDK retry (1), server-side refusal fallback on supported models. Rule-based fallback. |
| RDAP | `services/domain_service.py` | min(HTTP timeout, 8 s) | None; domain marked "unavailable". |

## State and concurrency

- Per browser session: `st.session_state` (current case, form values, rate-limit key).
- Per process: search cache, PDF cache, model-resolution and router-block flags, rate limiters
  (`st.cache_resource`), the Anthropic client. Running several server processes would give each its own copy.
- On disk: the SQLite history file. Each operation opens a short-lived connection.

## Extending it

- **A new risk rule**: add it in `agents/risk_agent.py`, and add the same weight to `WEIGHTS_UP`/`WEIGHTS_DOWN` in
  `ui/components.py` so the Method page stays accurate (nothing checks this automatically).
- **A new search query**: `plan_queries` in `agents/investigation_agent.py`; keep `max_search_queries` in mind.
- **A new data source**: put the I/O in `services/`, return typed data or a status, and never raise into the
  pipeline.
