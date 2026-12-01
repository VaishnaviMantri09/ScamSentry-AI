# ScamSentry AI

**Investigate. Connect. Protect.**

ScamSentry AI investigates suspicious job offers, messages, website addresses, company names and email addresses.
Instead of a bare "fraud / safe" label, it builds a case file: what the message claims, what the web says about those
claims, which identities hold up, how the entities connect, and exactly which rules produced the verdict.

> **Status:** hackathon project, v0.2.0. Runs locally as a single-user tool. Read
> [Deployment and data](#deployment-and-data) before putting it on a shared server.

## The problem

Recruitment and messaging scams follow a recognisable script: an unsolicited "you have been selected", a deadline, a
request to move to WhatsApp or Telegram, and then an "onboarding fee", a "refundable deposit", an OTP or identity
documents. They borrow the names of real companies, so the sender looks legitimate at a glance.

People usually check such a message with a pattern-matching filter or by asking a chatbot. Both give a verdict the
person cannot inspect, and both fail in two directions: a real company gets flagged because scammers use its name, or
a scam passes because its wording is new. Someone deciding whether to pay a fee or hand over a passport needs to know
*why*, and what to check next.

## What ScamSentry does

It treats every submission as a small investigation and keeps the reasoning visible:

- Every point of the risk score comes from a named rule with a weight, a basis and the evidence behind it.
- Verified facts, the sender's claims, AI interpretations and missing information are kept apart.
- "Insufficient Evidence" is an allowed answer, and an unverified identity is never treated as proof of fraud.
- Models help with extraction and the summary, but they never set the score.

## How an investigation works

```
input ─► Input Intelligence ─► Web Investigation ─► Identity Verification ─► Risk Assessment ─► Network graph ─► Report
         regex + optional LLM   You.com Search/Answer    rule-based checks         weighted rules       NetworkX        Markdown/PDF
                                + RDAP                                             + optional summary                       │
                                                                                                                  SQLite history
```

1. **Input Intelligence** extracts the company, recruiter, emails, phone numbers, links, job title, salary, payment
   demands and amounts, and tags pressure tactics (urgency, secrecy, data requests, refund promises, off-platform
   contact, unrealistic earnings). Regex extraction always runs. An LLM can add values, but a value is kept only if it
   appears word for word in the submitted text and fits a length limit.
2. **Web Investigation** plans up to 7 targeted searches (company, scam reports, domain, email, recruiter, phone,
   similar fraud patterns), runs them in parallel through the You.com Search API, and asks the You.com Answer API for
   a cited brief. Domains are analysed as text and looked up in the public RDAP registry. Submitted links are never
   opened.
3. **Identity Verification** looks for the company's official website in the evidence, then checks the email
   domain, website and recruiter against it.
4. **Risk Assessment** adds up weighted indicators into a score and a level, with a confidence rating and
   recommended actions.
5. **Network graph** maps the entities and how they connect.
6. **Report** writes the case up as Markdown and PDF and saves it to local history, where shared contacts link new
   cases to earlier ones.

The six steps are plain Python modules run in a fixed order by `agents/pipeline.py`. Each step is isolated: if one
fails, the case continues with partial results and says so. Details, data flow and trust boundaries:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Why the verdict is rule-based, not decided by an LLM

A verdict that can push someone to pay, or to ignore a real job, has to be explainable, repeatable and hard to
manipulate. So the score is computed by fixed rules and the models are kept at the edges:

- **Explainable.** Each indicator has a weight, severity, basis (message content, web source, domain registry,
  history) and evidence IDs. The case file shows the arithmetic, and the Method page lists every weight.
- **Repeatable.** The same inputs and evidence always give the same score.
- **Hard to manipulate.** A scam message can contain instructions aimed at a model. Here the model never decides the
  level; its extracted values must appear verbatim in the input, and its summary is shown only if it states the
  rule-based verdict and names no other risk level.
- **Honest about evidence.** *Critical Risk* requires a high-severity finding from outside the message. Message
  content alone can reach *High Risk* at most.

For example, the sample job offer in the app, investigated offline (no search key), scores like this:

| Weight | Indicator | Basis |
|---:|---|---|
| +35 | Upfront payment request (₹2,000) | Message content |
| +12 | Free webmail used for corporate recruitment | Deterministic analysis |
| +12 | Website link cannot be a real public site (`.example` is a reserved name) | Deterministic analysis |
| +8 | Unsolicited selection / no-interview offer | Message content |
| +8 | Fee framed as "refundable" | Message content |
| +6 | Suspicious domain characteristics (company name plus "careers") | Deterministic analysis |
| **81** | **High Risk.** Not Critical: nothing outside the message corroborates it. | |

You can reproduce it by investigating the sample offer with no API keys configured.

## What AI controls, and what it does not

AI is optional. With no model configured, every step still runs on rules and templates.

| AI is used for | Limits on it |
|---|---|
| **Extraction** (Claude or the You.com Inference Router): finding names, contacts, amounts and payment demands the regex missed | A value is kept only if it appears word for word in the submitted text and fits a per-field length cap. Anything else is discarded and counted in a note. |
| **Narrative summary** (same model) | Shown only if it states the rule-based risk level and names no other level; otherwise a template summary is used. |
| **You.com Answer brief**: a cited overview produced by You.com | The brief's text is labelled as AI interpretation and is never scored. The pages it cites are added as evidence items and judged by the same rules as search results. |

AI does **not** decide the score, the risk level, the confidence rating, the identity-check statuses, the recommended
actions or which links appear in the graph. Those are computed by fixed rules from the extracted values and the
evidence. A model can influence the result only indirectly, by pointing at text that is really in the message (for
example, quoting a fee demand the regex missed); the rules then decide what that text is worth.

## Evidence and identity verification

- Every web result becomes an evidence item with its URL, retrieval time, the query that found it, relevance,
  source reliability, the extracted entities it mentions, and whether it uses scam or fraud language. Citations from
  the You.com Answer brief become evidence too; the brief's own text is labelled as AI interpretation and never
  changes the score.
- The **official domain** is found independently: a search result whose domain matches the company name, excluding
  social networks, directories and sources that use scam language. It counts as corroborated when another source
  mentions it or the registry shows it is more than a year old. If the only matching site is the one the sender
  linked to, the company is not marked verified unless that site is corroborated.
- The email domain, website and recruiter are checked against that domain and reported as **Verified**,
  **Inconsistent**, **Unverified** or **Not enough information**, each with its explanation and evidence IDs.
- Scam reports that mention a contact detail from the message count fully. Reports that only name an established
  company with a corroborated official site are treated as likely impersonation warnings and weighted low, so checking
  a real company does not make it look risky.

## How the network graph helps

The graph shows the company, the people, every contact detail, the claimed and official domains, the payment demand,
the sources that mention them, and earlier cases that share a contact detail or the company name. Colour shows status (verified, unverified,
risk), shape shows the entity type, and the line style shows the kind of link (verified, claimed, suspected,
supported by a source, seen in history). Click any node or link to see the evidence behind it. It makes two things
quick to see: whether the sender's contacts connect to the real company at all, and whether the same email, phone or
domain has already appeared in another case. Only relationships that are claimed in the message, backed by a specific
source or matched in history are drawn; a table view lists the same data.

## Screenshots

No screenshots have been added yet. Planned:

| Screen | What it should show |
|---|---|
| Case file, top | Verdict, confidence, first step to take, summary |
| Annotated message and score ledger | Marked phrases linked to the weighted indicators |
| Network graph | Entities, link styles and the evidence inspector |
| History | Past cases with personal details masked |

Run the app and click **Try the sample offer** to see a full case.

## Getting started

### Prerequisites

- **Python 3.14.** Local validation was performed on Python 3.14.6 (macOS, Apple silicon). No other Python version
  or operating system has been tested yet.
- Optional: a You.com API key (https://you.com/platform) for live web evidence
- Optional: an Anthropic API key (https://console.anthropic.com) to run the model steps on Claude

### Install

Copy the repository URL from the **Code** button on this repository's GitHub page, run `git clone` with that URL,
and change into the folder it creates. Then, from that folder:

```bash
python3.14 -m venv .venv
source .venv/bin/activate                   # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip         # the pip bundled with some Python builds has a known vulnerability
pip install -r requirements.txt
cp .env.example .env                        # then add keys if you have them
```

### Run

```bash
streamlit run app.py
```

Open http://localhost:8501, click **Try the sample offer**, then **Investigate**. Restart the app after changing
`.env`, `.streamlit/config.toml` or any Python module.

### Offline demo (no API keys)

Without any key the app still runs a full investigation: rule-based extraction, domain analysis, identity checks,
scoring, graph and reports. Web evidence is the only thing missing, and the case file says so. To show the evidence,
verification and graph features offline, turn on **Synthetic demo evidence** in the sidebar: it adds a few records
that are clearly labelled `[SYNTHETIC]` everywhere they appear, cap the confidence rating at Medium, and are never used
when a search key is configured.

## Configuration

Everything is read from environment variables or `.env` (see [.env.example](.env.example)); nothing is required.
Invalid values stop the app at startup with a message naming the variable.

| Variable | Default | Purpose |
|---|---|---|
| `YDC_API_KEY` | – | You.com key for Search, Answer and the Inference Router. Aliases: `YOU_API_KEY`, `YOUCOM_API_KEY`. |
| `YOU_MODEL` | `mercury-3` | Inference Router model. If it is not available on your key, the app tries a built-in list of models ordered by You.com's published prices, then falls back to another model available to your account. |
| `ANTHROPIC_API_KEY` | – | When set, extraction and the summary run on Claude instead of the router. |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model. Cheaper options: `claude-sonnet-5-5`, `claude-haiku-5-5`. |
| `YOU_SEARCH`, `YOU_ANSWER`, `YOU_LLM` | `on` | Turn individual You.com features (or all model steps) off. |
| `SCAMSENTRY_HISTORY` | `on` | SQLite history. Turn off for shared deployments. |
| `SCAMSENTRY_RDAP` | `on` | Domain registration lookups via `rdap.org`. |
| `SCAMSENTRY_DB_PATH` | `data/scamsentry.db` | History file; relative paths resolve from the project folder. |
| `SCAMSENTRY_HTTP_TIMEOUT` | `15` | Seconds for search, answer and RDAP requests (1–120). |
| `SCAMSENTRY_LLM_TIMEOUT` | `45` | Seconds for model requests (1–300). |
| `SCAMSENTRY_RATE_LIMIT_SESSION` | `6` | Investigations per minute per browser session (0 = no limit). |
| `SCAMSENTRY_RATE_LIMIT_GLOBAL` | `30` | Investigations per minute for the whole server (0 = no limit). |
| `SCAMSENTRY_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR`. |

**Model notes.** Claude calls use low effort, no tools, and server-side refusal fallback on models that support it.
If the You.com router refuses your account or region (HTTP 403 region / 402 credits), ScamSentry stops calling it
until restart and uses rule-based extraction and a template summary; Search and Answer keep working.

## External services

ScamSentry has no HTTP API of its own; it is a Streamlit app. It calls these services, all from the server:

| Service | Endpoint | Used for | Without it |
|---|---|---|---|
| You.com Search | `POST https://ydc-index.io/v1/search` | Web and news evidence per query | No live web evidence |
| You.com Answer | `POST https://api.you.com/v1/answer` | Cited brief; citations become evidence | No brief |
| You.com Inference Router | `POST https://api.you.com/v1/chat/completions` | Entity extraction and summary | Regex extraction, template summary |
| Anthropic Messages API | via the `anthropic` SDK | Same as the router, when `ANTHROPIC_API_KEY` is set | Router or rules |
| RDAP | `GET https://rdap.org/domain/<domain>` | Registration date and registrar | No domain-age signals |

In code, the entry point is `agents.pipeline.run_investigation(text, input_type, use_synthetic, progress)`, which
returns a `schemas.Investigation`.

## Security

- Submitted URLs are never fetched. Only hostnames are analysed; IPs and internal names are rejected. The only
  outbound hosts are the fixed service endpoints above.
- All untrusted text is HTML-escaped before rendering and neutralised in Markdown reports; links must be `http(s)`.
- User content and web content are passed to models as delimited data; model output is validated and never scores.
- API keys stay on the server and are redacted from error messages. Investigations are rate-limited.

To report a vulnerability, please do not open a public issue. Use GitHub's private vulnerability reporting (the
repository's **Security** tab, then **Report a vulnerability**), and never include API keys or real investigation data.

## Deployment and data

ScamSentry has **no user accounts**. History is one SQLite file shared by everyone who can reach the app, and it
stores the full text people paste (which can include their own personal details). For any shared or public
deployment, set `SCAMSENTRY_HISTORY=off`, put the app behind authentication, keep the rate limits on, and run a
single server process (the rate limiter and caches are per process).

## Known limitations

- Without a You.com key, company presence, public reports and recruiter identity cannot be checked online.
- Official-domain discovery is heuristic, so companies with generic names may be missed.
- RDAP coverage varies by registry; some country-code domains return nothing.
- Regex extraction (used when no model is configured) can miss unusual phrasing.
- Search results reflect what the provider returned at query time; snippets are quoted, not verified.
- History shows the latest 100 cases; search and filters apply to those.
- The PDF is not tagged for screen readers; the Markdown report is the accessible alternative.
- Run and checked only on Python 3.14.6 on macOS. Linux, Windows and other Python versions are untested.
- Live calls to You.com, Claude and RDAP have not been verified in this release.
- The repository does not include automated tests or continuous integration.
- Dependencies are declared as version ranges with no lock file, so a fresh install can get newer versions than the
  ones validated locally.
- The scoring rules have not been measured against a labelled dataset, so no accuracy figure is claimed.

## Roadmap

- Per-user history (or none) and authentication for hosted deployments
- History pagination and retention settings
- Structured reason codes on identity checks, so scoring no longer depends on explanation wording
- Claude structured outputs (`output_config.format`) for extraction instead of free-form JSON parsing
- Testing on more Python versions; a hash-pinned lock file
- Tagged, accessible PDF output

## Documentation

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers the layers, data flow, trust boundaries, external calls and
extension points.

## Contributing

Pull requests are welcome. Describe what changed and how you checked it, and never put API keys or real investigation
data in issues or pull requests.

## License

No license has been chosen yet, so all rights are reserved by the author until a `LICENSE` file is added. The bundled
fonts are under the SIL Open Font License (see `static/fonts/OFL-*.txt`) and vis-network is dual-licensed Apache-2.0 /
MIT (see the header of `assets/vis-network.min.js`).
