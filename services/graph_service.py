# In plain words: this file draws the "network graph" of a case. build_graph() turns the extracted entities,
# the identity checks and the web evidence into nodes (company, recruiter, emails, phones, websites, sources,
# earlier cases) and the links between them. render_graph_html() turns that into an interactive web page
# (using the vis-network JavaScript library) with an inspector panel showing the evidence behind each item.
# agents/pipeline.py calls build_graph(); app.py calls render_graph_html() for the case page and the download.
# Rule: a link is drawn only if the message claims it, a specific source supports it, or history matches it.
# The page itself is the large _TEMPLATE string at the end of this file.

"""Scam Network graph.

Builds an entity-relationship graph with NetworkX from extracted entities, verification results and
evidence, then renders it as an interactive vis-network page (the same engine PyVis wraps) with a
click-to-inspect evidence panel.

Rule: only relationships that are (a) claimed in the submitted content, (b) supported by a specific
evidence item, or (c) a factual match in investigation history are drawn. Claimed links are styled as
unverified — nothing is invented to make the graph look impressive.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import networkx as nx

from schemas import (Evidence, ExtractedEntities, GraphData, GraphEdge, GraphNode, InvestigationFindings,
                     VerificationResult)
from services.domain_service import is_free_email_domain
from utils.helpers import registrable_domain, safe_http_url, truncate

# Folder with the bundled vis-network JavaScript file, so the graph can work without loading it online.
ASSETS = Path(__file__).resolve().parent.parent / "assets"

# Colour encodes STATUS, shape encodes TYPE. Palette: paper/ink + semantic tokens, no purple.
NODE_SHAPE = {
    # type: (shape, size)
    "Company": ("hexagon", 30),
    "Recruiter": ("dot", 20),
    "Email": ("diamond", 18),
    "Phone": ("diamond", 18),
    "Website": ("square", 18),
    "Official Domain": ("star", 24),
    "Job Offer": ("dot", 18),
    "Payment Request": ("triangle", 22),
    "Evidence": ("dot", 10),
    "Scam Report": ("dot", 12),
    "Prior Investigation": ("box", 14),
    "Submitted Content": ("ellipse", 16),
}
STATUS_STYLE = {
    # status: (border, fill, label)
    "verified": ("#2E6A3B", "#E0E4D8", "Verified"),
    "unverified": ("#875A00", "#E9E2D3", "Unverified"),
    "risk": ("#C8361F", "#F0DED6", "Risk"),
    "neutral": ("#5C574C", "#FBF9F4", "Neutral"),
}
# Line style by kind of link. `dashes` is False for a solid line, or a [dash length, gap length] pattern.
EDGE_STYLE = {
    # status: (color, dashes, width)
    "verified": ("#2E6A3B", False, 2.5),
    "claimed": ("#5C574C", [6, 6], 1.5),
    "suspected": ("#C8361F", [4, 4], 2.2),
    "evidence": ("#2D5C88", [2, 5], 1.2),
    "history": ("#875A00", [10, 4], 2.0),
}
# Plain names for each kind of link, used in the legend, tooltips and the inspector panel.
EDGE_STATUS_LABEL = {"verified": "Verified connection", "claimed": "Claimed / unverified", "suspected": "Suspected / risk",
                     "evidence": "Supported by source", "history": "Seen in history"}


# Builds the graph for one case and returns it as GraphData (lists of nodes and links plus counts). It is
# saved with the case, drawn by render_graph_html() and listed in the reports. NetworkX holds the graph
# while it is being built.
def build_graph(e: ExtractedEntities, f: InvestigationFindings, v: VerificationResult) -> GraphData:
    G = nx.DiGraph()
    # Quick lookups: evidence items by ID, and identity checks by their key (for example "email_verification").
    ev = f.evidence_by_id()
    status_of = {c.key: c for c in v.checks}

    # Small helpers. add_edge() quietly skips a link if either end is missing or both ends are the same node.
    def add_node(nid: str, label: str, ntype: str, status: str = "neutral", details=None, evidence_ids=None):
        G.add_node(nid, label=label, type=ntype, status=status, details=details or {}, evidence_ids=evidence_ids or [])

    def add_edge(a: str, b: str, label: str, status: str, explanation: str, evidence_ids=None):
        if a in G and b in G and a != b:
            G.add_edge(a, b, label=label, status=status, explanation=explanation, evidence_ids=evidence_ids or [])

    # Hub
    # The centre (hub) is the company if one was named, otherwise the submitted content itself. The company's
    # colour follows its check: Verified becomes verified, Inconsistent becomes risk, anything else unverified.
    comp_c = status_of.get("company_verification")
    if e.company_name:
        hub = "company"
        cstatus = {"Verified": "verified", "Inconsistent": "risk"}.get(comp_c.status if comp_c else "", "unverified")
        add_node(hub, e.company_name, "Company", cstatus,
                 {"Claimed in message": "Yes", "Verification": comp_c.status if comp_c else "—",
                  "Finding": comp_c.explanation if comp_c else ""}, comp_c.evidence_ids if comp_c else [])
    else:
        hub = "submitted"
        add_node(hub, "Submitted content", "Submitted Content", "neutral",
                 {"Note": "No company name found — entities are linked to the submitted content."})
    # Standard explanation for every link that only the message claims.
    claim = "Extracted from the submitted message; not independently verified."

    # Recruiter
    # The recruiter link counts as verified only if the recruiter check passed; otherwise it is a claimed link.
    # When a recruiter is named, the contact details hang off the recruiter instead of the hub.
    rec_c = status_of.get("recruiter_verification")
    contact_anchor = hub
    if e.recruiter_name:
        rstatus = "verified" if rec_c and rec_c.status == "Verified" else "unverified"
        add_node("recruiter", e.recruiter_name, "Recruiter", rstatus,
                 {"Verification": rec_c.status if rec_c else "—", "Finding": rec_c.explanation if rec_c else ""},
                 rec_c.evidence_ids if rec_c else [])
        if rstatus == "verified":
            add_edge("recruiter", hub, "linked in public sources", "verified", rec_c.explanation, rec_c.evidence_ids)
        else:
            add_edge("recruiter", hub, "claims to represent", "claimed", claim)
        contact_anchor = "recruiter"

    # Official domain discovered through evidence
    # Shown as verified only if the verification step found it corroborated. Its details say if it came from
    # a synthetic demo record.
    official = v.official_domain
    if official:
        oev = [v.official_domain_evidence] if v.official_domain_evidence else []
        add_node("official", official, "Official Domain", "verified" if v.official_domain_corroborated else "unverified",
                 {"Discovered via": "Search evidence" if not any(ev.get(i) and ev[i].is_synthetic for i in oev) else "SYNTHETIC demo record",
                  "Corroborated": "Yes" if v.official_domain_corroborated else "No"}, oev)
        if hub == "company":
            add_edge("company", "official", "discoverable official site", "verified" if v.official_domain_corroborated else "evidence",
                     "A website whose domain matches the company name appeared in the evidence.", oev)

    # Emails
    # Up to 4 emails. Verified if on the official domain; risk if an official domain is known but differs, or
    # if it is free webmail; otherwise unverified. A mismatch also gets a "suspected" link to the official
    # domain. The email check's result is shown on the first email only.
    email_c = status_of.get("email_verification")
    for i, addr in enumerate(e.email_addresses[:4]):
        nid = f"email{i}"
        dom = addr.split("@", 1)[1].lower()
        matches = bool(official and registrable_domain(dom) == official)
        estatus = "verified" if matches else ("risk" if official or is_free_email_domain(dom) else "unverified")
        add_node(nid, addr, "Email", estatus,
                 {"Domain": dom, "Free webmail": "Yes" if is_free_email_domain(dom) else "No",
                  "Verification": (email_c.status if email_c and i == 0 else "—"),
                  "Finding": (email_c.explanation if email_c and i == 0 else "")})
        add_edge(contact_anchor, nid, "contact email (claimed)", "verified" if matches else "claimed", claim)
        if official and not matches:
            add_edge(nid, "official", "domain mismatch", "suspected",
                     f"{dom} does not match the discoverable official domain {official}.",
                     [v.official_domain_evidence] if v.official_domain_evidence else [])

    # Phones
    # Up to 3 phone numbers, always shown as unverified claims from the message.
    for i, phone in enumerate(e.phone_numbers[:3]):
        add_node(f"phone{i}", phone, "Phone", "unverified", {"Source": "Submitted message"})
        add_edge(contact_anchor, f"phone{i}", "contact number (claimed)", "claimed", claim)

    # Websites
    # Up to 3 websites. "Risky" means a reserved name (like .example) or registered less than 180 days ago.
    # Status: verified if it matches the official domain; risk if risky or an official domain is known but
    # differs; otherwise unverified. Risky sites and mismatches get "suspected" links. The domain check's
    # result is shown on the first website only.
    dom_c = status_of.get("domain_verification")
    for i, d in enumerate(e.domains[:3]):
        nid = f"web{i}"
        report = f.domain_report(d)
        matches = bool(official and registrable_domain(d) == official)
        risky = bool(report and (report.is_reserved_tld or (report.age_days is not None and report.age_days < 180)))
        wstatus = "verified" if matches else ("risk" if risky or official else "unverified")
        details = {"Registrable domain": registrable_domain(d)}
        if report:
            details["Flags"] = "; ".join(report.lexical_flags) or "None"
            details["Registration"] = (f"{report.registration_date} ({report.age_days} days old)"
                                       if report.registration_date else report.rdap_message)
        if dom_c and i == 0:
            details["Verification"], details["Finding"] = dom_c.status, dom_c.explanation
        add_node(nid, d, "Website", wstatus, details)
        add_edge(hub, nid, "claimed website", "verified" if matches else ("suspected" if risky else "claimed"),
                 claim + (" " + dom_c.explanation if dom_c and i == 0 and risky else ""))
        if official and not matches:
            add_edge(nid, "official", "differs from official domain", "suspected",
                     f"{d} does not match the discoverable official domain {official}.",
                     [v.official_domain_evidence] if v.official_domain_evidence else [])

    # Job + payment
    # The payment request is always a risk node, linked to the job if there is one, otherwise to the hub.
    job_anchor = hub
    if e.job_title or e.salary:
        add_node("job", e.job_title or "Job offer", "Job Offer", "neutral",
                 {"Title": e.job_title or "—", "Offered salary (claimed)": e.salary or "—"})
        add_edge(hub, "job", "offers role (claimed)", "claimed", claim)
        job_anchor = "job"
    if e.payment_request:
        add_node("payment", f"Fee: {e.payment_amount or 'requested'}", "Payment Request", "risk",
                 {"Amount": e.payment_amount or "Not specified", "Quote": e.payment_quote or "",
                  "Why it matters": "Upfront fees before employment are a common recruitment-scam indicator."})
        add_edge(job_anchor, "payment", "requires upfront fee", "suspected", f"Message content: \"{e.payment_quote}\"")

    # Evidence nodes: only sources that actually mention an extracted entity
    # entity_node maps each extracted value (company, emails, phones, websites, recruiter) to its node ID.
    entity_node = {e.company_name: hub} if e.company_name else {}
    entity_node.update({addr: f"email{i}" for i, addr in enumerate(e.email_addresses[:4])})
    entity_node.update({p: f"phone{i}" for i, p in enumerate(e.phone_numbers[:3])})
    entity_node.update({d: f"web{i}" for i, d in enumerate(e.domains[:3])})
    if e.recruiter_name:
        entity_node[e.recruiter_name] = "recruiter"
    # At most 8 sources are drawn. The source that identified the official domain is skipped (it is already
    # attached to that node). Sources that use scam language are drawn as risk, with "suspected" links.
    shown = 0
    for item in f.evidence:
        if shown >= 8 or not item.mentions or item.id == v.official_domain_evidence:
            continue
        targets = [entity_node[m] for m in item.mentions if m in entity_node]
        if not targets:
            continue
        nid = f"ev_{item.id}"
        add_node(nid, f"[{item.id}] {truncate(item.source_domain or ('scam report' if item.scam_signal else 'source'), 24)}",
                 "Scam Report" if item.scam_signal else "Evidence", "risk" if item.scam_signal else "neutral",
                 {"Title": item.title, "Source": item.source_domain or item.provider, "Relevance": item.relevance,
                  "Reliability": item.reliability, "Synthetic": "YES — not real" if item.is_synthetic else "No"},
                 [item.id])
        # dict.fromkeys() removes repeated targets while keeping their order.
        for t in dict.fromkeys(targets):
            add_edge(nid, t, "reports concern about" if item.scam_signal else "mentions",
                     "suspected" if item.scam_signal else "evidence",
                     f"[{item.id}] {truncate(item.snippet, 220)}", [item.id])
        shown += 1

    # Cross-investigation links (the "network" across cases)
    # Up to 5 earlier cases from history, each linked to every entity it shares with this case (matched
    # ignoring upper/lower case). Earlier High Risk or Critical Risk cases are drawn as risk.
    for rel in f.related_investigations[:5]:
        nid = f"hist_{rel.investigation_id}"
        add_node(nid, rel.investigation_id, "Prior Investigation", "risk" if rel.risk_level in ("High Risk", "Critical Risk") else "neutral",
                 {"Date": rel.created_at, "Company": rel.company_name or "—", "Risk": rel.risk_level or "—",
                  "Shared": ", ".join(rel.matched_on)})
        for m in rel.matched_on:
            target = entity_node.get(m) or next((n for k, n in entity_node.items() if k and k.lower() == m.lower()), None)
            if target:
                add_edge(nid, target, "shares entity", "history", f"Same value seen in {rel.investigation_id}: {m}")

    # NetworkX analytics drive node sizing and stats
    # Copy the graph into plain GraphData. Each node gets a "Connections" count (its number of links). The
    # stats hold the number of nodes and links, counts for the main link kinds, and the number of separate
    # groups of connected nodes (components).
    degree = dict(G.degree())
    data = GraphData()
    for nid, attrs in G.nodes(data=True):
        data.nodes.append(GraphNode(id=nid, label=attrs["label"], type=attrs["type"], status=attrs["status"],
                                    details={k: str(v_) for k, v_ in attrs["details"].items()},
                                    evidence_ids=attrs["evidence_ids"]))
        data.nodes[-1].details["Connections"] = str(degree.get(nid, 0))
    for a, b, attrs in G.edges(data=True):
        data.edges.append(GraphEdge(source=a, target=b, label=attrs["label"], status=attrs["status"],
                                    explanation=attrs["explanation"], evidence_ids=attrs["evidence_ids"]))
    statuses = [d["status"] for _, _, d in G.edges(data=True)]
    data.stats = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
                  "verified": statuses.count("verified"), "claimed": statuses.count("claimed"),
                  "suspected": statuses.count("suspected"), "evidence": statuses.count("evidence"),
                  "components": nx.number_weakly_connected_components(G) if G.number_of_nodes() else 0}
    return data


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
# Returns the <script> tag for the vis-network library. The bundled file is inlined into the page, with any
# "</script" inside it escaped so it cannot end the tag early; if the file is missing, a CDN copy is used.
@lru_cache(maxsize=1)  # the bundle is ~690 KB; read it once per process, not on every case-page rerun
def _vis_js_tag() -> str:
    local = ASSETS / "vis-network.min.js"
    if local.exists():
        return "<script>" + local.read_text(encoding="utf-8").replace("</script", "<\\/script") + "</script>"
    return '<script src="https://cdn.jsdelivr.net/npm/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>'


# Turns Python data into JSON that is safe inside a <script> tag: "</" and "<!--" are escaped, so text
# taken from web pages or the message cannot close the script early.
def _json_for_script(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")


# Builds the full HTML page for a graph. Styles come from the tables at the top of this file; the data
# then replaces the __PLACEHOLDER__ markers in _TEMPLATE. `evidence` feeds the inspector panel.
def render_graph_html(graph: GraphData, evidence: list[Evidence], height: int = 600) -> str:
    # Count links per node, so better-connected nodes are drawn a little larger (counting at most 6 links).
    degree: dict[str, int] = {}
    for edge in graph.edges:
        degree[edge.source] = degree.get(edge.source, 0) + 1
        degree[edge.target] = degree.get(edge.target, 0) + 1

    # Keys starting with "_" are extra data that the page's inspector panel reads when a node is clicked.
    nodes = []
    for n in graph.nodes:
        shape, size = NODE_SHAPE.get(n.type, ("dot", 16))
        border, fill, _ = STATUS_STYLE.get(n.status, STATUS_STYLE["neutral"])
        nodes.append({
            "id": n.id, "label": truncate(n.label, 34), "shape": shape,
            "size": size + min(degree.get(n.id, 0), 6) * 1.5,
            "color": {"background": fill, "border": border, "highlight": {"background": fill, "border": "#16140F"},
                      "hover": {"background": fill, "border": "#16140F"}},
            "borderWidth": 2.5 if n.status in ("verified", "risk", "unverified") else 1.5,
            "borderWidthSelected": 3,
            "font": {"color": "#16140F", "size": 12 if n.type not in ("Evidence", "Scam Report") else 10,
                     "face": "IBM Plex Mono, monospace", "strokeWidth": 4, "strokeColor": "#FBF9F4"},
            "title": f"{n.type}: {n.label}",
            "_type": n.type, "_status": n.status, "_full": n.label, "_details": n.details, "_ev": n.evidence_ids,
        })
    # Same idea for links. An unknown link kind falls back to a thin dashed line in the neutral colour.
    edges = []
    for i, ed in enumerate(graph.edges):
        color, dashes, width = EDGE_STYLE.get(ed.status, ("#5C574C", True, 1.2))
        edges.append({
            "id": f"e{i}", "from": ed.source, "to": ed.target, "label": ed.label, "arrows": {"to": {"enabled": True, "scaleFactor": 0.6}},
            "dashes": dashes, "width": width, "color": {"color": color, "highlight": color, "hover": color, "opacity": 0.95},
            "font": {"color": "#5C574C", "size": 10, "face": "IBM Plex Mono, monospace", "strokeWidth": 4,
                     "strokeColor": "#FBF9F4", "align": "middle"},
            "smooth": {"type": "dynamic"}, "title": f"{ed.label} — {EDGE_STATUS_LABEL.get(ed.status, ed.status)}",
            "_status": ed.status, "_statusLabel": EDGE_STATUS_LABEL.get(ed.status, ed.status), "_expl": ed.explanation,
            "_ev": ed.evidence_ids,
        })
    # Evidence details for the inspector panel. safe_http_url() blanks any link that is not http(s), and the
    # page then shows the title without a link.
    ev_map = {x.id: {"title": x.title, "url": safe_http_url(x.url), "snippet": truncate(x.snippet, 300),
                     "source": x.source_domain or x.provider, "synthetic": x.is_synthetic} for x in evidence}
    # The legend lists only the statuses, node types and link kinds that appear in this graph.
    statuses = [st for st in STATUS_STYLE if any(n.status == st for n in graph.nodes)]
    types = [t for t in NODE_SHAPE if any(n.type == t for n in graph.nodes)]
    legend = {"status": [[STATUS_STYLE[s][2], STATUS_STYLE[s][0], STATUS_STYLE[s][1]] for s in statuses],
              "types": [[t, NODE_SHAPE[t][0]] for t in types],
              "edges": [[EDGE_STATUS_LABEL[s], EDGE_STYLE[s][0], EDGE_STYLE[s][1] or []]
                        for s in EDGE_STYLE if any(e_.status == s for e_ in graph.edges)]}

    # Fill in the template. The node, link, evidence and legend data go through _json_for_script() so they are
    # safe inside the page's script.
    return (_TEMPLATE.replace("__HEIGHT__", str(height))
            .replace("__VIS__", _vis_js_tag())
            .replace("__NODES__", _json_for_script(nodes))
            .replace("__EDGES__", _json_for_script(edges))
            .replace("__EVIDENCE__", _json_for_script(ev_map))
            .replace("__LEGEND__", _json_for_script(legend)))


# The page template. Everything inside this string is the web page itself: CSS styling, a toolbar (Fit,
# Zoom, Re-layout), the graph area, a legend, the inspector panel, and a script that draws the graph, stops
# the layout once it settles, and shows details when a node or link is clicked. It starts with the company
# node (or the first node) selected, and the inspector adds text as plain text, never as HTML. If the library fails
# to load, a message points to the table view. The __HEIGHT__, __VIS__, __NODES__, __EDGES__, __EVIDENCE__
# and __LEGEND__ markers are replaced by render_graph_html().
_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<style>
  /* Paper/ink case-file styling (design.md §18.24). Fonts resolve when embedded in the app (same origin);
     a downloaded copy falls back to generic serif/monospace. */
  @font-face{font-family:"IBM Plex Mono";src:url("/app/static/fonts/IBMPlexMono-Regular.ttf") format("truetype");font-weight:400}
  @font-face{font-family:"IBM Plex Mono";src:url("/app/static/fonts/IBMPlexMono-Medium.ttf") format("truetype");font-weight:500}
  @font-face{font-family:"Newsreader";src:url("/app/static/fonts/Newsreader-Variable.ttf") format("truetype");font-weight:200 800}
  :root{--paper:#F4F1EA;--sheet:#FBF9F4;--well:#ECE7DC;--ink:#16140F;--ink2:#5C574C;--rule:rgba(22,20,15,.14);--field:#8C8579;--warn:#875A00;--mono:"IBM Plex Mono",monospace;--serif:"Newsreader",serif}
  html,body{margin:0;padding:0;background:transparent;font-family:var(--serif);color:var(--ink)}
  #wrap{position:relative;width:100%;height:__HEIGHT__px;border:1px solid var(--rule);background:var(--sheet);overflow:hidden;box-sizing:border-box}
  #net{position:absolute;left:0;top:44px;bottom:64px;right:300px}
  #toolbar{position:absolute;left:12px;top:10px;display:flex;gap:6px;z-index:5}
  #toolbar button{font-family:var(--mono);font-weight:500;font-size:11px;letter-spacing:.08em;text-transform:uppercase;background:transparent;color:var(--ink);border:1px solid var(--field);border-radius:2px;min-height:28px;padding:0 10px;cursor:pointer}
  #toolbar button:hover{background:var(--well);border-color:var(--ink)}
  #toolbar button:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
  #legend{position:absolute;left:12px;right:312px;bottom:8px;display:flex;flex-wrap:wrap;gap:4px 16px;align-items:center;font-family:var(--mono);font-size:11px;color:var(--ink);z-index:5}
  #legend h4{margin:0;font-weight:500;font-size:10px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2)}
  .lg{display:inline-flex;align-items:center;gap:6px}
  .sw{width:10px;height:10px;border:2px solid;box-sizing:border-box;border-radius:50%}
  .ln{width:24px;height:0;border-top:2px solid}
  #panel{position:absolute;right:0;top:0;bottom:0;width:300px;padding:14px 16px;overflow:auto;background:var(--paper);border-left:1px solid var(--rule);box-sizing:border-box;z-index:6}
  #panel h4{margin:0 0 6px;font-family:var(--mono);font-weight:500;font-size:10.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2)}
  .hint{font-size:14px;line-height:1.5;color:var(--ink2)}
  .ptype{font-family:var(--mono);font-weight:500;font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2)}
  .ptitle{font-size:18px;font-weight:600;line-height:1.3;margin:4px 0 8px;word-break:break-word}
  .status{display:inline-flex;align-items:center;gap:6px;font-family:var(--mono);font-weight:500;font-size:12px}
  .kv{margin-top:12px}
  .kv div{padding:7px 0;border-top:1px solid var(--rule);font-size:14px;line-height:1.45;word-break:break-word}
  .kv b{display:block;font-family:var(--mono);font-weight:500;font-size:10.5px;letter-spacing:.08em;text-transform:uppercase;color:var(--ink2);margin-bottom:2px}
  .ev{padding:10px 0;border-top:1px solid var(--rule)}
  .ev a{color:var(--ink);font-weight:600;font-size:14px;text-underline-offset:.25em}
  .ev .src{font-family:var(--mono);font-size:11px;color:var(--ink2);margin-top:3px}
  .ev .sn{font-family:var(--mono);font-size:12px;line-height:1.6;margin-top:6px;border-left:2px solid var(--rule);padding-left:10px}
  .syn{font-family:var(--mono);font-weight:500;font-size:11px;color:var(--warn);margin-top:4px}
  #err{position:absolute;inset:0;display:none;align-items:center;justify-content:center;font-size:14px;color:var(--ink2)}
  @media (max-width:640px){
    #net{right:0;bottom:200px}
    #panel{left:0;right:0;top:auto;width:auto;height:150px;border-left:0;border-top:1px solid var(--rule)}
    #legend{right:12px;bottom:158px}
  }
</style></head>
<body>
<div id="wrap">
  <div id="toolbar" role="toolbar" aria-label="Graph controls"><button id="fit">Fit</button><button id="zin" aria-label="Zoom in">Zoom +</button><button id="zout" aria-label="Zoom out">Zoom −</button><button id="phys">Re-layout</button></div>
  <div id="net" aria-label="Interactive network graph. The table view has the same information."></div>
  <div id="legend"></div>
  <div id="panel"><h4>Inspector</h4><div class="hint">Select an entity to see what it is and where it came from, or a connection to see the evidence behind it. Drag to rearrange, scroll to zoom.</div></div>
  <div id="err">The graph engine failed to load. Use the table view.</div>
</div>
__VIS__
<script>
(function(){
  const NODES=__NODES__, EDGES=__EDGES__, EVIDENCE=__EVIDENCE__, LEGEND=__LEGEND__;
  const STATUS={verified:["Verified","#2E6A3B"],unverified:["Unverified","#875A00"],risk:["Risk","#C8361F"],neutral:["Neutral","#5C574C"]};
  const EDGECOL={verified:"#2E6A3B",claimed:"#5C574C",suspected:"#C8361F",evidence:"#2D5C88",history:"#875A00"};
  function el(tag,opts,children){const n=document.createElement(tag);if(opts){for(const k in opts){if(k==="style")n.setAttribute("style",opts[k]);else n[k]=opts[k];}}
    (children||[]).forEach(c=>n.appendChild(typeof c==="string"?document.createTextNode(c):c));return n;}
  function dot(color){return el("span",{className:"sw",style:"border-color:"+color+";background:"+color});}
  // Legend: colour = status, line = relationship
  const lg=document.getElementById("legend");
  if(LEGEND.status.length){lg.appendChild(el("h4",{textContent:"Status"}));
    LEGEND.status.forEach(([t,b,f])=>lg.appendChild(el("span",{className:"lg"},[el("span",{className:"sw",style:"border-color:"+b+";background:"+f}),t])));}
  if(LEGEND.edges.length){lg.appendChild(el("h4",{textContent:"Lines"}));
    LEGEND.edges.forEach(([t,c,d])=>lg.appendChild(el("span",{className:"lg"},[el("span",{className:"ln",style:"border-top-color:"+c+";border-top-style:"+(d.length?(d[0]<=2?"dotted":"dashed"):"solid")}),t])));}
  if(typeof vis==="undefined"){document.getElementById("err").style.display="flex";return;}
  const nodes=new vis.DataSet(NODES), edges=new vis.DataSet(EDGES);
  const net=new vis.Network(document.getElementById("net"),{nodes,edges},{
    interaction:{hover:true,tooltipDelay:120,navigationButtons:false,keyboard:false},
    physics:{solver:"forceAtlas2Based",forceAtlas2Based:{gravitationalConstant:-95,centralGravity:0.012,springLength:150,springConstant:0.06,avoidOverlap:0.7},
             stabilization:{iterations:300,fit:true}},
    edges:{selectionWidth:1.5,hoverWidth:1}, nodes:{shadow:false}
  });
  if(document.fonts&&document.fonts.load){document.fonts.load('12px "IBM Plex Mono"').then(()=>net.redraw()).catch(()=>{});}
  function snug(){net.fit();const s=net.getScale();net.moveTo({scale:s*0.88,animation:false});}
  net.once("stabilizationIterationsDone",()=>{net.setOptions({physics:{enabled:false}});snug();});
  document.getElementById("fit").onclick=snug;
  document.getElementById("zin").onclick=()=>net.moveTo({scale:net.getScale()*1.25});
  document.getElementById("zout").onclick=()=>net.moveTo({scale:net.getScale()/1.25});
  document.getElementById("phys").onclick=()=>{net.setOptions({physics:{enabled:true}});net.stabilize(200);
    net.once("stabilizationIterationsDone",()=>{net.setOptions({physics:{enabled:false}});snug();});};
  const panel=document.getElementById("panel");
  function status(label,color){return el("span",{className:"status",style:"color:"+color},[dot(color),label]);}
  function evidenceBlock(ids){
    const box=el("div");
    if(!ids||!ids.length){box.appendChild(el("div",{className:"hint",textContent:"No external source is attached. This was taken from the submitted text."}));return box;}
    ids.forEach(id=>{const e=EVIDENCE[id];if(!e)return;
      const head=e.url?el("a",{href:e.url,target:"_blank",rel:"noopener noreferrer nofollow",textContent:id+"  "+e.title+" ↗"}):el("div",{textContent:id+"  "+e.title,style:"font-weight:600"});
      const card=el("div",{className:"ev"},[head,el("div",{className:"src",textContent:e.source||""}),el("div",{className:"sn",textContent:e.snippet||""})]);
      if(e.synthetic)card.appendChild(el("div",{className:"syn",textContent:"SYNTHETIC: NOT A REAL SOURCE"}));
      box.appendChild(card);});
    return box;}
  function showNode(id){const n=nodes.get(id);if(!n)return;const st=STATUS[n._status]||STATUS.neutral;panel.replaceChildren();
    panel.appendChild(el("div",{className:"ptype",textContent:n._type}));
    panel.appendChild(el("div",{className:"ptitle",textContent:n._full}));
    panel.appendChild(status(st[0],st[1]));
    const kv=el("div",{className:"kv"});Object.entries(n._details||{}).forEach(([k,v])=>{if(v)kv.appendChild(el("div",{},[el("b",{textContent:k}),String(v)]));});
    panel.appendChild(kv);panel.appendChild(el("h4",{textContent:"Supporting evidence",style:"margin-top:14px"}));panel.appendChild(evidenceBlock(n._ev));}
  function showEdge(id){const e=edges.get(id);if(!e)return;const a=nodes.get(e.from),b=nodes.get(e.to);const c=EDGECOL[e._status]||"#5C574C";panel.replaceChildren();
    panel.appendChild(el("div",{className:"ptype",textContent:"Relationship"}));
    panel.appendChild(el("div",{className:"ptitle",textContent:(a?a._full:e.from)+" → "+e.label+" → "+(b?b._full:e.to)}));
    panel.appendChild(status(e._statusLabel,c));
    panel.appendChild(el("div",{className:"kv"},[el("div",{},[el("b",{textContent:"Basis"}),e._expl||"—"])]));
    panel.appendChild(el("h4",{textContent:"Supporting evidence",style:"margin-top:14px"}));panel.appendChild(evidenceBlock(e._ev));}
  net.on("click",p=>{if(p.nodes.length)showNode(p.nodes[0]);else if(p.edges.length)showEdge(p.edges[0]);});
  const hub=NODES.find(n=>n._type==="Company")||NODES[0]; if(hub){setTimeout(()=>{net.selectNodes([hub.id]);showNode(hub.id);},50);}
})();
</script>
</body></html>"""
