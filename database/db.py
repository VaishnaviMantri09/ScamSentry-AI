# In plain words: this file keeps past investigations in a local SQLite database file (one table, one row per
# case). They appear on the History page, and new cases can be linked to earlier ones that share a contact
# detail. app.py creates the table at start-up and lists, opens and deletes cases; agents/pipeline.py saves
# each finished case and calls find_related(). Every function opens its own short-lived connection.
# A database problem never stops an investigation: reads return nothing (an empty list or None), and writes
# return a short error message for the user (or None if it worked).

"""SQLite investigation history (local file, created on first run).

Can be disabled with SCAMSENTRY_HISTORY=off. Every function fails soft: a storage problem never breaks an
investigation. Write operations return a user-facing error message (or None) so the UI can report failures.

History is shared by everyone who can reach the app (there are no user accounts). Turn it off for shared or public
deployments.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import closing
from typing import Optional

from config import settings
from schemas import ExtractedEntities, Investigation, RelatedInvestigation

log = logging.getLogger("scamsentry.db")

# The table layout. The full case is stored as JSON in results_json. A few fields are also kept in their own
# columns for the history list, and entities_json is kept for finding related cases. "IF NOT EXISTS"
# makes it safe to run on every start.
SCHEMA = """
CREATE TABLE IF NOT EXISTS investigations (
    investigation_id TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,
    input_type       TEXT,
    input_text       TEXT NOT NULL,
    company_name     TEXT,
    risk_level       TEXT,
    confidence       TEXT,
    risk_score       INTEGER,
    entities_json    TEXT NOT NULL,
    results_json     TEXT NOT NULL,
    risk_json        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_investigations_created ON investigations (created_at DESC);
"""


# History can be turned off with SCAMSENTRY_HISTORY=off. Each public function below checks this first.
def enabled() -> bool:
    return settings.history_enabled


# Opens the database file, creating its folder if needed. timeout=5 waits up to 5 seconds if another
# connection is busy writing. Row results can be read by column name.
def _connect() -> sqlite3.Connection:
    settings.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


# Creates the table at start-up (called from app.py). Returns a message for the user if the database cannot
# be used.
def init_db() -> Optional[str]:
    if not enabled():
        return None
    try:
        # closing() makes sure the connection is closed. The second "conn" runs the work as one transaction:
        # saved if it succeeds, undone if it fails. The same pattern is used for every write below.
        with closing(_connect()) as conn, conn:
            conn.executescript(SCHEMA)
        return None
    except sqlite3.Error as exc:
        log.warning("History DB init failed: %s", exc)
        return f"Investigation history is unavailable ({type(exc).__name__})."


# Saves a finished case. INSERT OR REPLACE overwrites an existing row with the same case ID. The "?" marks
# are placeholders: the values are passed separately and never pasted into the SQL text.
def save_investigation(inv: Investigation) -> Optional[str]:
    if not enabled():
        return None
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO investigations (investigation_id, created_at, input_type, input_text, company_name, "
                "risk_level, confidence, risk_score, entities_json, results_json, risk_json) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (inv.investigation_id, inv.created_at, inv.input_type, inv.input_text, inv.entities.company_name,
                 inv.risk.risk_level, inv.risk.confidence, inv.risk.score, inv.entities.model_dump_json(),
                 inv.model_dump_json(), inv.risk.model_dump_json()))
        return None
    except sqlite3.Error as exc:
        log.warning("Saving investigation failed: %s", exc)
        return f"Could not save to history ({type(exc).__name__})."


# The newest cases first (up to `limit`), with only the columns the History list needs.
def list_investigations(limit: int = 100) -> list[dict]:
    if not enabled():
        return []
    try:
        with closing(_connect()) as conn:
            rows = conn.execute(
                "SELECT investigation_id, created_at, input_type, input_text, company_name, risk_level, confidence, "
                "risk_score FROM investigations ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        log.warning("Listing investigations failed: %s", exc)
        return []


def latest_per_level() -> dict[str, dict]:
    """Newest case for each risk level, keyed by risk_level (used by Recent cases on the Investigate page)."""
    if not enabled():
        return {}
    try:
        with closing(_connect()) as conn:
            # ROW_NUMBER numbers the cases inside each risk level from newest to oldest; keeping rn = 1 leaves the
            # newest case of each level.
            rows = conn.execute(
                "SELECT investigation_id, created_at, company_name, risk_level, risk_score FROM ("
                "  SELECT investigation_id, created_at, company_name, risk_level, risk_score,"
                "         ROW_NUMBER() OVER (PARTITION BY risk_level ORDER BY created_at DESC) AS rn"
                "  FROM investigations) WHERE rn = 1").fetchall()
        return {r["risk_level"]: dict(r) for r in rows}
    except sqlite3.Error as exc:
        log.warning("Listing latest case per level failed: %s", exc)
        return {}


# Loads one full case by its ID, rebuilt from the stored JSON. Returns None if it is missing or cannot be
# read.
def get_investigation(investigation_id: str) -> Optional[Investigation]:
    if not enabled():
        return None
    try:
        with closing(_connect()) as conn:
            row = conn.execute("SELECT results_json FROM investigations WHERE investigation_id = ?",
                               (investigation_id,)).fetchone()
        return Investigation.model_validate_json(row["results_json"]) if row else None
    except (sqlite3.Error, ValueError) as exc:
        log.warning("Loading investigation failed: %s", exc)
        return None


def delete_investigation(investigation_id: str) -> Optional[str]:
    """Delete one case. Returns a user-facing error message, or None on success."""
    if not enabled():
        return "Investigation history is turned off."
    try:
        with closing(_connect()) as conn, conn:
            cur = conn.execute("DELETE FROM investigations WHERE investigation_id = ?", (investigation_id,))
        # rowcount is 0 when no row had that ID (for example, it was already deleted).
        return None if cur.rowcount else "That case no longer exists in history."
    except sqlite3.Error as exc:
        log.warning("Deleting investigation failed: %s", exc)
        return f"Could not delete the case ({type(exc).__name__})."


def find_related(entities: ExtractedEntities, exclude_id: str = "", scan_limit: int = 300) -> list[RelatedInvestigation]:
    """Find earlier investigations that share an email, phone, domain or company name."""
    if not enabled():
        return []
    # The values to look for: this case's emails, phone numbers, domains and company name, in lower case.
    wanted = {v.lower() for v in entities.email_addresses + entities.phone_numbers + entities.domains}
    if entities.company_name:
        wanted.add(entities.company_name.lower())
    if not wanted:
        return []
    related: list[RelatedInvestigation] = []
    try:
        with closing(_connect()) as conn:
            # Only the most recent `scan_limit` other cases are checked (newest first), not the whole history.
            rows = conn.execute(
                "SELECT investigation_id, created_at, company_name, risk_level, entities_json FROM investigations "
                "WHERE investigation_id != ? ORDER BY created_at DESC LIMIT ?", (exclude_id, scan_limit)).fetchall()
        # A past case is related when one of its stored values equals one of ours, ignoring upper/lower case.
        # The match is reported in the past case's original spelling. Unreadable rows are skipped.
        for row in rows:
            try:
                past = json.loads(row["entities_json"])
            except json.JSONDecodeError:
                continue
            values = (past.get("email_addresses") or []) + (past.get("phone_numbers") or []) + (past.get("domains") or [])
            if past.get("company_name"):
                values.append(past["company_name"])
            original = {v.lower(): v for v in values}
            matched = [original[k] for k in original if k in wanted]
            if matched:
                related.append(RelatedInvestigation(investigation_id=row["investigation_id"], created_at=row["created_at"],
                                                    company_name=row["company_name"], risk_level=row["risk_level"],
                                                    matched_on=matched))
    except sqlite3.Error as exc:
        log.warning("Related-investigation lookup failed: %s", exc)
    # At most 10 related cases are returned, newest first.
    return related[:10]
