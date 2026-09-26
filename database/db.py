"""
SQLite persistence for submitted complaints and their routing decisions.

Deliberately plain `sqlite3` with no ORM: the schema is one table, the
project must run locally with no extra infrastructure, and keeping it
dependency-free means the database layer can be imported by tests without
any setup. Contains no NLP or model logic — it only stores what the
prediction service produced (a CLAUDE.md layering rule).

Fields that are lists/dicts (probabilities, entities, extracted info) are
stored as JSON strings, since SQLite has no native JSON column type, and
decoded again on read so callers always see real Python objects.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

# Overridable so tests (and any future second instance) can point at their own
# file without touching real complaint history.
DEFAULT_DB_PATH = os.environ.get("COMPLAINTS_DB_PATH", os.path.join("database", "complaints.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS complaints (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    complaint_text TEXT NOT NULL,
    department TEXT NOT NULL,
    department_confidence REAL,
    department_probabilities TEXT NOT NULL,
    urgency TEXT NOT NULL,
    urgency_confidence REAL,
    urgency_probabilities TEXT,
    urgency_source TEXT NOT NULL,
    entities TEXT NOT NULL,
    order_ids TEXT NOT NULL,
    extracted_information TEXT NOT NULL,
    explanation TEXT NOT NULL,
    review_reasons TEXT,
    input_quality TEXT,
    routing_status TEXT NOT NULL DEFAULT 'queued',
    model_run_name TEXT,
    created_at TEXT NOT NULL
);
"""

JSON_COLUMNS = (
    "department_probabilities",
    "urgency_probabilities",
    "entities",
    "order_ids",
    "extracted_information",
    "explanation",
    "review_reasons",
    "input_quality",
)

# Columns added after the first release. Existing database files predate them,
# so init_db adds any that are missing instead of requiring users to delete
# their complaint history.
ADDED_COLUMNS = (
    ("review_reasons", "TEXT"),
    ("input_quality", "TEXT"),
    ("suggested_department", "TEXT"),
    ("suggested_department_confidence", "REAL"),
)


def _resolve(db_path: Optional[str]) -> str:
    """
    Resolve the database path at CALL time, not import time.

    A module-level default (`db_path=DEFAULT_DB_PATH`) is bound once when the
    function is defined, so changing DEFAULT_DB_PATH later has no effect —
    which silently made tests write to the real database.
    """
    return db_path or DEFAULT_DB_PATH


def get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    db_path = _resolve(db_path)
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create the table if missing and migrate older ones. Safe on every startup."""
    db_path = _resolve(db_path)
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)

        existing = {row["name"] for row in conn.execute("PRAGMA table_info(complaints)")}
        for column, column_type in ADDED_COLUMNS:
            if column not in existing:
                conn.execute(f"ALTER TABLE complaints ADD COLUMN {column} {column_type}")

        _relax_department_confidence(conn)


def _relax_department_confidence(conn: sqlite3.Connection) -> None:
    """
    Databases created before the Human Review routing destination declared
    department_confidence NOT NULL. A complaint sent to human review has no
    department confidence (the model's number is stored as
    suggested_department_confidence instead), so the column must allow NULL.

    SQLite cannot drop a NOT NULL constraint with ALTER TABLE, so the table
    is rebuilt: create the new shape, copy every row across, swap. Existing
    complaint history is preserved.
    """
    info = {row["name"]: row for row in conn.execute("PRAGMA table_info(complaints)")}
    if not info.get("department_confidence") or not info["department_confidence"]["notnull"]:
        return  # already nullable, nothing to do

    columns = list(info.keys())
    column_list = ", ".join(columns)

    conn.execute("ALTER TABLE complaints RENAME TO complaints_old")
    conn.executescript(SCHEMA)
    for column, column_type in ADDED_COLUMNS:
        current = {row["name"] for row in conn.execute("PRAGMA table_info(complaints)")}
        if column not in current:
            conn.execute(f"ALTER TABLE complaints ADD COLUMN {column} {column_type}")
    conn.execute(f"INSERT INTO complaints ({column_list}) SELECT {column_list} FROM complaints_old")
    conn.execute("DROP TABLE complaints_old")


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    record = dict(row)
    for column in JSON_COLUMNS:
        raw = record.get(column)
        record[column] = json.loads(raw) if raw else None
    return record


def save_complaint(
    prediction: Dict[str, Any],
    routing_status: str = "queued",
    db_path: Optional[str] = None,
) -> int:
    """
    Persist one prediction (the dict returned by
    nlp.prediction.service.ComplaintRoutingService.predict) and return its
    new database id.
    """
    db_path = _resolve(db_path)
    record = (
        prediction["complaint"],
        prediction["department"],
        prediction.get("department_confidence"),
        prediction.get("suggested_department"),
        prediction.get("suggested_department_confidence"),
        json.dumps(prediction["department_probabilities"]),
        prediction["urgency"],
        prediction.get("urgency_confidence"),
        json.dumps(prediction.get("urgency_probabilities")) if prediction.get("urgency_probabilities") else None,
        prediction["urgency_source"],
        json.dumps(prediction.get("entities", [])),
        json.dumps(prediction.get("order_ids", [])),
        json.dumps(prediction.get("extracted_information", {})),
        json.dumps(prediction.get("explanation", {})),
        json.dumps(prediction.get("review_reasons", [])),
        json.dumps(prediction.get("input_quality", {})),
        routing_status,
        (prediction.get("model_info") or {}).get("run_name"),
        datetime.now(timezone.utc).isoformat(),
    )

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO complaints (
                complaint_text, department, department_confidence,
                suggested_department, suggested_department_confidence, department_probabilities,
                urgency, urgency_confidence, urgency_probabilities, urgency_source,
                entities, order_ids, extracted_information, explanation,
                review_reasons, input_quality,
                routing_status, model_run_name, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            record,
        )
        return cursor.lastrowid


def get_complaint(complaint_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    db_path = _resolve(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
    return _row_to_dict(row) if row else None


# Urgency is a text column, so ordering by it alphabetically would give
# High/Low/Medium. This maps it to a real priority rank for the work queue.
_URGENCY_RANK_SQL = """
    CASE urgency WHEN 'High' THEN 0 WHEN 'Medium' THEN 1 ELSE 2 END
"""

SORT_ORDERS = {
    # Newest first - the default history view.
    "recent": "id DESC",
    # Work-queue order: most urgent first, then longest-waiting within a level.
    "priority": f"{_URGENCY_RANK_SQL} ASC, id ASC",
    "oldest": "id ASC",
}


def _build_filters(
    status: Optional[str],
    department: Optional[str],
    urgency: Optional[str],
    search: Optional[str],
):
    """Shared WHERE clause so listing and counting can never disagree."""
    clauses, params = [], []

    if status:
        clauses.append("routing_status = ?")
        params.append(status)
    if department:
        clauses.append("department = ?")
        params.append(department)
    if urgency:
        clauses.append("urgency = ?")
        params.append(urgency)
    if search:
        # Parameterised LIKE - the search term is never interpolated into SQL.
        clauses.append("complaint_text LIKE ?")
        params.append(f"%{search}%")

    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    return where, params


def list_complaints(
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None,
    status: Optional[str] = None,
    department: Optional[str] = None,
    urgency: Optional[str] = None,
    search: Optional[str] = None,
    sort: str = "recent",
) -> List[Dict[str, Any]]:
    """
    Complaints matching the given filters.

    sort="recent" (default) powers the history view; sort="priority" powers
    the review queue, putting High urgency first and oldest-first within each
    urgency level so nothing starves.
    """
    db_path = _resolve(db_path)
    order_by = SORT_ORDERS.get(sort, SORT_ORDERS["recent"])
    where, params = _build_filters(status, department, urgency, search)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM complaints {where} ORDER BY {order_by} LIMIT ? OFFSET ?",
            (*params, limit, offset),
        ).fetchall()
    return [_row_to_dict(row) for row in rows]


def count_complaints(
    db_path: Optional[str] = None,
    status: Optional[str] = None,
    department: Optional[str] = None,
    urgency: Optional[str] = None,
    search: Optional[str] = None,
) -> int:
    db_path = _resolve(db_path)
    where, params = _build_filters(status, department, urgency, search)
    with get_connection(db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM complaints {where}", params).fetchone()[0]


def queue_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts per routing status and per urgency - drives the queue dashboard."""
    db_path = _resolve(db_path)
    with get_connection(db_path) as conn:
        by_status = {
            row["routing_status"]: row["n"]
            for row in conn.execute(
                "SELECT routing_status, COUNT(*) AS n FROM complaints GROUP BY routing_status"
            )
        }
        by_urgency = {
            row["urgency"]: row["n"]
            for row in conn.execute(
                "SELECT urgency, COUNT(*) AS n FROM complaints GROUP BY urgency"
            )
        }
        total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    return {"total": total, "by_status": by_status, "by_urgency": by_urgency}


def update_routing_status(
    complaint_id: int,
    routing_status: str,
    db_path: Optional[str] = None,
) -> bool:
    db_path = _resolve(db_path)
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            "UPDATE complaints SET routing_status = ? WHERE id = ?",
            (routing_status, complaint_id),
        )
        return cursor.rowcount > 0
