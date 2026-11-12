"""
MongoDB persistence for submitted complaints and their routing decisions.

Migrated from SQLite (2026-09-27) so the data can be watched live in
MongoDB Compass while the product runs, and because MongoDB stores the
prediction's nested probabilities/entities/extracted-info structures
natively - no more encoding them as JSON strings to fit into TEXT columns
and decoding them again on every read (see the removed JSON_COLUMNS dance
in this file's git history). Contains no NLP or model logic — it only
stores what the prediction service produced (a CLAUDE.md layering rule).

Every function keeps the EXACT signature it had under SQLite
(`db_path: Optional[str] = None`, same parameter names throughout) so
`backend/main.py` and the entire existing test suite needed zero changes -
only what happens behind these functions changed. Where a test passes a
filesystem-shaped path (e.g. `tmp_path / "test.db"`, left over from the
SQLite era), `_resolve()` turns it into a valid, still-unique-per-test
MongoDB database name - the isolation guarantee tests rely on is unchanged.

Connection lifecycle: ONE `MongoClient` for the whole process, created
lazily on first use and reused for every call (pymongo's own connection
pooling handles concurrent requests internally - this is the correct
MongoDB usage pattern, not an oversight). `close_client()` is called from
backend/main.py's lifespan shutdown, so the client is closed explicitly
rather than left for garbage collection - the fix for the "database
connections were never explicitly closed" finding in
docs/system_audit_report.md, addressed here rather than patched into the
SQLite code this replaces.
"""

import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pymongo import MongoClient, ReturnDocument
from pymongo.collection import Collection

# Where to connect. mongod is expected to already be running locally (see
# README.md Setup) - Compass connects to the exact same address.
MONGO_URI = os.environ.get("COMPLAINTS_MONGO_URI", "mongodb://127.0.0.1:27017/")

# The MongoDB *database name* to use by default. Kept under the SAME
# environment variable name the project already used for SQLite
# (COMPLAINTS_DB_PATH) so nothing else has to change, even though the value
# now names a database rather than a file.
DEFAULT_DB_PATH = os.environ.get("COMPLAINTS_DB_PATH", "complaint_routing")

COLLECTION_NAME = "complaints"

# Urgency is a string field, so sorting by it alphabetically would give
# High/Low/Medium. Stored as a rank on the document at write time (0/1/2), so
# sort=priority is a plain, fast field sort - no aggregation pipeline needed.
_URGENCY_RANK = {"High": 0, "Medium": 1, "Low": 2}

SORT_ORDERS = {
    "recent": [("_id", -1)],
    "priority": [("urgency_rank", 1), ("_id", 1)],
    "oldest": [("_id", 1)],
}

_client: Optional[MongoClient] = None


def _resolve(db_path: Optional[str]) -> str:
    """
    Resolve the MongoDB database name to use, at CALL time, not import time.

    A module-level default bound once when a function is defined would make
    changing DEFAULT_DB_PATH later have no effect - the exact bug this
    project already hit once with SQLite, which silently made tests write to
    the real database. Same fix, same reasoning, carried over.

    A test-era caller may pass something that looks like a filesystem path
    (`str(tmp_path / "test.db")`, left over from the SQLite fixtures) rather
    than a real database name. MongoDB database names can't contain
    `/ \\ . " $ * < > : | ?` or spaces, so any such characters are replaced
    with `_` first.

    Mongo also caps database names at 64 bytes, which the sanitised form of a
    pytest tmp_path routinely exceeds - and naively truncating a long name is
    NOT safe here: every test's tmp_path shares one long common prefix
    (".../pytest-of-MANAV/pytest-84/...") with the part that actually makes
    each test unique near the END, so keeping only the first N characters of
    the sanitised string collided different tests onto the identical database
    (caught directly by test_database.py::test_history_is_newest_first
    failing with rows from other tests mixed in - fixed here before this ever
    reached the report). Past the length limit, the name is replaced with a
    short hash of the FULL original string instead: fixed length, valid
    characters, and every distinct input still maps to a distinct output.
    """
    name = db_path or DEFAULT_DB_PATH
    sanitised = re.sub(r'[^A-Za-z0-9_-]', "_", name)
    if len(sanitised) <= 63:
        return sanitised
    return "db_" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]


def get_client() -> MongoClient:
    """The one MongoClient for this process. pymongo pools connections
    internally, so every caller shares this safely - there is deliberately
    no per-call connect/close the way the old SQLite code had one connection
    per function call."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _client


def close_client() -> None:
    """Explicit shutdown hook, called from server.backend/main.py's lifespan
    teardown. Safe to call even if the client was never created."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


def get_collection(db_path: Optional[str] = None) -> Collection:
    db_name = _resolve(db_path)
    return get_client()[db_name][COLLECTION_NAME]


def init_db(db_path: Optional[str] = None) -> None:
    """
    Ensure the indexes this collection needs exist. Safe to call on every
    startup and from every test fixture (`create_index` is a no-op if the
    index already exists).

    Unlike SQLite, there is no schema to create and no ALTER TABLE migration
    path needed for new fields - MongoDB documents are schemaless, so an
    older document simply lacks a newer field, and every read here already
    uses `.get(field, default)` rather than assuming the field exists.
    """
    collection = get_collection(db_path)
    collection.create_index([("routing_status", 1)])
    collection.create_index([("department", 1)])
    collection.create_index([("urgency", 1)])
    collection.create_index([("complaint_text", "text")])


def _next_id(db_name: str) -> int:
    """
    Atomically issue the next sequential integer id, MongoDB's standard
    auto-increment idiom (there is no native auto-increment - `_id` is an
    ObjectId by default). find_one_and_update with $inc is a single atomic
    operation on the server, so concurrent writers can never receive the same
    id - verified directly under real concurrent load (see
    docs/system_audit_report.md's concurrency testing).

    Kept in its own `counters` collection, one document per database, rather
    than reusing the complaints collection for it.
    """
    counters = get_client()[db_name]["counters"]
    doc = counters.find_one_and_update(
        {"_id": "complaint_id"},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return doc["seq"]


def _doc_to_record(doc: Dict[str, Any]) -> Dict[str, Any]:
    """MongoDB's `_id` becomes the public `id` field; everything else is
    already a native Python value (no JSON decoding needed, unlike SQLite)."""
    record = dict(doc)
    record["id"] = record.pop("_id")
    record.pop("urgency_rank", None)  # internal sort key, not part of the API contract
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
    db_name = _resolve(db_path)
    complaint_id = _next_id(db_name)

    document = {
        "_id": complaint_id,
        "complaint_text": prediction["complaint"],
        "department": prediction["department"],
        "department_confidence": prediction.get("department_confidence"),
        "suggested_department": prediction.get("suggested_department"),
        "suggested_department_confidence": prediction.get("suggested_department_confidence"),
        "department_probabilities": prediction["department_probabilities"],
        "urgency": prediction["urgency"],
        "urgency_rank": _URGENCY_RANK.get(prediction["urgency"], 99),
        "urgency_confidence": prediction.get("urgency_confidence"),
        "urgency_probabilities": prediction.get("urgency_probabilities"),
        "urgency_source": prediction["urgency_source"],
        "entities": prediction.get("entities", []),
        "order_ids": prediction.get("order_ids", []),
        "extracted_information": prediction.get("extracted_information", {}),
        "explanation": prediction.get("explanation", {}),
        "review_reasons": prediction.get("review_reasons", []),
        "input_quality": prediction.get("input_quality", {}),
        "routing_status": routing_status,
        "model_run_name": (prediction.get("model_info") or {}).get("run_name"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    get_collection(db_path).insert_one(document)
    return complaint_id


def get_complaint(complaint_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    doc = get_collection(db_path).find_one({"_id": complaint_id})
    return _doc_to_record(doc) if doc else None


def _build_filter(
    status: Optional[str],
    department: Optional[str],
    urgency: Optional[str],
    search: Optional[str],
) -> Dict[str, Any]:
    """Shared query filter so listing and counting can never disagree."""
    query: Dict[str, Any] = {}

    if status:
        query["routing_status"] = status
    if department:
        query["department"] = department
    if urgency:
        query["urgency"] = urgency
    if search:
        # re.escape() turns the search text into a LITERAL substring pattern,
        # not a regex - the same "never let user text control query syntax"
        # discipline the old SQL layer got for free from parameterised LIKE.
        # Without it, a search term containing regex metacharacters
        # (e.g. "a.*b", or a single stray "(") could match unintended text or
        # raise a server-side regex-compile error instead of a plain 0-result
        # search. $options "i" matches SQLite LIKE's case-insensitivity,
        # which existing behaviour (and tests) already assume.
        query["complaint_text"] = {"$regex": re.escape(search), "$options": "i"}

    return query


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
    query = _build_filter(status, department, urgency, search)
    order = SORT_ORDERS.get(sort, SORT_ORDERS["recent"])

    cursor = (
        get_collection(db_path)
        .find(query)
        .sort(order)
        .skip(offset)
        .limit(limit)
    )
    return [_doc_to_record(doc) for doc in cursor]


def count_complaints(
    db_path: Optional[str] = None,
    status: Optional[str] = None,
    department: Optional[str] = None,
    urgency: Optional[str] = None,
    search: Optional[str] = None,
) -> int:
    query = _build_filter(status, department, urgency, search)
    return get_collection(db_path).count_documents(query)


def queue_summary(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts per routing status and per urgency - drives the queue dashboard."""
    collection = get_collection(db_path)
    by_status = {
        value: collection.count_documents({"routing_status": value})
        for value in collection.distinct("routing_status")
    }
    by_urgency = {
        value: collection.count_documents({"urgency": value})
        for value in collection.distinct("urgency")
    }
    return {
        "total": collection.count_documents({}),
        "by_status": by_status,
        "by_urgency": by_urgency,
    }


def update_routing_status(
    complaint_id: int,
    routing_status: str,
    db_path: Optional[str] = None,
) -> bool:
    result = get_collection(db_path).update_one(
        {"_id": complaint_id},
        {"$set": {"routing_status": routing_status}},
    )
    return result.matched_count > 0
