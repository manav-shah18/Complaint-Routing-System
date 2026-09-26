"""
Tests for the review queue: filtering, search, priority ordering, status
transitions, and the queue summary.

These back the reviewer workflow - previously complaints were flagged
`needs_review` and then nothing could act on them.
"""

import pytest
from fastapi.testclient import TestClient

from server.backend.main import app
from server.database import db


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "queue_test.db")
    db.init_db(path)
    yield path
    db.get_client().drop_database(db._resolve(path))  # don't leave stray MongoDB databases behind


def prediction(text, department="Card Services", urgency="Low", status="queued", suggested=None):
    return {
        "complaint": text,
        "department": department,
        "department_confidence": None if suggested else 0.9,
        "suggested_department": suggested,
        "suggested_department_confidence": 0.5 if suggested else None,
        "department_probabilities": {"Card Services": 0.9},
        "urgency": urgency,
        "urgency_confidence": 0.8,
        "urgency_probabilities": {"Low": 0.8, "Medium": 0.1, "High": 0.1},
        "urgency_source": "model",
        "entities": [],
        "order_ids": [],
        "extracted_information": {},
        "explanation": {},
        "review_reasons": ["too short"] if suggested else [],
        "input_quality": {},
        "model_info": {"run_name": "test"},
        "routing_status": status,
    }


def seed(db_path):
    rows = [
        ("my mortgage escrow is wrong", "Mortgage & Housing Loans", "Low", "queued", None),
        ("someone stole my card", "Card Services", "High", "queued", None),
        ("xyz", "Human Review", "Medium", "needs_review", "Card Services"),
        ("abc", "Human Review", "High", "needs_review", "Debt Collection"),
        ("a debt I already paid", "Debt Collection", "Low", "resolved", None),
    ]
    for text, dept, urgency, status, suggested in rows:
        db.save_complaint(
            prediction(text, dept, urgency, status, suggested),
            routing_status=status,
            db_path=db_path,
        )


# ------------------------------------------------------------------ database

def test_filter_by_status(db_path):
    seed(db_path)
    assert db.count_complaints(db_path=db_path, status="needs_review") == 2
    assert db.count_complaints(db_path=db_path, status="queued") == 2


def test_filter_by_urgency_and_department(db_path):
    seed(db_path)
    assert db.count_complaints(db_path=db_path, urgency="High") == 2
    assert db.count_complaints(db_path=db_path, department="Debt Collection") == 1


def test_search_matches_complaint_text(db_path):
    seed(db_path)
    assert db.count_complaints(db_path=db_path, search="mortgage") == 1
    assert db.count_complaints(db_path=db_path, search="paid") == 1
    assert db.count_complaints(db_path=db_path, search="nothingmatches") == 0


def test_search_is_not_sql_injectable(db_path):
    """The search term is parameterised, never interpolated into SQL."""
    seed(db_path)
    assert db.count_complaints(db_path=db_path, search="'; DROP TABLE complaints; --") == 0
    assert db.count_complaints(db_path=db_path) == 5  # table still intact


def test_filters_combine(db_path):
    seed(db_path)
    assert db.count_complaints(db_path=db_path, status="needs_review", urgency="High") == 1


def test_priority_sort_puts_high_urgency_first(db_path):
    seed(db_path)
    urgencies = [r["urgency"] for r in db.list_complaints(db_path=db_path, sort="priority")]
    assert urgencies[0] == "High"
    assert urgencies[-1] == "Low"


def test_priority_sort_is_oldest_first_within_an_urgency_level(db_path):
    """So nothing starves at the back of the queue."""
    for i in range(3):
        db.save_complaint(prediction(f"urgent {i}", urgency="High"), db_path=db_path)
    high = [r for r in db.list_complaints(db_path=db_path, sort="priority") if r["urgency"] == "High"]
    assert [r["id"] for r in high] == sorted(r["id"] for r in high)


def test_recent_sort_is_newest_first(db_path):
    seed(db_path)
    ids = [r["id"] for r in db.list_complaints(db_path=db_path, sort="recent")]
    assert ids == sorted(ids, reverse=True)


def test_count_respects_the_same_filters_as_the_listing(db_path):
    seed(db_path)
    listed = db.list_complaints(db_path=db_path, status="needs_review", limit=100)
    assert len(listed) == db.count_complaints(db_path=db_path, status="needs_review")


def test_queue_summary_counts(db_path):
    seed(db_path)
    summary = db.queue_summary(db_path=db_path)
    assert summary["total"] == 5
    assert summary["by_status"]["needs_review"] == 2
    assert summary["by_urgency"]["High"] == 2


# ----------------------------------------------------------------------- API

@pytest.fixture
def client(tmp_path, monkeypatch):
    path = str(tmp_path / "api_queue.db")
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", path)
    db.init_db(path)
    seed(path)
    with TestClient(app) as test_client:
        yield test_client
    db.get_client().drop_database(db._resolve(path))  # don't leave stray MongoDB databases behind


def test_queue_summary_endpoint(client):
    body = client.get("/queue/summary").json()
    assert body["total"] == 5
    assert body["by_status"]["needs_review"] == 2


def test_listing_accepts_filters(client):
    body = client.get("/complaints?status=needs_review&sort=priority").json()
    assert body["total"] == 2
    assert body["complaints"][0]["urgency"] == "High"


def test_listing_rejects_unknown_status(client):
    assert client.get("/complaints?status=banana").status_code == 422


def test_listing_rejects_unknown_sort(client):
    assert client.get("/complaints?sort=sideways").status_code == 422


def test_status_can_be_updated(client):
    target = client.get("/complaints?status=needs_review").json()["complaints"][0]["id"]
    response = client.patch(f"/complaints/{target}/status", json={"routing_status": "in_progress"})
    assert response.status_code == 200
    assert response.json()["updated"] is True
    assert client.get(f"/complaints/{target}").json()["routing_status"] == "in_progress"


def test_resolving_removes_a_complaint_from_the_review_queue(client):
    before = client.get("/complaints?status=needs_review").json()["total"]
    target = client.get("/complaints?status=needs_review").json()["complaints"][0]["id"]
    client.patch(f"/complaints/{target}/status", json={"routing_status": "resolved"})
    assert client.get("/complaints?status=needs_review").json()["total"] == before - 1


def test_unknown_status_value_is_rejected(client):
    target = client.get("/complaints").json()["complaints"][0]["id"]
    assert client.patch(f"/complaints/{target}/status", json={"routing_status": "banana"}).status_code == 422


def test_updating_a_missing_complaint_is_404(client):
    assert client.patch("/complaints/99999/status", json={"routing_status": "resolved"}).status_code == 404


def test_search_endpoint(client):
    assert client.get("/complaints?search=mortgage").json()["total"] == 1
