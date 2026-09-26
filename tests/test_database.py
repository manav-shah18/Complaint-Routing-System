"""
Tests for the MongoDB persistence layer. Each test gets its own throwaway
database, named from the tmp_path fixture, so tests never touch the real
complaint_routing database - and each one is dropped again on teardown, so
running the suite repeatedly does not pile up stray databases in MongoDB
(exactly what happened before this fixture had a teardown: 247 of them
accumulated during this session's testing, visible - and confusing - in
MongoDB Compass until cleaned up by hand).
"""

import pytest

from server.database import db


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "test_complaints.db")
    db.init_db(path)
    yield path
    db.get_client().drop_database(db._resolve(path))


def sample_prediction(text="The bank charged me twice for the same payment."):
    return {
        "complaint": text,
        "department": "Banking Operations",
        "department_confidence": 0.82,
        "department_probabilities": {"Banking Operations": 0.82, "Card Services": 0.18},
        "urgency": "Medium",
        "urgency_confidence": 0.61,
        "urgency_probabilities": {"Low": 0.2, "Medium": 0.61, "High": 0.19},
        "urgency_source": "model",
        "entities": [{"text": "Wells Fargo", "label": "ORG", "start": 0, "end": 11}],
        "order_ids": ["ID: 12345"],
        "extracted_information": {"money": ["$45.99"], "dates": []},
        "explanation": {"important_tokens": [{"token": "charged", "weight": 0.3}], "attention_weights_available": True},
        "model_info": {"run_name": "gru_multitask"},
        "routing_status": "queued",
    }


def test_init_db_is_safe_to_call_twice(db_path):
    db.init_db(db_path)
    assert db.count_complaints(db_path) == 0


def test_save_returns_an_id_and_increments_the_count(db_path):
    complaint_id = db.save_complaint(sample_prediction(), db_path=db_path)
    assert complaint_id == 1
    assert db.count_complaints(db_path) == 1


def test_saved_complaint_can_be_read_back_with_real_python_objects(db_path):
    complaint_id = db.save_complaint(sample_prediction(), db_path=db_path)
    record = db.get_complaint(complaint_id, db_path=db_path)

    assert record["department"] == "Banking Operations"
    assert record["urgency"] == "Medium"
    assert record["urgency_source"] == "model"
    assert record["model_run_name"] == "gru_multitask"
    # JSON columns must come back decoded, not as strings
    assert isinstance(record["department_probabilities"], dict)
    assert isinstance(record["entities"], list)
    assert record["entities"][0]["text"] == "Wells Fargo"
    assert record["created_at"]


def test_missing_complaint_returns_none(db_path):
    assert db.get_complaint(999, db_path=db_path) is None


def test_history_is_newest_first(db_path):
    db.save_complaint(sample_prediction("first complaint"), db_path=db_path)
    db.save_complaint(sample_prediction("second complaint"), db_path=db_path)
    db.save_complaint(sample_prediction("third complaint"), db_path=db_path)

    history = db.list_complaints(db_path=db_path)
    assert [row["complaint_text"] for row in history] == [
        "third complaint",
        "second complaint",
        "first complaint",
    ]


def test_history_paging(db_path):
    for i in range(5):
        db.save_complaint(sample_prediction(f"complaint {i}"), db_path=db_path)

    page = db.list_complaints(limit=2, offset=0, db_path=db_path)
    assert len(page) == 2
    second_page = db.list_complaints(limit=2, offset=2, db_path=db_path)
    assert len(second_page) == 2
    assert page[0]["id"] != second_page[0]["id"]


def test_heuristic_fallback_predictions_store_null_urgency_confidence(db_path):
    prediction = sample_prediction()
    prediction["urgency_confidence"] = None
    prediction["urgency_probabilities"] = None
    prediction["urgency_source"] = "heuristic_fallback"

    complaint_id = db.save_complaint(prediction, db_path=db_path)
    record = db.get_complaint(complaint_id, db_path=db_path)

    assert record["urgency_confidence"] is None
    assert record["urgency_probabilities"] is None
    assert record["urgency_source"] == "heuristic_fallback"


def test_routing_status_can_be_updated(db_path):
    complaint_id = db.save_complaint(sample_prediction(), db_path=db_path)
    assert db.update_routing_status(complaint_id, "resolved", db_path=db_path) is True
    assert db.get_complaint(complaint_id, db_path=db_path)["routing_status"] == "resolved"


def test_updating_a_missing_complaint_reports_failure(db_path):
    assert db.update_routing_status(999, "resolved", db_path=db_path) is False
