"""
Tests for the live prediction service and the FastAPI endpoints.

The prediction/API tests need a trained checkpoint. If none exists yet
(fresh clone, model not trained), they skip with a clear message rather
than failing — the pure-validation tests still run.
"""

import glob
import os

import pytest
from fastapi.testclient import TestClient

from server.backend.main import app
from server.database import db

MODEL_AVAILABLE = bool(glob.glob(os.path.join("server", "nlp", "saved_models", "*_best.pt")))
requires_model = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="No trained checkpoint in nlp/saved_models/ — run server.nlp.training.train first.",
)

SAMPLE = (
    "Wells Fargo has been calling me every day about a debt I already paid off. "
    "They refuse to verify the debt and keep harassing me."
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    """Point the API's database at a throwaway one so tests never write real history."""
    path = str(tmp_path / "api_test.db")
    monkeypatch.setattr(db, "DEFAULT_DB_PATH", path)
    db.init_db(path)
    yield
    db.get_client().drop_database(db._resolve(path))  # don't leave stray MongoDB databases behind


# ------------------------------------------------------------------ prediction

@requires_model
def test_prediction_service_returns_the_full_contract():
    from server.nlp.prediction.service import get_service

    result = get_service().predict(SAMPLE)

    required = (
        "complaint", "department", "department_confidence", "department_probabilities",
        "urgency", "urgency_source", "entities", "order_ids", "extracted_information",
        "explanation", "routing_status", "complaint_id", "nlp_steps", "model_info",
    )
    for field in required:
        assert field in result, f"prediction is missing {field!r}"


@requires_model
def test_prediction_department_is_a_known_department():
    """
    A prediction resolves either to a real department, or to Human Review
    when the input-quality gate holds it back - in which case the model's own
    pick is still returned as a suggestion.
    """
    from server.nlp.labels import taxonomy
    from server.nlp.prediction.service import get_service

    result = get_service().predict(SAMPLE)

    if result["department"] == taxonomy.HUMAN_REVIEW_DEPARTMENT:
        assert result["department_confidence"] is None
        assert result["suggested_department"] in taxonomy.DEPARTMENTS
        assert 0.0 <= result["suggested_department_confidence"] <= 1.0
    else:
        assert result["department"] in taxonomy.DEPARTMENTS
        assert 0.0 <= result["department_confidence"] <= 1.0


@requires_model
def test_prediction_probabilities_sum_to_one():
    from server.nlp.prediction.service import get_service

    result = get_service().predict(SAMPLE)
    assert sum(result["department_probabilities"].values()) == pytest.approx(1.0, abs=1e-4)


@requires_model
def test_prediction_urgency_source_is_labelled_honestly():
    from server.nlp.prediction.service import get_service

    service = get_service()
    result = service.predict(SAMPLE)

    if service.multi_task:
        assert result["urgency_source"] == "model"
        assert result["urgency_confidence"] is not None
    else:
        assert result["urgency_source"] == "heuristic_fallback"
        assert result["urgency_confidence"] is None


@requires_model
def test_prediction_is_json_serializable():
    import json

    from server.nlp.prediction.service import get_service

    json.dumps(get_service().predict(SAMPLE))


@requires_model
def test_prediction_includes_nlp_step_output_for_the_ui():
    from server.nlp.prediction.service import get_service

    steps = get_service().predict(SAMPLE)["nlp_steps"]
    assert steps["processed_text"]
    assert steps["pos_tags"]
    assert {tag for _tok, tag in steps["pos_tags"]} != {"NOUN"}


# --------------------------------------------------------------------- health

def test_health_endpoint_always_answers(client):
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert len(body["departments"]) == 8
    assert body["urgency_levels"] == ["Low", "Medium", "High"]


# ----------------------------------------------------------------- validation

@pytest.mark.parametrize("bad_input", ["", "   ", "hi", "x" * 20001])
def test_bad_complaints_are_rejected_with_422(client, bad_input):
    assert client.post("/predict", json={"complaint": bad_input}).status_code == 422


def test_missing_field_is_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_unknown_complaint_id_returns_404(client):
    response = client.get("/complaints/999999")
    assert response.status_code == 404
    assert "999999" in response.json()["detail"]


@pytest.mark.parametrize("bad_id", ["-1", "0", "99999999999999999999999999"])
def test_invalid_complaint_ids_are_rejected_cleanly(client, bad_id):
    """
    Regression: an id larger than SQLite's 64-bit INTEGER range reached
    sqlite3's parameter binding and raised an unhandled OverflowError,
    surfacing to the client as a raw 500 instead of a clean 4xx. Reproduced
    against a real running server before the fix (backend/main.py now bounds
    the path parameter with fastapi.Path(gt=0, le=SQLITE_MAX_INTEGER)).
    Zero and negative ids are also now rejected before ever reaching the
    database, since no complaint could ever have that id.
    """
    assert client.get(f"/complaints/{bad_id}").status_code == 422
    assert client.patch(f"/complaints/{bad_id}/status",
                        json={"routing_status": "resolved"}).status_code == 422


def test_non_integer_complaint_id_is_rejected(client):
    response = client.get("/complaints/abc")
    assert response.status_code == 422


# ------------------------------------------------------------------ endpoints

@requires_model
def test_predict_endpoint_returns_a_routing_decision_without_saving(client):
    response = client.post("/predict", json={"complaint": SAMPLE})
    assert response.status_code == 200

    body = response.json()
    assert body["department"]
    assert body["complaint_id"] is None, "/predict must not save the complaint"


@requires_model
def test_complaints_endpoint_saves_and_returns_an_id(client):
    response = client.post("/complaints", json={"complaint": SAMPLE})
    assert response.status_code == 201

    body = response.json()
    assert body["complaint_id"] is not None

    fetched = client.get(f"/complaints/{body['complaint_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["department"] == body["department"]


@requires_model
def test_history_endpoint_lists_saved_complaints(client):
    client.post("/complaints", json={"complaint": SAMPLE})
    response = client.get("/complaints")
    assert response.status_code == 200

    body = response.json()
    assert body["total"] >= 1
    assert len(body["complaints"]) == body["count"]


def test_history_paging_parameters_are_validated(client):
    assert client.get("/complaints?limit=0").status_code == 422
    assert client.get("/complaints?limit=500").status_code == 422
    assert client.get("/complaints?offset=-1").status_code == 422
