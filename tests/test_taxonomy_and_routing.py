"""
Tests for the label taxonomy (departments + heuristic urgency) and the
routing decision function.
"""

import json

import pytest

from server.nlp.labels import taxonomy
from server.nlp.routing_logic.router import route_complaint


# --------------------------------------------------------------- department map

def test_there_are_eight_departments():
    assert len(taxonomy.DEPARTMENTS) == 8
    assert len(set(taxonomy.DEPARTMENTS)) == 8, "department names must be unique"


def test_every_raw_cfpb_product_maps_to_a_real_department():
    for product, department in taxonomy.PRODUCT_TO_DEPARTMENT.items():
        assert department in taxonomy.DEPARTMENTS, f"{product!r} maps to unknown department {department!r}"


def test_index_maps_are_consistent():
    for name, idx in taxonomy.department_to_index.items():
        assert taxonomy.index_to_department[idx] == name


def test_schema_drift_duplicates_collapse_to_one_department():
    """CFPB used different Product wording in different years — same department."""
    assert (
        taxonomy.PRODUCT_TO_DEPARTMENT["Credit card"]
        == taxonomy.PRODUCT_TO_DEPARTMENT["Credit card or prepaid card"]
        == taxonomy.PRODUCT_TO_DEPARTMENT["Prepaid card"]
        == "Card Services"
    )


def test_unmapped_product_raises_instead_of_silently_defaulting():
    with pytest.raises(KeyError):
        taxonomy.map_product_to_department("Crypto rocket fund")


# ------------------------------------------------------------- urgency heuristic

def test_fraud_issue_text_is_high_urgency():
    assert taxonomy.compute_urgency_label("Fraud or scam", "", False, 0) == "High"


def test_identity_theft_is_high_urgency():
    assert taxonomy.compute_urgency_label("Identity theft / Fraud / Embezzlement", "", False, 0) == "High"


def test_multiple_keyword_hits_are_high_urgency():
    assert taxonomy.compute_urgency_label("Managing an account", "", True, 3) == "High"


def test_single_keyword_hit_is_medium_urgency():
    assert taxonomy.compute_urgency_label("Managing an account", "", True, 1) == "Medium"


def test_no_signals_is_low_urgency():
    assert taxonomy.compute_urgency_label("Managing an account", "Deposits", False, 0) == "Low"


def test_urgency_handles_missing_issue_fields():
    assert taxonomy.compute_urgency_label(None, None, False, 0) == "Low"


# ------------------------------------------------------- human urgency labels

@pytest.mark.parametrize("raw, expected", [
    ("High", "High"), ("high", "High"), ("HIGH", "High"), ("H", "High"), ("h", "High"), (" High ", "High"),
    ("Medium", "Medium"), ("medium", "Medium"), ("MEDIUM", "Medium"), ("M", "Medium"), ("Med", "Medium"),
    ("Medium ", "Medium"),
    ("Low", "Low"), ("low", "Low"), ("LOW", "Low"), ("L", "Low"),
])
def test_human_urgency_spellings_normalise_to_one_level(raw, expected):
    assert taxonomy.normalize_urgency_label(raw) == expected


@pytest.mark.parametrize("blank", ["", "   ", None, float("nan")])
def test_blank_human_urgency_means_not_labelled(blank):
    assert taxonomy.normalize_urgency_label(blank) is None


@pytest.mark.parametrize("typo", ["Hihg", "urgent", "2", "Low/Medium"])
def test_unrecognised_human_urgency_raises_instead_of_being_dropped(typo):
    with pytest.raises(ValueError):
        taxonomy.normalize_urgency_label(typo)


def test_label_file_loader_normalises_and_ignores_note_columns(tmp_path):
    from server.nlp.evaluation.urgency_labelling import load_human_labels

    path = tmp_path / "labels.csv"
    path.write_text(
        "Complaint ID,complaint_text,human_urgency,notes\n"
        "1,a,HIGH,some note\n2,b,h,\n3,c,medium ,\n4,d,L,\n5,e,,\n",
        encoding="utf-8",
    )
    labels = load_human_labels(str(path))
    assert list(labels.columns) == ["Complaint ID", "complaint_text", "human_urgency"]
    assert labels["human_urgency"].tolist() == ["High", "High", "Medium", "Low", None]


def test_label_file_loader_reports_the_bad_row(tmp_path):
    from server.nlp.evaluation.urgency_labelling import load_human_labels

    path = tmp_path / "labels.csv"
    path.write_text("Complaint ID,complaint_text,human_urgency\n1,a,High\n2,b,Hihg\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="row 3: 'Hihg'"):
        load_human_labels(str(path))


# ------------------------------------------------------------------- routing

def _even_department_probs():
    return [1 / 8] * 8


def test_routing_picks_the_highest_probability_department():
    probs = _even_department_probs()
    probs[3] = 0.9
    result = route_complaint(probs, urgency_probs=[0.6, 0.3, 0.1])
    assert result["department"] == taxonomy.DEPARTMENTS[3]
    assert result["department_confidence"] == 0.9


def test_routing_uses_model_urgency_when_available():
    result = route_complaint(_even_department_probs(), urgency_probs=[0.1, 0.2, 0.7])
    assert result["urgency"] == "High"
    assert result["urgency_confidence"] == 0.7
    assert result["source"] == "model"


def test_routing_falls_back_to_heuristic_when_model_has_no_urgency_head():
    result = route_complaint(_even_department_probs(), urgency_probs=None, fallback_urgency="Medium")
    assert result["urgency"] == "Medium"
    assert result["urgency_confidence"] is None
    assert result["source"] == "heuristic_fallback"


def test_routing_requires_a_fallback_when_there_is_no_urgency_head():
    with pytest.raises(ValueError):
        route_complaint(_even_department_probs(), urgency_probs=None, fallback_urgency=None)


def test_routing_rejects_wrong_sized_probability_vectors():
    with pytest.raises(ValueError):
        route_complaint([0.5, 0.5])


def test_routing_output_is_json_serializable():
    result = route_complaint(_even_department_probs(), urgency_probs=[0.2, 0.3, 0.5])
    json.dumps(result)  # must not raise


def test_routing_returns_a_probability_for_every_department():
    result = route_complaint(_even_department_probs(), urgency_probs=[0.2, 0.3, 0.5])
    assert set(result["department_probabilities"]) == set(taxonomy.DEPARTMENTS)
