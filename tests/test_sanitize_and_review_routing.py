"""
Tests for gibberish stripping and the Human Review routing destination.

Both came from manual testing: "afhsvbuccnaoicnqd i need money" was routed
to a real department at 89.7% confidence. Gibberish is now removed before
the model sees it, and anything that still fails the quality gate is routed
to "Human Review" rather than a department.
"""

import pytest

from server.nlp.labels import taxonomy
from server.nlp.prediction.sanitize import capitalized_words, entity_words, strip_gibberish
from server.nlp.routing_logic.router import route_complaint

VOCAB = {w: i for i, w in enumerate(
    ["navient", "experian", "mortgage", "loan", "payment", "account", "money",
     "need", "i", "please", "help", "student", "escrow", "ocwen"]
)}


# ----------------------------------------------------------------- stripping

def test_gibberish_is_removed():
    kept, removed = strip_gibberish(
        ["afhsvbuccnaoicnqd", "i", "need", "money"],
        original_text="afhsvbuccnaoicnqd i need money",
        vocab=VOCAB,
    )
    assert kept == ["i", "need", "money"]
    assert removed == ["afhsvbuccnaoicnqd"]


def test_words_in_the_trained_vocabulary_survive():
    """Real company names learned from 160K complaints must not be stripped."""
    kept, removed = strip_gibberish(
        ["navient", "student", "loan"],
        original_text="Navient student loan",
        vocab=VOCAB,
    )
    assert removed == []


def test_capitalized_unknown_words_survive():
    """Protects names too new or rare for the vocabulary, e.g. 'Truist'."""
    kept, removed = strip_gibberish(
        ["truist", "closed", "account"],
        original_text="Truist closed my account",
        vocab=VOCAB,
    )
    assert "truist" in kept
    assert removed == []


def test_dictionary_words_survive_even_when_not_in_vocab():
    kept, removed = strip_gibberish(
        ["zebra", "account"], original_text="zebra account", vocab=VOCAB
    )
    assert "zebra" in kept


def test_named_entities_survive():
    kept, removed = strip_gibberish(
        ["ocwenbank", "loan"],
        original_text="ocwenbank loan",
        vocab=VOCAB,
        entities=[{"text": "ocwenbank", "label": "ORG"}],
    )
    assert "ocwenbank" in kept


def test_all_gibberish_is_kept_so_the_model_never_sees_an_empty_sequence():
    kept, removed = strip_gibberish(
        ["asdkjh", "qwe", "zxc"], original_text="asdkjh qwe zxc", vocab=VOCAB
    )
    assert kept == ["asdkjh", "qwe", "zxc"]
    assert removed == []


def test_no_vocabulary_means_no_stripping():
    """The FFNN baseline has no token vocabulary - it must not guess."""
    kept, removed = strip_gibberish(["anything", "zzz"], original_text="anything zzz", vocab=None)
    assert removed == []


def test_capitalized_words_helper_ignores_punctuation():
    assert capitalized_words("Wells, Fargo! called me") == {"wells", "fargo"}


def test_entity_words_helper_splits_multiword_entities():
    assert entity_words([{"text": "Wells Fargo"}]) == {"wells", "fargo"}


# ------------------------------------------------------------ review routing

def _probs(top_index=3, top=0.65):
    probs = [(1 - top) / 7] * 8
    probs[top_index] = top
    return probs


def test_human_review_is_not_a_model_class():
    """Adding it to DEPARTMENTS would change the model's output size."""
    assert taxonomy.HUMAN_REVIEW_DEPARTMENT not in taxonomy.DEPARTMENTS
    assert len(taxonomy.DEPARTMENTS) == 8


def test_failed_quality_gate_routes_to_human_review():
    result = route_complaint(_probs(), urgency_probs=[0.2, 0.3, 0.5], needs_review=True)
    assert result["department"] == taxonomy.HUMAN_REVIEW_DEPARTMENT
    assert result["department_confidence"] is None


def test_the_models_guess_is_kept_as_a_suggestion():
    result = route_complaint(_probs(top_index=3, top=0.65), urgency_probs=[0.2, 0.3, 0.5], needs_review=True)
    assert result["suggested_department"] == taxonomy.DEPARTMENTS[3]
    assert result["suggested_department_confidence"] == pytest.approx(0.65)


def test_probabilities_are_still_returned_for_review():
    result = route_complaint(_probs(), urgency_probs=[0.2, 0.3, 0.5], needs_review=True)
    assert set(result["department_probabilities"]) == set(taxonomy.DEPARTMENTS)


def test_urgency_still_resolved_for_reviewed_complaints():
    result = route_complaint(_probs(), urgency_probs=[0.1, 0.2, 0.7], needs_review=True)
    assert result["urgency"] == "High"
    assert result["source"] == "model"


def test_normal_routing_has_no_suggestion():
    result = route_complaint(_probs(), urgency_probs=[0.2, 0.3, 0.5], needs_review=False)
    assert result["department"] in taxonomy.DEPARTMENTS
    assert result["suggested_department"] is None
    assert result["department_confidence"] is not None
