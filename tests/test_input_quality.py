"""
Tests for the input-quality gate — the thing that stops the model returning a
confident department for junk input.

Regression origin: "afhsvbuccnaoicnqd i need money" was routed to
"Money Transfers & Digital Services" at 89.7% confidence, and
"customer harrasment" (2 words) to a department at 37.8%.
"""

import json
import os
import pathlib
import time

import pytest

from server.nlp.prediction import quality

from server.nlp.prediction.quality import (
    DEFAULT_MIN_CONFIDENCE,
    MAX_OOV_RATIO,
    MIN_USABLE_TOKENS,
    STATUS_NEEDS_REVIEW,
    STATUS_QUEUED,
    assess_input_quality,
)

# A stand-in vocabulary of ordinary complaint words.
VOCAB = {
    w: i
    for i, w in enumerate(
        ["wells", "fargo", "debt", "already", "paid", "refuse", "verify",
         "calling", "keep", "customer", "harrasment", "money", "need", "i",
         "credit", "card", "charged", "fee", "mortgage", "escrow"]
    )
}

GOOD_TOKENS = ["wells", "fargo", "keep", "calling", "debt", "already", "paid", "refuse"]


def test_a_normal_confident_complaint_is_queued():
    result = assess_input_quality(GOOD_TOKENS, VOCAB, confidence=0.93)
    assert result["routing_status"] == STATUS_QUEUED
    assert result["review_reasons"] == []


def test_gibberish_word_is_held_for_review():
    """The 'afhsvbuccnaoicnqd i need money' regression."""
    result = assess_input_quality(["afhsvbuccnaoicnqd", "i", "need", "money"], VOCAB,
                                  confidence=0.897, min_confidence=0.50)
    assert result["routing_status"] == STATUS_NEEDS_REVIEW
    assert any("not recognised" in r for r in result["review_reasons"])
    # High model confidence must NOT rescue unrecognisable input
    assert result["quality"]["oov_ratio"] >= MAX_OOV_RATIO


def test_two_word_complaint_is_held_for_review():
    """The 'customer harrasment' regression."""
    result = assess_input_quality(["customer", "harrasment"], VOCAB, confidence=0.378)
    assert result["routing_status"] == STATUS_NEEDS_REVIEW
    assert any("Too short" in r for r in result["review_reasons"])


def test_all_gibberish_is_held_for_review():
    result = assess_input_quality(["asdkjh", "qwe", "zxc"], VOCAB, confidence=0.6)
    assert result["routing_status"] == STATUS_NEEDS_REVIEW
    assert result["quality"]["oov_ratio"] == 1.0


def test_low_confidence_alone_triggers_review():
    result = assess_input_quality(GOOD_TOKENS, VOCAB, confidence=0.31, min_confidence=0.50)
    assert result["routing_status"] == STATUS_NEEDS_REVIEW
    assert any("confidence" in r for r in result["review_reasons"])


def test_confidence_just_above_threshold_is_queued():
    result = assess_input_quality(GOOD_TOKENS, VOCAB, confidence=0.51, min_confidence=0.50)
    assert result["routing_status"] == STATUS_QUEUED


def test_exactly_minimum_tokens_is_accepted():
    result = assess_input_quality(GOOD_TOKENS[:MIN_USABLE_TOKENS], VOCAB, confidence=0.9,
                                  min_confidence=0.50)
    assert result["routing_status"] == STATUS_QUEUED


def test_empty_input_is_held_for_review():
    result = assess_input_quality([], VOCAB, confidence=0.9, min_confidence=0.50)
    assert result["routing_status"] == STATUS_NEEDS_REVIEW


def test_multiple_problems_are_all_reported():
    result = assess_input_quality(["zzzqqq"], VOCAB, confidence=0.2, min_confidence=0.50)
    assert len(result["review_reasons"]) == 3  # too short + OOV + low confidence


def test_models_without_a_vocabulary_skip_the_oov_check():
    """The FFNN baseline has no token vocabulary — it must not be penalised."""
    result = assess_input_quality(["anything", "at", "all", "here"], vocab=None, confidence=0.9,
                                  min_confidence=0.50)
    assert result["routing_status"] == STATUS_QUEUED
    assert result["quality"]["oov_ratio"] == 0.0


def test_quality_signals_are_reported_for_the_ui():
    result = assess_input_quality(["afhsvbuccnaoicnqd", "i", "need", "money"], VOCAB,
                                  confidence=0.897, min_confidence=0.50)
    quality = result["quality"]
    assert quality["token_count"] == 4
    assert "afhsvbuccnaoicnqd" in quality["unrecognized_words"]
    assert quality["thresholds"]["min_confidence"] == 0.50


@pytest.mark.parametrize("confidence", [0.0, 0.5, 1.0])
def test_assessment_never_crashes_on_edge_confidences(confidence):
    assess_input_quality(GOOD_TOKENS, VOCAB, confidence=confidence, min_confidence=0.50)


# ------------------------------------------------- the measured threshold

def write_calibration(tmp_path, gate):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"run_name": "x", "temperature": 1.0, "gate": gate}),
                    encoding="utf-8")
    return str(path)


def test_threshold_is_read_from_the_calibration_file(tmp_path):
    """The gate must use the value calibration measured for the served model."""
    path = write_calibration(tmp_path, {"min_confidence": 0.42, "derived": True,
                                        "accuracy_below": 0.47, "flag_rate": 0.05})
    settings = quality.load_gate_settings(path)
    assert settings["min_confidence"] == 0.42
    assert settings["derived"] is True


def test_missing_calibration_falls_back_to_the_default(tmp_path):
    """A fresh clone has no calibration.json and must still work."""
    settings = quality.load_gate_settings(str(tmp_path / "nope.json"))
    assert settings["min_confidence"] == DEFAULT_MIN_CONFIDENCE
    assert settings["derived"] is False


def test_corrupt_calibration_falls_back_to_the_default(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text("{not json", encoding="utf-8")
    settings = quality.load_gate_settings(str(path))
    assert settings["min_confidence"] == DEFAULT_MIN_CONFIDENCE


def test_calibration_without_a_gate_block_falls_back(tmp_path):
    """Older calibration files predate the measured threshold."""
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"run_name": "x", "temperature": 1.1}), encoding="utf-8")
    assert quality.load_gate_settings(str(path))["min_confidence"] == DEFAULT_MIN_CONFIDENCE


def test_recalibration_is_picked_up_without_a_restart(tmp_path):
    """
    load_gate_settings() is deliberately uncached (see its docstring): an
    earlier mtime-keyed cache made this order-dependent in the full suite and,
    worse, could hide a real recalibration - two ordinary writes in this very
    test landed on an identical filesystem mtime often enough to make the old
    cache miss the change outright. Reading fresh removes the whole question.
    """
    path = write_calibration(tmp_path, {"min_confidence": 0.40, "derived": True})
    assert quality.load_gate_settings(path)["min_confidence"] == 0.40

    pathlib.Path(path).write_text(
        json.dumps({"gate": {"min_confidence": 0.60, "derived": True}}), encoding="utf-8")
    assert quality.load_gate_settings(path)["min_confidence"] == 0.60


def test_different_paths_are_never_confused_with_each_other(tmp_path):
    """
    Regression: a previous cache was keyed on mtime alone, so two different
    calibration files that happened to share a filesystem mtime would silently
    serve each other's settings. Force that collision directly.
    """
    path_a = write_calibration(tmp_path, {"min_confidence": 0.10, "derived": True})
    path_b = str(tmp_path / "other" / "calibration.json")
    os.makedirs(os.path.dirname(path_b), exist_ok=True)
    with open(path_b, "w", encoding="utf-8") as f:
        json.dump({"gate": {"min_confidence": 0.99, "derived": True}}, f)

    same_time = time.time()
    os.utime(path_a, (same_time, same_time))
    os.utime(path_b, (same_time, same_time))
    assert os.path.getmtime(path_a) == os.path.getmtime(path_b)  # the collision is real

    assert quality.load_gate_settings(path_a)["min_confidence"] == 0.10
    assert quality.load_gate_settings(path_b)["min_confidence"] == 0.99


def test_measured_threshold_is_reported_in_the_signals(tmp_path, monkeypatch):
    monkeypatch.setattr(quality, "CALIBRATION_PATH",
                        write_calibration(tmp_path, {"min_confidence": 0.63, "derived": True,
                                                     "accuracy_below": 0.48}))

    result = assess_input_quality(GOOD_TOKENS, VOCAB, confidence=0.55)
    assert result["routing_status"] == STATUS_NEEDS_REVIEW
    assert result["quality"]["thresholds"]["min_confidence"] == 0.63
    assert result["quality"]["thresholds"]["min_confidence_measured"] is True
    assert "48%" in " ".join(result["review_reasons"])
