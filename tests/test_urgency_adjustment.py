"""
Tests for the human-label urgency adjustment: the offset file is applied only
to the run it was fitted for, it moves urgency and never department, and the
importance weights undo the stratified sample.
"""

import glob
import json
import os

import numpy as np
import pandas as pd
import pytest

from server.nlp.labels import taxonomy

MODEL_AVAILABLE = bool(glob.glob(os.path.join("server", "nlp", "saved_models", "*_best.pt")))
requires_model = pytest.mark.skipif(
    not MODEL_AVAILABLE,
    reason="No trained checkpoint in nlp/saved_models/ — run server.nlp.training.train first.",
)

SAMPLE = (
    "Someone opened a credit card in my name and charged $4,000. The bank froze my "
    "checking account and I cannot pay rent this week. Please help urgently."
)


def _write_adjustment(tmp_path, run_name, high=2.5):
    path = tmp_path / "urgency_adjustment.json"
    path.write_text(json.dumps({"run_name": run_name, "offsets": {"Low": 0.0, "Medium": 0.0, "High": high}}),
                    encoding="utf-8")
    return str(path)


# ------------------------------------------------------------ offset loading

def test_offsets_load_in_urgency_level_order(tmp_path):
    from server.nlp.prediction.service import load_urgency_offsets

    path = _write_adjustment(tmp_path, "run_a", high=2.5)
    offsets = load_urgency_offsets(path, "run_a")
    assert offsets == [0.0, 0.0, 2.5]
    assert taxonomy.URGENCY_LEVELS == ["Low", "Medium", "High"]


def test_offsets_for_a_different_run_are_ignored(tmp_path):
    from server.nlp.prediction.service import load_urgency_offsets

    path = _write_adjustment(tmp_path, "run_a")
    assert load_urgency_offsets(path, "run_b") is None


def test_missing_file_or_no_urgency_head_means_no_offsets(tmp_path):
    from server.nlp.prediction.service import load_urgency_offsets

    assert load_urgency_offsets(str(tmp_path / "absent.json"), "run_a") is None
    assert load_urgency_offsets(_write_adjustment(tmp_path, "run_a"), None) is None


def test_probability_offset_equals_logit_offset():
    import torch

    from server.nlp.prediction.service import apply_urgency_offsets

    logits = torch.tensor([1.2, -0.3, 0.4])
    offsets = [0.0, 0.0, 2.5]
    expected = torch.softmax(logits + torch.tensor(offsets), dim=0).tolist()
    got = apply_urgency_offsets(torch.softmax(logits, dim=0).tolist(), offsets)
    assert got == pytest.approx(expected)


def test_only_readable_text_counts_as_readable():
    from server.nlp.prediction.service import is_readable_text

    def quality(tokens, oov):
        return {"quality": {"token_count": tokens, "oov_ratio": oov,
                            "thresholds": {"min_usable_tokens": 4, "max_oov_ratio": 0.25}}}

    assert is_readable_text(quality(20, 0.0))
    assert not is_readable_text(quality(2, 0.0))   # too short
    assert not is_readable_text(quality(20, 0.6))  # mostly unrecognised


# ---------------------------------------------------- weighting / trade-off

def test_population_weights_restore_the_real_class_mix():
    from server.nlp.evaluation.urgency_adjustment import population_weights

    heuristic = np.array([0] * 10 + [1] * 10 + [2] * 10)  # equal thirds, like the sample
    real = pd.Series(["Low"] * 70 + ["Medium"] * 20 + ["High"] * 10)
    w = population_weights(heuristic, real)
    weighted_share = [w[heuristic == k].sum() / w.sum() for k in range(3)]
    assert np.allclose(weighted_share, [0.7, 0.2, 0.1])


def test_bigger_high_offset_never_flags_fewer_high():
    from server.nlp.evaluation.urgency_adjustment import tradeoff

    rng = np.random.default_rng(0)
    logits = rng.normal(size=(200, 3))
    human = rng.integers(0, 3, 200)
    weights = np.ones(200)
    flagged = [tradeoff(logits, human, weights, off)["flagged_high"] for off in (0.0, 1.0, 2.0, 3.0)]
    assert flagged == sorted(flagged)
    assert tradeoff(logits, human, weights, 0.0)["flagged_high"] == pytest.approx(np.mean(logits.argmax(1) == 2))


# ------------------------------------------------- live service (real model)

@requires_model
def test_offset_moves_urgency_but_never_department():
    from server.nlp.prediction.service import get_service

    service = get_service()
    if not service.multi_task:
        pytest.skip("Served model has no urgency head.")

    saved = service.urgency_offsets
    try:
        service.urgency_offsets = None
        plain = service.predict(SAMPLE)
        service.urgency_offsets = [0.0, 0.0, 50.0]  # large enough to force High
        shifted = service.predict(SAMPLE)
    finally:
        service.urgency_offsets = saved

    assert shifted["department_probabilities"] == plain["department_probabilities"]
    assert shifted["department"] == plain["department"]
    assert shifted["urgency"] == "High"
    assert shifted["urgency_probabilities"]["High"] > plain["urgency_probabilities"]["High"]


@requires_model
def test_offset_is_not_applied_to_gibberish():
    """Junk must not be pushed to High - the review queue sorts by urgency."""
    from server.nlp.prediction.service import get_service

    service = get_service()
    if not service.multi_task:
        pytest.skip("Served model has no urgency head.")

    saved = service.urgency_offsets
    try:
        service.urgency_offsets = None
        plain = service.predict("asdkjh qwe zzzz")
        service.urgency_offsets = [0.0, 0.0, 50.0]
        shifted = service.predict("asdkjh qwe zzzz")
    finally:
        service.urgency_offsets = saved

    assert shifted["routing_status"] == "needs_review"
    assert shifted["urgency_probabilities"] == plain["urgency_probabilities"]


@requires_model
def test_served_model_reports_its_urgency_offsets():
    from server.nlp.prediction.service import get_service

    info = get_service().model_info()
    assert "urgency_offsets" in info
    if info["urgency_offsets"] is not None:
        assert len(info["urgency_offsets"]) == len(taxonomy.URGENCY_LEVELS)
