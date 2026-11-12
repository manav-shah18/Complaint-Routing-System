"""
Input-quality gate: decides whether a routing decision is trustworthy enough
to send straight to a department, or should go to human review instead.

Why this exists
---------------
A softmax always sums to 1, so the model returns *some* department with
*some* confidence no matter what you feed it. Typing
"afhsvbuccnaoicnqd i need money" produced "Money Transfers & Digital
Services" at 89.7% confidence — the model had latched onto "money" and had
no way to express "this isn't a complaint I can classify".

Rather than pretend, we measure three things and route low-quality inputs to
`needs_review`. Every threshold below was chosen from the real test split
(19,995 held-out complaints), not guessed, so the gate almost never fires on
genuine complaints:

  MIN_USABLE_TOKENS = 4    only 0.20% of real complaints are shorter
  MAX_OOV_RATIO     = 0.25 only 0.04% of real complaints are above this
  MIN_CONFIDENCE    = 0.50 the model is right less often than not below
                           this point

Confidence is temperature-scaled (nlp/evaluation/calibrate.py), which makes
0.50 a principled cut-off rather than an empirical one: a calibrated 0.50
genuinely means "about as likely wrong as right". Measured on the test split
with calibration applied, this threshold holds back 6.7% of complaints, and
those are only 41% accurate while the 93.3% that pass are 88% accurate.

Before calibration the same threshold caught 4.1%; softening overconfident
scores moved a few more borderline complaints below the line, which is the
intended effect, not a regression.
"""

import json
import os
from typing import Any, Dict, List, Optional, Sequence

MIN_USABLE_TOKENS = 4
MAX_OOV_RATIO = 0.25

# Fallback only. The confidence cut-off actually used is measured per model by
# nlp/evaluation/calibrate.py and read from calibration.json below, because a
# frozen constant silently changes meaning whenever the served model changes.
DEFAULT_MIN_CONFIDENCE = 0.50

CALIBRATION_PATH = os.path.join("server", "nlp", "saved_models", "calibration.json")

STATUS_QUEUED = "queued"
STATUS_NEEDS_REVIEW = "needs_review"

def load_gate_settings(path: str = None) -> Dict[str, Any]:
    """
    The measured confidence threshold for the model currently in production.

    Resolved at call time, never bound at import time - the same mistake that
    made the database tests write to the real database (see database/db.py).
    Falls back to the documented default when calibration has not been run, so
    a fresh clone still works.

    Deliberately uncached. An earlier version cached this by (path, mtime) to
    avoid re-reading the file on every prediction, but that traded a real
    correctness risk for a saving that does not exist: reading and parsing
    this ~400-byte file takes ~0.25ms, versus tens-to-hundreds of milliseconds
    for the model forward pass a prediction also does. Worse, filesystem
    mtimes are not fine-grained enough to be a reliable cache key - two
    ordinary writes a few hundred microseconds apart landed on the exact same
    mtime in testing, which would have made a fast recalibration silently
    invisible with no error anywhere. Always reading fresh costs nothing that
    matters and removes that whole class of bug.
    """
    path = path or CALIBRATION_PATH
    try:
        with open(path, encoding="utf-8") as f:
            gate = (json.load(f) or {}).get("gate") or {}
    except (OSError, json.JSONDecodeError):
        return {"min_confidence": DEFAULT_MIN_CONFIDENCE, "derived": False}

    settings = {
        "min_confidence": float(gate.get("min_confidence", DEFAULT_MIN_CONFIDENCE)),
        "derived": bool(gate.get("derived", False)),
        "accuracy_below": gate.get("accuracy_below"),
        "flag_rate": gate.get("flag_rate"),
    }
    return settings


def assess_input_quality(
    tokens: Sequence[str],
    vocab: Dict[str, int],
    confidence: float,
    removed_gibberish: Sequence[str] = (),
    min_confidence: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Decide the routing status for one prediction.

    tokens: the processed_text tokens the model actually saw (already
            gibberish-stripped by nlp/prediction/sanitize.py).
    removed_gibberish: words stripped before the model ran, reported so a
            reviewer can see what was discarded.
    vocab: the trained vocabulary (None/empty skips the OOV check — the FFNN
           baseline has no token vocabulary).
    confidence: the model's top department probability.

    Returns routing_status, human-readable review_reasons, and the raw
    quality signals (so the UI and stored record can show the evidence).
    """
    gate = load_gate_settings()
    if min_confidence is None:
        min_confidence = gate["min_confidence"]

    token_count = len(tokens)

    if vocab:
        oov_tokens = [t for t in tokens if t not in vocab]
        oov_ratio = len(oov_tokens) / token_count if token_count else 1.0
    else:
        oov_tokens, oov_ratio = [], 0.0

    reasons: List[str] = []

    if removed_gibberish:
        preview = ", ".join(removed_gibberish[:5])
        reasons.append(
            f"{len(removed_gibberish)} unreadable word"
            f"{'' if len(removed_gibberish) == 1 else 's'} removed before classifying "
            f"({preview}) - this may not be a real complaint."
        )

    if token_count < MIN_USABLE_TOKENS:
        reasons.append(
            f"Too short to classify reliably: only {token_count} usable word"
            f"{'' if token_count == 1 else 's'} after cleaning "
            f"(need at least {MIN_USABLE_TOKENS})."
        )

    if oov_ratio >= MAX_OOV_RATIO:
        preview = ", ".join(oov_tokens[:5])
        reasons.append(
            f"{oov_ratio:.0%} of the words were not recognised "
            f"(e.g. {preview}) - this may not be a real complaint."
        )

    if confidence < min_confidence:
        accuracy_below = gate.get("accuracy_below")
        measured = (f" it is right about {accuracy_below:.0%} of the time."
                    if accuracy_below is not None
                    else " it is right less often than not.")
        reasons.append(
            f"Model confidence is only {confidence:.0%}; below {min_confidence:.0%}"
            + measured
        )

    return {
        "routing_status": STATUS_NEEDS_REVIEW if reasons else STATUS_QUEUED,
        "review_reasons": reasons,
        "quality": {
            "token_count": token_count,
            "oov_ratio": round(oov_ratio, 4),
            "unrecognized_words": oov_tokens[:10],
            "removed_gibberish": list(removed_gibberish),
            "confidence": round(confidence, 4),
            "thresholds": {
                "min_usable_tokens": MIN_USABLE_TOKENS,
                "max_oov_ratio": MAX_OOV_RATIO,
                "min_confidence": round(min_confidence, 4),
                "min_confidence_measured": gate["derived"],
            },
        },
    }
