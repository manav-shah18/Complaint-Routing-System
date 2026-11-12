"""
Turns raw model output into a final routing decision.

Deliberately a pure function over plain floats/lists, not torch tensors —
`backend/` will need this later to build the "DL output" panel the UI
requires, and it shouldn't have to pull in torch just to read a routing
decision. Model code (nlp/model_architecture/, nlp/training/) is
responsible for converting logits to probabilities (softmax) and to plain
Python lists before calling this.
"""

from typing import Any, Dict, List, Optional

from server.nlp.labels import taxonomy


def route_complaint(
    department_probs: List[float],
    urgency_probs: Optional[List[float]] = None,
    fallback_urgency: Optional[str] = None,
    needs_review: bool = False,
) -> Dict[str, Any]:
    """
    Parameters
    ----------
    department_probs : list of 8 floats (softmax over taxonomy.DEPARTMENTS), summing to ~1.
    urgency_probs : list of 3 floats (softmax over taxonomy.URGENCY_LEVELS), or None if the
        model that produced department_probs has no urgency head (e.g. the FFNN baseline,
        or a department-only LSTM/GRU before the multi-task retrofit).
    needs_review : when True (the input-quality gate failed - see
        nlp/prediction/quality.py), the complaint is routed to
        taxonomy.HUMAN_REVIEW_DEPARTMENT instead of the model's pick. The
        model's pick is still returned as `suggested_department` so a human
        reviewer can see what it thought, and every probability is kept.
    fallback_urgency : one of taxonomy.URGENCY_LEVELS, used when urgency_probs is None.
        Callers should compute this via nlp.labels.taxonomy.compute_urgency_label() on the
        complaint's Issue/Sub-issue/urgency-keyword signals before calling this function,
        so routing always returns an urgency value regardless of which model ran.

    Returns
    -------
    A JSON-serializable dict — safe to hand straight to a future API response.
    """
    if len(department_probs) != len(taxonomy.DEPARTMENTS):
        raise ValueError(
            f"Expected {len(taxonomy.DEPARTMENTS)} department probabilities, got {len(department_probs)}"
        )

    dept_idx = max(range(len(department_probs)), key=lambda i: department_probs[i])
    department = taxonomy.index_to_department[dept_idx]
    department_confidence = department_probs[dept_idx]
    department_probabilities = {
        taxonomy.index_to_department[i]: p for i, p in enumerate(department_probs)
    }

    if urgency_probs is not None:
        if len(urgency_probs) != len(taxonomy.URGENCY_LEVELS):
            raise ValueError(
                f"Expected {len(taxonomy.URGENCY_LEVELS)} urgency probabilities, got {len(urgency_probs)}"
            )
        urgency_idx = max(range(len(urgency_probs)), key=lambda i: urgency_probs[i])
        urgency = taxonomy.index_to_urgency[urgency_idx]
        urgency_confidence = urgency_probs[urgency_idx]
        urgency_probabilities = {
            taxonomy.index_to_urgency[i]: p for i, p in enumerate(urgency_probs)
        }
        source = "model"
    else:
        if fallback_urgency is None:
            raise ValueError("urgency_probs is None and no fallback_urgency was provided.")
        urgency = fallback_urgency
        urgency_confidence = None
        urgency_probabilities = None
        source = "heuristic_fallback"

    # A complaint that failed the quality gate goes to a human instead of a
    # department. The model's guess is preserved, clearly marked as a
    # suggestion rather than a decision.
    if needs_review:
        return {
            "department": taxonomy.HUMAN_REVIEW_DEPARTMENT,
            "department_confidence": None,
            "suggested_department": department,
            "suggested_department_confidence": department_confidence,
            "department_probabilities": department_probabilities,
            "urgency": urgency,
            "urgency_confidence": urgency_confidence,
            "urgency_probabilities": urgency_probabilities,
            "source": source,
        }

    return {
        "department": department,
        "department_confidence": department_confidence,
        "suggested_department": None,
        "suggested_department_confidence": None,
        "department_probabilities": department_probabilities,
        "urgency": urgency,
        "urgency_confidence": urgency_confidence,
        "urgency_probabilities": urgency_probabilities,
        "source": source,
    }
