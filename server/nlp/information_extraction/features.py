"""
Information Extraction — feature flattening.

Converts NER entities and structured extraction into flat feature
columns, plus simple rule-based urgency signals from keyword matching.

Scope is intentionally minimal: this phase does NOT re-extract money
or dates (preprocessing.py already owns that) and does NOT do sentiment
analysis or anything beyond keyword counting. The downstream BiLSTM/BiGRU
model learns its own contextual features from clean_text directly — this
phase only adds lightweight supplementary signals.
"""

from typing import Dict, Any, List

from server.nlp.information_extraction.extraction import (
    extract_entities,
    extract_structured_info,
)

URGENCY_KEYWORDS = [
    "fraud",
    "unauthorized",
    "immediately",
    "identity theft",
    "stolen",
    "emergency",
    "urgent",
    "lawsuit",
    "lawyer",
    "scam",
]


def extract_entity_features(raw_text: str) -> Dict[str, Any]:
    """
    Flatten NER entities into simple feature columns.

    Parameters
    ----------
    raw_text : str
        Raw complaint narrative (NOT lowercased clean_text — entity
        extraction internally handles case-preserving prep).

    Returns
    -------
    Dict[str, Any]
        has_org_mention, org_count, mentioned_orgs (list of strings)
    """
    entities = extract_entities(raw_text)
    orgs = [e["text"] for e in entities if e["label"] == "ORG"]

    return {
        "has_org_mention": len(orgs) > 0,
        "org_count": len(orgs),
        "mentioned_orgs": orgs,
    }


def extract_order_id_features(raw_text: str) -> Dict[str, Any]:
    """
    Flatten order ID extraction into simple feature columns.
    """
    structured = extract_structured_info(raw_text)
    order_ids = structured.get("order_ids", [])

    return {
        "has_order_id": len(order_ids) > 0,
        "order_id_count": len(order_ids),
    }


def extract_urgency_features(clean_text: str) -> Dict[str, Any]:
    """
    Simple rule-based urgency signal via keyword matching.

    Parameters
    ----------
    clean_text : str
        Lowercased, cleaned text (output of TextPreprocessingPipeline's
        clean_text or processed_text). Keyword matching assumes
        lowercase input.

    Returns
    -------
    Dict[str, Any]
        has_urgency_keyword, urgency_keyword_count, matched_keywords
    """
    if not clean_text:
        return {
            "has_urgency_keyword": False,
            "urgency_keyword_count": 0,
            "matched_keywords": [],
        }

    text_lower = clean_text.lower()
    matched = [kw for kw in URGENCY_KEYWORDS if kw in text_lower]

    return {
        "has_urgency_keyword": len(matched) > 0,
        "urgency_keyword_count": len(matched),
        "matched_keywords": matched,
    }


def build_feature_row(raw_text: str, clean_text: str) -> Dict[str, Any]:
    """
    Combine all IE features into a single flat dict — one row per
    complaint, ready to become feature columns in the handoff dataset.
    """
    row: Dict[str, Any] = {}
    row.update(extract_entity_features(raw_text))
    row.update(extract_order_id_features(raw_text))
    row.update(extract_urgency_features(clean_text))
    return row