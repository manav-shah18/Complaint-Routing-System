import re
from typing import List, Dict, Any

from server.nlp.ner.text_prep import get_clean_text_cased
from server.nlp.ner.ner_model import extract_entities as _extract_entities_impl


def extract_entities(text: str) -> List[Dict[str, Any]]:
    """
    Extract named entities (ORG, PRODUCT) from a raw complaint narrative.

    Internally converts raw text to case-preserved, PII-stripped text
    (required for accurate NER — see nlp.ner.text_prep and nlp.ner.ner_model
    docstrings) before running the tested NER model.
    """
    clean_text_cased = get_clean_text_cased(text)
    return _extract_entities_impl(clean_text_cased)


def extract_structured_info(text: str) -> Dict[str, Any]:
    """
    Regex extraction for order IDs.

    Money and date extraction were removed from here — preprocessing.py
    already extracts both from the raw text with more targeted regex,
    so this was redundant duplication.
    """
    info = {
        "order_ids": re.findall(r'\b(?:order|id)[\s\-:]*#?\d+\b', text, re.IGNORECASE)
    }
    return info