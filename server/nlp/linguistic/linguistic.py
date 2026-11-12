"""
Linguistic feature extraction for the live single-complaint pipeline.

This module used to hold placeholders — `perform_pos_tagging` tagged every
token "NOUN" regardless of input, and `extract_linguistic_features` only
counted words and sentences. Both now delegate to the real, tested NLTK
implementation in `nlp/pos_tagging/pos_tagger.py` so that the live pipeline
(`nlp/pipeline.py` -> the UI) produces the same POS output the POS Tagging
phase was built and documented to produce. See docs/pos_tagging.md.

INPUT CONTRACT
--------------
Pass `clean_text` (post-cleaning, PRE-stopword-removal, PRE-lemmatization),
not `processed_text`. POS tagging needs the original grammatical structure —
stopwords, negations and verb endings — to tag accurately. This is a
project-wide decision recorded in docs/shared_decisions.md.
"""

from typing import Any, Dict, List, Tuple

from server.nlp.pos_tagging.pos_tagger import pos_features, tag_pos


def perform_pos_tagging(text: str) -> List[Tuple[str, str]]:
    """
    Return (token, POS tag) pairs using the project's real NLTK tagger.

    Accepts a string. If a list of tokens is passed (the old placeholder's
    signature), it is joined back into text first — POS tagging is
    context-sensitive, so it must see a sentence, not isolated tokens.
    """
    if isinstance(text, list):
        text = " ".join(text)

    return tag_pos(text)


def extract_linguistic_features(text: str) -> Dict[str, Any]:
    """
    Basic surface statistics plus the POS ratios that act as urgency signals
    (adjective/adverb/noun ratios and verb count — see docs/pos_tagging.md).
    """
    if isinstance(text, list):
        text = " ".join(text)

    features: Dict[str, Any] = {
        "word_count": len(text.split()) if text else 0,
        "sentence_count": (text.count(".") + text.count("!") + text.count("?")) if text else 0,
    }
    features.update(pos_features(text))
    return features
