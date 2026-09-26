"""
Semantic Analysis module.

Minimal scope: produces spaCy doc.vector embeddings only. No custom
embedding pipeline, no sentiment analysis — the downstream BiLSTM/BiGRU
model learns its own contextual features from clean_text directly. This
module exists purely to hand off a supplementary dense vector per
complaint, reusing spaCy's en_core_web_md model already loaded for NER.

INPUT CONTRACT
--------------
Expects text from server.nlp.ner.text_prep.get_clean_text_cased() — same
case-preserved, HTML/PII-stripped text NER uses. Reusing this keeps a
single text-prep path instead of introducing a second one.
"""

from typing import List

import spacy

from server.nlp.ner.text_prep import get_clean_text_cased

# Reuse the same model already used for NER (en_core_web_md includes
# word vectors). Loaded once at import time.
nlp = spacy.load("en_core_web_md")


def get_embedding(raw_text: str) -> List[float]:
    """
    Produce a single dense embedding vector for a complaint narrative.

    Parameters
    ----------
    raw_text : str
        Raw complaint narrative (NOT pre-cleaned — this function handles
        case-preserving prep internally via get_clean_text_cased()).

    Returns
    -------
    List[float]
        spaCy's doc.vector as a plain Python list (300-dim for
        en_core_web_md). Returns a zero vector if input is empty/invalid.
    """

    clean_text_cased = get_clean_text_cased(raw_text)

    if not clean_text_cased.strip():
        return [0.0] * nlp.vocab.vectors_length

    doc = nlp(clean_text_cased)

    return doc.vector.tolist()