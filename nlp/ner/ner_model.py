"""
Named Entity Recognition (NER) module.

Loads the spaCy model once and provides a reusable function to extract
named entities from consumer complaint narratives.

INPUT CONTRACT
--------------
This function expects text produced by `nlp.ner.text_prep.get_clean_text_cased`
(case preserved, HTML/redactions/PII stripped) — NOT the raw narrative
(still has PII), and NOT `clean_text` from
nlp.preprocessing.pipeline.TextPreprocessingPipeline (that one is
lowercased and sharply reduces entity detection — verified: 1 entity
detected on lowercase `clean_text` vs. 4 on case-preserved text for the
same sentence).

ENTITY SCOPE
------------
Only ORG and PRODUCT are returned. DATE, MONEY, CARDINAL, and PERSON are
intentionally excluded:
- DATE / MONEY are redundant — preprocessing already extracts these into
  separate fields from the raw text, with more targeted regex than
  spaCy's generic NER.
- PERSON is excluded because preprocessing's PII scrubbing is a
  deliberate privacy decision; surfacing person names via a side channel
  would undermine that.

KNOWN LIMITATION — ALL-CAPS FALSE POSITIVES
--------------------------------------------
spaCy's NER treats ALL-CAPS words as acronym-like and sometimes tags them
ORG even when they're just emphasis (e.g. "URGENT" gets mis-tagged as
ORG). Observed directly in testing, not theoretical. Do not assume every
returned ORG is a real company name without a downstream sanity check.
Tracked as an open item in docs/ner.md.
"""

from typing import Dict, List

import spacy

# Load the model once when this module is imported.
nlp = spacy.load("en_core_web_md")

RELEVANT_LABELS = {"ORG", "PRODUCT"}


def extract_entities(clean_text_cased: str) -> List[Dict[str, str]]:
    """
    Extract named entities from a complaint narrative.

    Parameters
    ----------
    clean_text_cased : str
        Output of nlp.ner.text_prep.get_clean_text_cased(). See module
        docstring — do not pass raw text or pipeline's `clean_text` here.

    Returns
    -------
    List[Dict[str, str]]
        Extracted entities, filtered to RELEVANT_LABELS. May include
        all-caps false positives — see module docstring.
    """

    if not isinstance(clean_text_cased, str) or not clean_text_cased.strip():
        return []

    doc = nlp(clean_text_cased)

    entities = []

    for ent in doc.ents:
        if ent.label_ not in RELEVANT_LABELS:
            continue

        entities.append(
            {
                "text": ent.text,
                "label": ent.label_,
                "start": ent.start_char,
                "end": ent.end_char,
            }
        )

    return entities