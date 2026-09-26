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

ALL-CAPS FALSE POSITIVES — MITIGATED (2026-09-25)
-------------------------------------------------
spaCy's NER treats ALL-CAPS words as acronym-like and sometimes tags them
ORG even when they're just emphasis (e.g. "URGENT", "OMBUDSMAN"). CFPB
complaints use caps emphasis constantly, so this produced a non-trivial
false-positive rate.

`_is_emphasis_false_positive()` now filters these out: an ALL-CAPS entity
whose words are all ordinary English dictionary words (checked against
WordNet) is treated as emphasis, not a company. Real company names
(EQUIFAX, TRANSUNION, CFPB, NAVIENT) are not dictionary words, so they
survive. Company names that *are* also dictionary words (CHASE, ALLY,
DISCOVER, WELLS FARGO) are protected by KNOWN_ORG_TOKENS.

The filter only applies to ALL-CAPS text — normally-cased entities like
"Wells Fargo" are never touched.
"""

from typing import Dict, List

import spacy
from nltk.corpus import wordnet

# Load the model once when this module is imported.
nlp = spacy.load("en_core_web_md")

RELEVANT_LABELS = {"ORG", "PRODUCT"}

# Real financial-institution names that are ALSO ordinary dictionary words.
# Without this, the dictionary-word rule below would wrongly drop them when
# a complaint shouts them in caps ("CHASE CLOSED MY ACCOUNT").
KNOWN_ORG_TOKENS = {
    # Bank / lender names that double as dictionary words
    "chase", "ally", "discover", "target", "wells", "fargo", "citi", "capital",
    "one", "amex", "express", "american", "synchrony", "mint", "green", "dot",
    "first", "national", "union", "regions", "citizens", "key", "fifth", "third",
    "santander", "sun", "trust", "truist", "gate", "city", "republic", "liberty",
    "freedom", "advance", "check", "cash", "money", "credit", "bank", "card",
    # Agency/regulator acronyms that WordNet also lists as ordinary entries
    "irs", "fbi", "ftc", "sba", "hud", "va", "usda", "ssa", "dmv", "fdic", "ncua",
}


# The dictionary rule below is only applied to words at least this long.
#
# WordNet turns out to contain an entry for almost every short string - "fl",
# "tx", "cc", "na", "bb", "t", "sls", "acs", "usps" all return synsets - so for
# short tokens "is this an ordinary dictionary word?" is very nearly always yes,
# and the rule degenerated into "drop every ALL-CAPS acronym not on the
# whitelist". Measured against the real dataset, that was silently discarding
# real institutions written in caps: BOA (Bank of America), SLS, ACS, FHA, USPS,
# SEC, BB & T, HARP, VISA, DOE, EOS.
#
# Emphasis words are pronounceable English words and are almost always 5+
# letters (URGENT, FRAUD, PLEASE, VALIDATION, OMBUDSMAN, ALLEGED). Financial
# acronyms are almost always 4 or fewer. Longer names that ARE dictionary words
# (CHASE, DISCOVER, TARGET) are what KNOWN_ORG_TOKENS already exists for.
#
# The trade-off is deliberate: short non-organisations (FL, TX, APR, NSF, CC)
# are now kept as noise, which this doc already accepts for regulator mentions,
# in exchange for no longer throwing away real company names.
MIN_DICTIONARY_WORD_LENGTH = 5


# A multi-word ALL-CAPS entity ending in one of these is treated as a real
# organisation name, not shouted emphasis, regardless of the dictionary-word
# check below. Found necessary by testing real debt-collector names that are
# built entirely from ordinary English words: "PORTFOLIO RECOVERY ASSOCIATES",
# "CAVALRY PORTFOLIO SERVICES" and "CONVERGENT OUTSOURCING" were all being
# dropped, because "every word is an ordinary dictionary word" is also true of
# many real company names, not just of emphasis phrases.
#
# The distinguishing signal used here: a shouted phrase ends in an imperative
# or adverb ("PLEASE HELP ME", "READ THIS CAREFULLY", "IMMEDIATE ACTION
# REQUIRED") while a company name ends in a corporate/organisational noun.
# Verified directly against both real multi-word debt-collector names (now
# correctly kept) and a set of genuine emphasis phrases (still all correctly
# dropped, unaffected by this list since none of them end in these words).
ORG_SUFFIX_WORDS = {
    "associates", "recovery", "funding", "services", "solutions", "systems",
    "system", "partners", "group", "holdings", "capital", "financial",
    "collections", "agency", "bureau", "adjusters", "enterprises",
    "corporation", "company", "outsourcing", "management", "acquisitions",
}


def _is_emphasis_false_positive(text: str) -> bool:
    """
    True if an ALL-CAPS entity looks like shouted emphasis rather than a
    company name.

    Rule: every alphabetic word of at least MIN_DICTIONARY_WORD_LENGTH letters
    is an ordinary English dictionary word (has a WordNet entry), none is a
    known org token, the entity does not end in a known organisational suffix
    word, and there is at least one such word to judge on.
    "URGENT" / "PLEASE HELP" / "VALIDATION" -> True (dropped).
    "EQUIFAX" / "CFPB" / "CHASE" / "BOA" / "SLS" -> False (kept).
    "PORTFOLIO RECOVERY ASSOCIATES" -> False (kept - ends in "ASSOCIATES").
    """
    if not text.isupper():
        return False

    words = [w for w in text.replace("-", " ").split() if w.isalpha()]
    if not words:
        return False

    if words[-1].lower() in ORG_SUFFIX_WORDS:
        return False

    judged = 0
    for word in words:
        lower = word.lower()
        if lower in KNOWN_ORG_TOKENS:
            return False
        if len(word) < MIN_DICTIONARY_WORD_LENGTH:
            continue          # too short for WordNet membership to mean anything
        judged += 1
        if not wordnet.synsets(lower):
            return False      # an unlisted long word - most likely a real name

    # No word was long enough to judge, so there is no evidence of emphasis.
    return judged > 0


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
        Extracted entities, filtered to RELEVANT_LABELS, with ALL-CAPS
        emphasis false positives removed — see module docstring.
    """

    if not isinstance(clean_text_cased, str) or not clean_text_cased.strip():
        return []

    doc = nlp(clean_text_cased)

    entities = []

    for ent in doc.ents:
        if ent.label_ not in RELEVANT_LABELS:
            continue

        if _is_emphasis_false_positive(ent.text):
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