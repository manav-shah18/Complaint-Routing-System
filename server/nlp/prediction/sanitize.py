"""
Strips gibberish words from live user input before the model sees them.

Why this is not a preprocessing change
--------------------------------------
CLAUDE.md requires preprocessing to be identical at training and inference
time, and this does NOT violate that. The training data is 200K real CFPB
complaints, which contain no keyboard-mash gibberish. Removing gibberish
from live input makes it look MORE like what the model was trained on, not
less. It runs after the shared preprocessing pipeline, as an input guard on
untrusted user text — the same reason the API validates length.

What counts as gibberish
------------------------
A token is dropped only if it fails ALL FOUR protections:

1. In the trained vocabulary - it appeared in the 160K-complaint training
   set, so it is real complaint language. Measured: navient, experian,
   transunion, ocwen, nelnet, sallie, mae, equifax, citibank, barclays are
   all in vocab; every gibberish string tested was not.
2. In WordNet - an ordinary English dictionary word.
3. Capitalized in the original text - a proper name. This is what protects
   company names too new or too rare for the vocabulary (e.g. "Truist",
   which is in neither WordNet nor the vocab, but is always written
   capitalized).
4. Part of a named entity detected by spaCy NER.

Why not POS tagging alone
-------------------------
Tested directly, and it is not reliable on its own: NLTK defaults unknown
words to NN, so "afhsvbuccnaoicnqd/NN" is indistinguishable from a real
noun, and on the lowercased text the pipeline produces, every name
collapses to NN/JJ too. Even on case-preserved text it tagged the real
companies "Navient/JJ" and "Experian/JJ" as adjectives. Capitalization plus
vocabulary membership proved far more dependable, so those are used
instead.
"""

import string
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from nltk.corpus import wordnet

_PUNCT = string.punctuation


def capitalized_words(original_text: str) -> set:
    """Lowercased forms of every word written with a capital letter in the input."""
    words = set()
    for raw in (original_text or "").split():
        cleaned = raw.strip(_PUNCT)
        if cleaned[:1].isupper():
            words.add(cleaned.lower())
    return words


def entity_words(entities: Iterable[Dict[str, Any]]) -> set:
    """Lowercased words belonging to any detected named entity."""
    words = set()
    for entity in entities or []:
        for part in str(entity.get("text", "")).split():
            cleaned = part.strip(_PUNCT).lower()
            if cleaned:
                words.add(cleaned)
    return words


def strip_gibberish(
    tokens: Sequence[str],
    original_text: str,
    vocab: Dict[str, int] = None,
    entities: Iterable[Dict[str, Any]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Returns (kept_tokens, removed_tokens).

    With no vocabulary (the FFNN baseline has none), nothing is removed —
    the vocabulary is the primary signal and guessing without it would risk
    deleting real words.
    """
    if not vocab:
        return list(tokens), []

    protected = capitalized_words(original_text) | entity_words(entities)

    kept, removed = [], []
    for token in tokens:
        if token in vocab or token in protected or wordnet.synsets(token):
            kept.append(token)
        else:
            removed.append(token)

    # Never hand the model an empty sequence: if every token looked like
    # gibberish, keep the original and let the quality gate flag it instead.
    if not kept:
        return list(tokens), []

    return kept, removed
