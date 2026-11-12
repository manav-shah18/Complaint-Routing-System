"""
Case-preserving text preparation for NER.

WHY THIS FILE EXISTS
---------------------
`clean_text` (produced by nlp.preprocessing.pipeline.TextPreprocessingPipeline,
owned by preprocessing) is lowercased by the time it's returned — confirmed
by tracing pipeline.py: `clean_text` is built from tokens produced AFTER
`normalize_case()` runs. That's fine for POS tagging, but spaCy's NER
relies on capitalization to detect entity boundaries (verified: 4 entities
found on cased text vs. 1, lowercased, on `clean_text` for the same test
sentence — see docs/ner.md).

pipeline.py and preprocessing.py are NOT owned by this phase and are not
modified here. Instead, this module composes the SAME underlying
functions from server.nlp.preprocessing.preprocessing — the actual shared,
reusable building blocks — in the same order TextPreprocessingPipeline
uses, just stopping one step earlier (before normalize_case). This is
reuse, not a fork: no regex or cleaning logic is redefined here, only
imported and orchestrated.

If this checkpoint turns out to be broadly useful (Semantic Analysis
will likely want it too), it's worth proposing to whoever owns
preprocessing.py that `clean_text_cased` be added directly to
TextPreprocessingPipeline — see docs/ner.md Open Items. Until then, this
keeps NER unblocked without touching code outside nlp/ner/.
"""

from server.nlp.preprocessing.preprocessing import (
    validate_text,
    normalize_unicode,
    remove_html_artifacts,
    decode_html_entities,
    remove_html,
    handle_redacted_values,
    extract_money,
    extract_dates,
    extract_urls_emails,
    extract_phone_numbers,
    handle_emojis,
    expand_contractions,
    remove_possessives,
    normalize_whitespace,
)


def get_clean_text_cased(text: str | None) -> str:
    """
    Produce case-preserved text suitable for NER, by running the same
    real preprocessing functions TextPreprocessingPipeline uses — in the
    same order — but stopping before normalize_case (lowercasing).

    HTML, redactions, and PII (money/dates/urls/emails/phones) are
    already stripped by the time this returns, matching what
    `clean_text` guarantees today. Only capitalization is preserved
    differently.

    Parameters
    ----------
    text : str | None
        Raw complaint narrative.

    Returns
    -------
    str
        Case-preserved, HTML/redaction/PII-free text. Empty string if
        input is empty/invalid at any stage.
    """

    text = validate_text(text)
    if not text.strip():
        return ""

    text = normalize_unicode(text)
    text = remove_html_artifacts(text)
    # decode_html_entities and remove_html are safe to call unconditionally
    # (BeautifulSoup parsing plain text is a no-op pass-through) — this
    # avoids re-implementing pipeline.py's own conditional-trigger logic
    # here, which would be a second form of duplication.
    text = decode_html_entities(text)
    text = remove_html(text)
    text = handle_redacted_values(text)

    text, _money = extract_money(text)
    text, _dates = extract_dates(text)
    text, _emails, _urls = extract_urls_emails(text)
    text, _phones = extract_phone_numbers(text)

    text = handle_emojis(text)
    text = expand_contractions(text)
    text = remove_possessives(text)

    return normalize_whitespace(text)