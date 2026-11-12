"""
Tests for nlp/validation/validator.py — the first gate any text passes through
in NLPPipeline.process(), before preprocessing, POS tagging or the model ever
see it. Had no test coverage before this file.
"""

import pytest

from server.nlp.validation.validator import validate_input


def test_none_is_rejected():
    ok, msg, safe = validate_input(None)
    assert ok is False
    assert safe == ""


def test_non_string_is_rejected():
    ok, msg, safe = validate_input(12345)
    assert ok is False
    assert "type" in msg.lower()


def test_empty_and_whitespace_only_are_rejected():
    for text in ("", "   ", "\t\n  "):
        ok, _, _ = validate_input(text)
        assert ok is False


def test_too_short_is_rejected():
    ok, _, _ = validate_input("ab")
    assert ok is False


def test_ordinary_english_complaint_is_valid():
    ok, msg, safe = validate_input("My bank charged me an incorrect fee.")
    assert ok is True
    assert msg == "Valid"
    assert safe == "My bank charged me an incorrect fee."


# ---------------------------------------------------- non-Latin scripts (regression)

@pytest.mark.parametrize(
    "label, text",
    [
        ("Hindi", "मेरी शिकायत है कि बैंक ने मेरे खाते से गलत तरीके से पैसे काट लिए"),
        ("Arabic", "لقد قامت الشركة بخصم أموال من حسابي دون إذني ولم تقم بإعادتها"),
        ("Chinese", "银行从我的账户中扣除了错误的费用，并且拒绝退还这笔钱"),
        ("Russian", "Банк списал деньги с моего счета без разрешения и отказывается их вернуть"),
        ("accented Latin", "Le café a débité mon compte sans autorisation et refuse le remboursement"),
    ],
)
def test_non_latin_script_complaints_are_accepted(label, text):
    """
    Regression: the alphanumeric check used to be [a-zA-Z0-9], ASCII only, so
    a genuine complaint written entirely in a non-Latin script was rejected
    with "Input contains no alphanumeric characters" - a message that is
    simply false, since the text plainly contains letters. Fixed to
    [^\\W_] (any Unicode letter or digit, in any script, excluding
    underscore).
    """
    ok, msg, _ = validate_input(text)
    assert ok is True, f"{label} complaint was rejected: {msg}"


# -------------------------------------------------------------- still rejected

@pytest.mark.parametrize(
    "label, text",
    [
        ("emoji only", "😡😡😡😡😡😡😡😡😡😡😡😡😡😡😡"),
        ("punctuation only", "!!! ??? ... --- ///"),
        ("underscore only", "_______________"),
    ],
)
def test_content_free_input_is_still_rejected(label, text):
    """The fix must not turn into 'accept anything' - these have no real content."""
    ok, msg, _ = validate_input(text)
    assert ok is False, f"{label} was incorrectly accepted"
    assert "alphanumeric" in msg.lower()


# ------------------------------------------------------------------ length handling

def test_extremely_long_input_is_truncated_not_rejected():
    """
    Note: this 50,000-char truncation path is currently unreachable through the
    live API, which rejects anything over 20,000 chars first
    (backend/schemas/complaint.py MAX_COMPLAINT_LENGTH). It only matters for a
    caller that uses NLPPipeline/validate_input directly, bypassing the API -
    e.g. a script or notebook. Covered here so that behaviour stays what it
    claims to be for such callers.
    """
    text = "word " * 20000  # 100,000 chars, well past the 50,000 cutoff
    ok, msg, safe = validate_input(text)
    assert ok is True
    assert len(safe) == 50000
    assert "truncated" in msg.lower()


def test_null_byte_does_not_crash_validation():
    ok, _, safe = validate_input("My bank charged\x00me an incorrect fee")
    assert ok is True
    assert "\x00" in safe  # preserved, not silently stripped
