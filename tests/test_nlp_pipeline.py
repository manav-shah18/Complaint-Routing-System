"""
Tests for the NLP side: preprocessing, POS tagging, NER filtering, and
information extraction.

These specifically lock in the two bugs fixed on 2026-09-25:
1. POS tagging used to label every token "NOUN".
2. NER used to return ALL-CAPS emphasis words like "URGENT" as organisations.
"""

import pytest

from server.nlp.information_extraction.extraction import extract_structured_info
from server.nlp.information_extraction.features import extract_urgency_features
from server.nlp.linguistic.linguistic import extract_linguistic_features, perform_pos_tagging
from server.nlp.ner.ner_model import _is_emphasis_false_positive, extract_entities
from server.nlp.pipeline import NLPPipeline
from server.nlp.preprocessing.pipeline import run_preprocessing_pipeline


# --------------------------------------------------------------- preprocessing

def test_preprocessing_returns_expected_fields():
    result = run_preprocessing_pipeline("I never received my refund from the bank.")
    for field in ("status", "original", "clean_text", "tokens", "processed_text", "extracted_info"):
        assert field in result, f"preprocessing result missing {field!r}"
    assert result["status"] == "success"


def test_preprocessing_extracts_money_and_dates_instead_of_deleting_them():
    result = run_preprocessing_pipeline("You charged me $45.99 on 12/05/2023 without telling me.")
    assert "$45.99" in result["extracted_info"]["money"]
    assert "12/05/2023" in result["extracted_info"]["dates"]
    # and they are scrubbed out of the text the model sees
    assert "45.99" not in result["processed_text"]


def test_preprocessing_keeps_negation_words():
    """'not'/'never' must survive stopword removal — they flip a complaint's meaning."""
    result = run_preprocessing_pipeline("I did not receive my refund and they never called back.")
    assert "not" in result["processed_text"] or "never" in result["processed_text"]


def test_preprocessing_handles_empty_input():
    result = run_preprocessing_pipeline("")
    assert result["status"] == "empty_input"
    assert result["processed_text"] == ""


def test_clean_text_keeps_stopwords_but_processed_text_drops_them():
    result = run_preprocessing_pipeline("I am writing about the loan that the bank gave to me.")
    assert len(result["clean_text"].split()) > len(result["processed_text"].split())


# ------------------------------------------------------------------ POS tagging

def test_pos_tagging_is_not_the_all_noun_placeholder():
    tags = perform_pos_tagging("I need my refund immediately because the bank charged me twice")
    assert tags, "POS tagger returned nothing"
    found = {tag for _token, tag in tags}
    assert found != {"NOUN"}, "POS tagger is still the all-NOUN placeholder"
    assert len(found) > 2, f"expected several distinct POS tags, got {found}"


def test_pos_tagging_assigns_sensible_tags():
    tags = dict(perform_pos_tagging("I need my refund immediately"))
    assert tags["immediately"].startswith("RB")   # adverb
    assert tags["refund"].startswith("NN")        # noun
    assert tags["need"].startswith("VB")          # verb


def test_pos_tagging_accepts_a_token_list_too():
    """The old placeholder took a list; callers passing one must still work."""
    tags = perform_pos_tagging(["the", "bank", "charged", "me"])
    assert len(tags) == 4


def test_linguistic_features_include_pos_ratios():
    features = extract_linguistic_features("The terrible bank quickly charged me unfair fees")
    for key in ("word_count", "adjective_ratio", "adverb_ratio", "noun_ratio", "verb_count"):
        assert key in features
    assert features["adjective_ratio"] > 0


def test_pos_tagging_handles_empty_text():
    assert perform_pos_tagging("") == []


# ------------------------------------------------------------------- NER filter

@pytest.mark.parametrize("text", ["URGENT", "FRAUD", "IMMEDIATELY", "OMBUDSMAN", "PLEASE HELP", "STOLEN"])
def test_allcaps_emphasis_words_are_filtered_out(text):
    assert _is_emphasis_false_positive(text) is True


@pytest.mark.parametrize("text", ["EQUIFAX", "TRANSUNION", "CFPB", "NAVIENT", "CHASE", "WELLS FARGO", "IRS"])
def test_real_company_names_survive_the_filter(text):
    assert _is_emphasis_false_positive(text) is False


@pytest.mark.parametrize(
    "text",
    ["BOA", "SLS", "ACS", "FHA", "USPS", "SEC", "BB & T", "HARP", "VISA", "DOE", "EOS", "CMS"],
)
def test_short_institution_acronyms_survive_the_filter(text):
    """
    Regression found by regenerating the dataset's organisation columns: WordNet
    has an entry for almost every short string ("fl", "tx", "cc", "sls", "acs",
    "usps" all return synsets), so the dictionary rule was dropping every
    ALL-CAPS acronym that was not on the whitelist. Measured on 40,000 real
    complaints, that discarded 290 BOA (Bank of America), 242 FHA, 166 USPS,
    149 SEC, 78 SLS and 70 ACS mentions, among others. The rule now only judges
    words long enough for dictionary membership to carry information.
    """
    assert _is_emphasis_false_positive(text) is False


@pytest.mark.parametrize("text", ["VALIDATION", "DISPUTE DEPARTMENT", "ALLEGED", "TIMES", "HOUSE"])
def test_longer_dictionary_words_are_still_filtered(text):
    """The fix must not reopen the original hole - these are real emphasis
    strings observed in the dataset, all 5+ letters."""
    assert _is_emphasis_false_positive(text) is True


def test_an_entity_of_only_short_words_is_kept():
    """No word is long enough to judge, so there is no evidence of emphasis."""
    assert _is_emphasis_false_positive("CC") is False
    assert _is_emphasis_false_positive("NA") is False


@pytest.mark.parametrize(
    "text",
    [
        "PORTFOLIO RECOVERY ASSOCIATES", "MIDLAND FUNDING", "MIDLAND CREDIT MANAGEMENT",
        "NATIONAL CREDIT ADJUSTERS", "ENCORE CAPITAL GROUP", "CAVALRY PORTFOLIO SERVICES",
        "CONVERGENT OUTSOURCING", "IC SYSTEM",
    ],
)
def test_multiword_company_names_made_of_dictionary_words_survive_the_filter(text):
    """
    Regression: real debt-collector names built entirely from ordinary English
    words ("PORTFOLIO", "RECOVERY", "ASSOCIATES" are all real dictionary
    words) were being dropped as emphasis, because "every word is an ordinary
    dictionary word" is also true of shouted phrases like "PLEASE HELP ME" -
    the dictionary check alone cannot tell the two apart. Fixed by treating an
    entity ending in a known organisational-suffix word (ASSOCIATES, FUNDING,
    SERVICES, RECOVERY, MANAGEMENT, GROUP, SYSTEM, OUTSOURCING, ...) as a real
    organisation regardless of the dictionary check.
    """
    assert _is_emphasis_false_positive(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "PLEASE HELP ME", "DO NOT IGNORE THIS", "THIS IS URGENT", "STOP CALLING ME",
        "IMMEDIATE ACTION REQUIRED", "READ THIS CAREFULLY",
    ],
)
def test_longer_emphasis_phrases_are_still_filtered(text):
    """The org-suffix fix must not reopen the original hole for phrases that
    happen to be several words long - none of these end in an org-suffix
    word, so they must still be caught."""
    assert _is_emphasis_false_positive(text) is True


@pytest.mark.parametrize("text", ["Wells Fargo", "Equifax", "Bank of America"])
def test_normally_cased_names_are_never_filtered(text):
    assert _is_emphasis_false_positive(text) is False


def test_ner_drops_emphasis_but_keeps_the_real_company():
    entities = extract_entities("URGENT! Wells Fargo closed my account and this is FRAUD.")
    found = {e["text"] for e in entities}
    assert "Wells Fargo" in found
    assert "URGENT" not in found
    assert "FRAUD" not in found


def test_ner_handles_empty_and_invalid_input():
    assert extract_entities("") == []
    assert extract_entities(None) == []


# ------------------------------------------------------- information extraction

def test_order_id_extraction():
    info = extract_structured_info("My order ID: 987654321 is delayed.")
    assert info["order_ids"], "expected an order id to be extracted"


def test_urgency_features_count_keywords():
    features = extract_urgency_features("this is fraud and i need help immediately, my card was stolen")
    assert features["has_urgency_keyword"] is True
    assert features["urgency_keyword_count"] >= 3


def test_urgency_features_on_calm_text():
    features = extract_urgency_features("i would like to ask a question about my statement")
    assert features["has_urgency_keyword"] is False
    assert features["urgency_keyword_count"] == 0


# ------------------------------------------------------------ full NLP pipeline

@pytest.fixture(scope="module")
def pipeline_result():
    pipeline = NLPPipeline()
    return pipeline.process(
        "URGENT! Wells Fargo charged me $250.00 on 01/15/2024 without authorization. "
        "My order ID: 12345 was never refunded. This is FRAUD."
    )


def test_pipeline_runs_without_crashing(pipeline_result):
    assert pipeline_result["status"] == "success"


def test_pipeline_produces_every_section(pipeline_result):
    for section in ("preprocessing", "linguistic", "extraction"):
        assert section in pipeline_result


def test_pipeline_pos_tags_are_real(pipeline_result):
    tags = {tag for _token, tag in pipeline_result["linguistic"]["pos_tags"]}
    assert tags != {"NOUN"}


def test_pipeline_extracts_entities_money_dates_and_order_ids(pipeline_result):
    assert any(e["text"] == "Wells Fargo" for e in pipeline_result["extraction"]["entities"])
    assert pipeline_result["extraction"]["structured_info"]["order_ids"]
    assert pipeline_result["preprocessing"]["extracted_info"]["money"]
    assert pipeline_result["preprocessing"]["extracted_info"]["dates"]


def test_pipeline_flags_urgency_keywords(pipeline_result):
    signals = pipeline_result["extraction"]["urgency_signals"]
    assert signals["has_urgency_keyword"] is True


def test_pipeline_rejects_empty_input():
    result = NLPPipeline().process("")
    assert result["status"] == "error"
