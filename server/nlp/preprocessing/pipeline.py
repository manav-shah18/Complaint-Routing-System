from __future__ import annotations

import re

from .preprocessing import (
    validate_text,
    normalize_unicode,
    remove_html_artifacts, 
    handle_redacted_values,
    remove_html,
    decode_html_entities,
    extract_money,
    extract_dates,
    extract_urls_emails,
    extract_phone_numbers,
    handle_emojis,
    expand_contractions,
    remove_possessives,
    normalize_case,
    normalize_repeated_characters,
    normalize_punctuation,
    normalize_whitespace,
    tokenize,
    remove_single_character_noise,
    remove_stopwords,
    lemmatize_tokens,
)


class TextPreprocessingPipeline:
    """
    Reusable preprocessing pipeline.

    This class can process:
        1. Dataset complaint narratives
        2. Future user-entered complaints

    It returns:
        - processed_text
        - extracted information
        - processing status
        - optional intermediate stages
    """

    # =====================================================
    # EMPTY CHECK
    # =====================================================

    @staticmethod
    def _is_empty(text: str) -> bool:
        """Return True if text contains no usable content."""
        return not text.strip()

    # =====================================================
    # EMPTY RESULT
    # =====================================================

    @staticmethod
    def _empty_result(
        status: str,
        stages: dict,
        extracted_info: dict,
    ) -> dict:
        """Return a standardized result when processing stops."""

        return {
            "status": status,
            "original": stages.get("original", ""),
            "stages": stages,
            "extracted_info": extracted_info,
            "clean_text": "",
            "tokens": [],
            "processed_text": "",
        }

    # =====================================================
    # MAIN PIPELINE
    # =====================================================

    def process(
        self,
        text: str | None,
        return_stages: bool = True,
    ) -> dict:

        stages = {}

        # Information that may be useful later for
        # information extraction / urgency features.
        extracted_info = {
            "money": [],
            "dates": [],
            "emails": [],
            "urls": [],
            "phone_numbers": [],
        }

        # =================================================
        # VALIDATION
        # =================================================

        text = validate_text(text)

        stages["original"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_input",
                stages,
                extracted_info,
            )

        # =================================================
        # UNICODE NORMALIZATION
        # =================================================

        text = normalize_unicode(text)

        stages["unicode_normalized"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_unicode_normalization",
                stages,
                extracted_info,
            )

        # =================================================
        # HTML ARTIFACTS
        # =================================================

        text = remove_html_artifacts(text)

        stages["html_artifacts_removed"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_html_artifact_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # HTML ENTITIES
        # =================================================

        if any(
            entity in text
            for entity in (
                "&lt;",
                "&gt;",
                "&amp;",
                "&quot;",
                "&#",
            )
        ):
            text = decode_html_entities(text)
            stages["html_entities_decoded"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_html_entity_decoding and removing artifacts",
                stages,
                extracted_info,
            )

        # =================================================
        # HTML TAGS
        # =================================================

        if re.search(
            r"<[^>]+>",
            text,
        ):
            text = remove_html(text)

            stages["html_removed"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_html_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # REDACTED VALUES
        # =================================================

        if re.search(
            r"\bX{2,}\b",
            text,
            flags=re.IGNORECASE,
        ):
            text = handle_redacted_values(text)

            stages["redacted_values_removed"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_redaction_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # MONEY
        # =================================================

        text, money_values = extract_money(text)

        if money_values:
            extracted_info["money"] = money_values
            stages["money_extracted"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_money_extraction",
                stages,
                extracted_info,
            )

        # =================================================
        # DATES
        # =================================================

        text, dates = extract_dates(text)

        if dates:
            extracted_info["dates"] = dates
            stages["dates_extracted"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_date_extraction",
                stages,
                extracted_info,
            )

        # =================================================
        # URLS + EMAILS
        # =================================================

        (
            text,
            emails,
            urls,
        ) = extract_urls_emails(text)

        if emails:
            extracted_info["emails"] = emails

        if urls:
            extracted_info["urls"] = urls

        if emails or urls:
            stages["urls_emails_extracted"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_url_email_extraction",
                stages,
                extracted_info,
            )

        # =================================================
        # PHONE NUMBERS
        # =================================================

        text, phone_numbers = extract_phone_numbers(text)

        if phone_numbers:
            extracted_info["phone_numbers"] = phone_numbers
            stages["phone_numbers_extracted"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_phone_extraction",
                stages,
                extracted_info,
            )

        # =================================================
        # EMOJIS
        # =================================================

        if any(
            ord(char) >= 0x1F000
            for char in text
        ):
            text = handle_emojis(text)

            stages["emojis_removed"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_emoji_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # CONTRACTIONS
        # =================================================

        if re.search(
            r"\b\w+['’]\w+\b",
            text,
            flags=re.IGNORECASE,
        ):
            text = expand_contractions(text)

            stages["contractions_expanded"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_contraction_expansion",
                stages,
                extracted_info,
            )

        # =================================================
        # POSSESSIVES
        # =================================================

        if re.search(
            r"\b[A-Za-z]+['’]s\b",
            text,
            flags=re.IGNORECASE,
        ):
            text = remove_possessives(text)

            stages["possessives_removed"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_possessive_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # LOWERCASE
        # =================================================

        text = normalize_case(text)

        stages["lowercase"] = text

        # =================================================
        # REPEATED CHARACTERS
        # =================================================

        if re.search(
            r"([A-Za-z])\1{2,}",
            text,
        ):
            text = normalize_repeated_characters(text)

            stages["repeated_characters_normalized"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_character_normalization",
                stages,
                extracted_info,
            )

        # =================================================
        # PUNCTUATION
        # =================================================

        text = normalize_punctuation(text)

        stages["punctuation_normalized"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_punctuation_normalization",
                stages,
                extracted_info,
            )

        # =================================================
        # WHITESPACE
        # =================================================

        text = normalize_whitespace(text)

        stages["whitespace_normalized"] = text

        if self._is_empty(text):
            return self._empty_result(
                "empty_after_whitespace_normalization",
                stages,
                extracted_info,
            )

        # =================================================
        # TOKENIZATION
        # =================================================

        tokens = tokenize(text)

        stages["tokenized"] = tokens

        if not tokens:
            return self._empty_result(
                "empty_after_tokenization",
                stages,
                extracted_info,
            )

        # =================================================
        # SINGLE CHARACTER NOISE
        # =================================================

        tokens = remove_single_character_noise(tokens)

        stages["single_character_noise_removed"] = tokens

        if not tokens:
            return self._empty_result(
                "empty_after_single_character_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # STOPWORDS
        # =================================================

        tokens = remove_stopwords(tokens)

        stages["stopwords_removed"] = tokens

        if not tokens:
            return self._empty_result(
                "empty_after_stopword_removal",
                stages,
                extracted_info,
            )

        # =================================================
        # BASIC LEMMATIZATION
        # =================================================

        tokens = lemmatize_tokens(tokens)

        stages["lemmatized"] = tokens

        if not tokens:
            return self._empty_result(
                "empty_after_lemmatization",
                stages,
                extracted_info,
            )

        # =================================================
        # FINAL TEXT
        # =================================================

        processed_text = " ".join(tokens)

        if self._is_empty(processed_text):
            return self._empty_result(
                "empty_after_preprocessing",
                stages,
                extracted_info,
            )

        # =================================================
        # FINAL RESULT
        # =================================================

        clean_text = " ".join(stages.get("single_character_noise_removed", stages.get("tokenized", [])))
        result = {
            "status": "success",
            "original": stages["original"],
            "extracted_info": extracted_info,
            "clean_text": clean_text,
            "tokens": tokens,
            "processed_text": processed_text,
        }

        # Intermediate stages are useful while developing
        # and debugging, but can be disabled later.
        if return_stages:
            result["stages"] = stages

        return result
# =========================================================
# CONVENIENCE WRAPPER
# =========================================================
def run_preprocessing_pipeline(text: str | None) -> dict:
    """
    Convenience function wrapping TextPreprocessingPipeline for callers
    that want a simple function interface instead of instantiating the
    class directly.
    """
    return TextPreprocessingPipeline().process(text)