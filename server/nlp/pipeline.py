from typing import Dict, Any, Optional

from server.nlp.validation.validator import validate_input
from server.nlp.preprocessing.pipeline import run_preprocessing_pipeline
from server.nlp.linguistic.linguistic import perform_pos_tagging, extract_linguistic_features
from server.nlp.information_extraction.extraction import extract_entities, extract_structured_info
from server.nlp.information_extraction.features import extract_urgency_features


class NLPPipeline:
    """
    The High-Level NLP Pipeline.
    Coordinates validation, preprocessing, linguistic processing,
    information extraction, and feature engineering.
    """
    def __init__(self):
        pass

    def process(self, text: Optional[str], include_embedding: bool = False) -> Dict[str, Any]:
        """
        Main entry point for processing a single text (e.g. a complaint).
        Returns a structured dictionary of all intermediate and final NLP outputs.

        include_embedding: when True, also computes the 300-dim spaCy
        sentence vector. Off by default because only the FFNN model needs
        it — the LSTM/GRU models read token sequences instead — and it adds
        an extra spaCy pass per complaint.
        """
        # 1. Validation
        is_valid, validation_msg, safe_text = validate_input(text)
        if not is_valid:
            return {
                "status": "error",
                "validation_message": validation_msg,
                "original_input": text
            }
            
        result: Dict[str, Any] = {
            "status": "success",
            "validation_message": validation_msg
        }
        
        # 2. Preprocessing
        prep_result = run_preprocessing_pipeline(safe_text)
        result["preprocessing"] = prep_result
        
        # clean_text: cleaned but NOT stopword-stripped or lemmatized — the
        # input POS tagging requires (docs/shared_decisions.md).
        # final_text: raw original text, NOT lowercased/cleaned — entity
        # extraction needs case-preserved text (see nlp.ner docstrings),
        # and does its own case-safe cleanup internally.
        clean_text = prep_result.get("clean_text", "")
        final_text = prep_result.get("original", "")

        # 3. Linguistic Processing
        result["linguistic"] = {
            "pos_tags": perform_pos_tagging(clean_text),
            "features": extract_linguistic_features(clean_text)
        }
        
        # 4. Information Extraction
        # We extract from final_text (raw, case-preserved) to retain
        # capitalization/punctuation which both NER and regex extraction
        # rely on (e.g. ORDER-123, or company names like "Wells Fargo").
        result["extraction"] = {
            "entities": extract_entities(final_text),
            "structured_info": extract_structured_info(safe_text),
            "urgency_signals": extract_urgency_features(clean_text),
        }

        # 5. Semantic embedding (optional — only the FFNN model consumes it)
        if include_embedding:
            from server.nlp.semantic.semantic_model import get_embedding

            result["embedding"] = get_embedding(final_text)

        return result