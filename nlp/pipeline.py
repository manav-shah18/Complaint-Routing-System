from typing import Dict, Any, Optional

from nlp.validation.validator import validate_input
from nlp.preprocessing.pipeline import run_preprocessing_pipeline
from nlp.linguistic.linguistic import perform_pos_tagging, extract_linguistic_features
from nlp.information_extraction.extraction import extract_entities, extract_structured_info
from nlp.feature_engineering.features import FeatureEngineer

class NLPPipeline:
    """
    The High-Level NLP Pipeline.
    Coordinates validation, preprocessing, linguistic processing, 
    information extraction, and feature engineering.
    """
    def __init__(self):
        # Initialize sub-components that might hold state or configs
        self.feature_engineer = FeatureEngineer()
        
    def process(self, text: Optional[str]) -> Dict[str, Any]:
        """
        Main entry point for processing a single text (e.g. a complaint).
        Returns a structured dictionary of all intermediate and final NLP outputs.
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
        
        tokens = prep_result.get("lemmatized", [])
        final_text = prep_result.get("final_text", "")
        
        # 3. Linguistic Processing
        result["linguistic"] = {
            "pos_tags": perform_pos_tagging(tokens),
            "features": extract_linguistic_features(final_text)
        }
        
        # 4. Information Extraction
        # We extract from safe_text to retain capitalization/punctuation 
        # which can be useful for regex (e.g. ORDER-123).
        result["extraction"] = {
            "entities": extract_entities(final_text),
            "structured_info": extract_structured_info(safe_text)
        }
        
        # 5. Feature Engineering
        result["features"] = self.feature_engineer.prepare_features(tokens)
        
        return result
