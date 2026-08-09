import re
from typing import Tuple, Optional

def validate_input(text: Optional[str]) -> Tuple[bool, str, str]:
    """
    Validates NLP input to ensure the pipeline handles unexpected or malicious
    data gracefully without crashing.
    
    Args:
        text (str): The raw input text.
        
    Returns:
        (is_valid, validation_message, safe_text)
    """
    if text is None:
        return False, "Input is None", ""
        
    if not isinstance(text, str):
        return False, f"Input is of type {type(text)}, expected str", ""
        
    safe_text = text.strip()
    
    if len(safe_text) == 0:
        return False, "Input is empty or whitespace-only", ""
        
    if len(safe_text) < 3:
        return False, "Input is too short to process", safe_text
        
    # Check for inputs containing only punctuation/symbols
    if not re.search(r'[a-zA-Z0-9]', safe_text):
        return False, "Input contains no alphanumeric characters", safe_text
        
    # Protection against extremely long texts that could cause OOM or timeout
    if len(safe_text) > 50000:
        # We could truncate here, but it's better to notify and truncate safely
        safe_text = safe_text[:50000]
        return True, "Input was exceptionally long and has been truncated", safe_text
        
    return True, "Valid", safe_text
