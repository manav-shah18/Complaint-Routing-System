import re
from typing import Tuple, Optional

# This pipeline-level ceiling is DELIBERATELY a different, larger number than
# backend/schemas/complaint.py's MAX_COMPLAINT_LENGTH (20,000) - the two are
# not supposed to agree, and that used to be undocumented, which made them
# look like a bug (two different "max length" numbers with no explanation).
#
# backend's limit is the normal, user-facing one: anyone going through the API
# gets a clean rejection past 20,000 characters, for UX/product reasons (the
# UI has no interest in rendering a 50,000-character wall of text).
#
# This one only matters for a caller that uses NLPPipeline/validate_input
# directly and skips the API entirely (a script, a notebook, a future
# integration). Such a caller gets a more permissive ceiling, and - rather
# than hard-failing a request that could still be processed - the text is
# truncated and the caller is told so, instead of being rejected outright.
# It exists purely as a backstop against a pathological input consuming
# excessive memory or CPU time; it is never reached through the live product,
# since the API's stricter check always runs first for API traffic.
PIPELINE_TRUNCATION_CEILING = 50000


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
        
    # Check for inputs containing only punctuation/symbols (or emoji).
    #
    # [^\W_] means "a Unicode word character that is not an underscore" - i.e.
    # any letter or digit in ANY script, not just ASCII a-zA-Z0-9. The
    # original pattern [a-zA-Z0-9] only matched Latin letters and digits, so a
    # complaint written entirely in Hindi, Arabic, Chinese, Russian, or any
    # other non-Latin script was rejected with the message "contains no
    # alphanumeric characters" - which is simply false; the text has plenty of
    # alphanumeric characters, just not ASCII ones. Confirmed against real
    # script samples in all four languages, plus that emoji-only,
    # punctuation-only and underscore-only text are still correctly rejected.
    # The model itself is trained only on English CFPB complaints, so
    # non-English input will still route poorly downstream - this fix only
    # stops the validator from giving a factually wrong reason for a correct
    # rejection, and lets genuinely non-Latin-script complaints reach the
    # quality gate (which can then flag them honestly as low-confidence /
    # high out-of-vocabulary, for Human Review, rather than a false claim
    # about the text's content).
    if not re.search(r'[^\W_]', safe_text, re.UNICODE):
        return False, "Input contains no alphanumeric characters", safe_text
        
    # See PIPELINE_TRUNCATION_CEILING's docstring above for why this is a
    # different, larger number than the API's MAX_COMPLAINT_LENGTH, and why
    # this truncates rather than rejects.
    if len(safe_text) > PIPELINE_TRUNCATION_CEILING:
        safe_text = safe_text[:PIPELINE_TRUNCATION_CEILING]
        return True, "Input was exceptionally long and has been truncated", safe_text
        
    return True, "Valid", safe_text
