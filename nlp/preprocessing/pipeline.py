from typing import Dict, Any
from .preprocessing import (
    normalize_text,
    remove_html,
    handle_emojis,
    expand_contractions,
    clean_special_characters,
    tokenize_text,
    remove_stopwords,
    lemmatize_tokens
)

def run_preprocessing_pipeline(text: str) -> Dict[str, Any]:
    """
    Runs the preprocessing operations in an ordered sequence
    and preserves intermediate outputs for inspection and debugging.
    """
    result = {"original": text}
    
    # 1. Normalize
    result["normalized"] = normalize_text(text)
    
    # 2. HTML and Emoji Handling
    result["no_html"] = remove_html(result["normalized"])
    result["no_emojis"] = handle_emojis(result["no_html"])
    
    # 3. Contraction Expansion
    result["expanded"] = expand_contractions(result["no_emojis"])
    
    # 4. Cleaning
    result["cleaned"] = clean_special_characters(result["expanded"])
    
    # 5. Tokenization
    result["tokens"] = tokenize_text(result["cleaned"])
    
    # 6. Stopword Handling
    result["stopword_filtered"] = remove_stopwords(result["tokens"])
    
    # 7. Lemmatization
    result["lemmatized"] = lemmatize_tokens(result["stopword_filtered"])
    
    # Final text representation
    result["final_text"] = " ".join(result["lemmatized"]).strip()
    
    return result
