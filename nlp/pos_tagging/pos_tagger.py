import nltk
from nltk.tokenize import word_tokenize

# Ensure necessary NLTK datasets are downloaded
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')

def tag_pos(text: str) -> list[tuple[str, str]]:
    """
    Returns (token, POS tag) pairs for the given text.
    Assumes the input text is a cleaned string (pre-stopword-removal, pre-lemmatization).
    """
    if not text or not str(text).strip():
        return []
    
    tokens = word_tokenize(text)
    return nltk.pos_tag(tokens)

def pos_features(text: str) -> dict:
    """
    Computes POS tag ratios and counts which serve as urgency signals.
    """
    tags = tag_pos(text)
    total_tokens = len(tags)
    
    if total_tokens == 0:
        return {
            "adjective_ratio": 0.0,
            "adverb_ratio": 0.0,
            "noun_ratio": 0.0,
            "verb_count": 0
        }
        
    adj_count = 0
    adv_count = 0
    noun_count = 0
    verb_count = 0
    
    for token, tag in tags:
        if tag.startswith('JJ'):
            adj_count += 1
        elif tag.startswith('RB'):
            adv_count += 1
        elif tag.startswith('NN'):
            noun_count += 1
        elif tag.startswith('VB'):
            verb_count += 1
            
    return {
        "adjective_ratio": adj_count / total_tokens,
        "adverb_ratio": adv_count / total_tokens,
        "noun_ratio": noun_count / total_tokens,
        "verb_count": verb_count
    }
