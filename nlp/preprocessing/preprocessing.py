import re
import html
from typing import List

# Essential negations to preserve for semantic meaning
NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "without", "none", "cannot"}

# A simplified stopword list (this can be expanded or replaced by NLTK/spaCy later)
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "at", 
    "from", "by", "for", "with", "about", "against", "between", "into", "through", 
    "during", "before", "after", "above", "below", "to", "of", "in", "on", "is", 
    "are", "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", 
    "did", "i", "me", "my", "we", "our", "you", "your", "he", "him", "his", "she", 
    "her", "it", "its", "they", "them", "their"
}

CONTRACTION_MAP = {
    "don't": "do not", "doesn't": "does not", "didn't": "did not", "can't": "cannot",
    "won't": "will not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
    "weren't": "were not", "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "wouldn't": "would not", "shouldn't": "should not", "couldn't": "could not",
    "mustn't": "must not", "it's": "it is", "i'm": "i am", "you're": "you are",
    "they're": "they are", "we're": "we are", "he's": "he is", "she's": "she is",
    "that's": "that is", "there's": "there is", "what's": "what is", "let's": "let us",
    "i'll": "i will", "you'll": "you will", "he'll": "he will", "she'll": "she will",
    "we'll": "we will", "they'll": "they will", "i've": "i have", "you've": "you have",
    "we've": "we have", "they've": "they have", "i'd": "i would", "you'd": "you would",
    "he'd": "he would", "she'd": "she would", "we'd": "we would", "they'd": "they would"
}

def normalize_text(text: str) -> str:
    """Lowercases and normalizes the text."""
    if not isinstance(text, str):
        return ""
    return text.lower().strip()

def remove_html(text: str) -> str:
    """Removes HTML tags and unescapes HTML entities."""
    text = html.unescape(text)
    clean = re.compile('<.*?>')
    return re.sub(clean, ' ', text)

def handle_emojis(text: str) -> str:
    """Removes or replaces emojis. For now, removes common unicode emoji ranges."""
    # Pattern to match a wide range of emojis
    return re.sub(r'[\U00010000-\U0010ffff]', '', text)

def expand_contractions(text: str) -> str:
    """Expands English contractions."""
    # Simple word substitution
    words = text.split()
    expanded_words = [CONTRACTION_MAP.get(word, word) for word in words]
    return ' '.join(expanded_words)

def clean_special_characters(text: str) -> str:
    """Removes unusual punctuation, retaining basic structure."""
    # Replace anything that isn't a word character, whitespace, or basic punctuation with space
    text = re.sub(r'[^\w\s\.,!\?\$]', ' ', text)
    # Remove repeated whitespaces
    return re.sub(r'\s+', ' ', text).strip()

def tokenize_text(text: str) -> List[str]:
    """Simple whitespace and punctuation tokenizer."""
    # Finds words or punctuation marks
    return re.findall(r'\b\w+\b|[.,!?$]', text)

def remove_stopwords(tokens: List[str]) -> List[str]:
    """Removes stopwords while preserving negations."""
    return [t for t in tokens if t not in STOPWORDS or t in NEGATION_WORDS]

def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """
    Applies very basic pseudo-lemmatization. 
    (Can be upgraded to spaCy or NLTK later without changing the interface).
    """
    lemmatized = []
    for token in tokens:
        # Avoid stripping punctuation
        if not re.match(r'\w+', token):
            lemmatized.append(token)
            continue
            
        if token.endswith("ing") and len(token) > 4:
            lemmatized.append(token[:-3])
        elif token.endswith("ed") and len(token) > 3:
            lemmatized.append(token[:-2])
        elif token.endswith("s") and not token.endswith("ss") and len(token) > 3:
            lemmatized.append(token[:-1])
        else:
            lemmatized.append(token)
    return lemmatized
