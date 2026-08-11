import re
import unicodedata

import contractions
import emoji
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# =========================================================
# STOPWORDS
# =========================================================

STOP_WORDS = set(stopwords.words("english"))

PRESERVED_WORDS = {
    "i",
    "not",
    "no",
    "never",
    "neither",
    "nor",
    "without",
}

STOP_WORDS -= PRESERVED_WORDS


# =========================================================
# LEMMATIZER
# =========================================================

LEMMATIZER = WordNetLemmatizer()


# =========================================================
# BASIC FUNCTIONS
# =========================================================

def validate_text(text: str | None) -> str:
    if text is None:
        return ""

    if not isinstance(text, str):
        text = str(text)

    return text.strip()


def normalize_unicode(text: str) -> str:
    return unicodedata.normalize("NFKC", text)


# =========================================================
# REDACTED VALUES
# =========================================================

def handle_redacted_values(text: str) -> str:
    """
    Replace dataset redactions with spaces.

    XXXX is not useful as a text feature and will therefore
    not appear in the final processed text.
    """

    return re.sub(
        r"\bX{2,}\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )


# =========================================================
# HTML
# =========================================================

def remove_html(text: str) -> str:
    return BeautifulSoup(
        text,
        "html.parser",
    ).get_text(" ")


# =========================================================
# HTML ENTITIES
# =========================================================

def decode_html_entities(text: str) -> str:
    """
    Decode entities such as:

        &lt; -> <
        &gt; -> >
        &amp; -> &
    """

    soup = BeautifulSoup(
        text,
        "html.parser",
    )

    return soup.get_text()


# =========================================================
# MONEY
# =========================================================

def extract_money(text: str) -> tuple[str, list[str]]:
    """
    Extract monetary values and remove them from the text.

    Returns:
        cleaned_text
        extracted_money_values
    """

    money_pattern = (
        r"(?:"
        r"\{\s*"
        r"[$€£₹]\s*[\d,]+(?:\.\d+)?"
        r"\s*\}"
        r"|"
        r"[$€£₹]\s*[\d,]+(?:\.\d+)?"
        r")"
    )

    values = re.findall(
        money_pattern,
        text,
        flags=re.IGNORECASE,
    )

    cleaned_text = re.sub(
        money_pattern,
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return cleaned_text, values


# =========================================================
# DATES
# =========================================================

def extract_dates(text: str) -> tuple[str, list[str]]:
    """
    Extract numeric dates while preserving the actual date
    for future urgency calculations.
    """

    date_pattern = (
        r"\b"
        r"\d{1,4}"
        r"[-/]"
        r"\d{1,2}"
        r"[-/]"
        r"\d{1,4}"
        r"\b"
    )

    dates = re.findall(
        date_pattern,
        text,
    )

    cleaned_text = re.sub(
        date_pattern,
        " ",
        text,
    )

    return cleaned_text, dates


# =========================================================
# URLS + EMAILS
# =========================================================

def extract_urls_emails(
    text: str,
) -> tuple[str, list[str], list[str]]:

    email_pattern = (
        r"\b[A-Za-z0-9._%+-]+"
        r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    url_pattern = (
        r"(https?://\S+|www\.\S+)"
    )

    emails = re.findall(
        email_pattern,
        text,
        flags=re.IGNORECASE,
    )

    urls = re.findall(
        url_pattern,
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        email_pattern,
        " ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        url_pattern,
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return text, emails, urls


# =========================================================
# PHONE NUMBERS
# =========================================================

def extract_phone_numbers(
    text: str,
) -> tuple[str, list[str]]:

    phone_pattern = (
        r"(?<!\d)"
        r"(?:\+?\d[\d\s().-]{7,}\d)"
        r"(?!\d)"
    )

    phones = re.findall(
        phone_pattern,
        text,
    )

    text = re.sub(
        phone_pattern,
        " ",
        text,
    )

    return text, phones


# =========================================================
# EMOJIS
# =========================================================

def handle_emojis(text: str) -> str:
    return emoji.replace_emoji(
        text,
        replace="",
    )


# =========================================================
# CONTRACTIONS
# =========================================================

def expand_contractions(text: str) -> str:
    return contractions.fix(text)


# =========================================================
# POSSESSIVES
# =========================================================

def remove_possessives(text: str) -> str:

    text = re.sub(
        r"\b([A-Za-z]+)['’]s\b",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\b([A-Za-z]+)['’]\b",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )

    return text


# =========================================================
# CASE
# =========================================================

def normalize_case(text: str) -> str:
    return text.lower()


# =========================================================
# REPEATED CHARACTERS
# =========================================================

def normalize_repeated_characters(text: str) -> str:
    return re.sub(
        r"([A-Za-z])\1{2,}",
        r"\1",
        text,
    )


# =========================================================
# PUNCTUATION
# =========================================================

def normalize_punctuation(text: str) -> str:
    return re.sub(
        r"[^a-zA-Z0-9_<>\s]",
        " ",
        text,
    )


# =========================================================
# WHITESPACE
# =========================================================

def normalize_whitespace(text: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip()


# =========================================================
# TOKENIZATION
# =========================================================

def tokenize(text: str) -> list[str]:
    return word_tokenize(text)


# =========================================================
# SINGLE CHARACTER NOISE
# =========================================================

def remove_single_character_noise(
    tokens: list[str],
) -> list[str]:

    return [
        token
        for token in tokens
        if not (
            len(token) == 1
            and token.isalpha()
            and token.lower() != "i"
        )
    ]


# =========================================================
# STOPWORDS
# =========================================================

def remove_stopwords(
    tokens: list[str],
) -> list[str]:

    return [
        token
        for token in tokens
        if token.lower() not in STOP_WORDS
    ]


# =========================================================
# BASIC LEMMATIZATION
# =========================================================

def lemmatize_tokens(
    tokens: list[str],
) -> list[str]:

    return [
        LEMMATIZER.lemmatize(
            token.lower()
        )
        for token in tokens
    ]

# =========================================================
# REMOVE UNWANTED HTML ARTIFACTS 
# =========================================================

def remove_html_artifacts(text: str) -> str:
    """Remove malformed HTML/entity artifacts from the dataset."""

    text = re.sub(
        r"&\s*lt\s*;?",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"&\s*gt\s*;?",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    # Remove standalone malformed HTML entity remnants.
    text = re.sub(
        r"\b(?:lt|gt)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )

    return text