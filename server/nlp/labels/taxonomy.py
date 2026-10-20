"""
Department and urgency label taxonomy.

Single source of truth for two label definitions that do not exist in the
raw CFPB data and had to be decided as part of the DL routing phase:

1. Department: the raw `Product` column has 18 overlapping values (CFPB
   changed its survey taxonomy across collection years, e.g. "Credit card"
   and "Credit card or prepaid card" are the same real-world concept). These
   are consolidated into 8 departments a routing system would actually have.
2. Urgency: CFPB complaints carry no urgency field at all. `compute_urgency_label`
   derives a 3-level heuristic proxy from signals Information Extraction
   already produced (`has_urgency_keyword`, `urgency_keyword_count`) plus a
   pattern match against `Issue`/`Sub-issue` text. This is a documented
   heuristic, not verified ground truth — see docs/shared_decisions.md.

Imported by nlp/training, nlp/evaluation, and nlp/routing_logic so the
mapping is defined exactly once, per the project's reuse-don't-duplicate
convention (see the features.py/extraction.py entry in
docs/shared_decisions.md for the precedent this follows).
"""

import re
from typing import Dict, List, Optional

# --------------------------------------------------------------------------
# Department taxonomy
# --------------------------------------------------------------------------

DEPARTMENTS: List[str] = [
    "Debt Collection",
    "Credit Reporting & Disputes",
    "Mortgage & Housing Loans",
    "Card Services",
    "Banking Operations",
    "Student Loans",
    "Consumer & Personal Loans",
    "Money Transfers & Digital Services",
]

# Where complaints go when the model's answer should not be trusted (too
# short, unrecognisable, or low confidence). This is a ROUTING DESTINATION,
# not a ninth model class: the model still outputs exactly len(DEPARTMENTS)
# logits, and this label is applied afterwards by nlp/routing_logic/router.py.
# Keeping it out of DEPARTMENTS is deliberate - adding it there would
# silently change the model's output layer size and break every checkpoint.
HUMAN_REVIEW_DEPARTMENT = "Human Review"

department_to_index: Dict[str, int] = {name: i for i, name in enumerate(DEPARTMENTS)}
index_to_department: Dict[int, str] = {i: name for i, name in enumerate(DEPARTMENTS)}

# Raw `Product` string (exact CFPB values, confirmed against the real
# dataset's value_counts) -> consolidated department.
PRODUCT_TO_DEPARTMENT: Dict[str, str] = {
    "Debt collection": "Debt Collection",
    "Credit reporting": "Credit Reporting & Disputes",
    "Credit reporting, credit repair services, or other personal consumer reports": "Credit Reporting & Disputes",
    "Mortgage": "Mortgage & Housing Loans",
    "Credit card": "Card Services",
    "Credit card or prepaid card": "Card Services",
    "Prepaid card": "Card Services",
    "Bank account or service": "Banking Operations",
    "Checking or savings account": "Banking Operations",
    "Student loan": "Student Loans",
    "Consumer Loan": "Consumer & Personal Loans",
    "Payday loan": "Consumer & Personal Loans",
    "Payday loan, title loan, or personal loan": "Consumer & Personal Loans",
    "Vehicle loan or lease": "Consumer & Personal Loans",
    "Money transfers": "Money Transfers & Digital Services",
    "Money transfer, virtual currency, or money service": "Money Transfers & Digital Services",
    "Virtual currency": "Money Transfers & Digital Services",
    "Other financial service": "Money Transfers & Digital Services",
}


def map_product_to_department(raw_product: str) -> str:
    """Map a raw CFPB `Product` string to its department.

    Raises KeyError on an unmapped value rather than silently defaulting —
    an unmapped Product means the data contains a taxonomy value this
    mapping doesn't know about yet (schema drift), which should be surfaced
    and fixed here, not swallowed.
    """
    try:
        return PRODUCT_TO_DEPARTMENT[raw_product]
    except KeyError as e:
        raise KeyError(
            f"Unmapped Product value: {raw_product!r}. "
            "Add it to PRODUCT_TO_DEPARTMENT in nlp/labels/taxonomy.py."
        ) from e


# --------------------------------------------------------------------------
# Urgency taxonomy (heuristic proxy label — no ground truth exists)
# --------------------------------------------------------------------------

URGENCY_LEVELS: List[str] = ["Low", "Medium", "High"]

urgency_to_index: Dict[str, int] = {name: i for i, name in enumerate(URGENCY_LEVELS)}
index_to_urgency: Dict[int, str] = {i: name for i, name in enumerate(URGENCY_LEVELS)}

# Spellings a human labeller may use for each level. Compared after
# stripping and lower-casing, so "HIGH", " high ", "H" and "High" all mean
# High. Deliberately a closed list: anything else is an error, not a guess.
_URGENCY_ALIASES: Dict[str, str] = {
    "low": "Low", "l": "Low",
    "medium": "Medium", "med": "Medium", "m": "Medium",
    "high": "High", "h": "High",
}


def normalize_urgency_label(value) -> Optional[str]:
    """Map a hand-typed urgency label to its canonical level.

    Returns None for a blank cell (row not labelled yet). Raises ValueError
    on any other unrecognised value rather than silently dropping the row -
    a typo like "Hihg" should be fixed in the file, not quietly lose a label.
    """
    if value is None or (isinstance(value, float) and value != value):  # None / NaN
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return _URGENCY_ALIASES[text.lower()]
    except KeyError as e:
        raise ValueError(
            f"Unrecognised urgency label {value!r}. Use one of: "
            f"{', '.join(URGENCY_LEVELS)} (any case) or L / M / H."
        ) from e

# Same intent family as information_extraction's URGENCY_KEYWORDS, but
# matched against Issue/Sub-issue category text rather than complaint body —
# these are the two or three CFPB issue *categories* that are inherently
# high-severity regardless of keyword hits in the narrative.
_HIGH_URGENCY_PATTERN = re.compile(
    r"fraud|identity theft|unauthoriz|scam|stolen", re.IGNORECASE
)


def compute_urgency_label(
    issue: Optional[str],
    sub_issue: Optional[str],
    has_urgency_keyword: bool,
    urgency_keyword_count: int,
) -> str:
    """Derive a heuristic 3-level urgency label for one complaint.

    Documented proxy label, not verified ground truth (CFPB data has no
    urgency field). Rules, in order:
    - High: Issue/Sub-issue text names an inherently severe category
      (fraud, identity theft, unauthorized activity, scam, stolen), OR the
      complaint body hit 2+ distinct urgency keywords.
    - Medium: the complaint body hit at least 1 urgency keyword.
    - Low: none of the above.
    """
    category_text = f"{issue or ''} {sub_issue or ''}"
    if _HIGH_URGENCY_PATTERN.search(category_text):
        return "High"
    if has_urgency_keyword and urgency_keyword_count >= 2:
        return "High"
    if has_urgency_keyword and urgency_keyword_count >= 1:
        return "Medium"
    return "Low"
