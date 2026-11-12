# Preprocessing

## Status
Complete

## Objective
Clean and prepare raw text data for downstream NLP and modeling tasks by removing noise, extracting key actionable information (e.g., money, dates), and standardizing text format.

## Inputs
`datasets/raw/Consumer_Complaints.csv`

## Outputs
- `datasets/processed/Consumer_Complaints_preprocessed.csv` (contains the newly processed text alongside extracted structured information).

## Implementation Summary
The preprocessing phase is built around a robust, reusable pipeline designed for both training datasets and future real-time inference.

- **Pipeline Core (`server/nlp/preprocessing/pipeline.py`)**:
  - Encapsulated in `TextPreprocessingPipeline`.
  - Implements sequential tracking (`return_stages`) to log exactly where a text might become empty (e.g., `empty_after_html_artifact_removal`), which is crucial for debugging data quality.
  - Extracts and isolates information that could be vital for downstream urgency routing (e.g., dates and money) instead of simply destroying it.

- **Preprocessing Functions (`server/nlp/preprocessing/preprocessing.py`)**:
  - **Validation & Normalization**: Checks for nulls, strips whitespace (`validate_text`), and normalizes Unicode (`normalize_unicode`).
  - **HTML Cleansing**: Removes HTML artifacts (`&lt;`, `&gt;`), decodes entities (`decode_html_entities`), and strips tags via BeautifulSoup (`remove_html`).
  - **Redaction Handling**: Targets dataset-specific redactions (`XXXX`) via regex (`handle_redacted_values`), converting them to spaces to reduce noise since they lack predictive value.
  - **Information Extraction (pre-modeling)**: Extracts `money`, `dates`, `urls`, `emails`, and `phone_numbers` into separate structured lists while scrubbing them from the main text to prevent model overfitting on specific PII.
  - **Text Normalization**: Strips emojis (`handle_emojis`), expands contractions (`expand_contractions`), removes possessives (`remove_possessives`), lowers case (`normalize_case`), truncates repeated characters (`normalize_repeated_characters`), and standardizes punctuation/whitespace.
  - **Tokenization & Lemmatization**: Utilizes `nltk.word_tokenize` and `nltk.WordNetLemmatizer`.
  - **Stopword Filtering**: Uses NLTK stopwords but explicitly preserves critical context words: `i`, `not`, `no`, `never`, `neither`, `nor`, `without` (`remove_stopwords`). Single-character noise is also removed.

- **Dataset Processing Script (`server/nlp/preprocessing/process_dataset.py`)**:
  - Reads `datasets/raw/Consumer_Complaints.csv`.
  - Applies `TextPreprocessingPipeline` row-by-row, capturing `processed_text`, `preprocessing_status`, and joining extracted lists (e.g., `extracted_money`, `extracted_dates`) with a pipe (`|`) delimiter.
  - Saves the final enriched dataset to `datasets/processed/Consumer_Complaints_preprocessed.csv`.

## Key Decisions & Rationale
- **Intermediate Stage Preservation**: See `docs/shared_decisions.md`. The pipeline saves `clean_text` to support context-aware NLP tasks that require stopwords and grammatical structure.
- **Preserving Negations**: Crucial terms like "not", "never", and "without" are explicitly excluded from the stopword list. This is critical for sentiment and urgency detection in a complaint context (e.g., "did not receive refund" vs "receive refund").
- **Extraction over Deletion**: Dates, money, and PII are extracted and stored as separate columns rather than simply deleted. This preserves the information for potential rule-based routing or urgency scoring later in the pipeline.
- **Fail-fast Pipeline Design**: The pipeline checks if the string is empty (`_is_empty()`) after nearly every major transformation step. If the text becomes empty (e.g., it was entirely an HTML tag or redactions), it immediately halts and tags the exact failure stage (e.g., `empty_after_redaction_removal`), saving processing time and aiding data quality audits.
- **Redaction Noise**: "XXXX" tokens (common in CFPB datasets) are actively replaced with spaces. They are ubiquitous but hold zero semantic value for classifying the nature of a complaint.

## Results / Metrics
- The dataset processing script logs the total rows processed, differentiating between `success`, `empty` (complaints that dissolved during cleaning), and `failed`.
- The final results, including extracted features and statuses, are stored in `Consumer_Complaints_preprocessed.csv`.

## Open Items / TODO
- None.

## Changelog
- 2026-09-05 — Refactored return shape to include and save `clean_text` for downstream POS tagging and NLP tasks.
- 2026-09-05 — Preprocessing pipeline, text cleaning, and dataset processing script implemented.
