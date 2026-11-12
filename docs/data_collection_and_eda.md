# Data Collection & EDA

## Status
Complete

## Objective
Analyze the raw customer complaints dataset to understand structure, missing values, class distributions, and text characteristics to inform preprocessing and model design.

## Inputs
`datasets/raw/Consumer_Complaints.csv`

## Outputs
EDA findings and analysis outputs.

## Implementation Summary
- `notebooks/legacy_checks/eda.py` implements the EDA pipeline (moved out of
  `server/nlp/` during the 2026-09-27 architecture cleanup — it was never
  imported by any production code, so it belongs with the project's other
  one-off exploration scripts, not inside the served package).
- `analyze_structure`: rows, columns, data types, memory usage.
- `analyze_missing_values`: missing counts and percentages.
- `analyze_duplicates`: duplicate rows, duplicate complaint IDs, duplicate narratives.
- `analyze_label_distribution`: unique counts, top classes, rare classes for Product, Issue, and Sub-issue.
- `calculate_text_statistics`: char count, word count, sentence count on 'Consumer complaint narrative'.
- `summarize_text_statistics`: min, max, mean, median, 95th percentile of text stats.
- `analyze_text_noise`: counts html, urls, emails, phone_numbers, numbers, emojis, repeated_punctuation, all_caps, multiple_spaces, contractions.

## Key Decisions & Rationale
- Target variables analyzed are Product, Issue, and Sub-issue.
- Analyzed text noise to inform which cleaning steps are required in the preprocessing phase (e.g., handling URLs, emails, phone numbers, HTML).

## Results / Metrics
N/A — Refer to `run_eda(df)` output for real-time statistics.

## Open Items / TODO
None

## Changelog
- 2026-09-05 — EDA implemented.
