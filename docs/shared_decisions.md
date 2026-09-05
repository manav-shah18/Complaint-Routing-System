# Shared Decisions

Cross-cutting decisions that affect more than one phase. Flat, dated, append-only —
never delete or rewrite past entries. Each phase doc should link here instead of
repeating the decision.

- 2026-09-05 — To support POS tagging and downstream context-aware tasks (NER, Semantic Analysis), the preprocessing pipeline was refactored to expose and save `clean_text` (post-cleaning, pre-stopword-removal, pre-lemmatization) alongside fully processed text. POS tagging and subsequent semantic tasks must consume `clean_text` to preserve grammatical structure.
- 2026-09-05 — Target variables are Product, Issue, and Sub-issue, as defined during EDA. Affects modeling and routing.
- 2026-09-05 — Preprocessing extracts dates and money instead of removing them, preserving them for future urgency calculations. Affects preprocessing, semantic analysis, and routing logic.
- 2026-09-05 — Redactions (XXXX) are treated as noise and replaced with spaces since they have no predictive value. Affects preprocessing.
