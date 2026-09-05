# Shared Decisions

Cross-cutting decisions that affect more than one phase. Flat, dated, append-only —
never delete or rewrite past entries. Each phase doc should link here instead of
repeating the decision.

- 2026-09-05 — Target variables are Product, Issue, and Sub-issue, as defined during EDA. Affects modeling and routing.
- 2026-09-05 — Preprocessing extracts dates and money instead of removing them, preserving them for future urgency calculations. Affects preprocessing, semantic analysis, and routing logic.
- 2026-09-05 — Redactions (XXXX) are treated as noise and replaced with spaces since they have no predictive value. Affects preprocessing.
