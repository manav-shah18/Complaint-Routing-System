# Word Embeddings

## Status
Complete

## Objective
Convert tokenized text into dense vector representations to capture semantic meanings for deep learning models.

## Inputs
- `processed_text` (from the NLP handoff dataset) — tokenized via `.split()`, vocabulary built from the **train split only**.
- `embedding` column (from the NLP handoff dataset) — precomputed spaCy `en_core_web_md` `doc.vector`, pipe-delimited string.

## Outputs
Two coexisting embedding strategies, feeding different models (see Key Decisions):
- A trainable `nn.Embedding` layer (100-dim, learned jointly with the LSTM/GRU) plus its vocabulary (`server/nlp/saved_models/vocab.json`).
- A cached `(N, 300)` float32 array of parsed spaCy vectors per split (`datasets/{train,validation,test}/embeddings_*.npy`), feeding the FFNN baseline.

## Implementation Summary
- `server/nlp/word_embeddings/embedding_utils.py`:
  - `EMBEDDING_DIM = 300` — names the `en_core_web_md` vector-length contract.
  - `parse_embedding_string()` / `parse_embedding_column()` — parse the `embedding` CSV column's `"0.12 | -0.4 | ..."` strings into numeric arrays. Vectorized, called once per split and cached to `.npy` (never re-parsed per epoch).
- `server/nlp/feature_engineering/features.py` (`FeatureEngineer`, completed this phase — was a stub with `build_vocab()` as a literal `pass`):
  - `build_vocab()` — `Counter` over train-split tokens, keeps the `vocab_size - 2` most common, indices start at 2 (0=`<PAD>`, 1=`<UNK>`, matching `nn.Embedding(padding_idx=0)`).
  - `save_vocab()` / `load_vocab()` — JSON persistence so training and evaluation/inference load the exact same vocabulary (the vocab-layer equivalent of "preprocessing must be identical at train and inference time").
  - `sequence_to_integers` / `pad_sequence` / `prepare_features` — pre-existing, unchanged.
- `server/nlp/training/prepare_data.py` — orchestrates both: builds+saves the vocab from the train split, and calls `parse_embedding_column()` per split.

## Key Decisions & Rationale
- **Two embedding strategies, not one, and this is deliberate, not redundant.** The FFNN baseline reads the precomputed spaCy `embedding` column — it's a bag-of-words average and can't represent word order regardless of which vectors feed it, so there's no benefit to training embeddings for it. The LSTM/GRU need order-sensitive, task-tuned representations, so they use a randomly-initialized `nn.Embedding` trained jointly with the rest of the network on `processed_text`. See `docs/shared_decisions.md` (framework/model-combination entry) and the NLP handoff doc, which flagged this distinction up front.
- **Vocabulary built from the train split only.** Validation/test never influence the vocabulary, avoiding label/vocab leakage across the split boundary.
- **`max_sequence_length` chosen from data, not guessed.** Train-split `processed_text` token counts: mean 94.9, median 68, 95th percentile 283, max 2,845. Set to the 95th percentile (283) — covers the large majority of complaints without padding every batch out to the 2,845-token outlier.
- **Static, not dynamic, padding.** Every sequence is padded/truncated to a fixed `max_sequence_length` up front rather than per-batch. Simpler for v1; dynamic per-batch padding via `pack_padded_sequence`-friendly bucketing is a documented Open Item, not a correctness issue (the LSTM/GRU models still use `pack_padded_sequence` with true lengths internally so padding timesteps aren't processed as real tokens — see `docs/model_architecture.md`).
- **0=PAD, 1=UNK convention** fixed across `FeatureEngineer` and the `nn.Embedding(padding_idx=0)` layers in `server/nlp/model_architecture/base.py`, so padding never gets a learned embedding.

## Results / Metrics
- Vocabulary: 20,000 tokens (cap), built from 159,960 train-split complaints.
- Validation-split OOV rate against the train-built vocab: **0.60%** (11,201 / 1,878,264 tokens) — low, as expected given the 20K cap and CFPB's fairly repetitive complaint vocabulary.
- `max_sequence_length` = 283 tokens.
- Parsed spaCy embeddings: `(159960, 300)` / `(19995, 300)` / `(19995, 300)` for train/validation/test, all non-null.

## Open Items / TODO
- Dynamic per-batch padding (`pack_padded_sequence`-style bucketing at the DataLoader/collate level) as a training-speed optimization — not needed for correctness, since the model already ignores padding timesteps internally.
- Possible future pretrained-embedding initialization (e.g. GloVe) for the LSTM/GRU `nn.Embedding` layer instead of random init — not pursued for v1 to avoid an external download dependency; current random-init + joint training already reached working accuracy (see `docs/model_architecture.md`).

## Changelog
- 2026-09-25 — Resolved the live-inference gap flagged above:
  `NLPPipeline.process(text, include_embedding=True)` now computes the 300-dim
  spaCy vector for single complaints, so the FFNN can serve live predictions.
  Off by default because only the FFNN needs it — the LSTM/GRU read token
  sequences — and it costs an extra spaCy pass per complaint.
- 2026-09-25 — Implemented both embedding strategies (static spaCy vectors for FFNN, trainable vocab/embedding for LSTM/GRU) and completed the `FeatureEngineer` stub. Verified against the full 199,950-row dataset via `server/nlp/training/prepare_data.py`.
- 2026-09-05 — scaffold created
