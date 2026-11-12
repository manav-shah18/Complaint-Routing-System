# Model Architecture

## Status
Complete

## Objective
Design and implement the deep learning models for classification, covering FFNN baseline, LSTM, GRU, and a multi-task head (department + urgency).

## Inputs
- **FFNN**: the precomputed 300-dim spaCy `embedding` column (see `docs/word_embeddings.md`).
- **LSTM / GRU**: padded integer token sequences built from `processed_text`
  via `FeatureEngineer` (vocab 20,000; `max_sequence_length` 283).

## Outputs
A `ModelOutput` dataclass from every model:
- `department_logits` — `(B, 8)`, one per department in `server/nlp/labels/taxonomy.py`.
- `urgency_logits` — `(B, 3)` for multi-task models, `None` otherwise.
- `extra["attention_weights"]` — `(B, T)` for LSTM/GRU, used by the UI to
  show which words drove the decision.

## Implementation Summary
- `server/nlp/model_architecture/base.py`
  - `ModelOutput` — the shared return contract, so training, evaluation,
    the prediction service and routing code never branch on architecture.
  - `RecurrentClassifier` — the shared trunk for both sequence models:
    `nn.Embedding(vocab, 100, padding_idx=0)` → bidirectional RNN(100→128)
    → `AdditiveAttention` → dropout → department head (`256→8`) and, when
    `multi_task=True`, an urgency head (`256→3`).
    Sequences are run through `pack_padded_sequence` with their true
    lengths so padding timesteps are never processed as real tokens.
- `server/nlp/model_architecture/attention.py` — `AdditiveAttention`, shared by
  LSTM and GRU rather than written twice. Masks padding to `-inf` before
  the softmax so padded positions get zero attention.
- `server/nlp/model_architecture/ffnn_model.py` — `FFNNClassifier`:
  `Linear(300,256) → ReLU → Dropout → Linear(256,128) → ReLU → Dropout →
  Linear(128,8)`. Department-only.
- `server/nlp/model_architecture/lstm_model.py` / `gru_model.py` —
  `LSTMClassifier` / `GRUClassifier`, thin subclasses that only fix
  `rnn_cls` to `nn.LSTM` / `nn.GRU`. All shared logic lives in `base.py`.

## Key Decisions & Rationale
- **Framework is PyTorch** — see `docs/shared_decisions.md`.
- **Architectures chosen: FFNN baseline + LSTM + GRU + multi-task head.**
  - The FFNN trains in ~6 minutes on the already-computed spaCy vectors,
    which made it the cheapest possible end-to-end correctness check
    before committing to sequence models.
  - LSTM and GRU read actual word order through a trainable embedding
    layer. This is the whole point for complaint text: a bag-of-vectors
    average cannot distinguish "did not receive my refund" from "received
    my refund". The measured gap confirms it — see Results.
  - Both were trained department-only first, on identical settings, so the
    LSTM-vs-GRU comparison is fair; the multi-task urgency head was then
    added to the winner.
- **AlexNet / Inception / ResNet excluded.** These are CNN architectures
  whose inductive bias is 2D spatial locality over a pixel grid. Complaint
  text has no such structure, so using them means inventing an artificial
  2D reshaping of a token sequence — real implementation complexity with
  no reason to expect it to beat a sequence model on this task. Recorded
  in `docs/shared_decisions.md`.
- **Vanilla RNN excluded.** Its vanishing-gradient weakness on long
  sequences (these complaints average 95 tokens, 95th percentile 283) is
  precisely what LSTM and GRU were invented to fix. Training one to
  demonstrate a known failure was judged lower value than training both
  fixes and comparing them.
- **Bidirectional.** Complaint meaning depends on both directions (an
  early "I never authorized" governs a much later clause). This also
  matches the "BiLSTM/BiGRU" the NLP phase already anticipated in
  `server/nlp/semantic/semantic_model.py`'s docstring.
- **Attention as the interpretability signal, not gate activations.** The
  UI needs to show *why* the model routed a complaint somewhere. Attention
  weights are per-token, cheap, and already needed for pooling. Raw
  LSTM/GRU gate activations would require abandoning PyTorch's fused
  cuDNN kernels for a manual per-timestep loop — far slower, for a signal
  that is harder to explain to a user.
- **The FFNN stays department-only.** It is a baseline for comparison, not
  a candidate for the multi-task head.
- **Models return raw logits; softmax happens in the prediction service.**
  Standard PyTorch practice — `CrossEntropyLoss` expects logits, and it
  keeps the numerically-stable path inside training.

## Results / Metrics
Validation department macro-F1 (the primary metric — see
`docs/evaluation.md` for why, and for full test-set numbers):

| Model | Val accuracy | Val macro-F1 |
|---|---|---|
| FFNN baseline (spaCy vectors) | 0.7366 | 0.6658 |
| LSTM (department-only) | 0.8523 | 0.8092 |
| GRU (department-only) | 0.8533 | 0.8111 |
| LSTM multi-task | 0.8505 | **0.8126** |
| GRU multi-task | 0.8499 | 0.8102 (urgency **0.8753**) |

The sequence models beat the FFNN baseline by roughly **+14 macro-F1
points**, which is the concrete evidence for the word-order argument above.

LSTM and GRU finish within noise of each other on department (their ranking
flips between validation and test), but the GRU's urgency head is clearly
stronger (0.8753 vs 0.8408). The served system therefore takes department
from the LSTM and urgency from the GRU - see `docs/evaluation.md`.

## Open Items / TODO
- Attention is single-head additive attention. Multi-head or a small
  transformer encoder would likely improve accuracy further, at the cost
  of training time and a heavier explanation to present in the UI.
- Hidden size (128) and embedding dim (100) were set to sensible defaults
  and not systematically searched.

## Changelog
- 2026-09-25 — FFNN, LSTM and GRU implemented with a shared `ModelOutput`
  contract and shared `RecurrentClassifier` trunk; multi-task urgency head
  added; attention exposed for the UI explanation panel.
- 2026-09-05 — scaffold created
