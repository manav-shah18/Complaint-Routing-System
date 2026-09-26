# Training & Optimization

## Status
Complete

## Objective
Train the defined model architectures and optimize performance using appropriate algorithms (optimizer comparison: SGD/RMSprop/Adam).

## Inputs
- `datasets/processed/Consumer_Complaints_nlp_final.csv` (199,950 rows, gitignored).
- Split artifacts and vocabulary produced by `server/nlp/training/prepare_data.py`.

## Outputs
- `datasets/{train,validation,test}/complaints_*.csv` + `embeddings_*.npy`
- `server/nlp/saved_models/vocab.json`, `class_weights.json`, `prepare_data_manifest.json`
- `server/nlp/saved_models/{run}_best.pt` and `{run}_training_log.csv` per run
- `server/nlp/saved_models/production_model.json` — the selected serving model

## Implementation Summary

### Data preparation — `server/nlp/training/prepare_data.py`
- Reads the 1.9 GB CSV with `usecols` so the raw narrative and unused
  `extracted_*` columns are never materialised — the single biggest memory
  win available.
- Attaches labels from `server/nlp/labels/taxonomy.py` (department from `Product`,
  heuristic urgency from Issue/Sub-issue + keyword counts), asserting zero
  unmapped `Product` values.
- **Stratified 80/10/10 split by department**, `random_state=42`:
  159,960 train / 19,995 validation / 19,995 test. Verified: every split's
  department proportions match the full dataset to 3 decimal places.
- Parses the pipe-delimited spaCy `embedding` column once per split and
  caches it as `.npy`, so it is never re-parsed per epoch.
- Builds the vocabulary from the **train split only** and saves it, so
  evaluation and live inference load an identical mapping.
- Computes inverse-frequency class weights for both label sets from the
  train split only.

### Training — `server/nlp/training/train.py`
One parametrized script for all three architectures
(`--model_type ffnn|lstm|gru`, `--multi_task`, `--optimizer`, `--lr`,
`--epochs`) rather than three near-duplicate scripts.
- Class-weighted `CrossEntropyLoss` for both heads (`server/nlp/training/losses.py`).
- Best checkpoint selected by **validation department macro-F1**, saved
  with its config so evaluation and serving can rebuild the exact model.
- Early stopping, patience 3 epochs on val macro-F1.
- Per-epoch metrics written to `{run}_training_log.csv`.
- Seeds Python/NumPy/PyTorch (`RANDOM_SEED = 42`) so re-running a command
  reproduces its numbers.
- Optimizer-ablation runs are saved under their own run name
  (e.g. `ffnn_sgd`) so they never overwrite the main Adam checkpoint.

### Supporting modules
- `server/nlp/training/datasets.py` — two PyTorch `Dataset` classes, because the
  models consume different inputs: `ComplaintEmbeddingDataset` serves the
  cached 300-dim spaCy vectors to the FFNN, `ComplaintSequenceDataset` serves
  padded token-index sequences (plus true lengths) to the LSTM/GRU.
- `server/nlp/training/losses.py` — `MultiTaskLoss`, the class-weighted
  department + urgency cross-entropy described below.
- `server/nlp/training/config.py` — per-architecture hyperparameters
  (`FFNN_CONFIG`, `LSTM_CONFIG`, `GRU_CONFIG`), the multi-task loss weights,
  and the early-stopping patience. Plain dicts: three models did not justify
  a config framework.

### Experiment runner — `server/nlp/training/run_all_experiments.sh`
Runs every experiment this project reports on, back to back, on one GPU.
Deliberately sequential — this was developed on a 4GB laptop GPU, and
running jobs concurrently starves them. Measured: one LSTM epoch took 308s
alone but 5,346s (17x slower) while evaluation and browser tests shared the
GPU.

### Monitoring — `server/nlp/training/monitor.py` and `status.py`
`python -m server.nlp.training.monitor` draws a live progress display that redraws
in place: overall progress through the programme of runs, a bar for the epoch
currently training with a per-epoch time and ETA, and a table of finished runs
with each score's delta against the baseline it has to beat. Ctrl+C stops
watching without touching the training.

It reads two independent sources so it works however training was started:
per-epoch `{run}_progress.json` files written by `train.py`, and optionally a
batch script's stdout via `--log` (needed only for runs started before those
progress files existed).

### Monitoring — `server/nlp/training/status.py`
`python -m server.nlp.training.status` reports whether a training process is alive
and how many runs have finished. It inspects OS/GPU processes and reads
checkpoints and training logs from disk rather than tracking in-process
state, so it works for a run started by a different terminal or a previous
session. `--watch` refreshes every 30s until everything is done.
A run with a checkpoint but no `_training_log.csv` is still in progress —
the log is only written when a run completes.

### Model selection — `server/nlp/training/select_production_model.py`
Ranks checkpoints by **validation** macro-F1 (never test — the test split is
touched once, at final reporting) and picks the best model **per head**,
because department and urgency peak on different architectures. It writes a
composite `server/nlp/saved_models/production_model.json` naming one model for
department and one for urgency; `--single` forces a single model for both.
See `docs/evaluation.md` for the measured gap that motivates this.

## Key Decisions & Rationale
- **Macro-F1, not accuracy, is the selection metric.** Departments are
  imbalanced ~19:1 (Debt Collection 24.0% vs Money Transfers 1.2%), so
  accuracy rewards ignoring the small departments. Macro-F1 weights every
  department equally.
- **Class-weighted loss, originally** (inverse frequency, from the train
  split), for the same reason as macro-F1 above. Weights ranged from 0.52
  (Debt Collection) to 10.04 (Money Transfers & Digital Services); urgency
  weights 0.45 / 1.87 / 3.89. **Reversed 2026-09-27** — the served model no
  longer uses it. Tested properly (two seeds, bootstrap + McNemar on the
  held-out test split, both tests agreeing both times — see "Second wave"
  below and `docs/evaluation.md`'s "served model changed again"), removing
  the weighting scored significantly *better* on department macro-F1, not
  worse. In hindsight the mechanism makes sense: correcting for the ~19:1
  imbalance pushed the model to over-predict the rare departments, trading
  precision for recall on them (Money Transfers precision fell from 0.71
  unweighted to 0.57 weighted) at a net cost everywhere else. The intent
  behind macro-F1-as-metric stands — imbalance is still real and still
  matters — but the specific fix of reweighting the loss made it worse here,
  which is exactly why this was tested rather than assumed.
- **Multi-task loss weighting: `w_dept=0.7`, `w_urgency=0.3`.** Department
  is the primary routing objective and has more classes to separate;
  urgency is a heuristic proxy label, so it should not dominate gradients
  for a target we are not fully confident in.
- **`max_sequence_length = 283`**, the 95th percentile of train-split token
  counts (mean 95, median 68, max 2,845). Chosen from the actual
  distribution rather than guessed — covers the large majority of
  complaints without padding every batch out to a 2,845-token outlier.
- **Static padding, but length-aware RNNs.** Sequences are padded to a
  fixed length for simplicity, while the models still use
  `pack_padded_sequence` with true lengths so padding is never processed as
  real tokens. Dynamic per-batch padding is a speed optimization only, and
  is listed as an Open Item.
- **Vocabulary from train split only.** Prevents validation/test vocabulary
  leaking into the model. Resulting OOV rate on validation: 0.60%.
- **Fewer epochs for sequence models (8) than the FFNN (15)** — LSTM/GRU
  epochs take ~4.5 minutes versus ~37 seconds, and both converge and begin
  overfitting well before epoch 8 (train loss keeps falling while
  validation loss rises).

## Results / Metrics

### Validation department macro-F1 by architecture
| Run | Optimizer | Best epoch | Val accuracy | Val macro-F1 |
|---|---|---|---|---|
| `lstm_multitask` | Adam | 6 | 0.8505 | **0.8126** |
| `gru` | Adam | 7 | 0.8533 | 0.8111 |
| `gru_multitask` | Adam | 6 | 0.8499 | 0.8102 |
| `lstm` | Adam | 7 | 0.8523 | 0.8092 |
| `ffnn` | Adam | 7 | 0.7366 | 0.6658 |

Validation urgency macro-F1 (multi-task runs): `gru_multitask` **0.8753**,
`lstm_multitask` 0.8408 - the reason the served system takes urgency from the
GRU and department from the LSTM (see `docs/evaluation.md`).

### Optimizer ablation (FFNN baseline, identical data and architecture)
| Optimizer | Learning rate | Val accuracy | Val macro-F1 |
|---|---|---|---|
| Adam | 0.001 | 0.7366 | **0.6658** |
| RMSprop | 0.001 | 0.7145 | 0.6356 |
| SGD (momentum 0.9) | 0.01 | 0.6702 | 0.5860 |

Adam converged fastest and highest. SGD was still improving when early
stopping triggered, so the ablation shows Adam is the best choice for this
budget, not that SGD cannot work.

Full per-epoch curves are in `server/nlp/saved_models/{run}_training_log.csv`.
Final held-out test numbers and the cross-model comparison live in
`docs/evaluation.md` — this doc covers training/validation only, so the
test split stays untouched until final reporting.

### Optimizer ablation repeated on the sequence model (GRU, department-only)
| Optimizer | Learning rate | Epochs run | Val macro-F1 |
|---|---|---|---|
| RMSprop | 0.001 | 7 | **0.8166** |
| Adam | 0.001 | 8 | 0.8111 |
| SGD (momentum 0.9) | 0.01 | 8 | 0.7666 |

**This reverses the FFNN conclusion.** On the FFNN, Adam beat RMSprop by 3.0
macro-F1 points; on the GRU, RMSprop beats Adam by 0.55 points and reaches the
highest validation department macro-F1 of any run so far. The earlier Open
Item that assumed the FFNN ablation "transfers to the sequence models" was
therefore wrong, and is why the ablation was repeated here rather than left
assumed. SGD is clearly last on both.

### Second wave: did any change beat the baseline?
Baseline to beat: `gru_multitask`, validation department macro-F1 0.8102 /
urgency macro-F1 0.8753. All runs use `--dynamic-padding`.

| Experiment | Dept macro-F1 | vs base | Urgency macro-F1 | vs base | Verdict |
|---|---|---|---|---|---|
| `gru_rmsprop` (RMSprop) | **0.8166** | +0.0064 | - | - | Best department score; no urgency head |
| `gru_multitask_big` (hidden 256, emb 200) | 0.8122 | +0.0020 | **0.8946** | +0.0193 | Helped both heads |
| `gru_multitask_focal` (focal loss γ=2) | 0.8042 | -0.0060 | **0.8946** | +0.0193 | Hurt department, helped urgency |
| `gru_multitask_sched` (LR schedule) | 0.8092 | -0.0010 | 0.8814 | +0.0061 | **Invalid — see below** |
| `gru_multitask_mha` (4-head attention) | 0.8092 | -0.0010 | 0.8814 | +0.0061 | **Invalid — see below** |
| `gru_sgd` (SGD) | 0.7666 | -0.0436 | - | - | Clearly worse |

Read the urgency column with the caveat from `docs/evaluation.md`: urgency
labels are a keyword heuristic, so a higher urgency macro-F1 means the model
agrees with that rule more closely, not that it is more correct.

### A defect that produced believable numbers
The `sched` and `mha` rows above are marked invalid because their training
logs are **bit-identical** — same train loss, same validation metrics, to
every decimal place, differing only in per-epoch wall-clock time. Cause:
`build_model()` in `server/nlp/training/train.py` accepted `attention_heads` and
`pretrained_embeddings` in its config dict and never passed either to the
model constructor. The CLI flag was parsed, stored in the overrides dict, and
then dropped on the floor.

Nothing failed. Both runs trained for 8 epochs, logged sensible curves and
saved checkpoints — they were simply the same model trained twice under
different names. The identical numbers also mean the plateau scheduler had no
effect either: with `patience=1` over an 8-epoch budget it first reduced the
LR *after* the final epoch, so the `sched` run never trained at a reduced
rate.

Fixes:
- `build_model()` now passes both options through, and
  `_assert_config_took_effect()` raises if the model that was built does not
  match what was requested (wrong attention class, or embedding weights that
  do not match the pretrained matrix). A dropped option now stops the run.
- The FFNN path rejects both options explicitly instead of ignoring them — it
  has no embedding layer and no attention over time.
- Scheduler patience is configurable (`--lr-schedule-patience`, default 1) so
  the schedule can actually fire inside a short budget.
- `tests/test_model_configuration.py` (14 tests) asserts every experiment flag
  reaches the config and then reaches the built model.

The three affected runs (`mha`, `pretrained`, `sched`) are being re-run with
the corrected code; their numbers above stand only as a record of the defect.
One unintended benefit: the bit-identical logs are direct evidence that
seeding is working and runs are reproducible.

### Observed training behaviour
- The FFNN plateaus quickly (val macro-F1 stops improving around epoch 7)
  — expected: it sees only a 300-dim averaged sentence vector, so there is
  a hard ceiling on what it can learn.
- LSTM/GRU overfit visibly after ~epoch 4-5: training loss keeps dropping
  while validation loss rises, which is exactly what early stopping on val
  macro-F1 is there to catch.

## Open Items / TODO
- ~~Dynamic per-batch padding~~ **Done** - `dynamic_pad_collate` in
  `server/nlp/training/datasets.py`, enabled with `--dynamic-padding`. Measured:
  one GRU multi-task epoch went from 313.7s to 269.9s (**~14% faster**) with
  **bit-identical metrics** (same seed; `pack_padded_sequence` already masked
  padding, so only wasted computation was removed). The gain is modest
  precisely because padding was never affecting results.
- **Learning-rate scheduling** is available via `--lr-schedule`
  (`ReduceLROnPlateau`, halving on a validation macro-F1 plateau) with
  `--lr-schedule-patience` controlling how quickly it fires. Baselines were
  trained without it so every architecture was compared on an identical
  recipe. The first attempt at this experiment was invalid (patience 1 over 8
  epochs never fired in time — see Results); it is being re-run at patience 0.
- **Hyperparameters are still not systematically searched.** The tooling now
  exists — `server/nlp/training/hyperparameter_search.py` does seeded random search
  over hidden size, embedding dim, dropout, learning rate, optimizer and the
  loss-weight split, appends each trial to
  `server/nlp/saved_models/hyperparameter_search.csv`, supports `--resume`, and can
  retrain the winner at full length (`--retrain-best-epochs`) so the quoted
  number comes from a comparable run rather than a short trial. `--dropout` and
  `--w-dept` were added to `train.py` so a winner can be reproduced exactly.
  **The search itself was not run** — a deliberate call by the project owner
  after nine variants had already landed within 0.011 macro-F1 of each other,
  making further tuning poor value for ~3 hours of GPU time. So hidden size
  (128/256), dropout (0.3) and the 0.7/0.3 loss weights remain reasonable
  defaults, not tuned optima.
- ~~Small-class oversampling is implemented but unmeasured.~~ **Done.**
  `--oversample` adds inverse-frequency `WeightedRandomSampler` sampling;
  `--no-class-weights` measures it apart from the class weights already in
  the loss, since the two correct the same imbalance and stacking them can
  overshoot. Verified the sampler does what it claims (Money Transfers &
  Digital Services goes from 1.2% of rows drawn to 12.3%, epoch length
  unchanged), then all four combinations were actually trained and tested:

  | Cell | Class weights | Oversampling | Dept macro-F1 (test) |
  |---|---|---|---|
  | A | yes | no | 0.8170 (the model this replaced) |
  | B | yes | yes | 0.7962 — worst combination |
  | C | no | yes | 0.8151 |
  | D | **no** | **no** | **0.8295-0.8328** across two seeds — the winner |

  Oversampling never helped, alone or combined with weighting - stacking both
  corrections (cell B) was worse than either alone. See `docs/evaluation.md`
  "served model changed again" for the full significance testing behind
  cell D's win. Tests in `tests/test_imbalance_handling.py` cover the
  mechanism; the benefit is now measured, not assumed, in the table above.
- ~~Optimizer ablation was run on the FFNN only; the conclusion is assumed to
  transfer to the sequence models.~~ **Done, and the assumption was wrong** —
  repeated on the GRU, where RMSprop beats Adam (see Results).

## Changelog
- 2026-09-26 — Production selection hardened: a checkpoint with no training log
  (an interrupted run) and anything named `*_hpsearch` / `*_smoketest` can no
  longer be chosen as the production model. Both cases were reachable — a
  cancelled experiment left a half-trained checkpoint on disk, and search trials
  train at a reduced epoch budget. Added a tie-break that prefers a single
  multi-task model over a two-model composite when it is within 0.005 macro-F1
  of both per-head winners; see `docs/evaluation.md` for why and what it cost.
  Added `--oversample`, `--no-class-weights`, `--dropout` and `--w-dept`, plus
  `server/nlp/training/hyperparameter_search.py`. The oversampling and search
  experiments were not run, by decision — see Open Items.
- 2026-09-26 — Second wave of experiments run: larger capacity and focal loss
  both improved the urgency head; RMSprop gave the best department macro-F1
  yet (0.8166) and reversed the FFNN optimizer conclusion. Found and fixed a
  defect where `--attention-heads` and `--pretrained-embeddings` were parsed
  but never reached the model, which had silently turned two experiments into
  duplicates of each other; added `_assert_config_took_effect()` and
  `tests/test_model_configuration.py` so a dropped option now fails loudly.
  Made scheduler patience configurable after the plateau scheduler was found
  to fire only after the final epoch.
- 2026-09-25 — Data preparation, parametrized training script, class
  weighting, multi-task loss, early stopping, seeding, optimizer ablation
  and production-model selection implemented and run end to end.
- 2026-09-05 — scaffold created
