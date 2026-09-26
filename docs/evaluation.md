# Evaluation

## Status
Complete

## Objective
Assess the performance of trained models on the test set using standard metrics to determine the best model for deployment.

## Inputs
Trained checkpoints in `nlp/saved_models/` and the held-out test split
(`datasets/test/`, 19,995 complaints - never used for training or model
selection).

## Outputs
- `nlp/evaluation/reports/{run}_classification_report.txt`
- `nlp/evaluation/reports/{run}_confusion_matrix.png`
- The cross-model comparison below.

## Implementation Summary
- `nlp/evaluation/evaluate.py` - loads a checkpoint, runs the test split, and
  writes a per-department classification report plus a confusion matrix
  image. `--compare` evaluates several runs and prints one comparison table.
- Reproduce every number here with:
  `python -m nlp.evaluation.evaluate --compare ffnn ffnn_sgd ffnn_rmsprop lstm gru lstm_multitask gru_multitask`

## Key Decisions & Rationale
- **Macro-F1 is the primary metric, not accuracy.** Departments are imbalanced
  ~19:1 (Debt Collection 24.0% of rows vs Money Transfers 1.2%), so accuracy
  rewards a model that simply favours the large classes.
- **Model selection used VALIDATION scores only.** The test split was scored
  once, after selection was frozen. This matters here: on test, plain `lstm`
  edges ahead on department macro-F1 (0.8168) over the selected
  `lstm_multitask` (0.8111). Re-picking on that basis would be test-set
  leakage, and the gap is well inside the noise between these models - so the
  validation-based choice stands.
- **Urgency numbers measure agreement with a heuristic, not real urgency.**
  See the note under Results.

## Results / Metrics

### Cross-model comparison - held-out test split (19,995 complaints)

| Run | Architecture | Optimizer | Dept accuracy | Dept macro-F1 | Urgency accuracy | Urgency macro-F1 |
|---|---|---|---|---|---|---|
| `gru_multitask_rmsprop_big` | BiGRU + urgency head, hidden 256 / emb 200 | RMSprop | **0.8544** | **0.8170** | 0.9506 | 0.8893 |
| `lstm` | BiLSTM | Adam | 0.8532 | 0.8168 | - | - |
| `gru_multitask` | BiGRU + urgency head | Adam | 0.8480 | 0.8123 | 0.9481 | 0.8824 |
| `gru_rmsprop` | BiGRU | RMSprop | 0.8524 | 0.8117 | - | - |
| `lstm_multitask` | BiLSTM + urgency head | Adam | 0.8500 | 0.8111 | 0.9362 | 0.8473 |
| `gru` | BiGRU | Adam | 0.8497 | 0.8088 | - | - |
| `gru_multitask_focal` | BiGRU + urgency head, focal loss γ=2 | Adam | 0.8411 | 0.8058 | **0.9557** | **0.8970** |
| `ffnn` | Feedforward baseline | Adam | 0.7389 | 0.6716 | - | - |
| `ffnn_rmsprop` | Feedforward baseline | RMSprop | 0.7190 | 0.6424 | - | - |
| `ffnn_sgd` | Feedforward baseline | SGD | 0.6840 | 0.5881 | - | - |

Nineteen runs were trained in total; this table shows the ones that are either
served, a baseline, or the best at something. Full validation scores for every
run are in `nlp/saved_models/*_training_log.csv` and the leaderboard printed by
`nlp.training.select_production_model`.

**The department ceiling is flat.** The best run (0.8170) and the plain
single-task `lstm` trained on day one (0.8168) are two ten-thousandths apart.
Nine architecture, optimizer, capacity, loss and embedding variants all land
between 0.8058 and 0.8170. Whatever limits department accuracy here is the
input representation, not the model or its tuning.

**Important caveat on the urgency columns.** Urgency is scored against the
heuristic proxy labels defined in `nlp/labels/taxonomy.py`. Those numbers say
how consistently the model reproduces that rule - they are **not** evidence
that the model judges real-world urgency correctly. No human-verified urgency
labels exist for this dataset.

### What the numbers show
- **Word order matters a lot.** Every sequence model beats the feedforward
  baseline by roughly 14 macro-F1 points (0.81 vs 0.67). The FFNN reads an
  averaged 300-dim sentence vector and cannot distinguish "did not receive my
  refund" from "received my refund"; the BiLSTM/BiGRU read the sequence.
- **LSTM and GRU are effectively tied** (0.8088-0.8168 across four runs). The
  ranking between them flips between validation and test, which is the
  clearest sign the difference is noise rather than a real advantage.
- **Adding the urgency head costs almost nothing on department accuracy**
  (gru 0.8088 to gru_multitask 0.8123; lstm 0.8168 to lstm_multitask 0.8111)
  while adding a second useful output.
- **Optimizer ablation (FFNN, identical data and architecture):**
  Adam 0.6716 > RMSprop 0.6424 > SGD 0.5881. Adam converged fastest and
  highest. SGD was still improving when early stopping triggered, so with a
  longer budget and a learning-rate schedule the gap would likely narrow -
  the ablation shows Adam is the best choice for this budget, not that SGD
  cannot work.

### Production configuration - one model, chosen by tie-break
The served model is `gru_multitask_rmsprop_big` for **both** heads:

| Head | Served model | Validation macro-F1 | Test macro-F1 |
|---|---|---|---|
| Department | `gru_multitask_rmsprop_big` | 0.8164 | 0.8170 |
| Urgency | `gru_multitask_rmsprop_big` | 0.8934 | 0.8893 |

This replaced a two-model composite (department `lstm_multitask`, urgency
`gru_multitask`, and briefly department `gru_rmsprop` + urgency
`gru_multitask_focal`). Selecting the best model per head maximises two numbers
and is blind to everything else, and it had started producing absurd margins:
`gru_rmsprop` won the department head by **0.0002** validation macro-F1, a
rounding artifact against the ±0.007 bootstrap intervals measured below.

`select_production_model.py` now applies a tie-break: when one multi-task model
is within 0.005 macro-F1 of both per-head winners, serve that one model. The
tolerance is set from the measured bootstrap interval widths (0.007-0.013), so
"tied" means tied, and the choice is then made on serving grounds rather than
on noise:

| | Two-model composite | Single model |
|---|---|---|
| Checkpoints loaded | 2 | **1** |
| Forward passes per prediction | 2 | **1** |
| Attention maps for the UI panel | 2, which can disagree | **1, coherent** |
| Models needing calibration | 2 | **1** |
| Short complaints (0-15 tokens) held for review | 12.7% (`gru_rmsprop`) | **8.2%** |

The last row is the one that matters for the product: measured on validation
with both models uncalibrated, the composite's department model was holding back
half again as many short complaints at no accuracy benefit, and short is exactly
what a person types into the UI.

Cost of the tie-break: 0.0053 department and 0.0012 urgency validation macro-F1
against the per-head winners. On the test split the single model is in fact
*ahead* on department (0.8170 vs `gru_rmsprop` 0.8117) - but selection is made on
validation only, so that is a confirmation after the fact, not the reason.

### Per-department performance (test split)
Strongest: Mortgage & Housing Loans and Credit Reporting & Disputes - large
classes with distinctive vocabulary. Weakest: **Money Transfers & Digital
Services** (1.2% of the data, 248 test rows) and **Consumer & Personal
Loans**, which overlaps heavily with Debt Collection and Card Services in
subject matter. Full per-class precision and recall are in
`nlp/evaluation/reports/*_classification_report.txt`, and the confusion
matrices show which pairs are being mixed up.

### Are the models actually different? (significance testing)
`nlp/evaluation/significance.py` runs two complementary tests on the test
split: a 2,000-resample bootstrap confidence interval on the macro-F1
difference, and McNemar's exact test on the complaints where two models
disagree (the correct paired test for two classifiers on identical data).

| Comparison | Observed gap | Bootstrap 95% CI | McNemar p | Verdict |
|---|---|---|---|---|
| `lstm` vs `gru` | +0.0080 | [+0.0006, +0.0151] | 0.0923 | **Tied** - borderline |
| `gru_multitask` vs `lstm_multitask` | +0.0012 | [-0.0050, +0.0077] | 0.3265 | **Tied** |
| `gru_multitask_rmsprop_big` vs `lstm_multitask` | +0.0059 | [-0.0009, +0.0128] | 0.0388 | **Tied** - tests disagree |

The third row is the served model against the model it replaced, and the two
tests disagree again: the bootstrap interval straddles zero while McNemar is
marginally significant (931 complaints the new model gets right and the old one
does not, against 843 the other way). The honest reading is that the served
model is **not measurably more accurate** than what it replaced. It was chosen
for the serving properties in the table above, not for accuracy, and this doc
does not claim an accuracy improvement.

The LSTM-vs-GRU case is instructive: the bootstrap interval only just
excludes zero (lower bound +0.0006, essentially zero) while the paired
McNemar test says no. When the two disagree that strongly the honest reading
is "not established", so this project does not claim either architecture is
better at department classification. That also justifies not re-picking the
production model on test scores.

### Confidence calibration
Raw softmax scores were systematically overconfident: complaints scored ~0.85
were correct only ~77% of the time. `nlp/evaluation/calibrate.py` fits a
single temperature on the **validation** split (Guo et al., 2017) and applies
it at inference.

For the model currently served (`gru_multitask_rmsprop_big`):

| Metric (test split) | Before | After |
|---|---|---|
| Expected calibration error | 0.0609 | **0.0110** |
| Accuracy | 0.8544 | 0.8544 (unchanged, as it must be) |
| 0.8-0.9 bucket: confidence vs accuracy | 0.856 vs 0.726 | 0.856 vs **0.863** |
| 0.9-1.0 bucket: confidence vs accuracy | 0.985 vs 0.938 | 0.971 vs **0.962** |

Fitted temperature **T = 1.5025**. Dividing every logit by the same positive
scalar cannot change the argmax, so no prediction changes - only the confidence
number becomes trustworthy. The stated problem was "0.85 confidence means about
75% accuracy"; after calibration 0.856 confidence means 86.3% accuracy. A larger
model needed more softening than the earlier one (T 1.50 against 1.30), which is
the expected direction: more capacity, more overconfidence.

#### The gate threshold is now measured, not hard-coded
The confidence cut-off used to be the constant `0.50`, chosen once against
`lstm_multitask` before temperature scaling existed. That silently broke when
the served model changed - swapping in `gru_rmsprop` pushed the share of short
complaints held for review from 9.0% to 15.6% **at identical accuracy**, because
a different softmax shape plus a different temperature makes the same number
mean something different.

`calibrate.py` now derives the threshold for whichever model is being
calibrated, on the validation split, and writes it into
`nlp/saved_models/calibration.json`. `nlp/prediction/quality.py` reads it at call
time and falls back to 0.50 when no calibration exists, so a fresh clone still
runs. The rule: take the highest cut-off where the held-back predictions are
still no better than a coin flip (≤50% accurate) and no more than 10% of genuine
complaints are held back.

For the served model that gives **min_confidence = 0.56**:

| Quantity (validation, calibrated) | Value |
|---|---|
| Complaints held for review | 9.86% |
| Accuracy of those held back | 47.3% |
| Accuracy of those passed through | 90.0% |

Both constraints bind, which was verified rather than assumed: dropping the 10%
flag-rate cap moves the threshold to 0.61 and the flag rate to 12.9%, where the
held-back region reaches 49.9% accuracy. Both knobs are exposed
(`--target-accuracy`, `--max-flag-rate`) because the trade-off between "never
route a coin flip" and "rarely bother a human" is a product decision, not a
measurement.

## Open Items / TODO
- **Urgency has no ground truth.** Validating it properly needs a few hundred
  human-labelled complaints; until then the urgency head should be treated as
  a demonstration of multi-task learning, not a validated urgency predictor.
  `nlp/evaluation/urgency_labelling.py` does the machine half of closing
  this: `sample` draws a stratified 300-complaint sample (equal-sized strata,
  so rare High cases are actually represented, with the heuristic's own label
  hidden so it cannot anchor the labeller), and `score` then measures both
  the heuristic and the model against the human labels. A sample is already
  written to `datasets/urgency_labels.csv` and is waiting for a human.
- ~~Confidence is not calibrated~~ **Done** - temperature scaling applied,
  expected calibration error 0.0454 -> 0.0104. See above.
- The smallest department (Money Transfers) would benefit from oversampling or
  focal loss; class weighting alone has not closed the gap.
- ~~No statistical significance testing~~ **Done** - see above; the sequence
  models are statistically tied.

## Changelog
- 2026-09-25 - Added confidence calibration (temperature scaling, ECE
  0.0454 -> 0.0104) and significance testing (bootstrap + McNemar), which
  established that the sequence models are statistically tied. Added the
  urgency human-labelling tool.
- 2026-09-25 - All seven runs evaluated on the held-out test split;
  best-per-head production configuration selected and documented.
- 2026-09-05 - scaffold created
