#!/usr/bin/env bash
# Second wave of experiments: does anything actually beat the baselines?
#
# Every run uses --dynamic-padding, which was measured to be ~14% faster with
# bit-identical metrics (same seed, and pack_padded_sequence already masked
# padding), so it does not affect comparability.
#
# Baselines to beat (validation department macro-F1 / urgency macro-F1):
#   gru            0.8111 / -
#   gru_multitask  0.8102 / 0.8753
#   lstm_multitask 0.8126 / 0.8408
#
# Sequential on purpose - this is a 4GB laptop GPU and concurrent jobs starve
# each other (measured: one epoch went from 308s to 5346s under contention).
set -e
cd "$(dirname "$0")/../../.."

echo "===== 1/6 GRU multi-task + LR schedule ====="
python -u -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \
    --lr-schedule --suffix sched

echo "===== 2/6 GRU multi-task + focal loss (small-class recall) ====="
python -u -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \
    --focal-gamma 2.0 --suffix focal

echo "===== 3/6 GRU multi-task + 4-head attention ====="
python -u -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \
    --attention-heads 4 --suffix mha

echo "===== 4/6 GRU multi-task + larger capacity (hidden 256, embedding 200) ====="
python -u -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \
    --hidden-dim 256 --embedding-dim 200 --suffix big

echo "===== 5/6 Optimizer ablation on the sequence model: GRU + SGD ====="
python -u -m server.nlp.training.train --model_type gru --dynamic-padding \
    --optimizer sgd --lr 0.01

echo "===== 6/6 Optimizer ablation on the sequence model: GRU + RMSprop ====="
python -u -m server.nlp.training.train --model_type gru --dynamic-padding \
    --optimizer rmsprop --lr 0.001

echo "===== IMPROVEMENT EXPERIMENTS DONE ====="
