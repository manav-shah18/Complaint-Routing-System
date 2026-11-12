#!/usr/bin/env bash
# Runs every training experiment the project reports on, one at a time
# (single GPU — running them in parallel would just make each slower).
#
# Order matters: the department-only LSTM/GRU comparison comes first, then
# the multi-task variants, then the optimizer ablation on the cheap FFNN
# baseline. Re-running this reproduces every number in docs/evaluation.md.
set -e

echo "===== GRU (department-only) ====="
python -u -m server.nlp.training.train --model_type gru

echo "===== GRU (multi-task: department + urgency) ====="
python -u -m server.nlp.training.train --model_type gru --multi_task

echo "===== LSTM (multi-task: department + urgency) ====="
python -u -m server.nlp.training.train --model_type lstm --multi_task

echo "===== Optimizer ablation on FFNN baseline ====="
python -u -m server.nlp.training.train --model_type ffnn --optimizer sgd --lr 0.01
python -u -m server.nlp.training.train --model_type ffnn --optimizer rmsprop --lr 0.001

echo "===== All experiments complete ====="
