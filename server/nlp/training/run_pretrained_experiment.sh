#!/usr/bin/env bash
# Does initialising the embedding layer from pretrained vectors beat random
# init? Run after run_improvement_experiments.sh, never alongside it - this is
# a 4GB laptop GPU and concurrent jobs starve each other.
#
# Build the matrix first (once):
#   python -m server.nlp.word_embeddings.pretrained
#
# Baseline to beat: gru_multitask, validation dept macro-F1 0.8102 /
# urgency 0.8753 (100-dim randomly initialised embeddings).
#
# Note the embedding dimension differs (300 vs 100) because that is spaCy's
# vector size, so this compares "pretrained 300-dim" against "random 100-dim"
# rather than isolating the pretraining alone. The random-300 control below
# separates the two effects.
set -e
cd "$(dirname "$0")/../../.."

echo "===== 1/2 GRU multi-task, pretrained 300-dim embeddings ====="
python -u -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \
    --pretrained-embeddings --embedding-dim 300 --suffix pretrained

echo "===== 2/2 Control: GRU multi-task, RANDOM 300-dim embeddings ====="
echo "Without this control, any gain could just be the larger embedding size."
python -u -m server.nlp.training.train --model_type gru --multi_task --dynamic-padding \
    --embedding-dim 300 --suffix rand300

echo "===== PRETRAINED EXPERIMENT DONE ====="
