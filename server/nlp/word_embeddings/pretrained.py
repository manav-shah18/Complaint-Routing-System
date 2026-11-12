"""
Initialise the trainable embedding layer from pretrained word vectors
instead of random noise.

Why spaCy's vectors rather than GloVe
-------------------------------------
The open item asked for GloVe. `en_core_web_md` is already a dependency of
this project (NER and the sentence vectors use it) and ships 300-dimensional
word vectors trained on web text - the same kind of resource GloVe provides.
Using it avoids an ~800MB download for what is, for this experiment, an
equivalent signal. If GloVe specifically is ever needed, only
`build_embedding_matrix` has to change.

What this does
--------------
For every token in the trained vocabulary, look up its pretrained vector. Hit
-> copy it in; miss -> leave the random initialisation for that row. The
matrix is still trainable, so the model can move any vector it disagrees
with; pretrained values are a starting point, not a constraint.

PAD stays at exactly zero so `padding_idx` keeps working.

Usage:
    python -m server.nlp.word_embeddings.pretrained          # build and cache the matrix
"""

import os

import numpy as np

from server.nlp.feature_engineering.features import FeatureEngineer

SAVED_MODELS_DIR = "server/nlp/saved_models"
MATRIX_PATH = os.path.join(SAVED_MODELS_DIR, "pretrained_embeddings.npy")
PRETRAINED_DIM = 300


def build_embedding_matrix(vocab_path: str = None) -> np.ndarray:
    import spacy

    vocab_path = vocab_path or os.path.join(SAVED_MODELS_DIR, "vocab.json")
    fe = FeatureEngineer.load_vocab(vocab_path)

    nlp = spacy.load("en_core_web_md")

    rng = np.random.default_rng(42)
    # Small random values for tokens with no pretrained vector, matching the
    # scale PyTorch's nn.Embedding would have used.
    matrix = rng.normal(0.0, 0.1, size=(len(fe.vocab), PRETRAINED_DIM)).astype(np.float32)
    matrix[0] = 0.0  # PAD

    hits = 0
    for token, index in fe.vocab.items():
        if index == 0:
            continue
        lexeme = nlp.vocab[token]
        if lexeme.has_vector:
            matrix[index] = lexeme.vector
            hits += 1

    coverage = hits / max(1, len(fe.vocab) - 1)
    print(f"Vocabulary: {len(fe.vocab):,} tokens")
    print(f"Pretrained vectors found for {hits:,} ({coverage:.1%})")
    print(f"Remaining {len(fe.vocab) - 1 - hits:,} keep their random initialisation.")
    return matrix


def main():
    matrix = build_embedding_matrix()
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)
    np.save(MATRIX_PATH, matrix)
    print(f"\nSaved {matrix.shape} matrix to {MATRIX_PATH}")
    print("Train with it using:")
    print("    python -m server.nlp.training.train --model_type gru --multi_task "
          "--dynamic-padding --pretrained-embeddings --embedding-dim 300 --suffix pretrained")


if __name__ == "__main__":
    main()
