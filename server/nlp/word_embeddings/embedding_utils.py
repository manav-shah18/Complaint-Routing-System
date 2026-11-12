"""
Word Embeddings phase.

Two distinct embedding strategies coexist in this project on purpose, per
docs/word_embeddings.md:

1. **Static spaCy embeddings** (this file): the `embedding` column already
   computed by the NLP/Semantic Analysis phase (nlp/semantic/semantic_model.py)
   is a 300-dim `en_core_web_md` doc.vector per complaint, stored in the
   final CSV as a "|"-delimited string of floats. This module parses that
   column back into a numeric array. It feeds the FFNN baseline only.
2. **Trainable embeddings** (nlp/feature_engineering/features.py +
   nlp.model_architecture's LSTM/GRU `nn.Embedding` layers): a vocabulary
   built from `processed_text` and a randomly-initialized embedding matrix
   learned jointly with the LSTM/GRU during training. This is what actually
   captures word order and is the "own trained embedding layer" the NLP
   handoff doc flagged as separate from the spaCy column.

Not redundant with each other: the FFNN can't read word order regardless of
which embedding feeds it (it just averages), so it uses the cheap
precomputed spaCy vector; the sequence models need order-sensitive,
task-tuned embeddings, so they train their own.
"""

import numpy as np
import pandas as pd

EMBEDDING_DIM = 300


def parse_embedding_string(s: str) -> np.ndarray:
    """Parse one "0.12 | -0.4 | ..." row into a (300,) float32 array."""
    return np.array([float(x) for x in s.split(" | ")], dtype=np.float32)


def parse_embedding_column(series: pd.Series) -> np.ndarray:
    """Vectorized parse of the full `embedding` column to an (N, 300) array.

    Call this once per dataset split and cache the result to a .npy file
    (see nlp/training/prepare_data.py) — parsing ~200K pipe-delimited
    strings is not something to repeat per epoch or per __getitem__.
    """
    # regex=False is required: " | " would otherwise be parsed as the regex
    # alternation "space OR space" (the bare "|" is a regex metachar), which
    # silently splits on every space instead of the literal " | " delimiter.
    split = series.str.split(" | ", regex=False)
    arr = np.array(split.tolist(), dtype=np.float32)
    if arr.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected {EMBEDDING_DIM}-dim embeddings, got shape {arr.shape}. "
            "Was this column produced by a different spaCy model?"
        )
    return arr
