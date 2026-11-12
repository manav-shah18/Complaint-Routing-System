"""
LSTM department/urgency classifier. Trainable nn.Embedding (built from the
processed_text vocabulary — nlp/feature_engineering/features.py) feeding a
bidirectional LSTM, distinct from the FFNN's static spaCy embedding input:
this model reads actual word order, which a bag-of-vectors average cannot.

All encoder/attention/head logic lives in RecurrentClassifier
(nlp/model_architecture/base.py) — this class only fixes rnn_cls=nn.LSTM.
"""

import torch.nn as nn

from server.nlp.model_architecture.base import RecurrentClassifier


class LSTMClassifier(RecurrentClassifier):
    def __init__(self, vocab_size: int, **kwargs):
        super().__init__(rnn_cls=nn.LSTM, vocab_size=vocab_size, **kwargs)
