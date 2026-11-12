"""
GRU department/urgency classifier — same design as LSTMClassifier
(nlp/model_architecture/lstm_model.py), trained head-to-head against it to
decide which sequence architecture gets the multi-task retrofit
(docs/model_architecture.md).

All encoder/attention/head logic lives in RecurrentClassifier
(nlp/model_architecture/base.py) — this class only fixes rnn_cls=nn.GRU.
"""

import torch.nn as nn

from server.nlp.model_architecture.base import RecurrentClassifier


class GRUClassifier(RecurrentClassifier):
    def __init__(self, vocab_size: int, **kwargs):
        super().__init__(rnn_cls=nn.GRU, vocab_size=vocab_size, **kwargs)
