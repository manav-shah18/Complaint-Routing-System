import json
from collections import Counter
from typing import List, Dict, Any

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


class FeatureEngineer:
    """
    Handles converting processed text/tokens into numerical representations
    that can be consumed by the Deep Learning pipeline later.
    """
    def __init__(self, vocab_size: int = 10000, max_sequence_length: int = 100):
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.vocab: Dict[str, int] = {}
        self.index_to_token: Dict[int, str] = {}
        # 0 is reserved for padding, 1 for UNK (matches nn.Embedding(padding_idx=0))

    def build_vocab(self, tokens_list: List[List[str]]) -> None:
        """
        Build a token -> integer vocabulary from a dataset of tokenized texts.

        Must be called on the TRAINING split only (see nlp/training/prepare_data.py)
        so validation/test never leak vocabulary the model wasn't trained on.
        Keeps the vocab_size - 2 most common tokens; everything else maps to UNK
        at lookup time via sequence_to_integers.
        """
        counter = Counter()
        for tokens in tokens_list:
            counter.update(tokens)

        self.vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token, _count in counter.most_common(self.vocab_size - 2):
            self.vocab[token] = len(self.vocab)

        self.index_to_token = {idx: token for token, idx in self.vocab.items()}

    def save_vocab(self, path: str) -> None:
        """Persist the vocab so training and inference/evaluation use the identical mapping."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"vocab_size": self.vocab_size, "max_sequence_length": self.max_sequence_length, "vocab": self.vocab},
                f,
            )

    @classmethod
    def load_vocab(cls, path: str) -> "FeatureEngineer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        fe = cls(vocab_size=data["vocab_size"], max_sequence_length=data["max_sequence_length"])
        fe.vocab = data["vocab"]
        fe.index_to_token = {idx: token for token, idx in fe.vocab.items()}
        return fe

    def sequence_to_integers(self, tokens: List[str]) -> List[int]:
        """Converts a sequence of string tokens to integer indices."""
        return [self.vocab.get(token, 1) for token in tokens]  # 1 = UNK
        
    def pad_sequence(self, sequence: List[int]) -> List[int]:
        """Pads or truncates an integer sequence to the max sequence length."""
        if len(sequence) >= self.max_sequence_length:
            return sequence[:self.max_sequence_length]
        return sequence + [0] * (self.max_sequence_length - len(sequence))
        
    def prepare_features(self, tokens: List[str]) -> Dict[str, Any]:
        """Main method to prepare features for a single tokenized input."""
        seq = self.sequence_to_integers(tokens)
        padded_seq = self.pad_sequence(seq)
        return {
            "sequence": padded_seq,
            "length": len(tokens)
        }
