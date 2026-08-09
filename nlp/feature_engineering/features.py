from typing import List, Dict, Any

class FeatureEngineer:
    """
    Handles converting processed text/tokens into numerical representations 
    that can be consumed by the Deep Learning pipeline later.
    """
    def __init__(self, vocab_size: int = 10000, max_sequence_length: int = 100):
        self.vocab_size = vocab_size
        self.max_sequence_length = max_sequence_length
        self.vocab: Dict[str, int] = {}
        # 0 is usually reserved for padding, 1 for UNK
    
    def build_vocab(self, tokens_list: List[List[str]]):
        """Placeholder for vocabulary building logic over a dataset."""
        pass
        
    def sequence_to_integers(self, tokens: List[str]) -> List[int]:
        """Converts a sequence of string tokens to integer indices."""
        # Dummy integer conversion (returns 1 for Unknown if not in vocab)
        return [self.vocab.get(token, 1) for token in tokens]
        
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
