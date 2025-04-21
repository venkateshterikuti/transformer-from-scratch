from dataclasses import dataclass
from typing import Dict, List


@dataclass
class SimpleCharTokenizer:
    itos: Dict[int, str]
    stoi: Dict[str, int]

    @classmethod
    def build(cls, text: str) -> "SimpleCharTokenizer":
        """Build a simple character-level tokenizer from text."""
        chars = sorted(list(set(text)))
        stoi = {c: i for i, c in enumerate(chars)}
        itos = {i: c for c, i in stoi.items()}
        return cls(itos=itos, stoi=stoi)

    def encode(self, s: str) -> List[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: List[int]) -> str:
        return ''.join(self.itos[i] for i in ids)
