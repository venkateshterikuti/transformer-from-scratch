from pathlib import Path
import torch
from typing import Tuple


class TinyDataset:
    def __init__(self, text_path: str, tokenizer, context: int, batch: int, device: str):
        text = Path(text_path).read_text(encoding='utf-8')
        self.tok = tokenizer.build(text)
        ids = torch.tensor(self.tok.encode(text), dtype=torch.long)
        n = int(0.9 * len(ids))
        self.train_ids = ids[:n]
        self.val_ids = ids[n:]
        self.context = context
        self.batch = batch
        self.device = torch.device(device)

    def _sample(self, source: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if len(source) <= self.context + 1:
            # pad by repeating if too short
            repeat = (self.context + 2 + len(source) - 1) // max(1, len(source))
            source = source.repeat(repeat)
        ix = torch.randint(0, len(source) - self.context - 1, (self.batch,), device=self.device)
        x = torch.stack([source[i : i + self.context] for i in ix])
        y = torch.stack([source[i + 1 : i + self.context + 1] for i in ix])
        return x.to(self.device), y.to(self.device)

    def train_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._sample(self.train_ids)

    def val_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._sample(self.val_ids)
