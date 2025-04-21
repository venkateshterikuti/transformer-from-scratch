from __future__ import annotations

from pathlib import Path
from typing import Tuple
import numpy as np
import torch


class TokenMemmapDataset:
    """Memory-mapped token dataset for large corpora."""

    def __init__(self, bin_path: str | Path, context: int, batch: int, device: str | torch.device):
        self.path = Path(bin_path)
        if not self.path.exists():
            raise FileNotFoundError(f"Token file not found: {bin_path}")
        self.tokens = np.memmap(self.path, dtype=np.uint16, mode='r')
        if len(self.tokens) <= context + 1:
            raise ValueError("Token file too small for given context length")
        self.context = context
        self.batch = batch
        self.device = torch.device(device)

    def _sample(self) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.tokens) - self.context - 1
        ix = np.random.randint(0, max_start, size=self.batch)
        x = np.stack([self.tokens[i : i + self.context] for i in ix], axis=0)
        y = np.stack([self.tokens[i + 1 : i + self.context + 1] for i in ix], axis=0)
        # convert to torch.long for embedding lookup
        xt = torch.from_numpy(x.astype(np.int64, copy=False)).to(self.device)
        yt = torch.from_numpy(y.astype(np.int64, copy=False)).to(self.device)
        return xt, yt

    def train_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._sample()

    def val_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._sample()
