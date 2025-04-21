import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from miniformer.model import MiniTransformerLM
import torch


def test_shapes():
    model = MiniTransformerLM(vocab_size=50, d_model=128, n_layers=2, n_heads=4, context=64)
    x = torch.randint(0, 50, (2, 64))
    y = model(x)
    assert y.shape == (2, 64, 50)
