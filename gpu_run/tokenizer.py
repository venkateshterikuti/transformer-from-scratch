from __future__ import annotations

from pathlib import Path
from typing import Iterable
from tokenizers import Tokenizer
from tokenizers import models, pre_tokenizers, trainers, normalizers, processors


SPECIAL_TOKENS = ["<pad>", "<s>", "</s>", "<unk>"]


def train_bpe_tokenizer(text_iter: Iterable[str], vocab_size: int = 32768, limit: int | None = None) -> Tokenizer:
    """Train a byte-level BPE tokenizer from an iterable of strings."""
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC()])
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS)

    if limit is None:
        tokenizer.train_from_iterator(text_iter, trainer=trainer)
    else:
        tokenizer.train_from_iterator((s for _, s in zip(range(limit), text_iter)), trainer=trainer)

    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    return tokenizer


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(path))


def load_tokenizer(path: str | Path) -> Tokenizer:
    file = Path(path)
    if not file.exists():
        raise FileNotFoundError(f"Tokenizer not found: {path}")
    return Tokenizer.from_file(str(file))
