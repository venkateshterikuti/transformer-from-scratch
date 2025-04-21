import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from gpu_run.tokenizer import train_bpe_tokenizer, save_tokenizer, load_tokenizer, SPECIAL_TOKENS


DATASETS = {
    'wikitext103': {
        'hf_name': 'wikitext',
        'subset': 'wikitext-103-v1',
        'train_split': 'train',
        'val_split': 'validation',
        'text_key': 'text',
    },
    'openwebtext': {
        'hf_name': 'openwebtext',
        'subset': None,
        'train_split': 'train',
        'val_split': None,
        'text_key': 'text',
    },
}


def iter_text(ds, text_key: str) -> Iterable[str]:
    for item in ds:
        text = item.get(text_key, '')
        if text:
            yield text


def encode_to_file(text_iter: Iterable[str], tokenizer, out_path: Path) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with open(out_path, 'wb') as f:
        for text in tqdm(text_iter, desc=f"writing {out_path.name}"):
            ids = tokenizer.encode(text).ids
            if not ids:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            arr.tofile(f)
            total += len(arr)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description='Prepare large text corpora for GPU training.')
    ap.add_argument('--dataset', choices=DATASETS.keys(), required=True)
    ap.add_argument('--out-dir', default='data/gpu')
    ap.add_argument('--tokenizer-out', default='data/gpu/tokenizer.json')
    ap.add_argument('--train-tokenizer', action='store_true')
    ap.add_argument('--vocab-size', type=int, default=32768)
    ap.add_argument('--tokenizer-limit', type=int, default=500000, help='Number of documents to sample for tokenizer training')
    ap.add_argument('--limit', type=int, default=None, help='Limit documents for faster experiments')
    ap.add_argument('--val-ratio', type=float, default=0.01)
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    train_ds = load_dataset(cfg['hf_name'], cfg['subset'], split=cfg['train_split'])
    if args.limit:
        train_ds = train_ds.select(range(min(args.limit, len(train_ds))))

    tokenizer_path = Path(args.tokenizer_out)
    if args.train_tokenizer or not tokenizer_path.exists():
        print('Training tokenizer...')
        tokenizer = train_bpe_tokenizer(iter_text(train_ds, cfg['text_key']), vocab_size=args.vocab_size, limit=args.tokenizer_limit)
        save_tokenizer(tokenizer, tokenizer_path)
    else:
        tokenizer = load_tokenizer(tokenizer_path)

    out_dir = Path(args.out_dir)
    val_tokens = 0
    if cfg['val_split']:
        val_ds = load_dataset(cfg['hf_name'], cfg['subset'], split=cfg['val_split'])
        if args.limit:
            cap = max(1, int(len(val_ds) * args.val_ratio))
            val_ds = val_ds.select(range(cap))
        val_tokens = encode_to_file(iter_text(val_ds, cfg['text_key']), tokenizer, out_dir / 'val.bin')
        train_tokens = encode_to_file(iter_text(train_ds, cfg['text_key']), tokenizer, out_dir / 'train.bin')
    else:
        split = train_ds.train_test_split(test_size=args.val_ratio, seed=42)
        train_tokens = encode_to_file(iter_text(split['train'], cfg['text_key']), tokenizer, out_dir / 'train.bin')
        val_tokens = encode_to_file(iter_text(split['test'], cfg['text_key']), tokenizer, out_dir / 'val.bin')

    meta = {
        'dataset': args.dataset,
        'train_tokens': int(train_tokens),
        'val_tokens': int(val_tokens),
        'vocab_size': int(tokenizer.get_vocab_size()),
        'special_tokens': SPECIAL_TOKENS,
        'dtype': 'uint16',
    }
    with open(out_dir / 'meta.json', 'w') as f:
        json.dump(meta, f, indent=2)
    print('Wrote metadata to', out_dir / 'meta.json')


if __name__ == '__main__':
    main()
