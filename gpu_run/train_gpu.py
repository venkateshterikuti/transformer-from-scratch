import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from miniformer.model import MiniTransformerLM
from miniformer.trainer import train as train_loop
from miniformer.utils import pick_device

from gpu_run.dataset import TokenMemmapDataset
from gpu_run.tokenizer import load_tokenizer


AMP_DTYPES = {
    'fp16': torch.float16,
    'bf16': torch.bfloat16,
}


def main() -> None:
    ap = argparse.ArgumentParser(description='Large-scale GPU training entry point.')
    ap.add_argument('--tokens-dir', default='data/gpu', help='Directory with train.bin/val.bin/meta.json')
    ap.add_argument('--tokenizer', default='data/gpu/tokenizer.json')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--d-model', type=int, default=512)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--context', type=int, default=512)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--log-csv', default='logs/train_gpu.csv')
    ap.add_argument('--amp', choices=AMP_DTYPES.keys(), default='bf16')
    args = ap.parse_args()

    device = pick_device(args.device)
    print('device:', device)

    tokens_dir = Path(args.tokens_dir)
    meta_path = tokens_dir / 'meta.json'
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        vocab_size = int(meta.get('vocab_size'))
    else:
        tokenizer = load_tokenizer(args.tokenizer)
        vocab_size = tokenizer.get_vocab_size()

    tokenizer = load_tokenizer(args.tokenizer)

    train_bin = tokens_dir / 'train.bin'
    val_bin = tokens_dir / 'val.bin'

    train_ds = TokenMemmapDataset(train_bin, context=args.context, batch=args.batch, device=device)
    val_ds = TokenMemmapDataset(val_bin, context=args.context, batch=args.batch, device=device)

    model = MiniTransformerLM(
        vocab_size=vocab_size,
        d_model=args.d_model,
        n_layers=args.layers,
        n_heads=args.heads,
        context=args.context,
        dropout=args.dropout,
    ).to(device)

    use_amp = device.type == 'cuda'
    amp_dtype = AMP_DTYPES.get(args.amp, torch.bfloat16) if use_amp else None

    get_batch = train_ds.train_batch
    train_loop(
        model,
        get_batch,
        vocab_size=vocab_size,
        device=device,
        steps=args.steps,
        lr=args.lr,
        log_csv=args.log_csv,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
    )

    # quick validation check
    model.eval()
    with torch.no_grad():
        x, y = val_ds.val_batch()
        if use_amp:
            with torch.cuda.amp.autocast(dtype=amp_dtype):
                logits = model(x)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        else:
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), y.reshape(-1))
        print('val loss:', float(loss))

    ckpt_dir = Path('checkpoints')
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / 'gpu_model.pt'
    torch.save({'model': model.state_dict(), 'config': vars(args), 'vocab_size': vocab_size}, ckpt_path)
    print('Saved checkpoint to', ckpt_path)


if __name__ == '__main__':
    main()
