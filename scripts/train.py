import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from miniformer.model import MiniTransformerLM
from miniformer.tokenizer import SimpleCharTokenizer
from miniformer.data import TinyDataset
from miniformer.trainer import train
from miniformer.utils import pick_device


ap = argparse.ArgumentParser()
ap.add_argument('--device', default='auto')
ap.add_argument('--layers', type=int, default=3)
ap.add_argument('--d-model', type=int, default=256)
ap.add_argument('--heads', type=int, default=4)
ap.add_argument('--context', type=int, default=256)
ap.add_argument('--batch', type=int, default=32)
ap.add_argument('--steps', type=int, default=800)
ap.add_argument('--lr', type=float, default=3e-3)
ap.add_argument('--log-csv', default=None)
ap.add_argument('--save', default=None)
args = ap.parse_args()


device = pick_device(args.device)
print('device:', device)


ds = TinyDataset('data/tiny_shakespeare.txt', SimpleCharTokenizer, args.context, args.batch, device)
model = MiniTransformerLM(vocab_size=len(ds.tok.itos), d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, context=args.context).to(device)


get_batch = ds.train_batch
model = train(model, get_batch, vocab_size=len(ds.tok.itos), device=device, steps=args.steps, lr=args.lr, log_csv=args.log_csv)

# optional checkpoint save
if args.save:
    ckpt_path = Path(args.save)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_args': {
            'vocab_size': len(ds.tok.itos),
            'd_model': args.d_model,
            'n_layers': args.layers,
            'n_heads': args.heads,
            'context': args.context,
        },
        'state_dict': model.state_dict(),
    }, str(ckpt_path))
    print(f'Saved checkpoint: {ckpt_path}')


# quick eval loss
model.eval()
with torch.no_grad():
    x, y = ds.val_batch()
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits.view(-1, len(ds.tok.itos)), y.view(-1))
    print('val loss:', float(loss))
