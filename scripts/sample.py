import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from miniformer.model import MiniTransformerLM
from miniformer.tokenizer import SimpleCharTokenizer
from miniformer.utils import pick_device


ap = argparse.ArgumentParser()
ap.add_argument('--prompt', default='To be, or not to be')
ap.add_argument('--max-new', type=int, default=200)
ap.add_argument('--temperature', type=float, default=1.0)
ap.add_argument('--device', default='auto')
ap.add_argument('--ckpt', default=None)
ap.add_argument('--top-k', type=int, default=0, dest='top_k')
ap.add_argument('--top-p', type=float, default=1.0, dest='top_p')
args = ap.parse_args()


device = pick_device(args.device)


# load tiny tokenizer from the same text to stay simple (no checkpoints here)
text = open('data/tiny_shakespeare.txt', 'r', encoding='utf-8').read()
tok = SimpleCharTokenizer.build(text)

# model: either fresh or from checkpoint
if args.ckpt and Path(args.ckpt).exists():
    ckpt = torch.load(args.ckpt, map_location=device)
    margs = ckpt.get('model_args', {})
    model = MiniTransformerLM(
        vocab_size=margs.get('vocab_size', len(tok.itos)),
        d_model=margs.get('d_model', 256),
        n_layers=margs.get('n_layers', 3),
        n_heads=margs.get('n_heads', 4),
        context=margs.get('context', 256),
    ).to(device)
    model.load_state_dict(ckpt['state_dict'])
else:
    model = MiniTransformerLM(vocab_size=len(tok.itos), d_model=256, n_layers=3, n_heads=4, context=256).to(device)
model.eval()


def top_k_top_p_filter(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    # top-k
    if top_k > 0:
        v, ix = torch.topk(logits, k=min(top_k, logits.size(-1)))
        min_thresh = v[..., -1, None]
        logits = torch.where(logits < min_thresh, torch.full_like(logits, float('-inf')), logits)
    # top-p (nucleus)
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = cumprobs > top_p
        mask[..., 0] = False
        sorted_logits = torch.where(mask, torch.full_like(sorted_logits, float('-inf')), sorted_logits)
        logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
    return logits


# Warm-start by feeding the prompt once
ids = torch.tensor([tok.encode(args.prompt)], dtype=torch.long, device=device)
for _ in range(args.max_new):
    logits = model(ids[:, -model.context:])[:, -1, :] / max(1e-6, args.temperature)
    logits = top_k_top_p_filter(logits, top_k=args.top_k, top_p=args.top_p)
    next_id = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)
    ids = torch.cat([ids, next_id], dim=1)


print(tok.decode(ids[0].tolist()))
