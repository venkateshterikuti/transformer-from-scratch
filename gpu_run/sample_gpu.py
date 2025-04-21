import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from miniformer.model import MiniTransformerLM
from miniformer.utils import pick_device

from gpu_run.tokenizer import load_tokenizer


def top_k_logits(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return logits
    values, _ = torch.topk(logits, k)
    min_values = values[..., -1, None]
    return torch.where(logits < min_values, torch.full_like(logits, float('-inf')), logits)


def generate(model, tokenizer, prompt: str, max_new_tokens: int, temperature: float, top_k: int, device) -> str:
    model.eval()
    ids = tokenizer.encode(prompt).ids
    context = model.context
    x = torch.tensor([ids[-context:]], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        logits = model(x)
        logits = logits[:, -1, :] / max(1e-6, temperature)
        if top_k:
            logits = top_k_logits(logits, top_k)
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_id], dim=1)
        if x.size(1) > context:
            x = x[:, -context:]

    output_ids = x[0].tolist()
    return tokenizer.decode(output_ids)


def main() -> None:
    ap = argparse.ArgumentParser(description='Sample from GPU-trained transformer checkpoint.')
    ap.add_argument('--checkpoint', default='checkpoints/gpu_model.pt')
    ap.add_argument('--tokenizer', default='data/gpu/tokenizer.json')
    ap.add_argument('--prompt', default='Once upon a time')
    ap.add_argument('--max-new', type=int, default=200)
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--device', default='auto')
    args = ap.parse_args()

    chk_path = Path(args.checkpoint)
    if not chk_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {chk_path}')

    device = pick_device(args.device)
    print('device:', device)

    state = torch.load(chk_path, map_location=device)
    vocab_size = state.get('vocab_size')
    config = state.get('config', {})

    tokenizer = load_tokenizer(args.tokenizer)
    if vocab_size is None:
        vocab_size = tokenizer.get_vocab_size()

    model = MiniTransformerLM(
        vocab_size=vocab_size,
        d_model=config.get('d_model', 512),
        n_layers=config.get('layers', 6),
        n_heads=config.get('heads', 8),
        context=config.get('context', 512),
        dropout=config.get('dropout', 0.1),
    ).to(device)
    model.load_state_dict(state['model'], strict=True)

    text = generate(model, tokenizer, args.prompt, args.max_new, args.temperature, args.top_k, device)
    print(text)


if __name__ == '__main__':
    main()
