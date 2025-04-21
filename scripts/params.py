import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from miniformer.model import MiniTransformerLM
from miniformer.tokenizer import SimpleCharTokenizer


def param_count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layers', type=int, default=3)
    ap.add_argument('--d-model', type=int, default=256)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--context', type=int, default=256)
    ap.add_argument('--vocab', type=int, default=None)
    ap.add_argument('--vocab-from', type=str, default=None)
    args = ap.parse_args()

    if args.vocab is None:
        if args.vocab_from and Path(args.vocab_from).exists():
            text = Path(args.vocab_from).read_text(encoding='utf-8')
            tok = SimpleCharTokenizer.build(text)
            vocab_size = len(tok.itos)
        else:
            raise SystemExit('Provide --vocab or --vocab-from <textfile>')
    else:
        vocab_size = args.vocab

    model = MiniTransformerLM(vocab_size=vocab_size, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, context=args.context)
    print('layers:', args.layers)
    print('d_model:', args.d_model)
    print('heads:', args.heads)
    print('context:', args.context)
    print('vocab:', vocab_size)
    print('params:', param_count(model))


if __name__ == '__main__':
    main()
