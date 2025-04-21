import argparse
import time
import csv
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import torch
from miniformer.model import MiniTransformerLM
from miniformer.utils import pick_device, sync_device


def param_count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='auto')
    ap.add_argument('--layers', type=int, nargs='+', default=[3])
    ap.add_argument('--d-model', type=int, nargs='+', default=[256])
    ap.add_argument('--heads', type=int, nargs='+', default=[4])
    ap.add_argument('--context', type=int, nargs='+', default=[256])
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--iters', type=int, default=50)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--vocab', type=int, default=80)
    ap.add_argument('--out', default='benchmarks/miniformer_bench.csv')
    args = ap.parse_args()

    dev = pick_device(args.device)
    print(f"device: {dev}")
    Path(os.path.dirname(args.out) or '.').mkdir(parents=True, exist_ok=True)

    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layers','d_model','heads','context','batch','params','forward_ms','backward_ms','tokens_per_s'])
        for L in args.layers:
            for C in args.context:
                for H in args.heads:
                    for D in args.d_model:
                        print(f"Config L={L}, D={D}, H={H}, C={C}, batch={args.batch} ...", flush=True)
                        model = MiniTransformerLM(vocab_size=args.vocab, d_model=D, n_layers=L, n_heads=H, context=C).to(dev)
                        x = torch.randint(0, args.vocab, (args.batch, C), device=dev)
                        y = x.clone()
                        model.train()
                        # warmup
                        for wi in range(args.warmup):
                            logits = model(x)
                            loss = torch.nn.functional.cross_entropy(logits.view(-1,args.vocab), y.view(-1))
                            model.zero_grad(set_to_none=True)
                            loss.backward()
                        f_ms, b_ms = [], []
                        for i in range(args.iters):
                            sync_device(dev)
                            t0 = time.perf_counter(); logits = model(x)
                            loss = torch.nn.functional.cross_entropy(logits.view(-1,args.vocab), y.view(-1))
                            sync_device(dev)
                            t1 = time.perf_counter()
                            model.zero_grad(set_to_none=True)
                            loss.backward()
                            sync_device(dev)
                            t2 = time.perf_counter()
                            f_ms.append((t1-t0)*1000); b_ms.append((t2-t1)*1000)
                            if (i+1) % max(1, args.iters // 5) == 0:
                                print(f"  iter {i+1}/{args.iters}: fwd {f_ms[-1]:.1f} ms, bwd {b_ms[-1]:.1f} ms", flush=True)
                        tok = args.batch * C
                        tok_s = tok / (sum(b_ms)/len(b_ms)/1000)
                        w.writerow([L,D,H,C,args.batch,param_count(model), sum(f_ms)/len(f_ms), sum(b_ms)/len(b_ms), tok_s])
                        print(f"  -> tokens/sec: {tok_s:,.0f}", flush=True)
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
