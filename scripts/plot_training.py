import argparse, csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt


def read_csv(path):
    rows = []
    with open(path, newline='') as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-csv')
    ap.add_argument('--bench-csv')
    args = ap.parse_args()
    out = Path('benchmarks'); out.mkdir(exist_ok=True)

    if args.train_csv and Path(args.train_csv).exists():
        rows = read_csv(args.train_csv)
        if rows:
            steps = [int(r['step']) for r in rows]
            losses = [float(r['loss']) for r in rows]
            tokps = [float(r['tokens_per_s']) for r in rows]
            p = out/'train_loss.png'
            plt.figure(); plt.plot(steps, losses); plt.xlabel('Step'); plt.ylabel('Loss'); plt.title('Training loss'); plt.grid(True); plt.tight_layout(); plt.savefig(p)
            print(f"Saved {p}")
            p = out/'train_tokens_per_s.png'
            plt.figure(); plt.plot(steps, tokps); plt.xlabel('Step'); plt.ylabel('Tokens/sec'); plt.title('Training throughput'); plt.grid(True); plt.tight_layout(); plt.savefig(p)
            print(f"Saved {p}")

    if args.bench_csv and Path(args.bench_csv).exists():
        rows = read_csv(args.bench_csv)
        if rows:
            # tokens/sec vs context (for the first matching d_model/heads/layers)
            # Simplify: just plot tokens/sec vs context for all rows
            contexts = [int(r['context']) for r in rows]
            tokps = [float(r['tokens_per_s']) for r in rows]
            p = out/'mini_tokens_per_s.png'
            plt.figure(); plt.scatter(contexts, tokps); plt.xlabel('Context'); plt.ylabel('Tokens/sec'); plt.title('Throughput vs Context'); plt.grid(True); plt.tight_layout(); plt.savefig(p)
            print(f"Saved {p}")
            # params vs tokens/sec
            params = [int(r['params']) for r in rows]
            p = out/'mini_params_vs_throughput.png'
            plt.figure(); plt.scatter(params, tokps); plt.xlabel('Params'); plt.ylabel('Tokens/sec'); plt.title('Throughput vs Params'); plt.grid(True); plt.tight_layout(); plt.savefig(p)
            print(f"Saved {p}")


if __name__ == '__main__':
    main()
