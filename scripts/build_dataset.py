"""Generate synthetic orders and write data/synthetic/{train,val,test}.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orderparser.dataset import build_dataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20000, help="examples to generate before dedup")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--exclude", type=Path, default=Path("data/handwritten"),
                    help="directory of hand-written JSONL whose messages must not appear in synthetic data")
    args = ap.parse_args()
    stats = build_dataset(args.n, args.out, seed=args.seed, val_frac=args.val, test_frac=args.test,
                          exclude_dir=args.exclude)
    print(json.dumps(stats.to_dict(), indent=2))


if __name__ == "__main__":
    main()
