"""Write results/comparison.json from the per-system summaries made by scripts/evaluate.py.

    python scripts/compare.py results/rule_based_handwritten.json results/api_handwritten.json ...
    python scripts/compare.py            # every summary JSON in results/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orderparser.compare import build_comparison, load_summaries, to_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summaries", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/comparison.json"))
    args = ap.parse_args()
    paths = args.summaries or sorted(p for p in Path("results").glob("*.json") if p.resolve() != args.out.resolve())
    summaries = load_summaries(paths)
    if not summaries:
        raise SystemExit("no evaluation summaries found")
    table = build_comparison(summaries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(to_markdown(table["rows"], table["columns"]))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
