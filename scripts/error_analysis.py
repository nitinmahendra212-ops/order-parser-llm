"""Error breakdown for one system from its predictions JSONL.

    python scripts/evaluate.py --system rule_based --predictions outputs/rule_based_preds.jsonl
    python scripts/error_analysis.py outputs/rule_based_preds.jsonl --out results/errors_rule_based.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orderparser.dataset import read_jsonl
from orderparser.errors import analyze, worst_lang_mixes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--examples", type=int, default=5, help="message ids kept per error kind")
    args = ap.parse_args()
    report = analyze(read_jsonl(args.predictions), max_examples=args.examples)
    report["predictions"] = str(args.predictions)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    print("worst lang mixes on measurements:", worst_lang_mixes(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
