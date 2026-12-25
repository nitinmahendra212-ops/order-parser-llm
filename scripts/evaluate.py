"""Evaluate one system on a JSONL set and write the summary JSON.

    python scripts/evaluate.py --system rule_based --data data/handwritten/test.jsonl --out results/rule_based_handwritten.json
    python scripts/evaluate.py --system api --model gpt-4o-mini --data data/synthetic/test.jsonl --limit 300
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from orderparser.dataset import read_jsonl
from orderparser.evaluate import evaluate
from orderparser.predictors import BaselinePredictor, Predictor


def make_predictor(args: argparse.Namespace) -> Predictor:
    if args.system == "rule_based":
        return BaselinePredictor()
    if args.system == "api":
        from orderparser.api_predictor import APIPredictor
        return APIPredictor.from_env(model=args.model)
    if args.system in ("base", "finetuned"):
        from orderparser.hf_predictor import HFPredictor
        if args.system == "base":
            return HFPredictor.from_pretrained(args.model, load_in_4bit=args.four_bit)
        return HFPredictor.from_adapter(args.adapter, base_model=args.model, load_in_4bit=args.four_bit)
    raise SystemExit(f"unknown system {args.system}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", choices=["rule_based", "api", "base", "finetuned"], default="rule_based")
    ap.add_argument("--data", type=Path, default=Path("data/handwritten/test.jsonl"))
    ap.add_argument("--model", default=None, help="API model name or HF model id")
    ap.add_argument("--adapter", default=None, help="path or hub id of the LoRA adapter (finetuned)")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None, help="summary JSON path")
    ap.add_argument("--predictions", type=Path, default=None, help="per-message predictions JSONL")
    args = ap.parse_args()

    records = read_jsonl(args.data)[:args.limit]
    summary = evaluate(make_predictor(args), records, predictions_out=args.predictions)
    summary["data"] = str(args.data)
    text = json.dumps(summary, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
