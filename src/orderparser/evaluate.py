"""Evaluation runner: run a predictor over a JSONL set and summarise accuracy, latency and cost."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from orderparser.extract import parse_order
from orderparser.metrics import EvalItem, compute_metrics, metrics_by
from orderparser.predictors import Prediction, Predictor
from orderparser.schema import Order


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (same as numpy's default), q in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def latency_summary(latencies_ms: Sequence[float]) -> dict[str, float]:
    out = {f"p{q}": round(percentile(latencies_ms, q), 2) for q in (50, 90, 95, 99)}
    out["mean"] = round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0
    return out


@dataclass
class Scored:
    record: dict[str, Any]
    prediction: Prediction
    item: EvalItem
    error: str | None

    def to_row(self) -> dict[str, Any]:
        pred = self.item.pred
        return {
            "id": self.record.get("id"),
            "lang_mix": self.record.get("lang_mix", ""),
            "raw": self.prediction.raw,
            "pred": None if pred is None else pred.to_json_dict(),
            "gold": self.item.gold.to_json_dict(),
            "json_valid": self.item.json_valid,
            "strict_json": self.item.strict_json,
            "error": self.error,
            "latency_ms": round(self.prediction.latency_ms, 2),
        }


def score_record(record: dict[str, Any], prediction: Prediction) -> Scored:
    gold = Order.model_validate(record["order"])
    if prediction.error:
        item = EvalItem(gold, None, json_valid=False, strict_json=False, group=record.get("lang_mix", ""))
        return Scored(record, prediction, item, prediction.error)
    parsed = parse_order(prediction.raw)
    item = EvalItem(gold, parsed.order, json_valid=parsed.json_valid, strict_json=parsed.extraction.strict,
                    group=record.get("lang_mix", ""))
    return Scored(record, prediction, item, parsed.error)


def run_predictor(predictor: Predictor, records: Sequence[dict[str, Any]],
                  progress: Callable[[int, int], None] | None = None) -> list[Scored]:
    scored = []
    for i, rec in enumerate(records):
        pred = predictor.predict(rec["message"], date.fromisoformat(rec["message_date"]))
        scored.append(score_record(rec, pred))
        if progress:
            progress(i + 1, len(records))
    return scored


def summarize(name: str, scored: Sequence[Scored]) -> dict[str, Any]:
    items = [s.item for s in scored]
    preds = [s.prediction for s in scored]
    n = len(scored)
    cost = sum(p.cost_usd for p in preds)
    return {
        "system": name,
        "n": n,
        "metrics": compute_metrics(items).to_dict(),
        "by_lang_mix": {k: {"n": m.n, "full_match": m.full_match, "measurement_f1": m.measurement_prf["f1"]}
                        for k, m in metrics_by(items).items()},
        "latency_ms": latency_summary([p.latency_ms for p in preds]),
        "tokens": {"prompt": sum(p.prompt_tokens for p in preds),
                   "completion": sum(p.completion_tokens for p in preds)},
        "cost_usd": round(cost, 6),
        "cost_per_1k_orders_usd": round(cost / n * 1000, 4) if n else 0.0,
        "request_errors": sum(1 for p in preds if p.error),
    }


def evaluate(predictor: Predictor, records: Sequence[dict[str, Any]], predictions_out: Path | None = None
             ) -> dict[str, Any]:
    scored = run_predictor(predictor, records)
    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out.open("w", encoding="utf-8") as fh:
            for s in scored:
                fh.write(json.dumps(s.to_row(), ensure_ascii=False) + "\n")
    return summarize(predictor.name, scored)
