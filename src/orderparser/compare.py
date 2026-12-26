"""Combine per-system evaluation summaries into one comparison table."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

# (column, path into the summary written by evaluate.summarize)
COLUMNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("full_match", ("metrics", "full_match")),
    ("json_valid", ("metrics", "json_valid")),
    ("schema_valid", ("metrics", "schema_valid")),
    ("garment_acc", ("metrics", "field_accuracy", "garment")),
    ("measurement_f1", ("metrics", "measurement_prf", "f1")),
    ("change_f1", ("metrics", "change_prf", "f1")),
    ("deadline_acc", ("metrics", "deadline_accuracy")),
    ("latency_p50_ms", ("latency_ms", "p50")),
    ("latency_p95_ms", ("latency_ms", "p95")),
    ("cost_per_1k_usd", ("cost_per_1k_orders_usd",)),
)


def _get(data: dict[str, Any], path: Sequence[str]) -> Any:
    for key in path:
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


def load_summaries(paths: Iterable[Path]) -> list[dict[str, Any]]:
    out = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "system" in data and "metrics" in data:
            data.setdefault("source", p.name)
            out.append(data)
    return out


def comparison_rows(summaries: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for s in summaries:
        row: dict[str, Any] = {"system": s["system"], "data": s.get("data", ""), "n": s.get("n", 0)}
        row.update({col: _get(s, path) for col, path in COLUMNS})
        rows.append(row)
    return sorted(rows, key=lambda r: (r["data"], -(r["full_match"] or 0.0)))


def build_comparison(summaries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = comparison_rows(summaries)
    best: dict[str, str] = {}
    for data in sorted({r["data"] for r in rows}):
        group = [r for r in rows if r["data"] == data and r["full_match"] is not None]
        if group:
            best[data] = max(group, key=lambda r: r["full_match"])["system"]
    return {"columns": ["system", "data", "n", *(c for c, _ in COLUMNS)], "rows": rows, "best_full_match": best}


def to_markdown(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    def fmt(v: Any) -> str:
        if v is None:
            return "-"
        return f"{v:.4g}" if isinstance(v, float) else str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines)
