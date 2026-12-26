import json

from orderparser.compare import build_comparison, comparison_rows, load_summaries, to_markdown
from orderparser.evaluate import evaluate
from orderparser.predictors import BaselinePredictor, FixedPredictor

RECORDS = [
    {"id": "a", "message": "blouse bust 34 waist 30", "message_date": "2026-03-02", "lang_mix": "en",
     "order": {"garment": "blouse", "measurements": [{"name": "bust", "value": 34}, {"name": "waist", "value": 30}]}},
    {"id": "b", "message": "kurta length 40 chahiye", "message_date": "2026-03-02", "lang_mix": "hi+en",
     "order": {"garment": "kurta", "measurements": [{"name": "length", "value": 40}]}},
]


def _write(tmp_path, name, summary):
    path = tmp_path / name
    path.write_text(json.dumps(summary))
    return path


def test_comparison_from_real_summaries(tmp_path) -> None:
    good = evaluate(FixedPredictor({r["message"]: json.dumps(r["order"]) for r in RECORDS}, name="oracle"), RECORDS)
    bad = evaluate(FixedPredictor({}, name="empty"), RECORDS)
    base = evaluate(BaselinePredictor(), RECORDS)
    for s in (good, bad, base):
        s["data"] = "hw"
    paths = [_write(tmp_path, f"{s['system']}.json", s) for s in (bad, base, good)]
    paths.append(_write(tmp_path, "other.json", {"not": "a summary"}))

    table = build_comparison(load_summaries(paths))
    rows = table["rows"]
    scores = [r["full_match"] for r in rows]
    assert scores == sorted(scores, reverse=True) and rows[-1]["system"] == "empty"
    assert rows[0]["full_match"] == 1.0 and rows[-1]["json_valid"] == 0.0
    assert table["best_full_match"]["hw"] in {"oracle", "rule_based"}
    assert set(table["columns"]) <= set(rows[0])


def test_missing_fields_are_none_and_markdown() -> None:
    rows = comparison_rows([{"system": "x", "metrics": {"full_match": 0.5}}])
    assert rows[0]["latency_p95_ms"] is None and rows[0]["full_match"] == 0.5
    md = to_markdown(rows, ["system", "full_match", "latency_p95_ms"])
    assert md.splitlines()[2] == "| x | 0.5 | - |"
