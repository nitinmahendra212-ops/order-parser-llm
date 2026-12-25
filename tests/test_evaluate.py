import json
from datetime import date

import pytest

from orderparser.evaluate import evaluate, latency_summary, percentile, score_record
from orderparser.predictors import BaselinePredictor, FixedPredictor, Prediction, Predictor

RECORDS = [
    {"id": "a", "message": "blouse bust 34 waist 30", "message_date": "2026-03-02", "lang_mix": "en",
     "order": {"garment": "blouse", "measurements": [{"name": "bust", "value": 34}, {"name": "waist", "value": 30}]}},
    {"id": "b", "message": "kurta length 40 chahiye", "message_date": "2026-03-02", "lang_mix": "hi+en",
     "order": {"garment": "kurta", "measurements": [{"name": "length", "value": 40}]}},
]


def test_percentile_matches_linear_interpolation() -> None:
    xs = [1.0, 2.0, 3.0, 4.0]
    assert percentile(xs, 50) == 2.5
    assert percentile(xs, 0) == 1.0 and percentile(xs, 100) == 4.0
    assert percentile([], 90) == 0.0
    assert latency_summary([10.0])["p99"] == 10.0


def test_score_record_handles_request_error() -> None:
    s = score_record(RECORDS[0], Prediction("", error="timeout"))
    assert s.item.pred is None and not s.item.json_valid and s.error == "timeout"


def test_score_record_repaired_json_is_not_strict() -> None:
    raw = "```json\n{'garment': 'blouse', 'measurements': [{'name': 'bust', 'value': 34}, {'name': 'waist', 'value': 30}]}\n```"
    s = score_record(RECORDS[0], Prediction(raw))
    assert s.item.json_valid and not s.item.strict_json and s.item.pred is not None


def test_evaluate_summary_and_predictions_file(tmp_path) -> None:
    outputs = {
        RECORDS[0]["message"]: json.dumps(RECORDS[0]["order"]),
        RECORDS[1]["message"]: "sorry, I can't",
    }
    out = tmp_path / "preds.jsonl"
    summary = evaluate(FixedPredictor(outputs, name="fake"), RECORDS, predictions_out=out)
    assert summary["system"] == "fake" and summary["n"] == 2
    assert summary["metrics"]["full_match"] == 0.5
    assert summary["metrics"]["json_valid"] == 0.5
    assert summary["by_lang_mix"]["en"]["full_match"] == 1.0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["id"] for r in rows] == ["a", "b"] and rows[1]["pred"] is None


def test_cost_per_1k_orders() -> None:
    class Paid:
        name = "paid"

        def predict(self, message: str, message_date: date) -> Prediction:
            return Prediction('{"garment": "blouse"}', latency_ms=100, prompt_tokens=500, completion_tokens=50,
                              cost_usd=0.0002)

    assert isinstance(Paid(), Predictor)
    summary = evaluate(Paid(), RECORDS)
    assert summary["cost_per_1k_orders_usd"] == pytest.approx(0.2)
    assert summary["tokens"] == {"prompt": 1000, "completion": 100}
    assert summary["latency_ms"]["p50"] == 100


def test_baseline_predictor_runs_end_to_end() -> None:
    summary = evaluate(BaselinePredictor(), RECORDS)
    assert summary["metrics"]["json_valid"] == 1.0
    assert summary["metrics"]["field_accuracy"]["garment"] == 1.0
    assert summary["request_errors"] == 0
