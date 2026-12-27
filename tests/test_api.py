from datetime import date

import pytest
from fastapi.testclient import TestClient

from orderparser.api import create_app, predictor_from_env
from orderparser.predictors import BaselinePredictor, FixedPredictor, Prediction

MSG = "blouse bust 34 waist 30 by 5 march"


class Failing:
    name = "failing"

    def predict(self, message: str, message_date: date) -> Prediction:
        raise RuntimeError("model down")


def client(predictor) -> TestClient:  # type: ignore[no-untyped-def]
    return TestClient(create_app(predictor))


def test_model_output_used_when_valid() -> None:
    raw = '```json\n{"garment": "kurta", "measurements": [{"name": "length", "value": 40}]}\n```'
    r = client(FixedPredictor({MSG: raw}, name="fake")).post("/parse", json={"message": MSG, "message_date": "2026-03-01"})
    assert r.status_code == 200
    body = r.json()
    assert body["source"] == "model" and body["system"] == "fake"
    assert body["order"]["garment"] == "kurta"


def test_falls_back_on_invalid_json() -> None:
    r = client(FixedPredictor({}, default="sorry, no idea")).post("/parse", json={"message": MSG, "message_date": "2026-03-01"})
    body = r.json()
    assert body["source"] == "fallback" and body["fallback_reason"]
    assert body["order"]["garment"] == "blouse"
    assert body["order"]["deadline"] == "2026-03-05"


def test_falls_back_on_schema_error() -> None:
    raw = '{"garment": "spacesuit"}'
    body = client(FixedPredictor({MSG: raw})).post("/parse", json={"message": MSG, "message_date": "2026-03-01"}).json()
    assert body["source"] == "fallback" and body["order"]["garment"] == "blouse"


def test_falls_back_on_exception_and_request_error() -> None:
    body = client(Failing()).post("/parse", json={"message": MSG}).json()
    assert body["source"] == "fallback" and "model down" in body["fallback_reason"]

    errored = FixedPredictor({})
    errored.predict = lambda m, d: Prediction("", error="timeout")  # type: ignore[method-assign]
    body = client(errored).post("/parse", json={"message": MSG}).json()
    assert body["fallback_reason"] == "timeout"


@pytest.mark.parametrize("payload", [{}, {"message": ""}, {"message": "x" * 2001}, {"message": MSG, "message_date": "soon"}])
def test_rejects_bad_requests(payload: dict) -> None:  # type: ignore[type-arg]
    assert client(BaselinePredictor()).post("/parse", json=payload).status_code == 422


def test_health_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ORDERPARSER_SYSTEM", raising=False)
    assert isinstance(predictor_from_env(), BaselinePredictor)
    assert TestClient(create_app()).get("/health").json() == {"status": "ok", "system": "rule_based"}
    monkeypatch.setenv("ORDERPARSER_SYSTEM", "nope")
    with pytest.raises(ValueError):
        predictor_from_env()
