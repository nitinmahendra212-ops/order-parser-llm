import json
from datetime import date

import httpx
import pytest

from orderparser.api_predictor import APIPredictor, Price, price_for

DAY = date(2026, 3, 2)


def completion(content: str, pt: int = 400, ct: int = 30) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct}}


def make(handler, **kw) -> APIPredictor:
    return APIPredictor("gpt-4o-mini", api_key="k", transport=httpx.MockTransport(handler), sleep=lambda s: None, **kw)


def test_price_lookup() -> None:
    assert price_for("gpt-4o-mini") == Price(0.15, 0.60)
    assert price_for("gpt-4o-mini-2024-07-18") == Price(0.15, 0.60)
    assert price_for("gpt-4o-2024-08-06") == Price(2.50, 10.00)
    assert price_for("qwen2.5-7b-instruct") == Price(0.0, 0.0)
    assert Price(1.0, 2.0).cost(1_000_000, 500_000) == pytest.approx(2.0)


def test_predict_sends_shared_prompt_and_counts_cost() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        return httpx.Response(200, json=completion('{"garment": "blouse"}'))

    pred = make(handler).predict("blouse chahiye", DAY)
    body = seen["body"]
    assert seen["auth"] == "Bearer k"
    assert body["temperature"] == 0 and body["response_format"] == {"type": "json_object"}
    assert body["messages"][0]["role"] == "system" and "blouse chahiye" in body["messages"][1]["content"]
    assert pred.raw == '{"garment": "blouse"}' and pred.error is None
    assert (pred.prompt_tokens, pred.completion_tokens) == (400, 30)
    assert pred.cost_usd == pytest.approx((400 * 0.15 + 30 * 0.60) / 1e6)


def test_retries_rate_limit_then_succeeds() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, text="slow down")
        return httpx.Response(200, json=completion("{}"))

    pred = make(handler).predict("x", DAY)
    assert len(calls) == 3 and pred.error is None


def test_gives_up_after_retries() -> None:
    pred = make(lambda r: httpx.Response(503, text="down"), max_retries=1).predict("x", DAY)
    assert pred.raw == "" and pred.error.startswith("HTTP 503")


def test_client_error_is_not_retried() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(400, text="bad request")

    pred = make(handler).predict("x", DAY)
    assert len(calls) == 1 and "400" in pred.error


def test_transport_error_and_bad_body() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    assert make(boom, max_retries=0).predict("x", DAY).error
    assert make(lambda r: httpx.Response(200, json={"oops": 1})).predict("x", DAY).error == "unexpected response body"


def test_json_mode_off_for_servers_without_it() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(200, json=completion("{}"))

    make(handler, json_mode=False).predict("x", DAY)
    assert "response_format" not in seen
