"""Predictor for an OpenAI-compatible chat completions endpoint, with token cost accounting.

Works with OpenAI and with local servers that speak the same API (vLLM, Ollama, llama.cpp).
Prices are USD per million tokens; check the provider's price page before quoting numbers, and
pass ``price`` explicitly for models not in the table.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import httpx

from orderparser.predictors import Prediction
from orderparser.prompt import build_messages


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.input_per_m + completion_tokens * self.output_per_m) / 1_000_000


PRICES: dict[str, Price] = {
    "gpt-4o-mini": Price(0.15, 0.60),
    "gpt-4o": Price(2.50, 10.00),
    "gpt-4.1-mini": Price(0.40, 1.60),
    "gpt-4.1-nano": Price(0.10, 0.40),
}
FREE = Price(0.0, 0.0)
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504}


def price_for(model: str) -> Price:
    """Exact match first, then the longest table key the model name starts with (dated snapshots)."""
    if model in PRICES:
        return PRICES[model]
    for key in sorted(PRICES, key=len, reverse=True):
        if model.startswith(key):
            return PRICES[key]
    return FREE


class APIPredictor:
    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None,
                 price: Price | None = None, max_tokens: int = 400, json_mode: bool = True, timeout: float = 60.0,
                 max_retries: int = 3, transport: httpx.BaseTransport | None = None,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.model = model
        self.name = f"api:{model}"
        self.price = price or price_for(model)
        self.max_tokens = max_tokens
        self.json_mode = json_mode
        self.max_retries = max_retries
        self._sleep = sleep
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout,
                                    transport=transport)

    @classmethod
    def from_env(cls, model: str | None = None, **kwargs: Any) -> APIPredictor:
        """Reads API_MODEL, API_BASE_URL and API_KEY (falls back to OPENAI_API_KEY)."""
        return cls(model=model or os.environ.get("API_MODEL", "gpt-4o-mini"),
                   base_url=os.environ.get("API_BASE_URL", "https://api.openai.com/v1"),
                   api_key=os.environ.get("API_KEY") or os.environ.get("OPENAI_API_KEY"), **kwargs)

    def _payload(self, message: str, message_date: date) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": self.model, "messages": build_messages(message, message_date),
                                   "temperature": 0, "max_tokens": self.max_tokens}
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        last: httpx.Response | Exception | None = None
        for attempt in range(self.max_retries + 1):
            if attempt:
                self._sleep(min(2 ** (attempt - 1), 8))
            try:
                resp = self._client.post("/chat/completions", json=payload)
            except httpx.TransportError as exc:
                last = exc
                continue
            if resp.status_code not in RETRY_STATUS:
                return resp
            last = resp
        if isinstance(last, httpx.Response):
            return last
        raise httpx.TransportError(f"request failed after {self.max_retries + 1} attempts: {last}")

    def predict(self, message: str, message_date: date) -> Prediction:
        start = time.perf_counter()

        def elapsed() -> float:
            return (time.perf_counter() - start) * 1000

        try:
            resp = self._post(self._payload(message, message_date))
        except httpx.HTTPError as exc:
            return Prediction("", elapsed(), error=str(exc))
        if resp.status_code != 200:
            return Prediction("", elapsed(), error=f"HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            body = resp.json()
            raw = body["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError):
            return Prediction("", elapsed(), error="unexpected response body")
        usage = body.get("usage") or {}
        pt, ct = int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))
        return Prediction(raw, elapsed(), pt, ct, self.price.cost(pt, ct))
