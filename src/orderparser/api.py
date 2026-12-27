"""FastAPI service: POST /parse turns one message into a validated Order.

The primary predictor is chosen with ORDERPARSER_SYSTEM (rule_based, api, finetuned). If it fails,
returns broken JSON or JSON that does not fit the schema, the rule-based parser answers instead, so
the endpoint always returns a valid order.

    uvicorn orderparser.api:app --port 8000
"""

from __future__ import annotations

import os
import time
from datetime import date
from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from orderparser.baseline import RuleBasedParser
from orderparser.extract import parse_order
from orderparser.predictors import BaselinePredictor, Predictor

MAX_MESSAGE_CHARS = 2000


class ParseRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    message_date: date | None = None  # defaults to today; relative deadlines are resolved against it


class ParseResponse(BaseModel):
    order: dict[str, Any]
    source: Literal["model", "fallback"]
    system: str
    fallback_reason: str | None = None
    repairs: list[str] = Field(default_factory=list)
    latency_ms: float


def predictor_from_env() -> Predictor:
    system = os.environ.get("ORDERPARSER_SYSTEM", "rule_based")
    if system == "rule_based":
        return BaselinePredictor()
    if system == "api":
        from orderparser.api_predictor import APIPredictor

        return APIPredictor.from_env(model=os.environ.get("ORDERPARSER_MODEL"))
    if system == "finetuned":
        from orderparser.hf_predictor import HFPredictor

        return HFPredictor.from_adapter(os.environ["ORDERPARSER_ADAPTER"], base_model=os.environ.get("ORDERPARSER_MODEL"),
                                        load_in_4bit=os.environ.get("ORDERPARSER_4BIT", "0") == "1")
    raise ValueError(f"unknown ORDERPARSER_SYSTEM {system!r}")


def create_app(predictor: Predictor | None = None, fallback: RuleBasedParser | None = None) -> FastAPI:
    app = FastAPI(title="orderparser")
    state: dict[str, Predictor] = {}
    rules = fallback or RuleBasedParser()

    def get_predictor() -> Predictor:
        if "p" not in state:  # load lazily so importing the module never pulls in a model
            state["p"] = predictor or predictor_from_env()
        return state["p"]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "system": get_predictor().name}

    @app.post("/parse", response_model=ParseResponse)
    def parse(req: ParseRequest) -> ParseResponse:
        start = time.perf_counter()
        message_date = req.message_date or date.today()
        pred = get_predictor()
        reason: str | None
        try:
            out = pred.predict(req.message, message_date)
            reason = out.error
        except Exception as exc:  # noqa: BLE001 - any model failure falls back to rules
            out, reason = None, f"{type(exc).__name__}: {exc}"
        if out is not None and reason is None:
            parsed = parse_order(out.raw)
            if parsed.order is not None:
                return ParseResponse(order=parsed.order.to_json_dict(), source="model", system=pred.name,
                                     repairs=parsed.extraction.repairs,
                                     latency_ms=round((time.perf_counter() - start) * 1000, 2))
            reason = parsed.error or "invalid output"
        order = rules.parse(req.message, message_date)
        return ParseResponse(order=order.to_json_dict(), source="fallback", system=pred.name, fallback_reason=reason,
                             latency_ms=round((time.perf_counter() - start) * 1000, 2))

    return app


app = create_app()
