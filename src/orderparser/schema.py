"""Target schema for a parsed tailoring order."""

from __future__ import annotations

import json
from datetime import date
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

Unit = Literal["in", "cm"]


class Garment(str, Enum):
    BLOUSE = "blouse"
    KURTA = "kurta"
    SALWAR = "salwar"
    CHURIDAR = "churidar"
    LEHENGA = "lehenga"
    ANARKALI = "anarkali"
    SAREE_FALL = "saree_fall"
    PETTICOAT = "petticoat"
    SHIRT = "shirt"
    TROUSERS = "trousers"
    SHERWANI = "sherwani"
    DRESS = "dress"
    OTHER = "other"


class MeasurementName(str, Enum):
    BUST = "bust"
    WAIST = "waist"
    HIP = "hip"
    SHOULDER = "shoulder"
    LENGTH = "length"
    SLEEVE_LENGTH = "sleeve_length"
    SLEEVE_ROUND = "sleeve_round"
    ARMHOLE = "armhole"
    FRONT_NECK = "front_neck"
    BACK_NECK = "back_neck"
    NECK_ROUND = "neck_round"
    INSEAM = "inseam"
    THIGH = "thigh"


class ChangeAction(str, Enum):
    TAKE_IN = "take_in"
    LET_OUT = "let_out"
    SHORTEN = "shorten"
    LENGTHEN = "lengthen"
    ADD_LINING = "add_lining"
    CHANGE_NECK = "change_neck"
    ADD_SLEEVES = "add_sleeves"
    REMOVE_SLEEVES = "remove_sleeves"
    ADD_PADS = "add_pads"
    REPAIR = "repair"


class ChangePart(str, Enum):
    WHOLE = "whole"
    SLEEVE = "sleeve"
    WAIST = "waist"
    BUST = "bust"
    HIP = "hip"
    LENGTH = "length"
    NECK = "neck"
    SHOULDER = "shoulder"
    ZIP = "zip"


class ReferenceKind(str, Enum):
    PHOTO = "photo"
    LINK = "link"
    PREVIOUS_ORDER = "previous_order"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True, validate_default=True)


class Measurement(_Strict):
    name: MeasurementName
    value: float = Field(gt=0, lt=300)
    unit: Unit = "in"


class Change(_Strict):
    action: ChangeAction
    part: ChangePart = ChangePart.WHOLE
    amount: float | None = Field(default=None, gt=0, lt=100)
    unit: Unit | None = None


class Reference(_Strict):
    kind: ReferenceKind
    detail: str | None = None


class Order(_Strict):
    garment: Garment
    quantity: int = Field(default=1, ge=1, le=50)
    measurements: list[Measurement] = Field(default_factory=list)
    changes: list[Change] = Field(default_factory=list)
    deadline: date | None = None
    reference: Reference | None = None
    notes: str | None = None

    @field_validator("measurements")
    @classmethod
    def _unique_measurements(cls, value: list[Measurement]) -> list[Measurement]:
        names = [m.name for m in value]
        if len(names) != len(set(names)):
            raise ValueError("duplicate measurement names")
        return value

    def to_json_dict(self) -> dict[str, Any]:
        """Canonical JSON-serialisable dict (dates as ISO strings)."""
        return self.model_dump(mode="json")

    def to_json(self) -> str:
        return json.dumps(self.to_json_dict(), ensure_ascii=False)


def validate_order(payload: dict[str, Any]) -> tuple[Order | None, str | None]:
    """Validate a dict against the schema, returning (order, error_message)."""
    try:
        return Order.model_validate(payload), None
    except ValidationError as exc:
        return None, "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())


def json_schema() -> dict[str, Any]:
    """JSON schema of the order, used in prompts and for constrained decoding."""
    return Order.model_json_schema()
