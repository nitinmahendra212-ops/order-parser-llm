"""HFPredictor with tiny fake model/tokenizer objects, so no torch is needed."""

import sys
from datetime import date

from orderparser.hf_predictor import HFPredictor
from orderparser.predictors import Predictor


class FakeIds(list):
    @property
    def shape(self) -> tuple[int, int]:
        return (1, len(self[0]))


class FakeBatch(dict):
    def to(self, device: str) -> "FakeBatch":
        self["device"] = device
        return self


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, conversation, tokenize=False, add_generation_prompt=True) -> str:
        return " ".join(m["content"] for m in conversation) + " <assistant>"

    def __call__(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True) -> FakeBatch:
        self.last_text = text
        return FakeBatch(input_ids=FakeIds([list(range(len(text.split())))]))

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids)


class FakeModel:
    device = "cpu"

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.kwargs: dict = {}

    def generate(self, input_ids, max_new_tokens: int, do_sample: bool, pad_token_id: int, **kw):
        self.kwargs = {"max_new_tokens": max_new_tokens, "do_sample": do_sample, **kw}
        return [input_ids[0] + [ord(c) for c in self.reply]]


def test_predict_decodes_only_new_tokens() -> None:
    tok, model = FakeTokenizer(), FakeModel('{"garment":"kurta"}')
    p = HFPredictor(model, tok, name="fake", max_new_tokens=64)
    assert isinstance(p, Predictor)
    pred = p.predict("ek kurta silwana hai", date(2026, 3, 2))
    assert pred.raw == '{"garment":"kurta"}'
    assert pred.completion_tokens == len('{"garment":"kurta"}')
    assert pred.prompt_tokens == len(tok.last_text.split())
    assert model.kwargs["do_sample"] is False and model.kwargs["max_new_tokens"] == 64


def test_prompt_uses_chat_template_and_message_date() -> None:
    p = HFPredictor(FakeModel("{}"), FakeTokenizer())
    text = p.prompt("blouse", date(2026, 3, 2))
    assert "2026-03-02 (Monday)" in text and text.endswith("<assistant>")


def test_importing_does_not_load_heavy_libraries() -> None:
    assert "peft" not in sys.modules and "transformers" not in sys.modules
