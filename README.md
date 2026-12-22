# order-parser-llm

Fine-tuning a small open LLM (LoRA / QLoRA) to turn messy WhatsApp-style tailoring orders into
structured JSON. Customers write things like

> bhaiya blouse stitch karna hai, bust 34 waist 30, sleeves thoda short karo 1 inch, friday tak chahiye 🙏 photo bheja hai

and the boutique needs

```json
{
  "garment": "blouse",
  "quantity": 1,
  "measurements": [
    {"name": "bust", "value": 34, "unit": "in"},
    {"name": "waist", "value": 30, "unit": "in"}
  ],
  "changes": [{"action": "shorten", "part": "sleeve", "amount": 1, "unit": "in"}],
  "deadline": "2026-12-25",
  "reference": {"kind": "photo", "detail": null},
  "notes": null
}
```

Messages mix English, Hindi and Telugu (romanised and native script), use abbreviations, typos
and emojis, and leave fields out. The project covers synthetic data generation, a QLoRA fine-tune
of a ~1-3B model, and an evaluation against the base model, a rule-based parser and an API model
on accuracy, cost and latency.

Status: in progress, see [ROADMAP.md](ROADMAP.md).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # data generation, evaluation, API
pip install -r requirements-train.txt    # GPU training / HF inference only
pytest -q
```

## Layout

```
src/orderparser/   package: schema, synthetic data, prompts, predictors, evaluation, API
scripts/           command-line entry points (data generation, evaluation, reports)
notebooks/         Colab notebook for the QLoRA fine-tune
results/           metrics JSON from real runs
tests/             pytest suite on small generated fixtures
```

## Order schema

Defined in `src/orderparser/schema.py` with pydantic. All measurements are normalised to a unit
(`in` or `cm`), changes use a fixed action vocabulary, and the deadline is an ISO date resolved
against the message timestamp. Anything the customer does not say stays `null` / empty, so the
model is rewarded for not inventing fields.

| Field | Type | Notes |
|---|---|---|
| `garment` | enum | blouse, kurta, salwar, lehenga, saree_fall, shirt, trousers, ... |
| `quantity` | int | defaults to 1 |
| `measurements` | list | `{name, value, unit}`, name from a fixed set (bust, waist, hip, ...) |
| `changes` | list | `{action, part, amount, unit}`, e.g. shorten sleeve by 1 in |
| `deadline` | date or null | resolved from "friday tak", "repu", "15th" |
| `reference` | object or null | `{kind: photo/link/previous_order, detail}` |
| `notes` | str or null | free text: fabric, colour, lining; not scored |

## Synthetic data

There is no public dataset of tailoring orders, so training data is generated
(`src/orderparser/generate.py`). An order is sampled first and the message is rendered from it,
which keeps labels exact:

- garment-aware sampling: measurements and alterations that make sense for the garment, realistic
  ranges, inches or cm, no contradictory changes (add sleeves + sleeveless)
- fragment-level code-mixing between English, Hindi and Telugu, mostly romanised with some
  Devanagari / Telugu script (`src/orderparser/vocab.py`)
- deadlines as relative days (`kal`, `repu`, `parso`), weekdays (`friday tak`, next occurrence),
  or dates (`25th dec`, `25/12`, `25 tarikh`), resolved against the message date
- chat noise: typos, stretched words, all-caps, emojis, shuffled fragment order

```python
from orderparser.generate import generate_examples

for ex in generate_examples(3, seed=0):
    print(ex.message, "->", ex.order.to_json())
```

## Results

Not run yet. Numbers will be filled in from `results/` once the fine-tune and evaluation are run.
