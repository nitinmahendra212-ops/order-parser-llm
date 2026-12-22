# Roadmap

Goal: a small open LLM, fine-tuned with LoRA/QLoRA, that turns messy WhatsApp-style tailoring
orders (English / Hindi / Telugu, often mixed and romanised) into validated JSON, compared against
the base model, a rule-based parser and an API model on accuracy, cost and latency.

## Foundations
- [x] 1. Package scaffold (`src/orderparser`, pyproject, ruff, pytest)
- [x] 2. Order schema with pydantic: garment, measurements, changes, deadline, reference, notes
- [x] 3. CI workflow (ruff + pytest on every push)

## Synthetic data
- [x] 4. Domain vocabulary: garments, body measurements, alteration verbs, date phrases in English, Hindi and Telugu (romanised and native script)
- [x] 5. Message generator: code-mixing, abbreviations, typos, emojis, voice-note style run-ons
- [ ] 6. Dataset builder: train/val/test JSONL, deduplication, stratified by language mix
- [ ] 7. Hand-written test set of realistic messages (~60) kept separate from synthetic data

## Modelling
- [ ] 8. Prompt template and chat formatting shared by training and inference
- [ ] 9. Robust JSON extraction and repair from raw model output
- [ ] 10. Rule-based baseline parser (regex + vocabulary) as a floor
- [ ] 11. LoRA/QLoRA training script (transformers + peft + trl), config in YAML
- [ ] 12. Colab notebook: data generation, QLoRA fine-tune, evaluation, summary JSON
- [ ] 13. Hugging Face predictors for the base model and the fine-tuned adapter

## Evaluation
- [ ] 14. Metrics: JSON validity, field exact match, measurement precision/recall/F1, deadline accuracy, full-record match
- [ ] 15. API model predictor (OpenAI-compatible endpoint) with token-based cost accounting
- [ ] 16. Evaluation runner: common predictor interface, latency percentiles, cost per 1k orders
- [ ] 17. Comparison report: results JSON + markdown table
- [ ] 18. Error analysis by field and by language mix

## Serving
- [ ] 19. FastAPI service: `POST /parse` with schema validation and fallback to the rule-based parser
- [ ] 20. Dockerfile and README usage, architecture and results sections
