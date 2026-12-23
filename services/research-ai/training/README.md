# Training a Hugging Face Model for ResearchFlow

This directory provides a complete, reproducible **SFT + DPO LoRA/QLoRA** pipeline that trains an open-weights Hugging Face model to follow ResearchFlow's scientific integrity, evidence grounding, and multi-turn entity-locking rules.

## Hardware Note
- **Google Colab Free T4 (16 GB VRAM) / Kaggle GPU (recommended):** Trains `Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` in 4-bit QLoRA.
- **8 GB Apple M1 Mac:** Cannot fit a 7B model in memory for fine-tuning; use `Qwen/Qwen2.5-0.5B-Instruct` for local smoke tests.

## Step 1 — Generate Verified SFT & DPO Datasets (Zero Dependencies)
Every `chosen` target is checked by `app.response_verifier.run_deterministic_checks()` before writing:

```bash
cd services/research-ai
/opt/homebrew/bin/python3.13 training/build_dataset.py --out-dir training/data
```

This writes `training/data/sft_train.jsonl` and `training/data/dpo_train.jsonl`. Expand `_seed_scenarios()` (or export verified production logs) to 1,000+ examples before a full run.

## Step 2 — Train on Colab T4 (or Local M1 Smoke Test)

Run a dataset preflight before loading the model weights. It rejects any example
whose complete chat template (including the assistant target) exceeds the context
budget, and validates both chosen and rejected DPO sequences. The current ten-seed
dataset is a smoke test only; do not treat it as a production training corpus.

```bash
pip install torch transformers datasets peft trl accelerate huggingface_hub bitsandbytes
python training/train_hf_lora.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --sft-data training/data/sft_train.jsonl \
  --dpo-data training/data/dpo_train.jsonl \
  --max-seq-len 2048 --run-dpo --preflight-only
python training/train_hf_lora.py \
  --model Qwen/Qwen2.5-7B-Instruct \
  --sft-data training/data/sft_train.jsonl \
  --dpo-data training/data/dpo_train.jsonl \
  --max-seq-len 2048 --run-dpo
```

SFT uses completion-only loss (assistant targets rather than prompt reproduction).
If a preflight fails, shorten the examples or use a larger context; never silently
truncate the assistant target. Evaluate on independent, held-out research topics
and compare JSON validity, factual grounding, and task quality with the base model
before publishing or integrating an adapter.

Optional: add `--push-to-hub <your-hf-username>/researchflow-qwen2.5-7b` with `HF_TOKEN` set.

## Step 3 — Plug Into ResearchFlow
Set on Render (no code change required):
- `HF_MODEL=<your-hf-username>/researchflow-qwen2.5-7b` (if served via HF Inference), **or**
- `OPENAI_BASE_URL=<your-vllm-endpoint>/v1`, `OPENAI_MODEL=<model>`, `AI_PROVIDER=openai`.
