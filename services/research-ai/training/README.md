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

This writes `training/data/sft_train.jsonl`, `training/data/dpo_train.jsonl` and `training/data/heldout_eval.jsonl`. The current 30 training and 8 held-out cases are a seed curriculum, not a release corpus. Expand with independently reviewed, rights-cleared examples spanning varied disciplines, languages, multi-turn references, evidence failures, and actual academic evidence before running a release candidate. Never include held-out topics or private production logs in training without explicit data review.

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
  --max-seq-len 2048 --run-dpo --smoke-test --epochs 1
```

SFT uses completion-only loss (assistant targets rather than prompt reproduction).
If a preflight fails, shorten the examples or use a larger context; never silently
truncate the assistant target. Evaluate on independent, held-out research topics
and compare JSON validity, factual grounding, and task quality with the base model
before publishing or integrating an adapter.

Automatic uploading is disabled: the smoke checkpoint must not replace the production model. Candidate training is blocked until at least 500 SFT and (if enabled) 250 DPO examples exist. These are provisional engineering minimums, not evidence of sufficient generalization. Evaluate the full checkpoint:

```bash
python training/evaluate_checkpoint.py --model Qwen/Qwen2.5-7B-Instruct \
  --adapter training/checkpoints/researchflow-lora/dpo_final \
  --eval-data training/data/heldout_eval.jsonl --output training/checkpoints/eval.json
```

The evaluation compares base with adapter on identical unseen prompts and preserves raw outputs. Promotion requires a minimum of 100 independent cases, 100% valid JSON envelopes, ≥95% deterministic integrity pass, no regression versus base, plus human-scored task quality and production load tests. A free Colab GPU is for experiments, not reliable 24/7 serving.

## Step 3 — Plug Into ResearchFlow
After evaluation and independent review, serve the chosen adapter or merged checkpoint under an explicit `researchflow-*` alias at a secured OpenAI-compatible endpoint. Set on Render:

```env
RESEARCHFLOW_MODEL_MODE=custom
RESEARCHFLOW_MODEL_ID=researchflow-qwen25-7b-v1
RESEARCHFLOW_MODEL_BASE_URL=https://your-owned-model-host/v1
RESEARCHFLOW_MODEL_API_KEY=<server-side-secret>
```

The custom-only route ignores all external LLM credentials and model IDs, forces live universal coaching, never returns a fixture on failure, and checks the served model alias on each call. It uses deterministic planning/verifiers and at most one bounded targeted repair, not competing provider drafts. Do not switch production or delete legacy secrets before a stable endpoint exists and has passed promotion gates. After successful cutover, remove unused provider credentials from the runtime and monitor availability. An alias check is not cryptographic proof of checkpoint weights; verify artifact hash, base revision and adapter identity when provisioning the owned server.
