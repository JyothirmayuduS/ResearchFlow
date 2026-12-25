# Training a Hugging Face Model for ResearchFlow

This directory provides a complete, reproducible **SFT + DPO LoRA/QLoRA** pipeline that trains an open-weights Hugging Face model to follow ResearchFlow's scientific integrity, evidence grounding, and multi-turn entity-locking rules.

> **Stage 5.5.1 containment:** See [offline integrity audit](STAGE551_AUDIT.md). The generated Stage 5.5/seed curricula are experimental only, contain synthetic evidence fixtures, and cannot authorize candidate training. The evaluator cannot independently approve release.

## Hardware Note
- **Google Colab Free T4 (16 GB VRAM) / Kaggle GPU (recommended):** Trains `Qwen/Qwen2.5-7B-Instruct` or `Qwen/Qwen2.5-3B-Instruct` in 4-bit QLoRA.
- **8 GB Apple M1 Mac:** Cannot fit a 7B model in memory for fine-tuning; use `Qwen/Qwen2.5-0.5B-Instruct` for local smoke tests.

## Step 1 — Build datasets (CPU only)

**For candidate training:** use the [Stage 5.5.1 C reviewed curriculum compiler](STAGE551_C_CURRICULUM.md). It reproduces a source-bound, reviewed package with leakage and diversity gates. The included pilot is development-only and cannot authorize training.

The legacy command below generates experimental seed/Stage 5.5 fixtures, not verified literature.
Every `chosen` target is checked by `app.response_verifier.run_deterministic_checks()` before writing:

```bash
cd services/research-ai
/opt/homebrew/bin/python3.13 training/build_dataset.py --out-dir training/data
```

This writes `training/data/sft_train.jsonl`, `training/data/dpo_train.jsonl` and `training/data/heldout_eval.jsonl`. The default Stage 5.5 profile generates 5,500 training and 320 held-out rows from shared templates; the smaller seed profile is also experimental. Neither profile is a release corpus. Expand with independently reviewed, rights-cleared examples spanning varied disciplines, languages, multi-turn references, evidence failures, and actual academic evidence before running a release candidate. Never include held-out topics or private production logs in training without explicit data review.

## Step 2 — Train on Colab T4 (or Local M1 Smoke Test)

Run a dataset preflight before loading the model weights. It rejects any example
whose complete chat template (including the assistant target) exceeds the context
budget, and validates both chosen and rejected DPO sequences. The current seed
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

On CUDA, set `CUDA_VISIBLE_DEVICES=0` before launch; the trainer rejects multiple visible GPUs until real distributed training is implemented. Periodic checkpoints use `--save-steps 100 --save-total-limit 2` by default; copy checkpoints to persistent storage before session termination. Exact resume and DPO-only loading remain unimplemented.

SFT uses completion-only loss (assistant targets rather than prompt reproduction).
If a preflight fails, shorten the examples or use a larger context; never silently
truncate the assistant target. Evaluate on independent, held-out research topics
and compare JSON validity, factual grounding, and task quality with the base model
before publishing or integrating an adapter.

Automatic uploading is disabled: the smoke checkpoint must not replace the production model. Candidate training requires the Stage 5.5.1 C content-bound package, recompilation of the exact SFT/DPO/evaluation exports and complete independent human review declarations, including the provisional diversity and minimum-count gates in STAGE551_C_CURRICULUM.md. A manifest flag alone cannot authorize candidate training. Review declarations are not proof of identity or sufficient generalization. Evaluate the full checkpoint:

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


## Experimental dual-model architecture

The generator remains a ResearchFlow-tuned 7B model. The second owned model is
a separately tuned Qwen2.5-1.5B-Instruct reviewer, not a second draft generator.
Train and compare the reviewer experimentally on a free GPU:

```bash
python training/reviewer_curriculum.py training/data/reviewer_sft.jsonl
python training/train_hf_lora.py --model Qwen/Qwen2.5-1.5B-Instruct \
  --sft-data training/data/reviewer_sft.jsonl --max-seq-len 1024 \
  --epochs 2 --lr 0.0001 --device cuda --smoke-test \
  --output-dir training/checkpoints/researchflow-reviewer
```

The 40 reviewer seed examples are 20 paired scenarios (valid and deliberately
flawed responses), not 40 independent tasks. Numeric examples are computed from
counts; non-numeric examples are authored. Evaluate on untouched paired cases,
measure both false approvals and false rejections, and compare generator-only
against generator-plus-reviewer on identical prompts. Do not count the whale
regression prompt as an independent holdout: it was present in the seed corpus.

If both models pass their release gates, expose both distinct aliases through
the same authenticated OpenAI-compatible inference host. Keep the previous
generator settings and add:

```env
RESEARCHFLOW_REVIEWER_MODEL_ID=researchflow-reviewer-1p5b-v1
```

The reviewer receives one bounded audit request on substantive turns when the
budget permits. A configured reviewer cannot become a fallback answer model.
The generator can make a single targeted repair. Unavailable or malformed
review results are disclosed, and a repaired draft has not received a second
independent model review. The local deterministic arithmetic helper supplies
exact references only for unambiguous explicit binary confusion matrices;
it does not solve arbitrary natural-language calculations.

These are code-level integration and experimental checkpoints only.
A stable inference host, strict structured output, model identity verification,
independent quality evaluation and end-to-end load testing remain prerequisites
for a production cutover. Free Colab sessions are not a production endpoint.

### Training run safety and offline verification (draft)

Before spending GPU quota, run the CPU-only package audit (no model or tokenizer
loading):

```bash
python training/train_hf_lora.py --audit-only --fresh-base-run \
  --sft-data /private/reviewed/sft_train.jsonl \
  --dpo-data /private/reviewed/dpo_train.jsonl --run-dpo
```

Use `--prior-sft` and, if applicable, `--prior-dpo` instead of `--fresh-base-run`
when auditing actual earlier training exports. This is a candidate data gate,
not approval to train, and does not prove previous training consumption. The
trainer still starts from the base model; continuing V0.1 requires a separate
verified adapter and historical corpus lineage workflow.

All runs (including smoke tests) now require a new or empty output directory.
`run_integrity.json` captures input hashes, requested base revision, software
versions, hyperparameters, phase, and hashes of completed safe adapter exports.
The SFT export is recorded before DPO proceeds. On the supported TRL pretrained
PEFT path, DPO must start against a frozen copy of the SFT adapter (`ref`), with
all base/reference parameters frozen and the policy adapter trainable. It
checks initial equality and the frozen reference digest after training, then
exports only the `default` policy adapter. Unsupported reference behavior
fails closed, leaving SFT intact. See the [TRL 1.20.0 implementation](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_trainer.py).

After copying a run's complete files to durable private storage, check them on
CPU, even if DPO was interrupted:

```bash
python training/run_integrity.py /path/to/new-run
```

A matching inventory detects missing/changed files, not semantic correctness,
model safety or malicious coordinated manifest edits. It is not a signed
attestation or an exact optimizer resume function. The phase may remain
`loading_model`, `sft_running` or `dpo_running` after interruption; periodic
trainer checkpoints still require copies and separate recovery tests. No GPU
or live PEFT training was used to validate this draft; run a bounded smoke
experiment before a qualified candidate run. No automatic promotion.
