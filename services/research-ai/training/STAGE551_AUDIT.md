# Stage 5.5.1: offline integrity containment (draft)

Base: `e42b17fa9c044c2bf515fab7fb7a41d17d5934a0` (Stage 5.5 custom-model-intelligence).
Existing V0.1 SFT adapter is not modified. Do not retrain or deploy it based on these screens.

## Reproduced baseline

The 5,500-row SFT/DPO and 320 held-out corpus rebuilt locally. The old deterministic reference audit reproduced the reported scores exactly, including release_gate_passed=true despite all feasibility negatives passing. No model inference was run here.

## Corpus findings (raw generated scenarios; lexical normalization)

| Field | Train rows | Unique normalized | Unique masked templates | Evaluation rows matching exact train text | Evaluation rows matching masked train template |
|---|---:|---:|---:|---:|---:|
| User message | 5500 | 4905 | 439 | 34/320 | 320/320 |
| Chosen reply | 5500 | 1779 | 120 | 39/320 | 320/320 |
| Rejected reply | 5500 | 1281 | 31 | 211/320 | 320/320 |

Topic slugs are disjoint (40 train / 18 evaluation), but template overlap is not. These counts are lexical heuristic proxies, not semantic duplicate proofs. The generator also creates synthetic paper records with invented titles, scores, methods, authors and allowlisted DOI associations: 500 training cases and 28 evaluation cases contain such records. Their DOI allowlist is a fixture, not external evidence. Do not treat V0.1 as factual-literature trained or publish it as a verified model.

## Before/after offline reference screens

| Screen | Reference pass before | Reference pass after | Negative pass before | Negative pass after |
|---|---:|---:|---:|---:|
| JSON | 100% | 100% | 100% | 100% |
| Feasibility/constraint | 100% | 100% | 100% | 25.71% |
| Math | 100% | 100% | 40% | 40% |
| Evidence | 100% | 100% | 68.75% | 68.75% |
| Conversation | 100% | 100% | 48.89% | 48.89% |
| Methodology | 96.56% | 100% | 61.88% | 60.62% |

Reference pass does **not** establish correctness. Negative pass percentages only mean non-detection by a screen, not necessarily incorrectness on every dimension. Pair audit uses a category-specific proxy; new generated rows also carry scenario-family metadata for finer diagnostics. The new automated gate fails and release approval is always blocked by this offline evaluator.

## Run locally (CPU)

```bash
cd services/research-ai
python training/build_dataset.py --out-dir /tmp/rf-stage55-data
python training/audit_curriculum.py --output /tmp/curriculum-audit.json
python training/evaluate_checkpoint.py --mode deterministic-reference \
  --eval-data /tmp/rf-stage55-data/heldout_eval.jsonl --output /tmp/reference-audit.json
python -m unittest discover -s tests
```

To rescore the user's existing 14-case raw model outputs without GPU:
```bash
python training/evaluate_checkpoint.py --mode replay \
  --eval-data training/data/quick_eval.jsonl \
  --replay-report /kaggle/working/researchflow_quick_eval.json \
  --output /kaggle/working/researchflow_quick_eval_rescored.json
```
Use the original quick_eval.jsonl, or regenerate it from the exact prior code and selection seed. Replay checks exact IDs and compares dataset digests when present; legacy reports without digest have no verified dataset identity.

## Scope and remaining release blockers

This change separates readable answer assessment from strict envelope validity, screens DOI strings in raw outputs, fixes a specific class of negated causal/feasibility assertions, surfaces novel multiword inline-code spans for human review, reports category/family-specific negative-screen detection, exposes incomplete coverage (no category => null), and prevents the generated dataset from authorizing release training. The manifest is a declaration, not cryptographic proof of human review. Candidate approval still requires independent data review. CUDA training now refuses automatic multi-device model placement and configures periodic checkpoints; actual GPU training and exact resume were not tested.

Still required: independently authored and reviewed benchmark, claim-level evidence verification, semantic cross-topic and entity verification, robust numerical solvers and answer binding, adversarial multilingual testing, verified real/rights-cleared corpus, resumable SFT/DPO and DPO-only loading with tested reference-model semantics, distributed training tests, dependency pinning, inference validation and end-to-end load testing. No production deployment, no additional training, no HF artifact writes.

Existing booleans and metric names are compatibility screening fields only. Non-detection is unverified; a context-review signal is not proof of hallucination. These English regex screens are inherently incomplete and should not be presented as general semantic understanding.
