# Stage 5.5.2 B–D, 5.5.3 and 5.6: validation infrastructure

Status: experimental branch only. No training, merge, production endpoint change or model promotion.

## Stage 5.5.2 B — context
Explicit user topic switches start a persistent topic epoch. Conversation and planner prompts use the active epoch; separately retained user constraints continue to apply unless superseded. This is an explicit English-language reset detector, not proof of correct interpretation of all implicit or multilingual topic shifts.

## Stage 5.5.2 C — retrieval
Catalog search renders bounded canonical records, distinguishes metadata-only from verified data files/licensing, and omits unsupported record links on known catalog hosts. A no-match or provider failure is not proof of dataset absence. Known OpenAlex retractions are rejected, including duplicates; a non-flagged record is not independently certified unretracted. DOI syntax is not verification of identity. Paper retrieval is still abstract/metadata bounded. Rights-cleared full-text acquisition and empirical data registration remain in the independent acquisition pipeline; no new sources have been represented as reviewed.

## Stage 5.5.2 D — model evaluation
Run on one allocated CUDA GPU after cloning this branch and installing ML dependencies. Use a read-only HF token from the runtime secret store. Start with the existing 14-question smoke check; for a release-quality benchmark use the independently reviewed and leakage-audited holdout, not the generated seed.

```bash
CUDA_VISIBLE_DEVICES=0 python training/evaluate_checkpoint.py --mode hf \
  --model Qwen/Qwen2.5-7B-Instruct \
  --adapter Jyothirmayudu/researchflow-qwen25-7b-sft-v0-1 \
  --eval-data training/data/quick_eval.jsonl --output /kaggle/working/pinned_eval.json
python training/blind_benchmark.py queue --report /kaggle/working/pinned_eval.json \
  --eval-data training/data/quick_eval.jsonl --queue /kaggle/working/review_queue.json \
  --private-key /kaggle/working/private_mapping.json
```

The evaluator resolves immutable Hub revisions, reports exact dataset digest, and preserves raw base and adapter messages under identical generation settings. This pins evaluated artifacts, not the historical training base revision. Local adapter evaluation records the weights hash but is excluded from the blinded remote-artifact workflow. Keep the mapping private from reviewers. Independent researchers receive only the queue (with prompts and evidence), check correctness, intent, evidence and constraints, mark material errors, and explain ratings. Review format: object containing queue_sha256 (canonical JSON SHA from the paired key), reviewer (name or ID), independent_human_attestation (true), and ratings (array of objects with id and answers mapping A/B to correctness, intent, evidence, constraints integers 0–2, major_error boolean, notes string). After signed-off review, score with:

```bash
python training/blind_benchmark.py score --queue review_queue.json \
  --private-key private_mapping.json --review completed_review.json --output reviewed_scores.json
```

This aggregates reviewer judgments; attestation does not authenticate reviewer identity. No score automatically authorizes release. Do not share private benchmark material publicly.

## Stage 5.5.3 — candidate training gate
Use the existing reviewed curriculum compiler, source rights/provenance/evidence records, and independent human reviews. The candidate trainer also reproduces the manifest and compares against the exact prior SFT/DPO files if supplied; the user must explicitly declare a fresh-base run or provide prior SFT and any actually used DPO. The trainer always initializes from the base checkpoint, not the old adapter. Prior-data scans are for evaluation independence, not model continuation. Exact and lexical near-duplicate checks cannot prove semantic independence or base-pretraining isolation. Preserve the actual historical dataset and do not substitute reconstructed seed rows as evidence of consumption. Candidate training requires an immutable base SHA, explicit --confirm-reviewed-training, and an empty output directory. Smoke tests remain separate and unpublishable by the trainer. No candidate training was authorized or run here.

## Stage 5.6 — staged website integration contract
Use the existing custom-only ResearchFlow backend configuration and separately hosted SFT model server. A Hub repository URL is storage, not an inference endpoint. No production URLs or secrets should be modified. On a private staging deployment, set RF_STAGING_MODEL_URL and RF_STAGING_SERVICE_URL to distinct staging origins (HTTPS or loopback), RF_STAGING_MODEL_KEY and RF_STAGING_SERVICE_KEY to separate secrets, and RF_STAGING_MODEL, RF_STAGING_BASE_REVISION, RF_STAGING_ADAPTER_REVISION, RF_STAGING_ADAPTER_SHA256 to independently recorded expected identity. Run:

```bash
python training/staging_preflight.py --confirm-staging --output staging_probe.json
```

The checker verifies authenticated model identity, model list, idle state, custom-only live service configuration, refusal of unauthenticated chat, and a single synthetic chat via the Research AI API. It refuses known production/Hub origins, redirects and missing identity. It does not test Vercel frontend rendering, browser session auth, concurrency, long context, service availability or cryptographically attest the serving process. For preview, point the server-side Research AI URL/token at the staging service; keep all model keys server-side. Complete actual browser tests and load tests with a stable host before requesting production cutover. A Kaggle GPU notebook is an experimental lab, not an always-on inference host.

Release remains blocked: real independent source/curriculum review, leakage audit on actual prior corpus, fresh pinned GPU benchmarking with independent human review, actual staged end-to-end website authentication and chat tests, multi-user performance/reliability and operational approval. No paid services required for local tests; a reliable free always-on GPU is not guaranteed.
