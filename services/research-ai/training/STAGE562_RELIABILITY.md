# Stage 5.6.2 — contextual response gates and curriculum redesign safeguards

Draft only. No GPU training, weight modification, merge, paid hosting or deployment.

## What the observed live output established

The computed two-model cost comparison is correct because a deterministic calculator produced it, not because the SFT model improved. The underlying model still returned conflicting group-split advice, renamed the accuracy metric, introduced camera flash, and proposed unrelated smart-meter/hydroelectricity details and a predetermined improvement. The model itself has not been validated on unfamiliar problems.

For the owned checkpoint, the explicitly recognized local grouped-validation and missing-prior-review planning tasks now return a bounded procedural answer instead of retaining the unreviewed draft. The original model is still invoked once (preserves existing experimental inference contract); its draft is not displayed for these narrowly recognized tasks. Explicit retrieval requests and other tasks do not use this replacement. This is an intentional quality-vs-flexibility tradeoff, not a general semantic solution. Metadata and notebook status identify the answer source; warnings distinguish deterministic calculation/scaffolds from model answers. The model's self-rated confidence is not carried into replaced responses; the schema uses a fixed uncalibrated 0.5 placeholder. This does not establish factual accuracy of unrestricted model prose.

## Reconstructed generator audit (CPU, actually executed)

Reproducible command: python training/audit_curriculum.py --output /tmp/reconstructed_audit.json

See reports/stage562_reconstructed_template_audit.json, generated from the current legacy generator at the prior draft commit dd11999. Of 5,500 chosen training answers, 1,779 were unique after normalization, with 3,721 repetitions beyond the first and 120 templates after masking known generator topic fields and numbers. All 320 held-out prompt/target rows matched a masked training shape; 34 held-out questions and 39 chosen answers matched exact normalized training text. Topics were disjoint by slug, not by template. 500 generated training cases include synthetic evidence fixtures. This is evidence of serious template overlap in the reconstructed generator, **not proof of historic training file consumption or actual model memorization**. Do not treat this benchmark as independently validated.

The new template_audit.py also fingerprints the actual supplied SFT/eval JSONL exports, optionally DPO, with a generic mask (numbers, links, inline literals). It reports exact repetition, masked counts, and overlap, without embedding actual case text in the summary. A reconstructed dataset must be labeled as such. The historical Kaggle SFT files are not available to this environment; if you still have the exact original files, preserve them and audit those instead. DPO export generation is not evidence of DPO completion.

```bash
python training/template_audit.py --sft training/data/sft_train.jsonl \
  --eval training/data/heldout_eval.jsonl --dpo training/data/dpo_train.jsonl \
  --reconstructed --output /kaggle/working/template_audit.json
```

Omit --reconstructed only when auditing files actually provided from the prior run; even then consumption is not independently established. Masking is lexical, not semantic, and cannot prove corpus independence or identify all variants. Legacy task extraction uses prompt delimiters and may be imperfect. Keep audit artifacts private where source content is private.

## Candidate curriculum policy

The reviewed compiler now also blocks long question/chosen/rejected fields with identical masked shapes across splits or high concentration within a split (>max(5, ceil(2% split))). The thresholds are provisional engineering policy. Legitimate similar templates can be flagged; diversify and re-review affected cases rather than inventing approvals or renaming case IDs. Existing manifest files must be recompiled under the new policy; do not modify review digests or call an unreviewed corpus eligible. Existing provenance, source rights, human review, lineage, source and lexical near-duplicate checks remain required. No new training records or independent human reviews have been fabricated. Real reviewed data and actual historical-file audit are outstanding.

## Reference-free model comparison (no training)

Eight assistant-authored development probes are included in curriculum_data/stage562_development_probes.jsonl. They are **not** a human-authored held-out release benchmark; keep them out of training. They test varied task forms without model-derived gold answers. Independent subject-matter reviewers must author and review separate release cases.

```bash
python training/open_eval.py --input training/curriculum_data/stage562_development_probes.jsonl \
  --output /kaggle/working/stage562_open.jsonl
CUDA_VISIBLE_DEVICES=0 python -u training/evaluate_checkpoint.py --mode hf --raw-only \
  --model Qwen/Qwen2.5-7B-Instruct --base-revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --adapter Jyothirmayudu/researchflow-qwen25-7b-sft-v0-1 --adapter-revision 407d9d8fabdb42684f9db9150d046827cecd09d6 \
  --eval-data /kaggle/working/stage562_open.jsonl --output /kaggle/working/stage562_raw_eval.json
python training/blind_benchmark.py queue --report /kaggle/working/stage562_raw_eval.json \
  --eval-data /kaggle/working/stage562_open.jsonl --queue /kaggle/working/stage562_review_queue.json \
  --private-key /kaggle/working/stage562_private_mapping.json
```

Use a separate clean GPU process, no model lab loaded, HF_TOKEN from a secret. Raw-only mode provides same system/user messages to base and adapter with no retrieved evidence, planner, calculator, postprocessing or expected-answer injection. It reports only structured-envelope validity and raw outputs; no mathematical, factual or reasoning score is automatically assigned. The blinded packet is for genuinely independent reviewers; do not share the private mapping. Use template_audit.py with --eval pointing to prepared raw probes to compare question-only exact/masked matches against prior SFT. Any release benchmark requires independent authors, overlap and provenance audit, sufficient breadth, human judgments and actual end-to-end load tests. Never promote based on these eight development cases.

## Remaining blockers

Open-ended semantic contradiction detection for unrestricted tasks; reviewed rights-cleared diverse training records; independent reviewer availability and live raw GPU comparisons; frontend staging, stable hosting and release approval. All tests in this change are deterministic or mock protocol tests, not proof of model generalization.
