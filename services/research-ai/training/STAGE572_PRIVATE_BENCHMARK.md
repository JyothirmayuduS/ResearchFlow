# Stage 5.7.2 — frozen private benchmark and blinded pairwise review

Draft, CPU-only implementation. No weights loaded, no GPU inference/training,
no merge or deployment. No human-authored independent benchmark has yet been
supplied, no reviewer approval has been fabricated, and no model earns a
release gate from this tooling.

## Why a distinct benchmark

The eight Stage 5.6.2 development prompts are exposed regression tests, not
release data. The previous raw run produced four valid JSON envelopes per
variant, but both models made material errors. Structured format is not a
scientific quality measure. A release benchmark must be independently authored
and reviewed, with a separate custodian and an immutable input set. This
workflow uses the existing raw HF evaluator for a paired base/adapter comparison;
the product's retrieval/planner/calculator/UI must be validated separately.

## Custodian preparation (private, not GitHub)

Use a local private directory or controlled institutional store. Keep benchmark
questions, sources, reference/negative targets, raw outputs, mapping, and
reviews out of training author access, public notebooks and source control.
The script creates new files with owner-only permissions where supported;
it is NOT an authentication system, encrypted store or access-control service.
The custodian must verify identity, licenses and independence in reality.

1. Obtain an evaluation-only reviewed curriculum Bundle (schema from
   `reviewed_curriculum.py`). Every case must be human-authored, with a
   content-bound human review declaration, separate authors/reviewers,
   source snapshot/rights metadata and both reference and negative targets.
   Do not relabel assistant-generated pilot cases as human authored.
2. Obtain the complete, actual prior exports for every adapter training phase
   that was used. Use the original SFT files and DPO files if used; regenerate
   neither and do not substitute reconstructed data. Provide their SHA-256
   digests, plus training author, lineage, topic and source inventories.
   A digest binds supplied bytes; it does not prove the historical optimizer
   consumed them.
3. Prepare a private JSON protocol with these exact top-level fields:

```json
{
  "custodian": "",
  "attestations": {
    "private_eval_access_controlled": false,
    "all_consumed_training_exports_supplied": false,
    "source_lineage_inventory_complete": false,
    "semantic_and_translated_overlap_reviewed": false,
    "evaluation_authors_excluded_from_training": false
  },
  "prior_exports": [],
  "training_authors": [],
  "training_lineages": [],
  "training_topics": [],
  "training_source_groups": [],
  "training_source_locators": [],
  "training_source_content_sha256": [],
  "model": "",
  "adapter": "",
  "base_revision": "",
  "adapter_revision": "",
  "max_new_tokens": 768
}
```

The template is intentionally blocked. A real custodian fills the inventory,
adds each prior export as an object with `kind` (sft/dpo) and `sha256`,
sets real model IDs and immutable 40-character revisions and attests only
after actual verification. The prior sources' content digest is the SHA-256
of exact UTF-8 content. Existing curriculum coverage applies to the eval split:
at least 300 cases, at least 30 per each of seven capability categories, at
least five disciplines, multiple languages, source and lineage diversity,
among other checks. These are provisional engineering thresholds, not a
sample-size justification or guarantee of broad quality.

```bash
cd services/research-ai
python -m training.private_benchmark freeze --bundle /private/eval-only.json \
  --protocol /private/protocol.json --prior /private/original-sft.jsonl \
  --out-dir /private/frozen-v1
```

Add another `--prior` for every consumed training export declared by hash.
The compiler refuses missing or changed exports, prior lexical/shape overlap,
training identity/topic/source/lineage conflicts, internal duplicates, exposed
development probes, inadequate coverage, stale or missing review declarations.
It exports raw input only, with the full approved source snapshots rather than
answer-selected excerpts. The target answers remain in the private Bundle;
source evidence may naturally include facts necessary to answer the question.
The frozen manifest binds exact dataset, protocol, case and source metadata
through bundle/case digests and predeclares raw model revisions and token cap.
Actual input length constraints of the raw evaluator still apply. No automatic
shortening. Legacy raw probes preserve their original system prompt; new
frozen cases use a clearer JSON-status instruction (do not compare historical
format scores directly to the new prompt).

## Future raw comparison (NOT authorized/executed for this implementation)

When the private frozen input is genuinely ready, the custodian may run the
existing `training/evaluate_checkpoint.py --mode hf --raw-only` with
`--eval-data /private/frozen-v1/private_eval.jsonl` and exact IDs, revisions,
and `--max-new-tokens` from the manifest. Use a single visible CUDA GPU, no
model lab process, private secrets, no public Kaggle output. The raw evaluator
does greedy decoding with identical prompts and no backend tools. This stage
does not validate actual GPU execution or assert deterministic GPU results.

## Independent review

```bash
python -m training.private_benchmark queue --bundle /private/eval-only.json \
  --frozen /private/frozen-v1/frozen_manifest.json \
  --eval-data /private/frozen-v1/private_eval.jsonl --report /private/raw.json \
  --out-dir /private/review-v1
```

Only share review_queue.json with two distinct human subject-matter reviewers
who are neither benchmark authors/case reviewers, training authors nor the
custodian. Each independently reviews both randomized A/B options for each
case. The packet includes supplied data, pre-reviewed reference and negative
example as aids, but equivalent correct answers must not be penalized.
Answers can reveal style/model identity indirectly; blinding is not guaranteed.

Each returns a separate JSON object with `reviewer`,
`independent_human_attestation` (true only after actual review),
`queue_sha256` (canonical digest from private_mapping.json, share this digest
only), and `ratings`: a row per case with `id` and `answers` mapping A/B to
correctness, intent, evidence and constraints (0 wrong, 1 partial, 2 correct),
major_error (boolean), and notes (nonempty). Score scientific correctness, not
similarity to reference. Mark material mistakes and incomplete/truncated
answers explicitly.

```bash
python -m training.private_benchmark score --frozen /private/frozen-v1/frozen_manifest.json \
  --queue /private/review-v1/review_queue.json --key /private/review-v1/private_mapping.json \
  --report /private/raw.json --review /private/reviewer-one.json \
  --review /private/reviewer-two.json --output /private/paired-summary.json
```

The score step verifies frozen run identity and raw answers against the private
mapping, distinct reviewer declarations, complete ratings and packet hashes.
Reports per-reviewer results, category denominators, descriptive paired scores
and major-error/score disagreements. Any disagreement requires separate
adjudication; no automated majority or passing decision. Equal answer texts
cannot establish mapping identity from text alone. All results are descriptive,
not statistically independent observations or promotion decisions. Reviewer
identity and true independence are not authenticated. Trusted custodian must
preserve manifests/mapping externally; hashes are not signatures. Semantic
paraphrases, translations and base pretraining overlap may escape lexical
screening. No actual benchmark cases or human approvals are committed.

## Test

```bash
python -m unittest discover -s tests -p 'test_stage572_private_benchmark.py' -v
python -m unittest discover -s tests
```

Unit tests use isolated mock author/reviewer/model-output fixtures and only
relax breadth inside fixture tests to exercise the successful path. The real
gate rejects the small pilot. No real benchmark or model quality validated.
