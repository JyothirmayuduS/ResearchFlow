# Stage 5.7.1 — exposed-probe quarantine and curriculum integrity

Draft, CPU-only. No training, weight changes, merging, production deployment,
or new human approvals. Current V0.1 checkpoint remains an experimental artifact.

## Findings from the eight raw paired development probes

The two models each returned four valid structured envelopes out of eight.
This is not an accuracy score. Both made significant arithmetic or experimental
design errors. V0.1 incorrectly calculated screening costs and accuracy,
asserted a fractional number of unique windows from overlap alone, and
introduced unrelated variables. It did better on writer-isolated handwriting
validation and character error rate. The base also produced invalid arithmetic
and a non-runnable two-example, single-class audio classifier. The comparisons
are development diagnostics, not independently reviewed benchmark results.

The previous reconstructed Stage 5.5 corpus audit (1,779 unique normalized
chosen replies among 5,500 rows; all 320 held-out questions matched a masked
training template) suggests a curriculum problem. It does not establish what
the historical run consumed, semantic similarity, or causal model degradation.

## Implementation

- Every checked-in `*_development_probes.jsonl` is treated as reserved; the
  Stage 5.6.2 registry must exist and must not be empty. Registry file digests,
  matched case IDs, split, fields and match types enter the compiled manifest.
- Exact, number/literal-masked, embedded masked, and near-lexical matches are
  screened against both candidate splits, both targets, conversation history
  and source text. Any finding blocks candidate eligibility, including reuse as
  a negative example. Distinct IDs and role changes do not authorize reuse.
- Cross-role masked leakage between train and evaluation is included in the
  existing shape audit. Existing source, lineage, near-duplicate, diversity
  and human review checks remain mandatory.
- Older compiled manifests must be rebuilt; verification recompiles and binds
  the new registry digest. Explicit experimental smoke runs remain available
  under the existing noncandidate policy; do not initiate them for this stage.
- This is lexical defense in depth, not semantic paraphrase detection, actual
  access control or authenticated identity. New exposed evaluation packets
  must be registered. Independently reviewed semantic/translated overlap and
  author separation remain necessary. The compiler cannot establish base
  pretraining contamination or prevent a person editing the trusted code.

## Reproduce locally (no GPU)

```bash
cd services/research-ai
python -m unittest discover -s tests -p 'test_stage571_curriculum_integrity.py' -v
python -m unittest discover -s tests
python training/reviewed_curriculum.py --bundle training/curriculum_data/stage551c_pilot.json --out-dir /tmp/rf-stage571-pilot
```

The existing 21-case pilot is only assistant-authored development material.
It has zero known reserved probe matches and remains ineligible for candidate
training. No new training rows or reviews are asserted.

## Next: independent benchmark and curriculum

Before a V0.2 experiment, preserve the original adapter and the exact prior
training exports if available. Establish a custodian-controlled, private
benchmark authored by people who are not training-data authors. Keep the
evaluation cases, reference answers, source lineage, hashes and independent
review packets outside training authors' access. Existing exposed prompts
are regression tests only. Score raw blind paired predictions independently
on factual correctness, task completion, source grounding and constraints;
report per-category sample sizes and major errors, not just JSON validity.
Test the complete product separately from the raw model.

Expand rights-cleared literature and dataset examples using the acquisition
pipeline; require rights, actual evidence, independently checked calculations,
and genuine human review. Vary research tasks and response structures; do
not create a large corpus by replacing names or numbers in a few templates.
The existing provisional candidate minimums are not evidence of adequate
coverage. Start a fresh pinned base for any authorized V0.2 training
experiment only after reviewed corpus and benchmark readiness, then compare
base/V0.1/V0.2 with identical inputs. No release until independent quality,
integration and hosting gates pass.
