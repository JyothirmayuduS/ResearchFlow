# Stage 5.5.1 B — bounded runtime reasoning verification (draft)

This is a backend and offline evaluator change on top of Stage 5.5.1 A.
It does not update the V0.1 adapter, start training, change hosting, or authorize a release.

## What changed

- Exact rational arithmetic for explicit, single binary confusion matrices
  (precision, recall, F1, accuracy, specificity, balanced accuracy) and explicit
  Bonferroni family-wise alpha/test counts. Verify named values, fractions,
  rounded decimals and percentages rather than matching reference substrings.
  Conflicting values are flagged; missing or ambiguous syntax is unverified.
  Undefined denominators are not silently assigned a zero. The solver uses
  no external model or evaluated code. It checks only recognized scalar
  assignments, not arbitrary tables, equations, natural-language mathematics,
  multi-model comparisons, or metric semantics.
- Runtime, dataset builder and offline evaluation use the same arithmetic and
  causal screens. Scope threshold claims to the matched text and permit decimal
  threshold values. Detect explicit recommendations to tune on a final test
  split or endorse full-data preprocessing as harmless. These are narrow
  English-language screens, not an exhaustive methodology validator.
- Selection lock requires lexical evidence for every referenced entity, rather
  than one substring from any candidate. New inline-code literals are review
  signals, not hallucination verdicts. No claim of semantic entity resolution,
  exclusion handling, or multilingual comprehension is made.
- The existing optional bounded reviewer receives selected entities, retained
  context, actual available evidence records and complete draft within a size
  budget. Reject malformed responses and non-boolean flags. A failed core flag
  is retained even with unrelated minor issues. No additional provider call is
  introduced. The provider can be the same as the generator; this is not a
  guarantee of independent model identity or factual verification.
- At most one bounded repair, with retained constraints and context; reject
  newly introduced major codes and repairs that erase checked arithmetic.
  Preserve prior reviewer issues; a modified draft is not independently
  reviewed again. Surface unavailable/stale review and incomplete arithmetic
  via API warnings. A serious unresolved issue is disclosed, not universally
  blocked or corrected. Frontend warning rendering and live reviewer behavior
  are not validated here.

## Local validation (CPU)

    python -m unittest discover -s tests
    python training/build_dataset.py --out-dir /tmp/rf-stage551b
    python training/evaluate_checkpoint.py --mode deterministic-reference \
        --eval-data /tmp/rf-stage551b/heldout_eval.jsonl --output /tmp/rf-stage551b-audit.json

192 Python tests pass, including 14 new targeted regression tests.
Rebuilt 5,500 SFT rows, 5,500 DPO rows and 320 generated held-out rows.
All chosen rows pass the current gate. Corpus remains release-ineligible.

| Screen | Phase A accepted bad examples | Phase B accepted bad examples | Phase B accepted references |
|---|---:|---:|---:|
| Methodology (all 320) | 60.62% | 50.94% | 100% |
| Evidence/overall screen (all 320) | 68.75% | 59.06% | 100% |
| Math (45) | 40% | 40% | 100% |
| Conversation (45) | 48.89% | 48.89% | 100% |
| Feasibility (35) | 25.71% | 25.71% | 100% |

Lower bad-example acceptance is desirable; these are generated negative-pair
screens, not model quality measures. The evidence rate shares overall verifier
failures, so an improvement is not proof of better citation verification.
Numeric verification covers 18/45 reference math cases (nine explicit confusion
matrices and nine Bonferroni examples). Their paired wrong answers are rejected
or unverified; no claims of exact correction on the other 27 cases. Threshold
ranking negatives now detected in 9/9 generated pairs; the incompatible-metric
ranking and majority-class traps still evade their screens (9/9 each).
The same generated corpus is template-overlapping and synthetic. Removing the
legacy reference-token screen changes measurement semantics; do not compare
the math score as though the metric had not changed.

Still required: independent corpus and benchmark, genuine citation-to-claim
verification, robust context/constraint reasoning and more numerical tasks,
human review of both false approvals and false rejections, full live inference
and frontend integration tests, and actual V0.1 GPU evaluation. No production
or model promotion is authorized. No retraining is recommended yet.
