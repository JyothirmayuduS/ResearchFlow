# Stage 5.2 Phase B — open-vocabulary extraction, association, and provenance

Phase B only. Ranking, relevance labels, research-question generation, DOI verification status, Markdown normalisation, dataset-portal rendering, novelty checks, and report shape are unchanged.

Prompt version remains `idea-analyst-v15.1-retrieval-coverage`.

## What changed

`services/research-ai/app/evidence.py` now extracts methods, metrics, datasets, and units from source wording.

- Method extraction and method-to-result association are separate.
- A method, metric, dataset, or unit does not need to appear in a supported-term catalog.
- Synonym maps only normalize a stated name, such as `mean absolute error` to `MAE`, or `beats per minute` to `bpm`.
- Extracted results keep the source sentence, paper identifier, dataset, protocol, unit, uncertainty, sample, role, and association confidence when the abstract states them.
- Relative reductions such as `reducing the mean absolute error by 22.6%` are not stored as absolute MAE.
- MAEP stays distinct from MAE.
- Ranges keep both endpoints and the unit.
- Unknown associations stay `unknown`.
- `verified` stays false for abstract-only extraction. `verification_status` is `abstract_only`.

`extract_abstract_methods` now uses the same open-vocabulary extractor.

## Compatibility

Existing EvidenceTests still pass, including Decision Tree, DenseNet121 RMSE 4.14, Random Forest RMSE 4.97, XGBoost/LSTM association, and unknown method when the producer is unstated.

Provider IDs, fallback order, retrieval sequence, and the topic gate were not changed.

## Local tests

Measured on this branch after the Phase B extraction change:

| Suite | Result |
| --- | --- |
| Phase A fixture + compatibility | 6 passed |
| Existing research-ai suites | 55 passed |
| Phase A contracts | 6 passed, 13 failed |
| Full `unittest discover` | 80 ran, 67 passed, 13 failed |

Resolved Phase A contracts:

- SMD-NLMS result keeps method, unit, dataset, and protocol
- Relative 22.6% MAE reduction is not stored as absolute MAE
- Metric ranges keep spaces and units
- MAEP is not extracted as a second MAE
- Neonatal 9.67 keeps mmHg and is not a heart-rate MAE
- SPECMAR keeps method, 2.09, and BPM

## Remaining contract failures

These tests were left unchanged.

Later-phase gaps:

- Research question, search-term hygiene: Phase C and Phase D
- Ranking survival and relevance labels: Phase D
- DOI syntax reported as verified: later verification work
- Markdown separator, dataset rendering, one-report shape: Phase C and Phase E
- Human-collection requirement: Phase F

Frozen production-reply assertions:

- `test_heart_year_matches_the_source_record` fails because the saved reply still cites hEARt as 2021
- `test_saved_reply_does_not_claim_unverified_novelty` and `test_saved_reply_is_one_report_without_a_second_evidence_dump` assert against the saved production reply

Generalisation quote check:

- GraphSAGE-Lite, SMD-NLMS, THD+N, PLSR, mixed-effects treatment effect, and Helioformer-XR now extract
- CVoD-T extracts method `CVoD-T estimator`, metric `systolic error`, value `11.4 to 6.8`, unit `mmHg`, and sample `n = 42`
- The contract then requires the normalized range `11.4 to 6.8` to appear inside the quote
- The preserved source sentence is `from 11.4 mmHg to 6.8 mmHg`, so that substring is absent
- The test was not rewritten

## Limitations

- Method lists can still include extra source tokens such as `RSS` or dataset names that were not removed
- Association uses source aliases and limited anaphora; unsupported links stay unknown
- This phase does not change ranking, report rendering, or production

## Status

Phase B extraction is implemented on the pull request branch. It is not reviewed, merged, or deployed. Production remains on v15.1.
