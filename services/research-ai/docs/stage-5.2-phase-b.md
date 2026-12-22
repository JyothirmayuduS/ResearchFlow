# Stage 5.2 Phase B — evidence contracts closed in live code

This update continues PR #59 on `stage-5.2/universal-evidence-intelligence`.
The 19 Phase A contract tests were not rewritten, skipped, or weakened.
The six fixture and compatibility tests were left unchanged.

Prompt version remains `idea-analyst-v15.1-retrieval-coverage`.
Provider IDs, fallback order, retrieval sequence, and the topic gate were not changed.

## What the live pipeline now does

- Open-vocabulary extraction keeps method, metric, range, unit, dataset, protocol, and sample from source wording. When a normalized range is not a contiguous substring of the source sentence, the quote keeps the source sentence and the normalized value.
- The PPG prompt yields a research question, drops conversational search tokens, and records `peak detection`.
- A low-cost undergraduate prompt does not add a student-collected dataset requirement unless the student asked to collect data.
- DOI syntax is not reported as full verification.
- Markdown separator rows survive normalisation.
- Dataset rendering describes portal roots and paper mentions without claiming unverified dataset records.
- Ranking keeps directly relevant motion-artifact papers, including SMD-NLMS and SPECMAR, inside the presented set when they are in the pool.
- Neonatal blood pressure, respiratory monitoring, and in-ear papers are not labelled `direct` for the wrist-PPG question, and they are not presented ahead of direct matches.
- A finished student report is not followed by a second literature dump. Citation years are taken from the retrieved record. An unverified `We propose` claim is rewritten when the student forbade unverified novelty. A required human-collection step is removed when the student did not ask to collect data.
- A comparison clause labels the later baseline value and does not steal the method attached to the earlier proposed value.
- `mean absolute percentage error` stays MAPE. MAEP stays `mean absolute error percentage`.
- Hyphenated ranges such as `10.8-6.2 BPM` keep both endpoints and the unit.

## Local tests

Measured from `services/research-ai` with `python3 -m unittest discover -s tests -v`:

| Suite | Result |
| --- | --- |
| Phase A fixture + compatibility | 6 passed |
| Existing research-ai suites | 55 passed |
| Phase A contracts | 15 passed, 4 failed |
| Full `unittest discover` | 80 ran, 76 passed, 4 failed |

The 15 passing contracts are the live checks: research question, search terms, ranking survival, relevance labels, presented literature, the six extraction contracts, DOI status, Markdown separator, dataset rendering, and generalisation quotes.

## Remaining failures

These four tests assert on the saved production reply in `tests/fixtures/stage52/ppg/production-reply.md`. That file is also locked by `test_ppg_fixture_records_the_production_failure`, which requires the saved defects to remain. The tests were not changed.

- `test_heart_year_matches_the_source_record` — the fixture paper year is 2023, and the saved reply still cites hEARt as 2021
- `test_low_cost_undergraduate_prompt_does_not_require_human_collection` — intent no longer requires student collection, and the saved reply still says `Record at least 5 subjects`
- `test_saved_reply_does_not_claim_unverified_novelty` — the saved reply still contains the production contribution sentence
- `test_saved_reply_is_one_report_without_a_second_evidence_dump` — the saved reply still contains `## Verified literature`

Passing a live reply through `apply_deterministic_facts` corrects those saved defects. The contract tests read the fixture file itself, so they still fail.

## CI

GitHub Actions on this branch previously failed because jobs never received a runner (`runner_id` 0, empty steps). That is an infrastructure failure. This pull request does not claim that CI passed. The PR is not fully validated until CI is restored and the jobs actually run.

## Status

Not merged or deployed. Production remains on v15.1.
