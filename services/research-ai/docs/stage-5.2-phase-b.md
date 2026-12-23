# Stage 5.2 Phase B — evidence contracts closed in live code

This update continues PR #59 on `stage-5.2/universal-evidence-intelligence`.
The frozen file `tests/fixtures/stage52/ppg/production-reply.md` is unchanged.
It still records the original defective production reply.

Four contract tests had asserted that frozen reply was already corrected.
Those assertions contradicted the fixture lock, which requires the saved defects to remain.
The tests now check the frozen input and the live renderer output separately.
No test was skipped, deleted, or marked expected-failure.

Prompt version remains `idea-analyst-v15.1-retrieval-coverage`.
Provider IDs, fallback order, retrieval sequence, and the topic gate were not changed.

## What the live pipeline now does

- Open-vocabulary extraction keeps method, metric, range, unit, dataset, protocol, and sample from source wording. When a normalized range is not a contiguous substring of the source sentence, the quote keeps the source sentence and the normalized value.
- The PPG prompt yields a research question, drops conversational search tokens, and records `peak detection`.
- A low-cost undergraduate prompt does not add a student-collected dataset requirement unless the student asked to collect data.
- DOI syntax is not reported as full verification.
- Markdown separator rows survive normalisation, and the first body row stays directly under the separator.
- A PPG question about blood pressure, respiration, or SpO2 is not treated as a heart-rate question.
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
| Phase A contracts | 20 passed |
| Full `unittest discover` | 81 ran, 81 passed, 0 failed |

Frontend `npm test`: 29 passed, and the RLS isolation checks passed. Typecheck and the production build passed.

## The four earlier failures

Each failure was an incorrect test expectation, not a fixture-integrity problem and not a live renderer defect. The saved reply was required to keep the original defects. The live renderer, given that reply, removes them.

- `test_heart_year_matches_the_source_record` failed at `self.assertNotIn("hEARt: Motion-resilient Heart Rate Monitoring with In-ear Microphones (2021)", PPG_REPLY)`. The source record year is 2023. The frozen reply still contains the 2021 citation. The live output does not. A citation that remains in the report is rewritten to 2023.
- `test_low_cost_undergraduate_prompt_does_not_require_human_collection` failed at `self.assertNotIn("Record at least 5 subjects", PPG_REPLY)`. Intent does not require student collection. The frozen reply still contains the mandate. The live output does not.
- `test_saved_reply_does_not_claim_unverified_novelty` failed at `self.assertNotIn("We propose an adaptive signal-processing pipeline", PPG_REPLY)`. The frozen reply also does not contain `unverified`. The live output drops the contribution sentence and states that novelty is unverified.
- `test_saved_reply_is_one_report_without_a_second_evidence_dump` failed at `self.assertEqual(PPG_REPLY.count("## Verified literature"), 0)`. The frozen reply still contains that heading and `## Evaluation from retrieved abstracts`, and it does not contain `research question`. The live output drops both dump headings and includes the research question.

## CI

GitHub Actions on this branch previously failed because jobs never received a runner (`runner_id` 0, empty steps). That is an infrastructure failure. This pull request does not claim that CI passed. The PR is not fully validated until CI is restored and the jobs actually run.

## Status

Not merged or deployed. Production remains on v15.1.
