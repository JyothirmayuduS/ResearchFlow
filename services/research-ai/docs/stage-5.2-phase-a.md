# Stage 5.2 Phase A — fixtures, failing contracts, evidence-model inspection

Phase A only. Production extraction, ranking, rendering, provider IDs, fallback order, retrieval sequence, topic-gate drops, and the no-padding rule are unchanged.

Prompt version remains `idea-analyst-v15.1-retrieval-coverage`.

This is not a PPG-only patch. The 22 December 2026 PPG Idea Analyst reply is the required regression fixture. The same contracts also cover unseen terminology from other disciplines.

## Scope of this phase

Implemented in Phase A:

- Saved PPG prompt and production reply as regression fixtures.
- Frozen 14-paper PPG pool for ranking and extraction replay.
- Cross-domain generalisation passages with human-reviewed ground truth.
- Compatibility locks for v15.1 retrieval configuration.
- Contract tests that describe required evidence behaviour and currently fail on v15.1.

Not implemented in Phase A:

- Open-vocabulary extraction (Phase B).
- Single structured report contract (Phase C).
- Retrieval and ranking improvements (Phase D).
- Novelty overlap and dataset-record provenance (Phase E).
- Feasibility-aware methodology and benchmark scoring (Phase F).
- Database migrations, UI changes, production deploy, Stage 6.

## Confirmed root causes

These causes were inspected on main `ae180a8` and reproduced against the frozen fixtures. They are architectural, not PPG-specific.

### Intent and query construction

`parse_research_intent` keeps framing tokens such as `develop` and `objective` in `search_terms`. Named methods come from a closed `_METHODS` list, so `peak detection` is absent from `methods_named`. `research_questions` stays empty because the numbered asks do not end in `?`. Literature detection looks for words such as `literature` and `related work`, so the saved ask `closely related academic research` does not set the literature section.

When datasets are requested, `dataset_requirements` always adds `student-collected measurements where public data is not enough`. The saved prompt asked for a low-cost final-year undergraduate plan. It did not authorize new human collection. Ethics and a numeric budget are not in that saved text.

### Retrieval ranking

Provider order remains OpenAlex, then arXiv, Europe PMC, PubMed, Semantic Scholar, and Crossref. Topic-gate drops and the no-padding rule still work on the hostel-water junk fixture.

On the frozen 14-paper PPG pool, `_rank_and_trim(..., limit=8)` keeps hEARt in slot 8 and drops:

- DOI `10.1109/access.2026.3730182` (SMD-NLMS), rank 10
- DOI `10.1007/s11517-018-1909-x` (SPECMAR), rank 14

The production idea run did not store the pre-trim pool. A local v15.1 replay of the same student prompt previously retrieved SMD-NLMS and ranked it ninth in a larger pool. The frozen fixture reproduces the same class of failure: a directly relevant paper can be retrieved and then trimmed.

`classify_relevance` is an audit label. Neonatal blood pressure, respiratory monitoring, and in-ear papers are labelled `direct` for this wrist-PPG prompt. Ranking does not use those labels as a keep or presentation rule.

### Extraction

`evidence._METHOD_NAMES` is a closed catalog of mostly machine-learning names. NLMS is in `academic_hooks._METHOD_CATALOG` and absent from `evidence._METHOD_NAMES`. Method-to-result pairing also requires a catalog name followed by a verb such as `achieved` or `yielded`. Otherwise the method is `unknown`.

`ExtractedResult` stores method, metric, value, unit, source id, quote, and a `verified=True` flag. It has no dataset, protocol, role, uncertainty, or association-confidence field. `_value_near` strips spaces from ranges, so `10.8 to 6.2` becomes `10.8to6.2`. The metric catalog does not include MAEP, THD+N, treatment effect, median absolute deviation, or systolic error. Relative reductions such as `reducing the mean absolute error by 22.6%` are stored as absolute MAE.

`verified=True` on every extracted row overstates source verification.

### Source verification

`verify_paper` sets `verification_status="verified"` when the DOI matches `10.` syntax and the topic gate passes. That is not DOI resolution, metadata reconciliation, abstract verification, or claim verification. The hEARt production citation used year 2021 while the fixture record year is 2023.

### Datasets

`datasets.py` verifies portal roots, not dataset records. `render_verified_datasets` states that specific dataset records are not claimed and suggests search terms taken from the contaminated intent terms.

### Novelty and report rendering

The saved reply proposed accelerometer-guided spectral subtraction even though the student forbade unverified novelty. Orchestration still asks for a contribution sentence. There is no overlap check against retrieved papers.

`apply_deterministic_facts` appends a second literature table, citations, evaluation lines, and portal list when the model reply does not already contain the portal URLs. `_normalize_student_markdown` then breaks a valid `| --- |` separator row.

## Evidence-model inspection

Current application structures:

| Structure | What it can represent | What it cannot represent |
| --- | --- | --- |
| `ResearchIntent` | problem text, search terms, a small method list, dataset requirements | open-vocabulary methods, generated research questions for this prompt, constraint-aware collection rules |
| `PaperEvidence` | paper methods, paper-level dataset name guesses, limitations, findings | relationships, roles, aliases, provenance status |
| `ExtractedResult` | metric, value, unit, method, quote | dataset, protocol, sample, comparator, uncertainty, association confidence |
| `verify_paper` fields | DOI syntax, topic overlap, relevance class | DOI resolution, claim verification against a passage |
| `DatasetEntry` | portal name and root URL | dataset record identity, licence, modality, download status |

The later evidence model should stay application-level and extensible. Phase A does not add a migration. Compatible optional fields on extracted results are enough for Phase B. Relationships should be stored separately from co-occurrence in the same abstract.

Open-vocabulary rule for later phases: dictionaries may help, but a method, metric, dataset, or unit that has never appeared in the codebase must still be extractable from the source passage, with unknown fields preserved.

## Implementation plan after Phase A

Each later phase needs its own review. Do not merge or deploy until review and measured evaluation.

### Phase B — extraction, association, metrics, provenance

Acceptance:

- Unseen methods and metrics extract from source passages without an allowlist change.
- Method extraction and method-to-result association remain separate.
- Units, ranges, relative versus absolute error, MAE versus MAEP, and dataset or protocol stay attached when the source states them.
- Unknown associations stay unknown.
- PPG fixture extracts SMD-NLMS MAE 2.43 bpm on the IEEE Signal Processing Cup 2015 20-subject set, and SPECMAR 2.09 BPM.
- Generalisation passages extract GraphSAGE-Lite, THD+N, PLSR, mixed-effects treatment effect, Helioformer-XR, and CVoD-T.

### Phase C — one report contract and research question

Acceptance:

- A complete assessment uses one report, not a coaching essay plus a second evidence dump.
- The PPG prompt yields a defensible research question about wrist PPG heart-rate error during walking and jogging versus peak detection.
- Valid Markdown separator rows survive normalisation.
- Narrow questions stay short.

### Phase D — retrieval and ranking

Acceptance:

- Search terms drop conversational framing.
- Method-oriented queries exist in addition to problem queries.
- Directly relevant papers survive ranking when they are in the verified pool, including the SMD-NLMS regression without hardcoding that DOI.
- Relevance labels affect presentation.
- Provider IDs, fallback order, retrieval sequence, topic-gate drops, and no-padding stay unchanged.

### Phase E — novelty and dataset records

Acceptance:

- A retrieval miss does not become a novelty claim.
- Overlap, partial overlap, methodological similarity, counter-evidence, candidate gap, and unverified novelty are distinct outcomes.
- Dataset recommendations distinguish verified records, portal roots, papers mentions, and unknown availability.

### Phase F — feasibility and cross-domain benchmarks

Acceptance:

- Methodology follows stated constraints. The saved PPG prompt does not require 5-subject collection.
- Human-subject work, when relevant, names review and consent requirements.
- Quality measures are reported separately. No invented before-and-after improvement.

## Fixtures

| Path | Role |
| --- | --- |
| `tests/fixtures/stage52/ppg/prompt.txt` | Saved student prompt, project `8883cbb0-5eff-4c7f-b95b-6a5b8fe08789` |
| `tests/fixtures/stage52/ppg/production-reply.md` | Saved production reply, 22 December 2026, 9:02 PM IST |
| `tests/fixtures/stage52/ppg/meta.json` | Provider, model, latency, prompt version |
| `tests/fixtures/stage52/ppg/papers.json` | Frozen 14-paper pool, including SMD-NLMS and SPECMAR |
| `tests/fixtures/stage52/generalisation/passages.json` | Unseen terminology from computer science, signal processing, electronics, environmental science, statistics, interdisciplinary, and biomedical engineering |

SPECMAR has no OpenAlex abstract in the fixture notes. The frozen abstract is the Europe PMC passage. OpenAlex year is 2018 and Europe PMC year is 2019. Year reconciliation belongs to a later verification phase.

## Tests

Run from `services/research-ai`:

```bash
python3 -m unittest tests.test_stage52_phase_a.PhaseAFixtureTests tests.test_stage52_phase_a.PhaseACompatibilityTests -v
python3 -m unittest tests.test_stage52_phase_a.PhaseAContractTests -v
python3 -m unittest discover -s tests -v
```

Measured on main `ae180a8` with Phase A fixtures only:

| Suite | Result |
| --- | --- |
| `PhaseAFixtureTests` + `PhaseACompatibilityTests` | 6 passed |
| `PhaseAContractTests` | 19 failed, as required on v15.1 |
| Existing research-ai tests plus Phase A discover | 80 ran, 19 failed, all 19 from `PhaseAContractTests` |
| Existing suites alone (`test_reasoning_retrieval`, `test_operational_reliability`, `test_production_ai_foundation`) | 55 passed |

Because CI runs `python -m unittest discover -s tests -v`, the research-ai job is expected to fail on this Phase A pull request until later phases close the contracts. That failure is the Phase A signal. Existing tests still pass.

### Contract tests that fail on v15.1

1. PPG prompt yields a research question.
2. Search terms drop `develop` and keep peak detection.
3. SMD-NLMS and SPECMAR survive ranking when present in the pool.
4. Out-of-scope papers are not labelled direct.
5. Presented literature uses relevance labels.
6. SMD-NLMS result keeps method, unit, dataset, and protocol.
7. Relative 22.6% MAE reduction is not stored as absolute MAE.
8. Metric ranges keep spaces and units.
9. MAEP is not extracted as a second MAE.
10. Neonatal 9.67 keeps mmHg and is not a heart-rate MAE.
11. SPECMAR keeps method, 2.09, and BPM.
12. DOI syntax is not full verification.
13. Saved reply does not cite hEARt as 2021.
14. Markdown separator row is preserved.
15. Dataset rendering does not contradict named records.
16. Low-cost undergraduate prompt does not require human collection.
17. Saved reply does not claim unverified novelty.
18. Saved reply is one report without a second evidence dump.
19. Generalisation passages extract unseen methods and metrics.

## Compatibility preserved

- Prompt version: `idea-analyst-v15.1-retrieval-coverage`
- Fast provider order: groq, gemini, openrouter, openai, anthropic, huggingface
- Debate synthesis order: groq, gemini, openrouter, huggingface, openai, anthropic
- Retrieval sequence: OpenAlex, then arXiv, Europe PMC, PubMed, Semantic Scholar, Crossref
- Hostel-water topic gate still drops the circumpolar junk paper and does not pad

No production environment variables, migrations, UI, provider IDs, or paid services were changed.

## Remaining limitations

- Production retrieval provenance for the saved idea run was not stored, so the frozen 14-paper pool is a ranking fixture, not a byte-for-byte replay of the live pre-trim pool.
- Phase A does not improve extraction, ranking, novelty, datasets, feasibility, or report rendering.
- Generalisation passages are curated source sentences with known ground truth. They are not a substitute for full-paper evaluation.
- SPECMAR year differs across OpenAlex and Europe PMC. Phase A records that discrepancy and does not resolve it.
- No research-quality improvement is claimed.

## Status

Phase A is implemented as fixtures, inspection, and tests. It is not reviewed, merged, or deployed. Production remains on v15.1.
