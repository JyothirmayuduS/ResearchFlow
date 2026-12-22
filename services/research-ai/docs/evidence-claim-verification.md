# Evidence extraction and research claim verification

Follow-up to PR #51 (`idea-analyst-v15.1-retrieval-coverage`). Prompt version after this change: `idea-analyst-v15.2-evidence-claims`.

Retrieval coverage is preserved. This change fixes how abstract metrics are labeled, contextualized, and protected in the student-facing reply.

## 1. Root causes of the Dec 12 metric errors

| Symptom | Root cause |
| --- | --- |
| DOI `10.3791/73066`: accuracy got 97.86, precision got 98.04, recall got 97.95 | `_value_near` preferred the **next** number after a metric token. In `98.21% accuracy, 97.86% precision, …` that stole the following metric’s value. |
| DOI `10.1038/s41598-026-37287-3`: method = unknown despite “neural network … with 99.28% accuracy” | Method pairing required producer verbs (`achieved` / `showing`). Sentence-level / “method … with N% metric” fallback was missing. |
| DOI `10.1002/wer.70466`: MAE 0.008 shown without target (risk of NTU misread) | No `prediction_target` field. WQI/WQC context in the abstract was ignored. |
| Gaps / coaching could sound like confirmed novelty; tabular CSV results could be read as tank deployments | Fact restore re-appended tables but did not scrub invented units or frame gaps as candidates; no water-specific claim safeguards. |

Full-text extraction is still out of scope: evidence location remains `abstract` with status `abstract_only` / `incomplete`.

## 2. Changed files and data structures

| File | Change |
| --- | --- |
| `app/evidence.py` | Extended `ExtractedResult` with target, dataset, protocol, evidence location, verification status; fixed before-metric value binding; sentence-level method fallback; WQI/WQC/potability targets |
| `app/claims.py` | Water claim safeguards + prior-work gap framing (direct / methodological / background; candidate gaps only) |
| `app/render.py` | Richer verified literature table; evaluation bullets via `format_result_bullet`; gap + water safeguards in fact block; scrub invented `MAE … NTU` / affirmative novelty phrasing |
| `app/academic_hooks.py` | `_enrich_paper` attaches structured `_evidence` |
| `app/provider.py` | Prompt `idea-analyst-v15.2-evidence-claims` + honesty rules for labels/targets/status |
| `tests/test_reasoning_retrieval.py` | Dec 12 DOI fixtures and claim-verification regressions |
| `docs/evidence-claim-verification.md` | This report |
| `docs/examples/hostel-water-corrected-evidence.md` | One complete corrected hostel-water demonstration |

`ExtractedResult` fields retained per metric:

- metric, value, unit
- prediction_target, dataset, evaluation_protocol
- method, source_id, quote
- evidence_location, verification_status

Missing fields stay explicit (`not stated` / `unknown`); nothing is invented.

## 3. Regression tests and results

```text
python3 -m unittest tests.test_reasoning_retrieval -v
Ran 44 tests … OK
```

Covered Dec 12 cases: precision/recall/F1/accuracy label preservation; neural-network method ID; MAE→WQI not NTU; source passage; missing/duplicate metrics; fact restore that keeps verified numbers and scrubs `0.008 NTU`; candidate-only gap framing.

## 4. Before / after extraction examples

### DOI 10.3791/73066

Before: accuracy=97.86, precision=98.04, recall=97.95 (swapped).  
After: accuracy=98.21, precision=97.86, recall=98.04, F1=97.95; 10-fold mean accuracy=97.94±0.42; target=water potability; dataset=Kaggle Water Potability.

### DOI 10.1038/s41598-026-37287-3

Before: accuracy=99.28, method=unknown.  
After: accuracy=99.28, method=neural network, dataset=custom 6,000-point dataset, target=water impurity / anomaly class, status=abstract_only.

### DOI 10.1002/wer.70466

Before: MAE=0.008 with no target.  
After: MAE=0.008 and R²=0.999 → target water quality index (WQI); classification accuracy=99.96 → water quality class (WQC). Not NTU.

## 5. Remaining limitations

- Abstract-only evidence; no PDF/full-text parser.
- Method stays `unknown` when the abstract names no model (e.g. “prediction model” on DOI 10.3791/73066).
- LLM coaching prose can still paraphrase before restore; deterministic restore + scrub catch label/unit inventing in the fact block path, not every free-sentence rewording.
- Gap classes use token overlap heuristics; they are comparison aids, not novelty proofs.
- Live rematch quality is not claimed from unit tests alone.

## 6. Corrected hostel-water demonstration

See `docs/examples/hostel-water-corrected-evidence.md` (generated via `apply_deterministic_facts` on the three Dec 12 DOI abstracts).
