# Academic retrieval coverage diagnosis (PR #50.1)

Follow-up to PR #50 (`idea-analyst-v15-retrieval-reliability`). Live Dec 12 hostel-water rematches returned **zero DOIs** even though the model emitted reasonable Scholar/OpenAlex search suggestions. This change diagnoses where literature was lost and fixes only the failure stages the funnel proved.

Prompt version after this change: `idea-analyst-v15.1-retrieval-coverage`.

## 1. Exact root cause of zero-paper retrieval

Live v15 student replies were empty because **retrieval coverage collapsed before presentation**, not because the hard topic gate demanded the word "hostel".

Diagnosed failure chain:

1. **Negation pollution.** `"Don't turn this into a soil or farm project"` put `soil` / `farm` into `search_terms` and into a planned OpenAlex query, wasting budget on off-intent strings.
2. **Thin water modality pack.** Water ideas only emitted two calibration/ML queries. Drift, biofouling, IoT anomaly, and optical turbidity calibration were missing as complementary queries.
3. **OpenAlex-first budget starvation.** Up to ~10 near-duplicate planned queries ran on OpenAlex under a 10s wall clock. Diversifiers (Europe PMC, PubMed, S2, Crossref) often never ran. When OpenAlex errored or returned thin results on Render, the pool stayed empty with **no provider fallback**.
4. **Missing rejection funnel.** Provenance stored only `provider_counts` / `failures` / `selected_dois`, so live "0 DOIs" could not distinguish provider-empty from gate-wipe.
5. **arXiv unwired.** `_arxiv_search` existed but was never called from `search_literature`, so non-DOI sensing preprints could not recover coverage.

Local reproduction on the same hostel-water prompt **before** these fixes still returned water papers when OpenAlex succeeded (8 presented). That shows the topic gate / relevance floor were **not** wiping a healthy water pool by themselves. The live empty path matches **provider miss + no diversifier recovery + polluted/thin queries**.

The gate was **not** blindly weakened. Circumpolar Health DOIs still reject. Papers without the exact words "hostel" / "tank" still pass when turbidity/pH/drinking-water overlap is present.

## 2. Provider-by-provider retrieval counts

Labeled live diagnostic after the fix (same Dec 12 hostel-water prompt, `LITERATURE_FETCH_BUDGET_SEC=10`):

| Provider | Raw records (sum) | Request status |
| --- | ---: | --- |
| OpenAlex | 32 | 4× ok |
| arXiv | 8 | 1× ok |
| Europe PMC | 8 | 1× ok |
| PubMed | 2 | 1× ok |
| Crossref | 6 | 1× ok |
| Semantic Scholar | 0 | 1× HTTPError (prior OpenAlex/europepmc/arxiv merges preserved) |

Funnel after merge/rank:

| Stage | Count |
| --- | ---: |
| Raw unique merged | 55 |
| After topic/source verify | 55 (0 topic/source rejects in this run) |
| Relevance floor rejects | 0 |
| Presented | 8 |
| Presented with verified DOI | 7 |
| Presented without DOI (stable URL/id) | ≥0 depending on pool |
| Relevance classes (presented) | direct: 8 |

Attempt log records query text, research-context source (`modality` / `planned` / `seed` / `keywords`), provider, status (`ok` / `empty` / `error` / `skipped_budget`), and raw/normalized counts.

Artifact: `/opt/cursor/artifacts/v15_1_funnel_hostel.json`.

## 3. Rejected records and rejection reasons

Instrumentation now attaches:

- `rejection_reason` on `verify_paper` (`topic_gate: overlap=N …` or `source_missing: …`)
- `relevance_class`: `direct` | `methodological` | `background` | `irrelevant` (audit label only)
- Funnel lists: `topic_or_source_rejected`, `relevance_floor_rejected`

Regression fixture example (still enforced):

| Title | DOI | Reason |
| --- | --- | --- |
| Proceedings of the 15th International Congress on Circumpolar Health | `10.3402/ijch.v72i0.22447` | `topic_gate` / `topic_rejected` / class `irrelevant` |

Hostel-water live diagnostic after the fix did not need to reject a Circumpolar hit because polluted soil queries were removed and modality-first water queries dominated.

## 4. Changes made and files affected

| File | Change |
| --- | --- |
| `app/doi_verify.py` | Funnel helpers: `normalize_doi`, `classify_relevance`, URL/non-DOI keep path, rejection reasons |
| `app/research_intent.py` | Strip "don't turn this into …" negations; stopwords for filler (`did`/`don`/`cite`/`has`) |
| `app/academic_hooks.py` | Tagged queries; expanded water modality pack; OpenAlex cap; interleaved diversifiers; wire arXiv; DOI dedupe; full provenance funnel |
| `app/provider.py` | Prompt version `idea-analyst-v15.1-retrieval-coverage` |
| `tests/test_reasoning_retrieval.py` | Coverage diagnosis regressions (37 tests total) |
| `docs/academic-retrieval-coverage.md` | This report |

Preserved from PR #50: no pad-to-three, Circumpolar drop, UCI scrub, marker strip, provider-failure merge preserve, no fabricated literature.

## 5. Regression-test results

```text
python3 -m unittest tests.test_reasoning_retrieval -v
Ran 37 tests in 0.030s
OK
```

New coverage cases: negation without soil/farm; equivalent hostel prompts; water modality related-area terms; drift/IoT prompts; narrow empty pool; non-DOI keep; irrelevant DOI reject reason; DOI URL dedupe; funnel reject log; hostel token not required.

## 6. Before / after retrieval coverage

| | Live v15 Dec 12 (before) | Local funnel after #50.1 |
| --- | --- | --- |
| Student-visible DOIs | 0 / 0 (first + warm) | 7–8 presented water papers |
| Suggested search queries | Shown (honest empty path) | Still available when empty |
| Soil/farm in query plan | Yes (`… did don soil`) | No |
| Diversifiers | Often skipped | arXiv + Europe PMC + PubMed + Crossref run |
| Non-DOI usable metadata | Not emphasized | Kept when title/authors/venue/URL present |
| Circumpolar / markers / broken UCI | Clean (PR #50) | Still clean |

**Do not claim a research-quality or peak upgrade from unit tests or this local funnel alone.** Peak still requires a live rematch with ≥3 relevant verified DOIs after deploy.

## 7. Remaining limitations

- Free scholarly APIs and the wall-clock budget still bound coverage; slow OpenAlex calls can overrun the nominal 10s budget because in-flight HTTP is not cancelled.
- Semantic Scholar may 403/HTTPError without a key; failures are logged and other providers are preserved.
- Evidence remains abstract-only; no fabricated metrics.
- Relevance class labels are explanatory for audits, not a separate keep rule.
- Live Render rematch after deploy is still required before any ranking claim vs saved Claude/ChatGPT answers.
