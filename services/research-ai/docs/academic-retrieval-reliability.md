# Academic retrieval reliability

Follow-up to PR #49 (`idea-analyst-v14-structured-evidence`). The December 11 hostel-water rematch showed that coaching prose improved while evidence reliability did not.

## Root causes

| Failure | Cause |
| --- | --- |
| Irrelevant DOI `10.3402/ijch.v72i0.22447` | Greeting tokens such as `hey` entered search terms; polluted queries ran first; water modality queries sat late in the list; the 10s budget burned early; there was no topic gate; thin pools kept junk papers |
| Warm retry with zero DOIs | Each chat project runs an independent search; the same polluted path can return an empty pool; the prompt then says cite none |
| Fewer than three relevant verified papers | Correct not to fabricate results, but off-topic survivors and empty pools looked like reliability bugs |
| Invalid UCI URL | The model invented `/ml/datasets/Water+Quality`; packs only listed portal roots; the renderer did not scrub invented paths |
| HTML comments visible | `FACT_START` / `FACT_END` were returned to the student |
| Coaching up, evidence not | PR #49 fixed intent, extraction, and fact restore. It did not fix query pollution, hard off-topic rejection, URL allowlisting, or marker strip |

Final ranking after PR #49 was already relevance-first. Metric-count primary sort was already gone. Residual problems were query pollution, thin-pool junk keep, and `_score_against_idea` penalties overwritten by `rank_papers`.

## Correction boundary

Changes stay in `services/research-ai/`. No new models, no Stage 1/2 rebuild, no database migrations, no frontend changes. Empty verified pools stay empty. Do not force three DOIs.

## Before and after fixtures

### Hostel-water informal prompt

Before (v14 first reply): one DOI, Circumpolar Health proceedings, not water sensors. Suggested search terms included `hey`. Fact markers were visible.

After: query plan contains turbidity / water / pH terms and excludes `hey`. Circumpolar-class papers fail the topic gate. Fact markers are stripped. Dataset section emits verified portal roots only.

### Warm empty retrieval

Before: empty lit led the model to invent a broken UCI dataset path while still showing fact markers.

After: empty verified pool cites no DOIs. Broken invented dataset URLs are scrubbed. Verified portals remain labeled as portals, not as confirmed dataset records.

## Files changed

- `app/research_intent.py` — greeting stopwords, cleaned search context, query fingerprint
- `app/doi_verify.py` — topic/DOI gates; drop off-topic papers; do not pad to three
- `app/datasets.py` — verified portal allowlist; scrub invented/broken dataset URLs
- `app/ranking.py` — modality penalties inside score_paper; no metric-count boost
- `app/academic_hooks.py` — modality-first query order; provenance; hard relevance floor; provider-failure preserve
- `app/render.py` — strip fact markers from student output; verified datasets; reset_turn
- `app/provider.py` — search from structured intent; reset turn per request; prompt `idea-analyst-v15-retrieval-reliability`
- `tests/test_reasoning_retrieval.py` — Dec 11 hostel-water and reliability regressions

## Tests

`python3 -m unittest tests.test_reasoning_retrieval -v` — 27 passed.

Covered: hostel informal/structured query plans without `hey`, Circumpolar DOI dropped, empty verified pool cites no DOI, provider failure preserves successes, duplicate DOI merge, broken UCI URL scrub, HTML/internal markers stripped, method/metric restore, turn ContextVar reset.

## Remaining limits

- Evidence is still abstract-only.
- Free scholarly providers and the fetch budget still bound coverage.
- Live answer quality is not claimed from unit fixtures alone. A rematch still needs at least three relevant verified DOIs before any peak claim.
