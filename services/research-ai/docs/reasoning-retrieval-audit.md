# Reasoning and retrieval audit

Idea Analyst chat currently routes by keyword lists, seeds academic search from the first line, stops after three papers with extractable metrics, ranks metric count above relevance, assigns methods from the nearest catalog name, and lets the debate reviser rewrite citations, tables, and dataset URLs.

## Request path

1. `src/lib/actions/idea.ts` sends `raw_idea`, project domain, title, history, and the latest message to `/v1/idea/chat`.
2. `services/research-ai/app/main.py` validates `ChatRequest` and returns `ChatOutput` with `output.reply`.
3. `run_chat` in `provider.py` builds coaching from `classify_student_asks` and literature from `_literature_block_for_user`.
4. Live answers go through debate: parallel drafts, judge, critique, revise, then `_normalize_student_markdown`.
5. Fixture mode returns `idea_analyst.chat` and must keep the same response shape.

## File-level findings

- `app/main.py`: `/health`, `/v1/idea/chat`, `/v1/idea/chat/compare`, clarify, brief, and questions. The chat contract is `output.reply`.
- `app/schemas.py`: `ChatRequest` has `raw_idea`, `domain`, `project_title`, `messages`, and `user_message`. There is no structured intent model.
- `app/provider.py`: `classify_student_asks` matches substrings such as `dataset` and `timeline`. `free data` and `next two weeks` miss those lists. `coaching_for_asks` then decides literature tables and dataset instructions. `_literature_block_for_user` searches `project_title + domain + raw_idea + user_message`. `_draft_heuristic_score` rewards words such as `rmse` and `dataset`. The reviser can change method labels, smash tables, and drop URLs. `_normalize_student_markdown` only repairs some smashed tables afterward.
- `app/academic_hooks.py`: `_idea_seed_query` uses `Research idea:` when present, otherwise the first non-empty line, truncated to 180 characters. `detect_domain` returns only `soil`, `air`, or `general` from keyword hits. `_search_queries` builds seed, first-line keywords, modality queries, then soil or air packs. `search_literature` searches `queries[:6]` and stops when three papers have extractable metrics. `_rank_and_trim` sorts by extracted metric count before relevance. `_methods_near` labels each number with the nearest catalog method. `DT` is absent from that catalog, so Decision Tree results can be tagged XGBoost. The RMSE pattern also matches the `RMSE` inside `nRMSE`. Accuracy extraction matches `accuracy of 97%` and misses `96% accuracy`. `MAE of 14.37` can be missed when the abstract uses a special character. `dataset_pack_for_query` and `should_include_dataset_pack` gate dataset text on keyword hits. Soil and air packs include URLs. The general pack names portals, and the model may omit them.
- `app/orchestrator.py` and `app/model_roles.py`: role panel for brief and questions, separate from chat debate.
- `app/idea_analyst.py`: fixture clarify, brief, questions, and chat.
- `supabase/migrations/20260308000001_stage1_foundation.sql` and `supabase/migrations/20260308000002_stage2_idea_analyst.sql`: Stage 1 and Stage 2 tables. Chat turns live in `idea_runs` snapshots. No migration is required for this correction.
- Tests: `src/lib/utils.test.ts` covers greetings only. Research-ai has `scripts/smoke_fixture.sh` and no unit tests for retrieval, extraction, or ranking.

## Root causes

- Intent depends on individual phrases, so equivalent asks produce different coaching sections.
- Search uses the first line, so a greeting becomes the seed.
- Search stops at three metric-bearing papers, so later problem, method, dataset, and evaluation queries are skipped.
- Ranking prefers metric count, so papers with easy numbers can outrank closer papers.
- Method assignment infers a nearby catalog name instead of keeping the stated method or marking it unknown.
- Metric names and number-first forms are incomplete, so present numbers are marked verify full text.
- The reviser rewrites factual tables, so verified DOI, method, metric, and URL content can change or disappear.

## Correction boundary

Changes stay in `services/research-ai/`. New modules cover intent, evidence, ranking, and deterministic rendering. Existing API fields, fixture fallback, and database tables stay in place. No new models, paid APIs, or frontend rebuild.

## Before and after, from unit fixtures

These examples come from the regression fixtures. They are not a live quality-score rematch.

### Hostel-water greeting prompt

Before: the search seed was the greeting line, such as `hey, my guide said this idea is too thin and I panicked a bit`. `free data` missed the dataset keyword list.

After: the problem statement starts at the water-tank idea. The seed is `watch drinking water our hostel tank cheap turbidity sensor probe ping warden`. Requested sections include literature and datasets. `free data` and `datasets` both request the datasets section.

### Soil prompt

Before: first-line seeding and keyword routing decided which coaching sections appeared.

After: `capacitive soil moisture sensor with on-device ML calibration vs gravimetric VWC` seeds as `capacitive soil moisture sensor on-device calibration gravimetric vwc rmse`. Requested sections include literature, datasets, evaluation, and implementation.

### Decision Tree / XGBoost abstract

Before: nearest catalog matching labeled Decision Tree RMSE 1.181 as XGBoost, because `DT` was absent from the method catalog. `nRMSE` 0.065 could be read as RMSE.

After: `DT achieved RMSE of 1.181, nRMSE of 0.065, MAE of 0.657, and MAPE of 10.561` extracts method Decision Tree for each of those values. nRMSE stays nRMSE.

### nRMSE abstract

Before: the RMSE pattern matched the `RMSE` inside `nRMSE`.

After: `reported nRMSE of 0.065` extracts metric nRMSE with value 0.065.

### Accuracy phrasings

Before: `accuracy of 97%` extracted, and `96% accuracy` could be missed and marked verify full text.

After: `accuracy of 97%` extracts accuracy 97, and `96% accuracy` extracts accuracy 96.

### Ranking and rendering

A closer soil-moisture paper with one RMSE outranks an unrelated vision paper with more extracted metrics. If a revised reply changes Decision Tree to XGBoost, the verified table restores Decision Tree, the DOI, the metric value, and the requested dataset URLs.

## Remaining limits

- Evidence is taken from abstracts. Full-text methods, tables, and supplements are not read.
- Coverage still depends on the free scholarly search sources and their rate limits.
- Coaching prose still depends on the existing free models. The renderer restores factual tables, citations, and dataset URLs after revision.
- Unit fixtures do not establish a live answer-quality score. No quality-score upgrade is claimed from these results.
