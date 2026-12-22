# Stage 5.2 regression fixtures

These fixtures freeze the 22 December 2026 PPG production failure and a small cross-domain generalisation set. They are test inputs. They are not a production allowlist.

## PPG production case

- Project: `8883cbb0-5eff-4c7f-b95b-6a5b8fe08789`
- Saved: 22 December 2026, 9:02 PM IST
- Prompt version: `idea-analyst-v15.1-retrieval-coverage`
- Provider / model: `debate:gemini` / `gemini-3.5-flash-lite`

`ppg/prompt.txt` and `ppg/production-reply.md` are the saved student prompt and assistant reply. `ppg/papers.json` is a frozen ranking and extraction pool. It includes DOI `10.1109/access.2026.3730182` and DOI `10.1007/s11517-018-1909-x` so later ranking changes can be tested without hardcoding those identifiers into production ranking.

## Generalisation passages

`generalisation/passages.json` contains source sentences with known methods, metrics, units, and datasets. The terminology is intentionally absent from the current extraction catalogs. Later extractors must recognise these names from the passage, not from a new hardcoded list.
