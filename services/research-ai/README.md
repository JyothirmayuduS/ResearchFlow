# research-ai (Stage 2 Idea Analyst)

FastAPI service with **real HTTP endpoints** for one Idea Analyst module:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness + `ai_mode` / provider / model |
| `POST` | `/v1/idea/clarify` | Idea → clarification questions |
| `POST` | `/v1/idea/brief` | Idea + answers → structured brief |
| `POST` | `/v1/idea/questions` | Approved brief → research questions |

## `AI_MODE` (fixture vs live)

| `AI_MODE` | Behavior |
| --- | --- |
| `fixture` (default when no LLM key) | Deterministic Idea Analyst; same HTTP contracts |
| `live` | Requires a working LLM (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`); **fails loud** (HTTP 502/503) on missing keys, provider errors, or invalid JSON — **no silent fixture fallback** |

Optional `AI_PROVIDER=openai|anthropic|fixture` overrides OpenAI-then-Anthropic selection.

If `AI_MODE` is unset: presence of an LLM key implies live; otherwise fixture (backward compatible).

Invalid LLM JSON in **fixture** mode (or when keys absent with default) falls back to fixture. Never invent citations.

## Auth

If `RESEARCH_AI_SERVICE_TOKEN` is set, callers must send `Authorization: Bearer <token>`.  
Next.js uses `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN` (server-only). When `RESEARCH_AI_URL` is set, Next **does not** silently fall back to in-process fixtures.

## Local run

```bash
cd services/research-ai
pip install -r requirements.txt
export RESEARCH_AI_SERVICE_TOKEN=dev-token
export AI_MODE=fixture
uvicorn app.main:app --reload --port 8000
```

Smoke (fixture):

```bash
./scripts/smoke_fixture.sh   # from services/research-ai, with uvicorn already up
```

Point the Next.js app:

```bash
RESEARCH_AI_URL=http://127.0.0.1:8000
RESEARCH_AI_SERVICE_TOKEN=dev-token
```

Or `docker compose up research-ai` from the repo root (Docker required).

## Hosting

- `Dockerfile` — any container host (Fly, Railway, Render, Cloud Run)
- `render.yaml` — Render blueprint (`AI_MODE=fixture` by default)

### Env vars on the FastAPI host

| Variable | Required | Notes |
| --- | --- | --- |
| `RESEARCH_AI_SERVICE_TOKEN` | Strongly recommended | Shared secret with Vercel |
| `AI_MODE` | Recommended | `fixture` or `live` |
| `AI_PROVIDER` | Optional | `openai` / `anthropic` / `fixture` |
| `OPENAI_API_KEY` | For live OpenAI | Never `NEXT_PUBLIC_*` |
| `ANTHROPIC_API_KEY` | For live Anthropic | Never `NEXT_PUBLIC_*` |
| `OPENAI_MODEL` / `ANTHROPIC_MODEL` | Optional | Defaults documented in `.env.example` |
| `RESEARCH_AI_CORS_ORIGINS` | Optional | Comma-separated; server-to-server Next calls do not need CORS |

### After deploy — Vercel

- `RESEARCH_AI_URL=https://<your-host>`
- `RESEARCH_AI_SERVICE_TOKEN=<same token>`

CORS defaults allow localhost + `researchflow-nine.vercel.app` (`RESEARCH_AI_CORS_ORIGINS`).

See also: repo `docs/research-ai-hosting.md` for exact Render/Fly/Docker steps and remaining blockers.
