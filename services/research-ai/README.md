# research-ai (Stage 2 Idea Analyst)

FastAPI service with **real HTTP endpoints** for one Idea Analyst module:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness + active provider/model |
| `POST` | `/v1/idea/clarify` | Idea → clarification questions |
| `POST` | `/v1/idea/brief` | Idea + answers → structured brief |
| `POST` | `/v1/idea/questions` | Approved brief → research questions |

## Provider selection

| Env | Behavior |
| --- | --- |
| `OPENAI_API_KEY` set | OpenAI chat completions (`OPENAI_MODEL`, default `gpt-4o-mini`) |
| else `ANTHROPIC_API_KEY` set | Anthropic messages API |
| neither | Deterministic **fixture** Idea Analyst (same contracts) |

Invalid LLM JSON falls back to fixture. Never invent citations.

## Auth

If `RESEARCH_AI_SERVICE_TOKEN` is set, callers must send `Authorization: Bearer <token>`.  
Next.js uses `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN` (server-only).

## Local run

```bash
cd services/research-ai
pip install -r requirements.txt
export RESEARCH_AI_SERVICE_TOKEN=dev-token
uvicorn app.main:app --reload --port 8000
```

Point the Next.js app:

```bash
RESEARCH_AI_URL=http://127.0.0.1:8000
RESEARCH_AI_SERVICE_TOKEN=dev-token
```

Or `docker compose up research-ai` from the repo root (Docker required).

## Hosting

- `Dockerfile` — any container host (Fly, Railway, Render, Cloud Run)
- `render.yaml` — Render blueprint

After deploy, set Vercel:

- `RESEARCH_AI_URL=https://<your-host>`
- `RESEARCH_AI_SERVICE_TOKEN=<same token>`

CORS defaults allow localhost + `researchflow-nine.vercel.app` (`RESEARCH_AI_CORS_ORIGINS`).
