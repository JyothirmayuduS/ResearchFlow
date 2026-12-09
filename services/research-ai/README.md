# research-ai (Stage 2 Idea Analyst)

FastAPI service with **real HTTP endpoints** for one Idea Analyst module:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness + `ai_mode` / orchestration / cascade |
| `POST` | `/v1/idea/clarify` | Idea → clarification questions |
| `POST` | `/v1/idea/brief` | Idea + answers → structured brief |
| `POST` | `/v1/idea/questions` | Approved brief → research questions |

## `AI_MODE` (fixture vs live)

| `AI_MODE` | Behavior |
| --- | --- |
| `fixture` (default when no LLM keys) | Deterministic Idea Analyst; same HTTP contracts |
| `live` | **Single-provider cascade** by default (fast chat); optional **multi-model panel** when `ORCHESTRATION_MODE=panel`; fails loud if all paths fail — **no silent fixture fallback** |

If `AI_MODE` is unset: any configured LLM key → `live`; otherwise `fixture`.

## Live provider cascade (default — chat-friendly)

When `ORCHESTRATION_MODE` is unset or `cascade`/`single`, clarify/brief/questions each use **one** successful LLM call through the cascade (not the 7-role panel).

Default order when `AI_PROVIDER` is unset — only providers with API keys are attempted:

1. **Groq** (free tier, fastest) — `GROQ_API_KEY`, model `GROQ_MODEL` or `llama-3.3-70b-versatile`  
   Sign up: [Groq console](https://console.groq.com) — add this key on Render for low-latency live chat.

2. **Google Gemini** (free tier) — `GEMINI_API_KEY` or `GOOGLE_API_KEY`, model `GEMINI_MODEL` or `gemini-2.0-flash`  
   Sign up: [Google AI Studio](https://aistudio.google.com/apikey)

3. **OpenRouter** (optional free models) — `OPENROUTER_API_KEY`, model `OPENROUTER_MODEL` or `meta-llama/llama-3.3-70b-instruct:free`  
   Sign up: [OpenRouter](https://openrouter.ai)

4. **Hugging Face** (serverless router) — `HF_TOKEN` or `HUGGINGFACE_API_KEY`, model `HF_MODEL` or `Qwen/Qwen3.5-9B`  
   Sign up: [Hugging Face tokens](https://huggingface.co/settings/tokens)

5. **OpenAI** (paid optional) — `OPENAI_API_KEY`

6. **Anthropic** (paid optional) — `ANTHROPIC_API_KEY`

Pin a single provider with `AI_PROVIDER=groq|gemini|openrouter|huggingface|openai|anthropic`.

Responses include `_meta.provider` / `_meta.model` from the **winning** provider. `/health` shows `orchestration=cascade` and comma-separated `cascade` order.

## Multi-model panel (optional — slower, richer)

Set `ORCHESTRATION_MODE=panel` and configure `HF_TOKEN` and/or `OPENROUTER_API_KEY` (`ORCHESTRATOR_PANEL_GATEWAY=auto` prefers HF when both are set unless `ORCHESTRATOR_PREFER_GATEWAY=openrouter`):

1. **Parallel role panel** — Qwen (main), DeepSeek distill (alt reasoning), Gemma (creative), Llama (critic), Nemotron (research), Gemma 3 (alt ideas), Qwen 3 (technical critique). Per-phase subsets; see Project doc `docs/multi-model-orchestration.md`.
2. **Synthesis** — main reasoning model merges role JSON into the student-facing schema.
3. **`_meta`** — `orchestration=panel`, `roles_contributed=role:model;...;synthesis:model`.

Override models via `ROLE_*_MODEL` env vars (see [`.env.example`](.env.example)).

### Hugging Face panel gateway

Set `HF_TOKEN` (or `HUGGINGFACE_API_KEY`) on the FastAPI host. The service calls `https://router.huggingface.co/v1/chat/completions` with per-role Hub model IDs (`ROLE_*_HF_MODEL` — see `.env.example`). HF also participates in the **single-model cascade** as `HF_MODEL` (default `Qwen/Qwen3.5-9B`).

Panel failures can fall back to cascade when `ORCHESTRATION_FALLBACK_CASCADE=true` (default).

`/health` with panel enabled shows `orchestration=panel` and `provider` like `huggingface-panel`. `_meta.orchestration` and `roles_contributed` appear on panel responses.

Never invent citations. JSON must validate against existing Pydantic schemas.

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

Smoke:

```bash
./scripts/smoke_fixture.sh          # AI_MODE=fixture
./scripts/smoke_live.sh             # AI_MODE=live — GROQ/GEMINI and/or OPENROUTER for panel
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

Store **free API keys as host secrets** (Render/Fly env), not on Vercel. Vercel only needs `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN`.

See [`docs/research-ai-hosting.md`](../../docs/research-ai-hosting.md) and [`services/research-ai/.env.example`](.env.example).