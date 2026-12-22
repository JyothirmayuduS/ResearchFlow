# research-ai (Stage 2 Idea Analyst)

FastAPI service with **real HTTP endpoints** for one Idea Analyst module:

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Liveness + auth/mode/key configuration. Does not probe providers. |
| `GET` | `/v1/diagnostics/providers` | Authenticated, rate-limited models-list probe. A reachable API is not proof a chat model will complete. |
| `POST` | `/v1/idea/clarify` | Idea → clarification questions |
| `POST` | `/v1/idea/chat` | Conversational reply about an idea |
| `POST` | `/v1/idea/chat/compare` | Same chat prompt on every configured model |
| `POST` | `/v1/idea/brief` | Idea + answers → structured brief |
| `POST` | `/v1/idea/questions` | Approved brief → research questions |

## `AI_MODE` (fixture vs live)

| `AI_MODE` | Behavior |
| --- | --- |
| `fixture` (default when no LLM keys) | Deterministic Idea Analyst; same HTTP contracts |
| `live` | **Debate** default (multi-draft → judge → critique → revise); **race** only if explicitly set; optional **panel**; fails loud — **no silent fixture fallback** |

If `AI_MODE` is unset: any configured LLM key → `live`; otherwise `fixture`.

## Quality path (default live — beat shallow race answers)

Unset `ORCHESTRATION_MODE` or set `ORCHESTRATION_MODE=debate` (aliases: `critique`, `quality`, …). **Never first-wins.**

### Default — multi-draft → judge → critique → revise (`DEBATE_STRATEGY=critique`)

This is the **debate v8** free-lit path: adaptive coaching, **domain-adaptive OpenAlex
retrieval** (soil vs air vs general — never dump soil packs onto air-quality asks),
**machine-extracted abstract metrics** (RMSE/R²) fed to the reviser, matching **free
dataset packs**, and **abstract-only attribution** (verify full text when no extracted
metric). Strong reviser prefers Anthropic → OpenAI → Gemini when keys exist; free cascade
works without paid keys.

1. **Multi-draft** — every configured free provider answers (wait for all within `DEBATE_COLLECT_TIMEOUT_SEC`).
2. **Judge** — pick the single strongest draft. Never first-wins.
3. **Critique** — different provider scores at a Claude-level bar; checks that the reply answers *this* ask.
4. **Literature** — prefetch real papers (OpenAlex; S2 optional) and inject titles/DOIs into critique + revise.
5. **Strong revise** — prefer the strongest configured model; answer the student's actual question with adaptive markdown; cite only retrieved papers.
6. **`_meta`** — `orchestration=debate`, `roles_contributed=strategy=critique;…;lit=N` (never keys).

Hard research rules: stack ≠ contribution, falsifiable metrics when sensing is discussed, citation honesty, student-readable GFM markdown. Structure follows the question — not a uniqueness/paper outline for every turn.

Optional pins: `DEBATE_DRAFT_PROVIDER`, `DEBATE_JUDGE_PROVIDER`, `DEBATE_CRITIC_PROVIDER`, `DEBATE_REVISE_PROVIDER`. Toggle lit with `LITERATURE_RETRIEVAL=on|off`.

### Opt-in — ensemble best-points (`DEBATE_STRATEGY=ensemble`)

All drafts → merge best points → critique → revise (same lit + strong reviser wiring). Pin: `DEBATE_MERGE_PROVIDER`.

### Legacy — merge only (`DEBATE_STRATEGY=merge` / `merge_only`)

All providers answer → synthesizer merges (no critique pass). Prefer default critique for quality.

On critic/revise failure, returns the chosen draft. On full failure, falls back to **cascade** (not race) when `ORCHESTRATION_FALLBACK_CASCADE=true`.

On **Render**: leave `ORCHESTRATION_MODE=debate` + preferably **two+** free keys. On **Vercel**: leave `RESEARCH_AI_FETCH_TIMEOUT_MS` unset, or set `240000`.

Idea Analyst ChatGPT-style UX is unchanged — still one student-facing reply.

## Race path (opt-in only — snappy, lower quality)

Set `ORCHESTRATION_MODE=race` (alias `fast`) only if you want **first valid JSON wins**. Not recommended for research quality.

- `ORCHESTRATION_MODE=single` — first configured provider only.
- `ORCHESTRATION_MODE=cascade` — serial failover.

Free **Render** web services can sleep; warm with `GET /health` when opening Idea Analyst.

## Multi-model panel (opt-in — richer, slower)

Set `ORCHESTRATION_MODE=panel` when `HF_TOKEN` and/or `OPENROUTER_API_KEY` is configured (`ORCHESTRATOR_PANEL_GATEWAY=auto` prefers HF when both are set unless `ORCHESTRATOR_PREFER_GATEWAY=openrouter`):

1. **Parallel role panel** — Qwen (main), DeepSeek distill (alt reasoning), Gemma (creative), Llama (critic), Nemotron (research), Gemma 3 (alt ideas), Qwen 3 (technical critique). Per-phase subsets; see Project doc `docs/multi-model-orchestration.md`.
2. **Synthesis** — main reasoning model merges role JSON into the student-facing schema.
3. **`_meta`** — `orchestration=panel`, `roles_contributed=role:model;...;synthesis:model`.

Override models via `ROLE_*_MODEL` env vars (see [`.env.example`](.env.example)).

### Hugging Face panel gateway

Set `HF_TOKEN` (or `HUGGINGFACE_API_KEY`) on the FastAPI host. The service calls `https://router.huggingface.co/v1/chat/completions` with per-role Hub model IDs (`ROLE_*_HF_MODEL` — see `.env.example`). HF also participates in the **single-model cascade** as `HF_MODEL` (default `Qwen/Qwen3.5-9B`).

Panel failures can fall back to cascade when `ORCHESTRATION_FALLBACK_CASCADE=true` (default).

## Live provider cascade (`ORCHESTRATION_MODE=cascade`)

Default order when `AI_PROVIDER` is unset — only providers with API keys are attempted:

1. **Groq** (free tier) — `GROQ_API_KEY`, model `GROQ_MODEL` or `openai/gpt-oss-20b`  
   Sign up: [Groq console](https://console.groq.com)  
   OpenAI-compatible base: `https://api.groq.com/openai/v1`  
   Note: `llama-3.3-70b-versatile` was retired for free/dev tiers (2026-08-16).

2. **Google Gemini** (free tier) — `GEMINI_API_KEY` or `GOOGLE_API_KEY`, model `GEMINI_MODEL` or `gemini-4-hydrogen`  
   Sign up: [Google AI Studio](https://aistudio.google.com/apikey)  
   Note: `gemini-2.0-flash` shut down 2026-06-01.

3. **OpenRouter** (optional free models) — `OPENROUTER_API_KEY`, model `OPENROUTER_MODEL` or `google/gemma-2-9b-it:free`  
   Sign up: [OpenRouter](https://openrouter.ai)

4. **OpenAI** (paid optional) — `OPENAI_API_KEY`

5. **Anthropic** (paid optional) — `ANTHROPIC_API_KEY`

Responses include `_meta.provider` / `_meta.model` from the **winning** provider or panel synthesis. `/health` shows `orchestration`, `cascade`, and model snapshot.

Never invent citations. JSON must validate against existing Pydantic schemas.

## Auth

`RESEARCH_AI_SERVICE_TOKEN` is required. If it is missing or empty, `/v1/idea/*` returns **503**. Missing or invalid `Authorization: Bearer <token>` returns **401**. `/health` stays unauthenticated and reports `service_auth=configured|missing`, key presence, and `provider_availability=unverified` without exposing the secret. A configured key is not treated as provider availability.  
On Render (`RENDER=true`) or `RESEARCH_AI_ENV=production`, fixture mode is rejected with **503**.  
Next.js uses `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN` (server-only). When `RESEARCH_AI_URL` is set, Next **does not** fall back to in-process fixtures, including on HTTP 404. Production Next also rejects a live response whose `_meta` is still fixture.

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