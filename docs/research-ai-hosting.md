# research-ai hosting & Phase A env

Phase A completes the Idea Analyst live path. This doc covers deploy + env; Stage 3 is out of scope.

## Status

| Item | Status |
| --- | --- |
| Code + `AI_MODE` | Shipped in repo (`services/research-ai`) |
| Local fixture smoke | `services/research-ai/scripts/smoke_fixture.sh` |
| Public host | **Blocked** without a container platform account + secrets (Render/Fly/etc.) |
| Live LLM e2e | **Blocked** without `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` on the host |
| Vercel wire | Set after host exists |

Cursor vault currently has Supabase secrets only — no OpenAI/Anthropic/Render/Fly tokens.

## FastAPI host env

| Variable | Example | Notes |
| --- | --- | --- |
| `RESEARCH_AI_SERVICE_TOKEN` | long random string | Required for non-open endpoints |
| `AI_MODE` | `fixture` or `live` | Explicit; live fails loud |
| `AI_PROVIDER` | `openai` / `anthropic` | Optional |
| `OPENAI_API_KEY` | sk-… | Live OpenAI |
| `ANTHROPIC_API_KEY` | sk-ant-… | Live Anthropic |
| `OPENAI_MODEL` | `gpt-4o-mini` | Optional |
| `ANTHROPIC_MODEL` | `claude-3-5-haiku-latest` | Optional |
| `RESEARCH_AI_CORS_ORIGINS` | prod + localhost | Optional for server-to-server |

## Vercel (Next.js) env — production

Project: [researchflow-nine.vercel.app](https://researchflow-nine.vercel.app)  
Dashboard → Project → Settings → Environment Variables → **Production** (and Preview if desired):

| Variable | Example | Required when |
| --- | --- | --- |
| `RESEARCH_AI_URL` | `https://researchflow-research-ai.onrender.com` | Hosting FastAPI remotely |
| `RESEARCH_AI_SERVICE_TOKEN` | same secret as FastAPI host | Whenever URL is set |

Do **not** put `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `AI_MODE` on Vercel — those belong on the FastAPI host only.

When `RESEARCH_AI_URL` is set, Next fails loud on FastAPI errors (no silent fixture). Leave unset for offline Next fixtures (local/dev). After changing Production env, redeploy Vercel.

## Deploy options

### A. Render (blueprint)

1. Connect the GitHub repo in Render.
2. Use `services/research-ai/render.yaml` (or create a Web Service with root `services/research-ai`, build `pip install -r requirements.txt`, start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).
3. Set `RESEARCH_AI_SERVICE_TOKEN`, `AI_MODE=fixture` (or `live` + an LLM key).
4. Confirm `GET https://<service>/health` returns `status=ok` and `ai_mode`.
5. Copy the public URL into Vercel `RESEARCH_AI_URL`.

### B. Fly.io

```bash
cd services/research-ai
fly launch --name researchflow-research-ai --region ord --no-deploy
fly secrets set RESEARCH_AI_SERVICE_TOKEN=… AI_MODE=fixture
# optional: fly secrets set OPENAI_API_KEY=… AI_MODE=live
fly deploy
```

### C. Docker (any host)

```bash
docker build -t researchflow-research-ai ./services/research-ai
docker run -p 8000:8000 \
  -e RESEARCH_AI_SERVICE_TOKEN=… \
  -e AI_MODE=fixture \
  researchflow-research-ai
```

Root `docker compose up research-ai` for local containers.

## Acceptance checklist

1. Hosted `/health` green from outside the VM.
2. Vercel has matching `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN`.
3. Fixture or live: clarify → brief → questions; approved artifacts remain immutable.
4. `ai_runs.provider` / `model` / `prompt_version` reflect FastAPI `_meta`.
5. Live e2e only after an LLM key is bound on the host with `AI_MODE=live`.
