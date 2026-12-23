# research-ai hosting and Stage 3 production AI foundation

This document covers FastAPI deploy, Vercel wiring, and the Stage 3 fail-closed AI path. Stage 5 CI and deploy verification live in [`docs/CI.md`](CI.md) and [`docs/DEPLOYMENT_VERIFICATION.md`](DEPLOYMENT_VERIFICATION.md).

## Status

| Item | Status |
| --- | --- |
| Service token required on `/v1/idea/*` | Stage 3 — missing/empty token returns 503; bad/missing Bearer returns 401 |
| Live fixture fallback | Removed when `RESEARCH_AI_URL` is set, including HTTP 404 |
| Production fixture results | Next.js production rejects FastAPI `_meta.provider=fixture`. Render FastAPI rejects fixture mode. |
| Local/dev fixtures | Allowed only when the URL is unset and the process is not production |
| Observability | Request ID, provider, model, request type, latency, success/failure, failure category, fallback attempts |
| Public host | Manual deploy only — this change does not deploy |

## Required secrets

| Host | Variable | Required | Notes |
| --- | --- | --- | --- |
| Render / FastAPI | `RESEARCH_AI_SERVICE_TOKEN` | Yes | Long random string. Must match Vercel. |
| Vercel / Next.js | `RESEARCH_AI_URL` | Yes in production | Example: `https://researchflow-1-kgyn.onrender.com` |
| Vercel / Next.js | `RESEARCH_AI_SERVICE_TOKEN` | Yes whenever URL is set | Same secret as FastAPI. Server-only. Never `NEXT_PUBLIC_*`. |
| Vercel / Next.js | `RESEARCH_AI_FETCH_TIMEOUT_MS` | Default `240000` | First debate turns have completed near 186s. Cap is 290000 so the wait stays under the Vercel Hobby 300s function maximum. |
| FastAPI | `AI_MODE=live` plus at least one free key | Yes for live coaching | Keys stay on the FastAPI host only |

Do **not** put `GROQ_API_KEY`, `GEMINI_API_KEY`, `AI_MODE`, or other LLM keys on Vercel.

`:free` model IDs are not proof that a model is available or unmetered. Keep the existing provider IDs except Groq `llama-3.1-8b-instant`, which free keys 404.

## Free LLM keys (recommended for live)

| Provider | Env | Signup |
| --- | --- | --- |
| Groq (primary) | `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |
| Google Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| OpenRouter | `OPENROUTER_API_KEY` | [openrouter.ai](https://openrouter.ai) |
| Hugging Face | `HF_TOKEN` or `HUGGINGFACE_API_KEY` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

Paid optional (cascade last): `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`. Stage 3 does not add paid providers.

Default live `ORCHESTRATION_MODE=debate`: multi-draft → judge → critique → revise.

Free Render instances sleep when idle. The first request after wake can take tens of seconds. Idea Analyst still pings `/health` on mount.

## FastAPI host env

| Variable | Example | Notes |
| --- | --- | --- |
| `RESEARCH_AI_SERVICE_TOKEN` | long random string | Required. Empty config fails closed. |
| `AI_MODE` | `live` | Use `live` + at least one free key |
| `ORCHESTRATION_MODE` | `debate` | Default quality path |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Do not pin `llama-3.1-8b-instant` — Groq now treats that id as enterprise-only and free keys 404 |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Do not change for Stage 3 |
| `OPENROUTER_MODEL` | `google/gemma-4-31b-it:free` | Do not change for Stage 3 |
| `HF_MODEL` | `Qwen/Qwen2.5-7B-Instruct` | Do not change for Stage 3 |
| `RESEARCH_AI_CORS_ORIGINS` | prod + localhost | Optional |

`GET /health` remains public. It reports process availability, `service_auth=configured|missing`, `ai_mode`, per-provider key presence, and `provider_availability=unverified`. `live_ready=yes` means at least one provider key is present; it does not prove a model is available. `/health` never calls vendors. Authenticated `GET /v1/diagnostics/providers` is a separate, rate-limited models-list probe. Neither response returns secrets.

## Vercel (Next.js) env — production

Project: [researchflow-nine.vercel.app](https://researchflow-nine.vercel.app)

| Variable | Example | Required when |
| --- | --- | --- |
| `RESEARCH_AI_URL` | `https://researchflow-1-kgyn.onrender.com` | Production live path |
| `RESEARCH_AI_SERVICE_TOKEN` | same secret as FastAPI host | Whenever URL is set |
| `RESEARCH_AI_FETCH_TIMEOUT_MS` | `240000` | Debate. Leave unset to use the 240s default. |

After this code is deployed, Vercel production without URL or token will show an explicit configuration error instead of fixture coaching.

Latency budgets:

| Hop | Cap |
| --- | --- |
| Next → FastAPI (`RESEARCH_AI_FETCH_TIMEOUT_MS`) | default 240s; configurable from 5s to 290s |
| Vercel function `maxDuration` | 300s on Idea Analyst pages (Hobby default and maximum) |
| FastAPI request deadline (`RESEARCH_AI_REQUEST_DEADLINE_SEC`) | default 220s |
| Response reserve (`RESEARCH_AI_RESPONSE_RESERVE_SEC`) | default 5s, held back from the next provider call |
| FastAPI → each LLM provider (`httpx`) | min(90s, remaining deadline after the reserve) |
| Idea chat mount | best-effort `GET /health` warm-up |

## Failure handling

| Condition | Next / FastAPI behavior |
| --- | --- |
| Missing URL or token | Explicit configuration error; no fixture |
| HTTP 401 / 403 | Authentication failure |
| HTTP 404 | Endpoint not found; never fixture text |
| HTTP 429 | Rate limited |
| HTTP 5xx | Upstream failure |
| Timeout | Controlled timeout error |
| Malformed JSON | Invalid response error |
| Provider 401/403/402 | No retry loop; honest failure or next provider after permanent fail |
| Provider 429 | One bounded retry, then existing model fallback order |

Logs record request id, provider, model, request type, latency, success/failure, failure category, recovered failure categories, fallback attempts, backend completion, and delivery. A successful backend reply logs `success=true` and an empty `failure_category`. Delivery stays `unknown` on FastAPI because the service cannot see whether Next.js saved the reply. They must not include API keys or student research text.

If the FastAPI deadline expires after a usable debate draft already exists, the service returns that draft and does not start judge, critique, or revise. Client cancellation still fails the request and must not be delivered as a saved success. If the deadline expires before any usable draft exists, the request fails with timeout.

## Manual deploy (not automatic)

1. Set `RESEARCH_AI_SERVICE_TOKEN` on Render if it is missing. Redeploy FastAPI with this Stage 3 code.
2. Confirm `GET /health` shows `service_auth=configured` and `prompt_version=idea-analyst-v15.1-retrieval-coverage`.
3. Set matching Vercel `RESEARCH_AI_URL` and `RESEARCH_AI_SERVICE_TOKEN`. Redeploy Vercel.
4. Confirm an unauthenticated `POST /v1/idea/chat` returns 401.
5. Confirm a signed-in Idea Analyst turn still returns a live reply.

### Render (blueprint)

1. Connect GitHub repo; use `services/research-ai/render.yaml`.
2. Secrets: `RESEARCH_AI_SERVICE_TOKEN`, `AI_MODE=live`, `ORCHESTRATION_MODE=debate`, preferably two or more free keys.
3. `GET /health` → `orchestration=debate`; `cascade` lists configured providers.
4. Set Vercel `RESEARCH_AI_URL` + matching token. Leave `RESEARCH_AI_FETCH_TIMEOUT_MS` unset, or set it to `240000`. Do not leave a 90000 value in place.

### Docker

```bash
docker build -t researchflow-research-ai ./services/research-ai
docker run -p 8000:8000 \
  -e RESEARCH_AI_SERVICE_TOKEN=… \
  -e AI_MODE=live \
  -e GROQ_API_KEY=… \
  researchflow-research-ai
```

## Acceptance checklist

1. Hosted `/health` green; `service_auth=configured`; `cascade` non-empty when keys set.
2. Vercel `RESEARCH_AI_URL` + matching token.
3. Unauthenticated FastAPI `/v1/idea/*` returns 401.
4. Live Idea Analyst failures never show fixture coaching.
5. `ai_runs` stores provider, model, prompt version, latency, and request id.
6. v15.1 retrieval tests remain green.
