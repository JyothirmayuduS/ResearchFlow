# research-ai hosting & Phase A env

Phase A completes the Idea Analyst live path. This doc covers deploy + env; Stage 3 is out of scope.

## Orchestration (latency)

| `ORCHESTRATION_MODE` | Behavior |
| --- | --- |
| **unset** (default) | **Cascade** — one fast LLM call per clarify/brief/questions hop |
| `cascade` or `single` | Same as default |
| `panel` | 7-role parallel panel + synthesis (slower; richer coaching) |

Live `/health` should show `orchestration=cascade` unless you opt into panel. For production chat on Render, prefer **cascade** and add **`GROQ_API_KEY`** for the fastest free tier.

Default single-model cascade order (providers with keys only): **Groq → Gemini → OpenRouter → Hugging Face → OpenAI → Anthropic**.

## Status

| Item | Status |
| --- | --- |
| Code + `AI_MODE` + cascade default | On `main` |
| Local fixture smoke | `services/research-ai/scripts/smoke_fixture.sh` |
| Live smoke | `services/research-ai/scripts/smoke_live.sh` when free keys on host |
| Public host example | `https://researchflow-1-kgyn.onrender.com` (set env on dashboard) |
| Vercel wire | `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN` |

Store LLM keys on the **FastAPI host**, not Vercel.

## Free LLM keys (recommended for live)

| Provider | Env | Signup |
| --- | --- | --- |
| Groq (primary, fastest) | `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |
| Google Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| OpenRouter | `OPENROUTER_API_KEY` | [openrouter.ai](https://openrouter.ai) |
| Hugging Face | `HF_TOKEN` or `HUGGINGFACE_API_KEY` | [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) |

Paid optional (cascade last): `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`.

Pin with `AI_PROVIDER=groq` etc.

## FastAPI host env

| Variable | Example | Notes |
| --- | --- | --- |
| `RESEARCH_AI_SERVICE_TOKEN` | long random string | Required for non-open endpoints |
| `AI_MODE` | `live` | Use `live` + at least one free key |
| `ORCHESTRATION_MODE` | `cascade` | Default when unset; use `panel` only when you want multi-model |
| `AI_PROVIDER` | `groq` | Optional pin |
| `GROQ_API_KEY` | gsk_… | **Recommended** for fast live chat |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Optional |
| `GEMINI_API_KEY` | AI… | Free tier fallback |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Optional |
| `OPENROUTER_API_KEY` | sk-or-… | Optional free `:free` models |
| `OPENROUTER_MODEL` | `meta-llama/llama-3.3-70b-instruct:free` | Optional |
| `HF_TOKEN` | hf_… | HF cascade + panel gateway |
| `HF_MODEL` | `Qwen/Qwen3.5-9B` | Single-model HF cascade |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | — | Paid optional |
| `RESEARCH_AI_CORS_ORIGINS` | prod + localhost | Optional |

## Vercel (Next.js) env — production

Project: [researchflow-nine.vercel.app](https://researchflow-nine.vercel.app)  
Settings → Environment Variables → **Production**:

| Variable | Example | Required when |
| --- | --- | --- |
| `RESEARCH_AI_URL` | `https://researchflow-1-kgyn.onrender.com` | Remote FastAPI |
| `RESEARCH_AI_SERVICE_TOKEN` | same secret as FastAPI host | Whenever URL is set |

Do **not** put `GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`, `AI_MODE`, or `ORCHESTRATION_MODE` on Vercel — **FastAPI host only**. Redeploy Vercel after env changes.

When `RESEARCH_AI_URL` is set, Next fails loud on FastAPI errors (no silent fixture).

Latency budgets (so Idea Analyst chat cannot sit on “Thinking” for ~1 minute):

| Hop | Cap |
| --- | --- |
| Next → FastAPI (`FETCH_TIMEOUT_MS`) | ~22s |
| FastAPI → each LLM provider (`httpx`) | ~12s (5s connect) |
| Idea chat mount | best-effort `GET /health` warm-up for cold hosts |

Free-tier Render sleep still adds cold-start time on the first hit after idle; the warm-up ping runs when the chat opens so clarify/brief are less likely to pay that cost.

## Deploy options

### Render (blueprint)

1. Connect GitHub repo; use `services/research-ai/render.yaml`.
2. Secrets: `RESEARCH_AI_SERVICE_TOKEN`, `AI_MODE=live`, **`GROQ_API_KEY`** (and/or other free keys).
3. Optional: `ORCHESTRATION_MODE=cascade` explicit on dashboard until deploy includes cascade-by-default code.
4. `GET /health` → `orchestration=cascade`; `cascade` lists configured providers.
5. Set Vercel `RESEARCH_AI_URL` to the Render URL.

### Fly.io

```bash
cd services/research-ai
fly launch --name researchflow-research-ai --region ord --no-deploy
fly secrets set RESEARCH_AI_SERVICE_TOKEN=… AI_MODE=live GROQ_API_KEY=…
fly deploy
```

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

1. Hosted `/health` green; `orchestration=cascade` (unless `ORCHESTRATION_MODE=panel`); `cascade` non-empty when keys set.
2. Vercel `RESEARCH_AI_URL` + matching token.
3. Idea Analyst clarify → brief → questions; `ai_runs` reflect `_meta` provider/model.
4. Live e2e with free keys on host (`AI_MODE=live`).