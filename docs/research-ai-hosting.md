# research-ai hosting & Phase A env

Phase A completes the Idea Analyst live path. This doc covers deploy + env; Stage 3 is out of scope.

## Status

| Item | Status |
| --- | --- |
| Code + `AI_MODE` + free cascade | Shipped on PR #9 branch |
| Local fixture smoke | `services/research-ai/scripts/smoke_fixture.sh` |
| Live smoke | `services/research-ai/scripts/smoke_live.sh` when free keys on host |
| Public host | **Blocked** without Render/Fly/Docker credentials in agent VM |
| Vercel wire | Set after host URL exists |

Cursor app vault (Dec 2025): Supabase only — add **free** LLM keys on the **FastAPI host**, not Vercel.

## Free LLM keys (recommended for live)

| Provider | Env | Signup |
| --- | --- | --- |
| Groq (primary) | `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) |
| Google Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| OpenRouter (optional) | `OPENROUTER_API_KEY` | [openrouter.ai](https://openrouter.ai) |

Paid optional (cascade last): `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`.

Default live **`ORCHESTRATION_MODE=race`** (alias `fast`): **all configured providers race in parallel**; first valid JSON wins (not stuck on one model). Add several free keys on the host. Use **`debate`** for the quality path — default **draft → critique → revise** (`DEBATE_STRATEGY=critique`; aliases `critique`/`revise`). Set `DEBATE_STRATEGY=merge` for the older parallel-merge ensemble. Use `single` / `cascade` / `panel` as needed. Pin with `AI_PROVIDER=groq` etc.

Free **Render** instances sleep when idle; the first request after wake often takes **~50s** before `/health` and clarify respond. Warm the service when opening Idea Analyst chat.

## FastAPI host env

| Variable | Example | Notes |
| --- | --- | --- |
| `RESEARCH_AI_SERVICE_TOKEN` | long random string | Required for non-open endpoints |
| `AI_MODE` | `live` | Use `live` + at least one free key |
| `ORCHESTRATION_MODE` | `race` | Default race. `debate` = quality path; `single` / `cascade` / `panel` as needed |
| `DEBATE_STRATEGY` | `critique` | `critique` = draft→critique→revise (best); `merge` = parallel ensemble |
| `DEBATE_DRAFT_PROVIDER` / `DEBATE_CRITIC_PROVIDER` / `DEBATE_REVISE_PROVIDER` | — | Optional pins for critique strategy |
| `DEBATE_COLLECT_TIMEOUT_SEC` | `35` | Merge strategy — max wait for parallel drafts |
| `DEBATE_SYNTHESIS_PROVIDER` | `groq` | Merge strategy synthesizer pin |
| `AI_PROVIDER` | `groq` | Optional pin |
| `GROQ_API_KEY` | gsk_… | Free tier primary |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Optional (llama-3.3 retired) |
| `GEMINI_API_KEY` | AI… | Free tier race/debate runner |
| `GEMINI_MODEL` | `gemini-4-hydrogen` | Optional (2.0-flash shut down) |
| `OPENROUTER_API_KEY` | sk-or-… | Optional free `:free` models |
| `OPENROUTER_MODEL` | `google/gemma-2-9b-it:free` | Optional |
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | — | Paid optional |
| `RESEARCH_AI_CORS_ORIGINS` | prod + localhost | Optional |

## Vercel (Next.js) env — production

Project: [researchflow-nine.vercel.app](https://researchflow-nine.vercel.app)  
Settings → Environment Variables → **Production**:

| Variable | Example | Required when |
| --- | --- | --- |
| `RESEARCH_AI_URL` | `https://researchflow-research-ai.onrender.com` | Remote FastAPI |
| `RESEARCH_AI_SERVICE_TOKEN` | same secret as FastAPI host | Whenever URL is set |
| `RESEARCH_AI_FETCH_TIMEOUT_MS` | `90000` | Recommended when Render uses `ORCHESTRATION_MODE=debate` |

Do **not** put `GROQ_API_KEY`, `GEMINI_API_KEY`, `AI_MODE`, or other LLM keys on Vercel — **FastAPI host only**. Redeploy Vercel after env changes.

When `RESEARCH_AI_URL` is set, Next fails loud on FastAPI errors (no silent fixture).

Latency budgets (so Idea Analyst chat cannot sit on “Thinking” for ~1 minute):

| Hop | Cap |
| --- | --- |
| Next → FastAPI (`RESEARCH_AI_FETCH_TIMEOUT_MS`) | ~55s default; use ~90s for debate |
| FastAPI → each LLM provider (`httpx`) | ~90s per call (debate caps collect window) |
| Idea chat mount | best-effort `GET /health` warm-up for cold hosts |

Free-tier Render/Fly sleep still adds cold-start time on the first hit after idle; the warm-up ping runs when the chat opens so clarify/brief are less likely to pay that cost.

## Deploy options

### Render (blueprint)

1. Connect GitHub repo; use `services/research-ai/render.yaml`.
2. Secrets: `RESEARCH_AI_SERVICE_TOKEN`, `AI_MODE=live`, `ORCHESTRATION_MODE=race` (snappy) or **`debate`** (quality; default critique-revise), preferably **two** free keys (`GROQ_API_KEY` + `GEMINI_API_KEY`).
3. `GET /health` → `orchestration` shows `race` / `debate` / …; `cascade` lists configured providers.
4. Set Vercel `RESEARCH_AI_URL` (+ `RESEARCH_AI_FETCH_TIMEOUT_MS=90000` if debate).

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

1. Hosted `/health` green; `cascade` non-empty when keys set.
2. Vercel `RESEARCH_AI_URL` + matching token.
3. Idea Analyst clarify → brief → questions; `ai_runs` reflect `_meta` provider/model.
4. Live e2e with free keys on host (`AI_MODE=live`).