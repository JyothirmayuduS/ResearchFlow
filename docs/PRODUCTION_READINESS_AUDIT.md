# ResearchFlow — Production Readiness Audit

**Audit date:** 22 December 2026 (IST)  
**Code baseline:** `origin/main` at `3358790` (merge of PR #51; prompt `idea-analyst-v15.1-retrieval-coverage`)  
**Scope:** Inspect only. No production source, schema, model IDs, or deploy changes were made for this audit.  
**Live probes:** Vercel `https://researchflow-nine.vercel.app`; FastAPI `https://researchflow-1-kgyn.onrender.com/health`.

This document is the source of truth for what already works, what is incomplete, and the safest path toward a professional private beta. The companion implementation plan is [`docs/PRODUCTION_IMPLEMENTATION_ROADMAP.md`](./PRODUCTION_IMPLEMENTATION_ROADMAP.md).

---

## 1. Executive summary

ResearchFlow is a working **Stage 1 + Stage 2 Idea Analyst** application with a partially production-ready FastAPI research service. Students can sign in, create projects, chat with Idea Analyst, generate briefs and research questions, and approve those artifacts. Live academic retrieval (OpenAlex, Crossref, Semantic Scholar, Europe PMC, arXiv, PubMed) and DOI *format* verification are shipped on `main`.

The application is **not yet suitable for a professional private beta**. The blocking issues are reliability, honesty of the live AI path, authorization gaps, missing CI, and product claims that exceed implemented capabilities.

| Area | Verdict |
| --- | --- |
| Auth, projects, RLS foundation | Implemented and usable |
| Idea Analyst workflow | Implemented; chat history is persisted as `idea_runs` snapshots |
| Live FastAPI Idea Analyst | Partially implemented; debate orchestration is live on Render when the host is awake |
| Provider gateway | Early cascade/debate code; not a professional gateway |
| Document / PDF / storage | Missing |
| Faculty collaboration | Schema only |
| Experiments / Paper Studio / code execution | Missing |
| Tests | 9 frontend utility tests + 37 research-ai retrieval tests; no CI in-repo |
| Production host | Vercel 200; Render `/health` first returned 502, then 200 after wake (~14.5s) with live debate + v15.1 |

**Smallest private-beta path (preview of §16):** keep Stage 1/2 and v15.1 retrieval; make the live AI path fail closed and honest; lock the FastAPI token; align marketing copy with real features; add in-repo CI and basic observability; verify two-user isolation. Do **not** build a general AI workspace, PDF pipeline, Python sandbox, Redis, or a new frontend before that bar is met.

Unmerged work exists and must not be treated as shipped: PR #52 (evidence/claim verification, v15.2) and PR #53 (PPG novelty/metrics/datasets, v15.3). Those branches are quality follow-ups; they are not a substitute for the production-readiness gaps below.

---

## 2. Current architecture

```text
Browser
  → Next.js 16 App Router (Vercel: researchflow-nine.vercel.app)
      → Supabase Auth (email/password, Google, GitHub) + PostgreSQL RLS
      → Server actions in src/lib/actions/{auth,projects,idea}.ts
      → src/lib/research-ai.ts  POST RESEARCH_AI_URL/v1/idea/*
  → FastAPI services/research-ai (Render: researchflow-1-kgyn.onrender.com)
      → provider.py debate / cascade / race / panel
      → llm.py + huggingface.py  (JSON-only, 90s httpx)
      → academic_hooks.py free literature search
      → render.py deterministic fact overlay
```

| Layer | Implementation |
| --- | --- |
| Frontend | Next.js App Router, React 19, TypeScript, Tailwind 4, shadcn-style UI, Lucide. Routes under `src/app/`. Juice workspace for Idea Analyst chat. |
| App boundary | Server actions + one Next API route (`src/app/api/idea/compare/route.ts`). Session via `@supabase/ssr` cookies. Middleware in `src/lib/supabase/middleware.ts` / `src/proxy.ts`. |
| Data | Supabase project `guczobgfibksxgwjtwjn`. Migrations: `supabase/migrations/20260308000001_stage1_foundation.sql`, `...00002_stage2_idea_analyst.sql`. App uses the **anon key only**. |
| AI service | FastAPI 0.8.0 in `services/research-ai`. Process-local HTTP clients. No job queue, no streaming, no worker. |
| Retrieval | Free scholarly APIs only. No paid literature APIs. |
| Hosting | Vercel for Next; Render blueprint `services/research-ai/render.yaml`. Docker compose defaults FastAPI to fixture mode. |

Request flow for a chat turn: UI → `sendIdeaChatMessage` → persist user turn in `idea_runs` → `runChat` in `src/lib/research-ai.ts` → FastAPI `/v1/idea/chat` → debate + literature prefetch → persist assistant turn + a sparse `ai_runs` row.

---

## 3. Actual feature implementation matrix

Classification uses the definitions in the audit brief. Paths are from `main` unless noted.

### 3.1 Stage 1 — application foundation

| Feature | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Next.js App Router + React/TS/Tailwind | **IMPLEMENTED** | `package.json`, `src/app/**`, `src/components/**` | Preserve. |
| Email/password auth | **IMPLEMENTED** | `src/lib/actions/auth.ts` `signUp`/`signIn`; `src/app/(auth)/*` | Password ≥ 8 chars. |
| Google + GitHub OAuth | **IMPLEMENTED** | `src/components/oauth-buttons.tsx`; `src/app/auth/callback/route.ts` PKCE exchange | Provider secrets live in Supabase, not Next. |
| Password recovery | **IMPLEMENTED** | `forgotPassword` in `src/lib/actions/auth.ts` | Redirects to `/auth/callback?next=/settings/profile`. |
| Profiles, projects, memberships, audit logs | **IMPLEMENTED** | Stage 1 SQL; `src/lib/actions/projects.ts`; `src/lib/data.ts` | Owner membership created by trigger `handle_new_project`. |
| Row Level Security | **PARTIALLY IMPLEMENTED** | RLS enabled on all listed tables | Member = writer. See §6. |
| Project create / workspace | **IMPLEMENTED** | `/projects`, `/projects/new`, `/projects/[id]` | Ask-box also creates a project (`createProjectFromAsk`). |
| Student / faculty roles | **PARTIALLY IMPLEMENTED** | `profiles.role`; `updateProfile` lets the user set `faculty` | No faculty invite, no faculty dashboard, no membership UI. |

### 3.2 Stage 2 — Idea Analyst (preserve)

| Feature | Status | Evidence | Notes |
| --- | --- | --- | --- |
| Idea submission | **IMPLEMENTED** | `saveIdea`, `beginIdeaAnalystChat` in `src/lib/actions/idea.ts` | |
| Clarification workflow | **IMPLEMENTED** | `startClarification`, `answerClarificationItem`; `/projects/[id]/idea` | |
| Research brief generation | **IMPLEMENTED** | `generateBrief`; `/projects/[id]/brief` | |
| Research question generation | **IMPLEMENTED** | `generateQuestions`; `/projects/[id]/questions` | |
| Approval / rejection | **IMPLEMENTED** | `approveBrief`, `rejectBrief`, question-set equivalents | Any project member can approve, including the student owner. |
| Version history | **IMPLEMENTED** | `research_brief_versions`, `research_question_set_versions`; `/projects/[id]/history` | |
| Workflow status | **IMPLEMENTED** | `research_projects.workflow_status` check constraint | |
| Chat transcript | **IMPLEMENTED** (project-scoped) | `insertChatTurn` writes chat snapshots into `idea_runs` with `phase='clarify'` | Not a general conversation store. No rename/archive/regenerate/edit/export. |

### 3.3 General AI workspace (future)

| Capability | Status | Evidence |
| --- | --- | --- |
| Multiple conversations | **MISSING** | One Idea Analyst thread per project, reconstructed from `idea_runs`. |
| Persistent conversation history | **PARTIALLY IMPLEMENTED** | Chat turns stored as JSON snapshots, not a messages table. |
| Streaming responses | **MISSING** | FastAPI routes return a single JSON body. UI shows `ThinkingRow` until the action completes. |
| Conversation / project context | **PARTIALLY IMPLEMENTED** | Last 12 messages + project title/domain sent to FastAPI (`run_chat`). |
| File attachments | **MISSING** | Home composer attach/upload buttons are `disabled` (`src/components/home-dashboard.tsx`). |
| Document Q&A | **MISSING** | No storage, extraction, or retrieval. |
| Regeneration, edit, rename, archive, export | **MISSING** | No such actions or schema. |
| Error recovery | **PARTIALLY IMPLEMENTED** | Failed FastAPI calls surface `error` on the action; chat 404 still falls back to fixture (see §5). |

### 3.4 Document intelligence

| Capability | Status | Evidence |
| --- | --- | --- |
| PDF / DOCX / TXT / CSV / XLSX / code / ZIP / GitHub | **MISSING** | No upload routes, no storage bucket SQL, no extractors. |
| File validation, size limits, isolation, OCR, chunking, page refs | **MISSING** | |
| Abstract vs full-text distinction | **PARTIALLY IMPLEMENTED** | Prompts and `academic_hooks.py` tell the model to “verify full text” when abstract metrics are absent. No full-text fetch or page locator. |

Landing copy claims PDF upload and library cross-check (`src/components/landing/landing-page.tsx` FAQ ~751–763). Sidebar marks Library and Templates as locked (`src/components/app-sidebar.tsx`). Those routes are not implemented.

### 3.5 Research intelligence

| Capability | Status | Evidence | Notes |
| --- | --- | --- | --- |
| 1. Literature discovery | **PARTIALLY IMPLEMENTED** | `search_literature` / `prefetch_literature_context` in `academic_hooks.py` | Free multi-source search, topic gate, ranking. Not a standalone UI. Library nav is locked. |
| 2. Paper intelligence | **PARTIALLY IMPLEMENTED** | Abstract metrics/methods in `evidence.py` + literature table in `render.py` | Abstract-level only. |
| 3. Evidence extraction | **PARTIALLY IMPLEMENTED** | `extract_results`, `PaperEvidence` | v15.1 on `main` has known metric/method bugs; stronger extractors are on open PRs #52/#53, not `main`. |
| 4. Research gap analysis | **PARTIALLY IMPLEMENTED** | Prompt rules + coaching; gap language is model-generated | No dedicated gap store. Novelty overlap detector is **not** on `main`. |
| 5. Methodology designer | **MISSING** | Coaching prose only | |
| 6. Dataset intelligence | **PARTIALLY IMPLEMENTED** | `datasets.py` `VERIFIED_PORTALS` allowlist | Portal-level, not curated dataset records (PPG records are on PR #53). |
| 7. Experiment planning | **MISSING** | | |
| 8. Experiment execution | **MISSING** | No Python runtime | Correct: do not execute untrusted code in FastAPI. |
| 9. Result analysis | **MISSING** | | |
| 10. Paper Studio | **MISSING** | | |
| 11. Citation validation | **PARTIALLY IMPLEMENTED** | `doi_verify.py` `verify_paper` / `filter_verified_papers` | DOI **regex** `^10.\d{4,9}/\S+`, not a Crossref/doi.org resolver. Topic gate required. |
| 12. Faculty review | **MISSING** / schema stub | `approvals` table; faculty role on profile | No invite, no faculty-only approve, no review queue. |

### 3.6 Labs / compare

| Feature | Status | Evidence |
| --- | --- | --- |
| Model compare | **IMPLEMENTED** (lab) | `/labs/model-compare`; `POST /api/idea/compare`; FastAPI `/v1/idea/chat/compare` | Signed-in only. Runs every configured provider. No rate limit. |

---

## 4. Provider configuration and fallback matrix

**Do not change these IDs or order as part of follow-up unless a later task explicitly allows it.** A `:free` suffix is not proof that a model is currently available or unmetered.

Primary defaults in `services/research-ai/app/provider.py` (`PROVIDER_SPECS`):

| Provider | Env key | Default model | Role in current live host (health, 22 Dec 2026 IST) |
| --- | --- | --- | --- |
| Groq | `GROQ_API_KEY` | `openai/gpt-oss-20b` | Configured (`cascade` includes groq) |
| Gemini | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `gemini-3.5-flash-lite` | Configured |
| OpenRouter | `OPENROUTER_API_KEY` | `google/gemma-4-31b-it:free` | Configured |
| Hugging Face | `HF_TOKEN` or `HUGGINGFACE_API_KEY` | `Qwen/Qwen2.5-7B-Instruct` | Configured |
| OpenAI | `OPENAI_API_KEY` | `gpt-4o-mini` | Optional paid; last in cascade |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-3-5-haiku-latest` | Optional paid; last in cascade |

Per-provider model fallbacks (`PROVIDER_MODEL_FALLBACKS`), tried after the primary on selected HTTP errors:

| Provider | Fallback order after primary |
| --- | --- |
| OpenRouter | `google/gemma-4-31b-it:free` → `google/gemma-4-26b-a4b-it:free` → `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free` → `meta/muse-ember-1.1:free` |
| Hugging Face | `Qwen/Qwen2.5-7B-Instruct` → `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| Groq | `openai/gpt-oss-20b` → `llama-3.1-8b-instant` |
| Gemini | `gemini-3.5-flash-lite` → `gemini-3.5-flash` → `gemini-3.8-flash` → `gemini-2.5-flash-lite` → `gemini-4-hydrogen` |

Provider cascade when not pinned (`DEFAULT_CASCADE`): Groq → Gemini → OpenRouter → Hugging Face → OpenAI → Anthropic.

Chat-oriented order (`FAST_PROVIDER_ORDER`, used by debate/race/single): Groq → Gemini → OpenRouter → OpenAI → Anthropic → Hugging Face (HF last because Inference Providers often return 402).

Live host `/health` on 22 Dec 2026 after wake:

```json
{
  "status": "ok",
  "ai_mode": "live",
  "provider": "debate:groq,gemini,openrouter,huggingface",
  "model": "openai/gpt-oss-20b+gemini-3.5-flash-lite+google/gemma-4-31b-it:free+Qwen/Qwen2.5-7B-Instruct",
  "orchestration": "debate",
  "prompt_version": "idea-analyst-v15.1-retrieval-coverage"
}
```

Health lists **configured keys and default model IDs**. It does **not** prove that each model currently answers, is free, or is within quota.

Panel mode (`model_roles.py`) uses a separate OpenRouter/HF role catalog (Qwen, DeepSeek, Gemma, Llama, Nemotron). Several of those IDs differ from the cascade defaults. Panel is opt-in (`ORCHESTRATION_MODE=panel`) and is not the live default.

---

## 5. FastAPI integration status

| Item | Status | Evidence |
| --- | --- | --- |
| HTTP API | **IMPLEMENTED** | `services/research-ai/app/main.py`: `/health`, `/v1/idea/clarify\|chat\|chat/compare\|brief\|questions` |
| Fixture vs live | **IMPLEMENTED** | `ai_mode()` in `provider.py`; fixture implementations in `idea_analyst.py` |
| Live debate default | **IMPLEMENTED** | `orchestration_mode()` defaults to debate; Render env `ORCHESTRATION_MODE=debate` |
| Next → FastAPI client | **PARTIALLY IMPLEMENTED** | `src/lib/research-ai.ts` |
| Token auth | **PARTIALLY IMPLEMENTED** | `verify_token` skips auth entirely if `RESEARCH_AI_SERVICE_TOKEN` is empty |
| CORS | **IMPLEMENTED** | Allowlist default localhost + Vercel |
| Streaming | **MISSING** | |
| Usage / cost capture | **MISSING** | LLM responses’ `usage` objects are not read |
| Live 502 / cold start | **NEEDS VERIFICATION** ongoing | First probe 502 in 0.58s; retry 200 in 14.5s. Free Render sleep is documented in `docs/research-ai-hosting.md`. |

### Integration defects

**F1 — Chat 404 still serves a fixture even when `RESEARCH_AI_URL` is set.**  
Severity: **High**.  
`runChat` treats any error message containing `404` as a cue to return `fixtureChat` (`src/lib/research-ai.ts` ~171–185). Clarify/brief/questions honor `allowLocalFixtureFallback()` and fail loud when the URL is set. Chat does not. A stale or mis-deployed FastAPI can therefore show deterministic fixture text as if it were a live coach.  
Recommended action: fail closed for all phases when `RESEARCH_AI_URL` is set; keep fixture only for local/dev without the URL.  
Regression risk: local setups that pointed at an old host without `/v1/idea/chat`.

**F2 — Service token is optional.**  
Severity: **Critical** if the token is unset on the public Render host; **High** as a code default.  
`verify_token` returns immediately when the env var is empty. CORS is not authentication. Anyone who can reach the public URL could invoke live models.  
Recommended action: in production, refuse to start (or 503) when the token is missing; require the same token on Next.

**F3 — `/health` always reports `status: ok`.**  
Severity: **Medium**.  
Health does not ping providers. Debate can fail while health stays green.

**F4 — Process-global `_last_live_meta`.**  
Severity: **Medium**.  
`provider.py` stores last provider/model in a module dict. Concurrent requests can overwrite `_meta` on another user’s response.

**F5 — FastAPI schema is weaker than Next Zod.**  
Severity: **Medium**.  
`ChatOutput.output` is an untyped `dict` (`schemas.py`). Next requires `reply: string` (`ChatOutputSchema`). Invalid live JSON can pass FastAPI and fail at Next, or the reverse if fields are extra.

**F6 — Hosting docs point at the wrong Render hostname.**  
Severity: **Medium**.  
`docs/research-ai-hosting.md` cites `researchflow-research-ai.onrender.com` (404 on this audit). The live host that answered is `researchflow-1-kgyn.onrender.com`. Wrong URL on Vercel would break Idea Analyst.

**F7 — README still says literature search is locked.**  
Severity: **Low** (docs drift).  
`README.md` Stage 2 section vs shipped `academic_hooks.py`.

---

## 6. Database and RLS assessment

Migrations present: Stage 1 foundation, Stage 2 Idea Analyst. No later migrations. No storage policies.

### What works

- RLS is enabled on profiles, projects, members, audit logs, and all Stage 2 tables.
- `is_project_member` is `SECURITY DEFINER` with a fixed `search_path`.
- Project insert is owner-only (`user_id = auth.uid()`).
- Faculty access is membership-based, not “all faculty see all projects” (comment on `profiles.role`).
- Server actions call `requireUser()` before writes.

### Findings

**D1 — Any project member can update the project, including `user_id`.**  
Severity: **High**.  
Policy `projects_update_member` allows update if the caller is owner **or** member, with no column restriction (`stage1` SQL ~190–201). There is no trigger preventing a collaborator from rewriting `user_id`.  
Recommended action: additive policy/trigger — members may update metadata; only owner may change `user_id` / delete. Non-destructive.  
Dependencies: none. Regression: legitimate owner edits must still work.

**D2 — Approvals are not role-gated.**  
Severity: **Medium** for student-only beta; **High** if faculty review is marketed.  
`approveBrief` only checks membership (`idea.ts`). A student can approve their own brief.

**D3 — Users can self-assign `faculty`.**  
Severity: **Medium**.  
`updateProfile` writes `role` from the form. The role currently grants no extra data access (membership still required), but it becomes dangerous the moment faculty dashboards are added.

**D4 — Chat history is overloaded onto `idea_runs`.**  
Severity: **Medium**.  
`insertChatTurn` stores `{chat, role, content}` with `phase='clarify'` and `status='succeeded'`. History UI and `idea_runs` “runs” mix clarification jobs with chat turns. Adequate for Stage 2; insufficient for a general workspace.

**D5 — `ai_runs` columns exist but are not populated.**  
Severity: **Medium** (observability).  
Schema has `latency_ms`, `input_tokens`, `output_tokens`, `cost_estimate`, hashes. Inserts in `idea.ts` set only `project_id`, `module`, `provider`, `model`, `prompt_version`.

**D6 — No automated RLS tests.**  
Severity: **High** for beta. Isolation is assumed from SQL, not proven with two users.

**D7 — No service-role usage in the app.**  
Status: **good**. The Next app uses the anon key + user session. Keep it that way.

**D8 — Database backups.**  
Status: **NEEDS VERIFICATION**. Backup/PITR depends on the Supabase plan; not represented in the repo.

---

## 7. File-processing assessment

**Status: MISSING** for every document type in the brief.

| Check | Current state |
| --- | --- |
| Validation / MIME / size | None |
| Storage isolation / signed URLs | No Supabase Storage usage in repo |
| Text extraction / OCR | None |
| Chunking / metadata / page refs | None |
| Permissions | N/A |
| Processing failures | N/A |

Closest existing behavior: literature retrieval uses **abstracts** from scholarly APIs. `render.py` can show method/metric/quote from those abstracts. That is not uploaded-paper analysis.

Until a document pipeline exists, a research-paper answer cannot preserve page/section location, and full-text vs abstract-only must continue to be labeled honestly.

---

## 8. AI Gateway assessment

Current code is a **provider adapter + orchestration layer**, not a finished gateway.

### 8.1 What exists

| Gateway concern | Current behavior | Files |
| --- | --- | --- |
| Provider identification | `ProviderSpec.id` / health `cascade` | `provider.py` |
| Model identification | env or default + fallback list | `provider.py` `_models_to_try` |
| Input | Single system + user string (history flattened) | `run_chat` |
| Temperature | Hardcoded `0.2` | `llm.py` |
| Token limits | Anthropic `max_tokens: 2000`; others unset | `llm.py` |
| Structured JSON | `response_format` / Gemini JSON mime; one retry without format on 400/422 | `openai_compatible_json` |
| Timeouts | httpx 90s; Next fetch default 120s; debate collect 35s | `llm.py`, `research-ai.ts`, `DEBATE_COLLECT_TIMEOUT_SEC` |
| JSON parse | Strip markdown fences, `json.loads` | `parse_json_content` |
| Schema validate | Pydantic on module outputs; live mode raises on failure | `_run_with_validate` |
| Secret redaction | Regex + URL scrub | `llm.redact_secrets`, Next `redactSecrets` |
| Fallback | Model fallback then provider cascade; debate fails over to cascade (not race) | `_call_provider`, `_llm_json` |
| Compare / latency | Compare endpoint records per-provider `latency_ms` | `run_chat_compare` |

### 8.2 Gaps vs a professional gateway

| Requirement | Status | Notes |
| --- | --- | --- |
| Common provider interface | **PARTIALLY IMPLEMENTED** | Call sites branch on provider; no shared `complete()` / `stream()` type. |
| System/messages/tools as structured input | **PARTIALLY IMPLEMENTED** | History is concatenated into one user string. |
| Streaming | **MISSING** | |
| Usage metadata | **MISSING** | |
| Intelligent task routing | **MISSING** | Every live Idea Analyst turn uses debate (all configured providers draft) unless env overrides. Simple explanations still pay debate cost. |
| Retry with backoff | **MISSING** | Model fallback on 400/404/429/503; no sleep/backoff; 401/402/403 are not classified. |
| Rate-limit handling | **MISSING** | 429 may hop to the next model immediately. |
| Provider health / circuit breaker | **MISSING** | |
| Auth/billing fail-fast | **PARTIALLY IMPLEMENTED** | Non-retry statuses raise; not labeled `auth` vs `quota`. |
| Empty / truncated stream handling | **MISSING** (no streams) | Empty JSON content can throw on `json.loads`. |
| Observability | **MISSING** | No structured request log of provider, latency, retries, failure category. |

### 8.3 Routing recommendation (do not invoke all four models every time)

Keep debate for **Idea Analyst research turns** until quality is re-benchmarked. Add task classes later:

| Task | Suggested route |
| --- | --- |
| Greeting / simple explanation | One fast model (Groq or Gemini) |
| Idea analysis | Current debate path |
| Literature extraction / schema repair | One structured-output model + validator |
| Novelty challenge | Independent critic model, not the drafter |
| Hard synthesis | Multi-model only when the first answer fails validators |

Paid OpenAI/Anthropic must stay last and unused unless keys are deliberately configured. This audit does not recommend adding paid dependencies.

---

## 9. Research intelligence assessment

### Preserve (shipped on `main` / v15.1)

- Intent parsing and query hygiene: `research_intent.py`, tests in `test_reasoning_retrieval.py`.
- Multi-source retrieval with failure isolation: `academic_hooks.py`.
- Topic gate + DOI format + source-id keep rules: `doi_verify.py`. **Do not weaken these.**
- Deterministic fact overlay: `render.py` (`apply_deterministic_facts`).
- Dataset URL scrubbing and portal allowlist: `datasets.py`.
- Regression cases covering hostel water, wrist PPG, and tomato blight intents (prompt fixtures in the same test module).

v15.1 test run on this audit: **37 tests, OK**.

### Integrity gaps on `main`

| Requirement | Status | Evidence |
| --- | --- | --- |
| DOI verification ≠ proof of a claim | **PARTIALLY IMPLEMENTED** | `doi_verified` is format-only. Claims still depend on abstract snippets and model prose. |
| Preserve method, dataset, metric, value, unit, protocol | **PARTIALLY IMPLEMENTED** | `ExtractedResult` has method/metric/value/unit. Target/dataset/protocol fields and several pairing bugs are addressed on unmerged PR #52/#53. |
| Never invent experimental results | **PARTIALLY IMPLEMENTED** | Prompt + renderer; no full-text check. |
| Candidate gaps vs confirmed novelty | **PARTIALLY IMPLEMENTED** | Prompt language; no `already_done` overlap detector on `main`. |
| Source provenance | **PARTIALLY IMPLEMENTED** | Retrieval provenance is process-global (`_LAST_RETRIEVAL_PROVENANCE`), same concurrency issue as `_last_live_meta`. |
| Evidence availability | **PARTIALLY IMPLEMENTED** | Abstract-only is implied, not stored per claim. |
| Source disagreements | **MISSING** | No structured conflict record. |
| Unsupported conclusions | **PARTIALLY IMPLEMENTED** | Renderer restores some metrics; not a claim-level verifier. |

Open PRs #52 and #53 improve evidence and PPG novelty. They should be reviewed and merged **after** the private-beta reliability/security bar, or in parallel if they do not change gateway/auth. They do not replace this audit.

Benchmark evaluation must stay human- and fixture-grounded (hostel water, wrist PPG, tomato blight). Do not optimize solely for an LLM judge score.

---

## 10. Security findings

| ID | Finding | Severity | Evidence | Recommended action | Dependencies | Regression risk |
| --- | --- | --- | --- | --- | --- | --- |
| S1 | FastAPI token optional | Critical if unset in prod | `main.py` `verify_token` | Require token in production | Render + Vercel env | Local dev can keep optional token |
| S2 | Chat 404 fixture fallback | High | `research-ai.ts` `runChat` | Fail closed when URL set | None | Old deploys without chat route |
| S3 | Member can update project `user_id` | High | `projects_update_member` | Additive RLS/trigger | SQL migration (non-destructive) | Owner updates |
| S4 | Self-serve faculty role | Medium | `updateProfile` | Restrict role changes; faculty by invite | Product decision | Settings UI |
| S5 | Any member can approve | Medium | `approveBrief` | Keep for student beta; gate later for faculty review | Membership model | Current approve flow |
| S6 | Compare endpoint spends provider quota | Medium | `/api/idea/compare` | Auth already required; add rate limit or staff-only | None | Lab page |
| S7 | No file validation surface | Low now / High later | No uploads | Design isolation before enabling attach | Storage milestone | — |
| S8 | Secrets in LLM errors | Low (mitigated) | Redaction helpers exist | Keep; never log raw provider URLs with keys | — | — |
| S9 | CORS allowlist | Low | `main.py` | Keep explicit origins; do not use `*` | — | Preview URLs |
| S10 | Untrusted code execution | N/A (absent) | No exec paths | If added later: sandbox workers, never in-process | Experiment milestone | — |
| S11 | Landing overclaims PDF/library | High (trust) | `landing-page.tsx` FAQ | Align copy with shipped features | Copy-only | Marketing |
| S12 | App uses anon key only | Positive | `src/lib/supabase/*` | Preserve | — | — |

Input validation: FastAPI uses Pydantic request models. Next chat accepts free text with trim checks. There is no max length on idea/chat messages at the FastAPI boundary beyond what the model context will hold.

---

## 11. Reliability findings

| ID | Finding | Severity | Evidence | Recommended action |
| --- | --- | --- | --- | --- |
| R1 | Render cold start / 502 | High | First `/health` 502; retry 200 after 14.5s. Docs warn ~50s wake. | Keep wake ping (`wakeResearchAi`, 8s). For beta, prefer an always-on instance or a scheduled ping. Do not treat first 502 as “service gone” without retry. |
| R2 | Debate latency vs host timeouts | High | Debate calls multiple models; Next default wait 120s; compare route `maxDuration = 60`. Hosting doc also mentions 55–90s. | Measure p95; set Next timeout and Vercel duration together. Do not silently fixture. |
| R3 | No persistent jobs | Medium | Clarify inserts `idea_runs.status='running'` then blocks on the HTTP call. Crash leaves a running row. | For beta, mark failed on exception (partially done in catch paths — **NEEDS VERIFICATION** per phase). Full workers later. |
| R4 | No cancellation | Medium | User cannot cancel a debate. | Accept for beta; add cancel with workspace work. |
| R5 | Sync FastAPI handlers | Medium | `def idea_chat` not `async`; thread pools inside debate. | Fine for low concurrency; watch Render CPU. |
| R6 | Global retrieval provenance | Medium | `_LAST_RETRIEVAL_PROVENANCE` | Move to request context (as `render.py` already does with `ContextVar`). |
| R7 | No error tracker | Medium | `console.error` / FastAPI default logs | Add a free/low-cost error sink; redact research text by default. |
| R8 | Backups | Unknown | Not in repo | Confirm Supabase backup setting before inviting external users. |
| R9 | Vercel is up | Positive | Homepage and `/login` returned 200 | — |

There is no Redis, queue, or Kubernetes. That is appropriate for the current scale **if** long work stays within request timeouts. Add a queue only after document processing or experiments create jobs that cannot finish in one request.

---

## 12. Testing gaps

### Executed on this audit (no behavior changes)

| Suite | Command | Result |
| --- | --- | --- |
| Frontend | `npm test` | **9 passed**, 0 failed (`src/lib/utils.test.ts` — greetings and display names only) |
| Research-ai | `python3 -m unittest tests.test_reasoning_retrieval -v` | **37 passed**, 0 failed |

No existing test failed. Passing these suites does **not** mean the live product is beta-ready.

### Coverage present

- Intent, evidence extraction, ranking, render, retrieval reliability, coverage diagnosis (`services/research-ai/tests/test_reasoning_retrieval.py`).
- Fixture/live smoke scripts exist but are not wired to CI (`scripts/smoke_fixture.sh`, `smoke_live.sh`).

### Coverage missing

| Area | Status |
| --- | --- |
| In-repo CI | **MISSING** — no `.github/workflows` |
| Next API / server-action tests | **MISSING** |
| Provider failure, 401/429, fallback | **MISSING** as unit tests with mocked HTTP |
| Invalid JSON / empty model output | **MISSING** |
| Streaming | N/A until streaming exists |
| RLS / two-user isolation | **MISSING** |
| File access | N/A |
| Fixture fallback when URL set | **MISSING** (the chat 404 path is untested) |
| Background job recovery | **MISSING** |
| Live benchmark rematch | Manual only; last live `/health` confirms v15.1, not answer quality |

Preserve v15.1 retrieval tests when changing retrieval. Any future gateway work needs mocked provider tests that never call paid APIs.

---

## 13. Technical debt

1. Idea Analyst chat history stored as `idea_runs` snapshots (`phase='clarify'`).
2. `provider.py` is a 2,000+ line module mixing prompts, debate, cascade, and phase runners.
3. Panel role model IDs in `model_roles.py` diverge from cascade IDs (stale `:free` names).
4. Hosting docs and README lag the shipped chat + literature path and the live Render hostname.
5. Marketing site describes PDF library features that the app disables.
6. `ai_runs` observability columns unused.
7. Compare lab is reachable by URL but not linked from primary nav (**NEEDS VERIFICATION** of product intent).
8. Open PRs #10, #33, #52, #53 remain unmerged; several are superseded quality experiments.
9. `docker-compose.yml` omits HF/OpenRouter-related debate env vars that Render sets.
10. FastAPI `ChatOutput.output: dict` vs Next Zod `reply`.

None of this requires a rewrite. Prefer extraction of a gateway module later, after the private-beta fixes.

---

## 14. Target architecture

Incremental, same stack, solo-dev budget:

```text
Next.js (existing UI + auth boundary)
  → Supabase Auth + Postgres RLS (+ Storage later)
  → FastAPI AI service
        AI Gateway (adapters, timeouts, classified errors, usage)
        Task router (debate only when the task needs it)
        Prompt registry (versioned; keep v15.1 retrieval contract)
        Research modules (retrieval, evidence, later gaps/methods)
        Evidence engine (abstract now; full text later)
        Evaluation engine (fixture benchmarks, not LLM-score-only)
  → OpenAlex / Crossref / Semantic Scholar / Europe PMC / arXiv / PubMed
  → Background workers only when a request cannot finish in time
  → Sandboxed Python only in a later experiment milestone
  → Structured logs + error tracking + ai_runs metrics
```

Do **not** introduce Redis, Kubernetes, LangGraph, or a separate vector database unless a measured limitation appears. `pgvector` is justified only after document chunk retrieval exists and Postgres full-text search is insufficient.

---

## 15. Prioritized implementation roadmap

Detailed tasks and acceptance criteria live in [`PRODUCTION_IMPLEMENTATION_ROADMAP.md`](./PRODUCTION_IMPLEMENTATION_ROADMAP.md).

| Priority | Work | Why |
| --- | --- | --- |
| P0 | Fail-closed live AI; require service token; fix chat 404 fixture | Honesty and abuse prevention |
| P0 | Align landing/FAQ with shipped features | Professional trust |
| P0 | In-repo CI for `npm test` + research-ai unittest | Regression safety |
| P0 | Confirm Vercel `RESEARCH_AI_URL` matches the live Render host; wake/retry | Idea Analyst availability |
| P1 | Populate `ai_runs` latency; structured gateway logs; request-scoped meta | Operability |
| P1 | Additive RLS: freeze `user_id`; two-user isolation test | Multi-user beta |
| P1 | Classify provider errors; no infinite retry on 401/402 | Cost and stability |
| P2 | Merge reviewed evidence PRs (#52 then #53) after live rematch | Research quality |
| P3 | General workspace schema/API (conversations) | Product expansion |
| P4 | Document intelligence | PDF claims become true |
| P5 | Faculty review, experiments, Paper Studio, sandbox | Later milestones |

---

## 16. Private beta acceptance checklist

A private beta is acceptable only when **all** of the following are true:

- [ ] Two distinct student accounts cannot read or write each other’s projects (manual + automated RLS test).
- [ ] Live Idea Analyst never returns fixture text when `RESEARCH_AI_URL` is set.
- [ ] FastAPI rejects unauthenticated `/v1/idea/*` calls in production.
- [ ] `/health` reports live mode, prompt version, and configured cascade; a failed debate surfaces an error to the student.
- [ ] Hostel water, wrist PPG, and tomato blight prompts retrieve on-topic papers and do not invent DOIs (human review of live replies, not unit tests alone).
- [ ] v15.1 retrieval regression tests still pass.
- [ ] Marketing and in-app copy do not claim PDF upload, library Q&A, or faculty review.
- [ ] Attach/upload controls stay disabled until document intelligence exists.
- [ ] `npm test` and research-ai unittests run in CI on every PR.
- [ ] `ai_runs` records provider, model, prompt version, and latency for live turns.
- [ ] Secrets are absent from client bundles and error toasts.
- [ ] Supabase backups are confirmed.
- [ ] Render cold-start behavior is documented for beta users, or the host stays warm.
- [ ] No paid AI API is required for the beta path.
- [ ] Faculty self-role cannot grant cross-project access.

---

## Significant findings index

Each item lists evidence, path, status, severity, action, dependencies, and regression risk.

### Finding A — Live path can present fixture coaching

- **Evidence:** `runChat` returns `fixtureChat` on 404 even if `RESEARCH_AI_URL` is set.
- **Path:** `src/lib/research-ai.ts`
- **Status:** PARTIALLY IMPLEMENTED live client
- **Severity:** High
- **Action:** Fail closed for chat when the URL is configured
- **Dependencies:** FastAPI must expose `/v1/idea/chat` (it does on current `main`)
- **Regression:** Local fixture demo without URL must still work

### Finding B — Optional FastAPI authentication

- **Evidence:** Empty `RESEARCH_AI_SERVICE_TOKEN` disables `verify_token`
- **Path:** `services/research-ai/app/main.py`
- **Status:** PARTIALLY IMPLEMENTED
- **Severity:** Critical if production token missing; High as default
- **Action:** Require token when not in local fixture/dev
- **Dependencies:** Matching Vercel env
- **Regression:** Smoke scripts that omit the header

### Finding C — DOI “verified” is a format check

- **Evidence:** `doi_ok = bool(doi and re.match(r"^10\.\d{4,9}/\S+", doi))`
- **Path:** `services/research-ai/app/doi_verify.py`
- **Status:** PARTIALLY IMPLEMENTED
- **Severity:** Medium (integrity)
- **Action:** Keep format gate; later add resolver lookup. Never treat DOI as claim proof
- **Dependencies:** Network to Crossref/doi.org
- **Regression:** v15.1 keep/drop tests

### Finding D — Product copy vs disabled uploads

- **Evidence:** FAQ claims PDF upload; home buttons `disabled`
- **Path:** `src/components/landing/landing-page.tsx`, `src/components/home-dashboard.tsx`
- **Status:** MISSING feature, incorrect claim
- **Severity:** High for a professional beta
- **Action:** Copy correction only; do not build upload to match the FAQ
- **Dependencies:** None
- **Regression:** None if copy-only

### Finding E — No CI

- **Evidence:** No `.github/` directory; `package.json` test script is local
- **Path:** repo root
- **Status:** MISSING
- **Severity:** High
- **Action:** Add a workflow that runs existing tests
- **Dependencies:** GitHub Actions minutes
- **Regression:** None

### Finding F — Render availability

- **Evidence:** 22 Dec 2026 IST: first health 502, second 200 with v15.1 debate
- **Path:** live host; `docs/research-ai-hosting.md`
- **Status:** NEEDS VERIFICATION (intermittent)
- **Severity:** High
- **Action:** Confirm URL, wake strategy, and timeout budget before beta invites
- **Dependencies:** Render plan
- **Regression:** None

### Finding G — Tests do not cover the product

- **Evidence:** 9 frontend tests are greeting/name helpers; 37 Python tests cover retrieval helpers
- **Path:** `src/lib/utils.test.ts`, `services/research-ai/tests/test_reasoning_retrieval.py`
- **Status:** PARTIALLY IMPLEMENTED
- **Severity:** High
- **Action:** Add gateway, fallback, and RLS tests in later PRs
- **Dependencies:** Finding E
- **Regression:** Existing 37 retrieval tests must stay green

---

## Final question

**What is the smallest, safest and most cost-effective set of changes required to make the current ResearchFlow application suitable for a professional private beta?**

Ship a **narrow, honest Idea Analyst beta** on the existing stack. Do not build the general AI workspace, PDF pipeline, experiment sandbox, or a new architecture first.

The minimum change set:

1. **Make live AI honest and closed.** When `RESEARCH_AI_URL` is set, every Idea Analyst phase — including chat — must fail with a visible error instead of fixture text. Require `RESEARCH_AI_SERVICE_TOKEN` on the public FastAPI host. Point Vercel at the host that actually serves `/health`.
2. **Keep the product truthful.** Change landing/FAQ copy so it describes Idea Analyst, projects, and academic search only. Leave upload/library locked until those features exist.
3. **Make failures observable.** Record latency on `ai_runs`, stop using process-global provider meta, and add structured logs that omit research content and secrets. Confirm Render wake behavior and request timeouts so debate turns finish or fail cleanly.
4. **Prove isolation.** Add a non-destructive RLS tightening so members cannot reassign `user_id`, and run a two-account check. Do not add faculty review until invites and role changes are locked down.
5. **Lock regressions.** Add GitHub Actions for the existing `npm test` and `unittest` suites. Keep v15.1 retrieval behavior and free providers. Treat PRs #52/#53 as quality follow-ups after a live rematch, not as beta blockers unless a live reply still invents metrics or novelty.
6. **Operate cheaply.** Stay on Vercel + Supabase + one FastAPI host + free scholarly APIs. No Redis, no paid models, no Kubernetes, no UI redesign.

That set makes the current application dependable enough for invited users. Everything else in the product vision can grow on this foundation without rebuilding Stage 1, Stage 2, or the retrieval stack.
