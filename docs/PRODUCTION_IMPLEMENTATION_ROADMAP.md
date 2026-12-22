# ResearchFlow — Production Implementation Roadmap

Companion to [`PRODUCTION_READINESS_AUDIT.md`](./PRODUCTION_READINESS_AUDIT.md).  
Baseline: `main` @ `3358790`, prompt `idea-analyst-v15.1-retrieval-coverage`.

This roadmap is incremental. Each milestone assumes the previous private-beta gates are met. It does **not** authorize a frontend rewrite, paid AI APIs, Redis, Kubernetes, LangGraph, or a separate vector database.

Provider IDs, model IDs, provider priority, and fallback order stay as configured in `services/research-ai/app/provider.py` unless a later, explicit change request says otherwise.

---

## Milestone 1: Production AI Gateway

**Goal:** Make the existing FastAPI + Next client a dependable, fail-closed AI path without replacing debate or retrieval.

### Tasks

1. Require `RESEARCH_AI_SERVICE_TOKEN` for all `/v1/idea/*` routes in non-local environments. Reject process start or return 503 if the token is missing in production.
2. Remove the chat-only fixture fallback on HTTP 404 when `RESEARCH_AI_URL` is set (`src/lib/research-ai.ts`). Keep fixtures only when the URL is unset.
3. Introduce a thin gateway module that wraps current `llm.py` / `huggingface.py` calls: provider id, model id, messages, system text, temperature, timeout, structured flag, error class (`timeout`, `auth`, `quota`, `rate_limit`, `invalid_response`, `unavailable`).
4. Classify 401/403 as auth (no retry), 402 as quota/billing (no retry), 429 as rate limit (bounded retry with backoff, then fallback), 5xx/timeout as retry-then-fallback.
5. Keep current model fallback lists and provider order. Do not call all four providers for every future task; Idea Analyst debate may remain the default **for research turns** until Milestone 4 re-benchmarks.
6. Make provider/model metadata request-scoped (replace process-global `_last_live_meta`).
7. Persist `latency_ms` (and token usage when the provider returns it) on `ai_runs`. Leave cost estimate null for free tiers rather than inventing a price.
8. Health: keep liveness; add a separate readiness field that reports whether at least one provider key is configured. Do not claim a model is available solely because `/health` lists it.
9. Align Next fetch timeout, Vercel function duration, and debate collect timeout. Document the budget.
10. Confirm production `RESEARCH_AI_URL` is the host that returns v15.1 `/health` (`researchflow-1-kgyn.onrender.com` as of this audit). Update stale hosting docs.
11. Add mocked-HTTP tests: timeout, 401, 429 then success, invalid JSON, empty body, all providers fail.
12. Add GitHub Actions for `npm test` and `python3 -m unittest tests.test_reasoning_retrieval`.

### Acceptance criteria

- With `RESEARCH_AI_URL` set, a FastAPI 404/502/timeout produces a student-visible error, never fixture prose.
- Unauthenticated `POST /v1/idea/chat` returns 401 when the production token is set.
- A 401 from a provider does not retry that provider in a loop.
- Debate failure still falls back to serial cascade only (existing behavior), then errors if cascade fails.
- `ai_runs.latency_ms` is non-null on successful live clarify/chat/brief/questions.
- CI runs the existing 9 + 37 tests on every pull request and fails the PR if they fail.
- v15.1 retrieval tests remain green.
- No provider/model ID changes in this milestone.

---

## Milestone 2: General AI workspace

**Goal:** Identify and then add the data/API foundation for multi-conversation chat. Do not redesign the existing Idea Analyst UI in this milestone unless a later task asks for it.

### Database / API requirements (design first)

| Need | Suggested additive design |
| --- | --- |
| Multiple conversations | New `conversations` table: `id`, `user_id`, optional `project_id`, `title`, `archived_at`, timestamps. RLS: owner or project member. |
| Messages | New `messages` table: `conversation_id`, `role`, `content`, `provider`, `model`, `status`, `created_at`. Do not keep overloading `idea_runs` for new chat. |
| Project context | Nullable `project_id`; Idea Analyst project threads can be linked later without deleting Stage 2 history. |
| Attachments | Defer binary storage to Milestone 3; messages may store attachment ids only after storage exists. |
| Streaming | FastAPI SSE or chunked JSON; Next route handler with auth. |
| Regenerate / edit | New assistant message rows; do not silently overwrite history. |
| Rename / archive | Columns on `conversations`. |
| Export | Server action returning Markdown/JSON for the owner. |
| Error recovery | Persist `status=failed` + safe error code; allow retry of the same user message. |

### Tasks

1. Write a short schema proposal (additive migration only) and RLS policies before UI work.
2. Implement conversation CRUD APIs behind the existing Supabase session.
3. Add streaming only after Milestone 1 gateway timeouts and error classes exist.
4. Keep Idea Analyst routes working unchanged during the transition.

### Acceptance criteria

- A signed-in user can create two conversations, reload, and see both histories.
- User B cannot list or read User A’s conversations (RLS test).
- Idea Analyst Stage 2 pages still save briefs/questions as today.
- A failed generation stores a failed message and can be retried without duplicating the user turn.
- No UI redesign of the current Idea Analyst workspace is required to mark this milestone’s **backend** acceptance; any UI must reuse existing components if added.

---

## Milestone 3: Document intelligence

**Goal:** Support uploaded research documents with isolation, extraction, and source locations. Do not claim this capability until these criteria pass.

### Tasks

1. Add a private Supabase Storage bucket; path prefix by `user_id` / `project_id`. RLS/storage policies deny cross-user reads.
2. Allowlist MIME types and extensions: PDF, DOCX, TXT, CSV, XLSX, `.py`, `.js`, `.ts`. ZIP and GitHub import only after the single-file path works. Reject executables and oversized files (set an explicit limit, e.g. 20 MB, in config).
3. Extract text with a maintained library; OCR only as a fallback for image-only PDFs, behind a size/page cap.
4. Store document metadata: filename, mime, byte size, page count, checksum, extraction status, error.
5. Chunk with page/section offsets. Preserve “abstract-only” vs “full text” as an evidence availability field.
6. Retrieval: start with Postgres full-text search. Add `pgvector` only if measured recall is insufficient.
7. Answers about a paper must cite file id + page (or section) and must not present abstract-only evidence as full-text proof.
8. Processing failures set a failed status and a retryable job record. Long extracts run off the request path (a simple worker or deferred job — still no Redis unless the existing host cannot do it).
9. Enable the existing disabled attach/upload controls only after the above works. Update landing copy in the same change.

### Acceptance criteria

- User A cannot download User B’s file via guessed path or signed URL reuse after expiry.
- A text PDF yields extractable text and page-referenced chunks.
- An image-only PDF either OCRs within limits or fails with a clear status; it never returns invented text.
- A Q&A answer includes a page or section reference when the source is an uploaded PDF.
- Rejected files (wrong type, too large) never enter extraction.
- Existing Idea Analyst and retrieval tests still pass.

---

## Milestone 4: Research intelligence

**Goal:** Deepen literature and evidence quality on top of v15.1 retrieval. Preserve keep/drop rules.

### Tasks

1. Keep `doi_verify.py` topic gate and DOI format gate. Optionally add a resolver lookup; a resolvable DOI still does **not** prove a claim.
2. Review and merge evidence work from open PR #52 (metric/target/protocol binding) after a live hostel-water rematch.
3. Review and merge PPG novelty/dataset work from open PR #53 after a live wrist-PPG rematch.
4. Store per-claim provenance: source id, DOI, evidence availability (`abstract` | `full_text` | `none`), quote, method, dataset, metric, value, unit, protocol.
5. Record disagreements when two retrieved sources report conflicting metrics; do not average them away.
6. Label gaps as **candidate** unless a dedicated novelty check against retrieved papers says otherwise. Never present confirmed novelty from model prose alone.
7. Add a literature discovery view later; until then, keep Library locked and copy honest.
8. Faculty review: invite-only membership, faculty cannot be self-assigned, approve/reject requires a faculty member on the project. Additive RLS only.
9. Re-run the three benchmark ideas (hostel water, wrist PPG, tomato early blight) with human scoring for relevance, evidence accuracy, method extraction, metric-method association, dataset quality, novelty reasoning, question quality, feasibility, and citation reliability. Do not optimize solely for an LLM evaluator.

### Acceptance criteria

- v15.1 retrieval regression tests still pass; off-topic DOIs still drop.
- Live benchmark replies do not invent DOIs, datasets, or experimental numbers.
- Metric values stay bound to the stated method when the abstract states both.
- Candidate gaps are labeled as candidate.
- Two disagreeing abstracts remain visible as a disagreement, not a single fabricated consensus.
- Faculty review, if enabled, cannot be completed by the student owner alone.
- No weakening of retrieval filters to “always return three papers.”

---

## Milestone 5: Experiment and Paper Studio

**Goal:** Planning and writing tools, plus isolated execution. This milestone starts only after Milestones 1–4 foundations exist.

### Tasks

1. Methodology designer and experiment planner as structured artifacts (protocol, variables, metrics, datasets) stored per project. Suggestions only — no invented results.
2. Result analysis operates on **user-supplied** tables/files. The system must not fabricate measurements.
3. Paper Studio: outline, section draft, citation list drawn only from retrieved or user-attached sources.
4. Citation validation: format + resolver + “cited source is in the project evidence set.” Unsupported sentences are flagged.
5. Python execution, if added: **never** in the FastAPI process. Use resource-limited sandbox workers (CPU, memory, wall time, no network by default, no host filesystem). Treat all student code as untrusted.
6. GitHub repository analysis: read-only clone or archive ingest into the document pipeline; no write tokens in the browser.

### Acceptance criteria

- Planner output contains no numeric experimental results unless the user or an uploaded file supplied them.
- Paper Studio citations all resolve to a stored source id; unknown citations are rejected or marked unverified.
- A sandbox job that exceeds time/memory is killed; the API process stays up.
- Network egress from the sandbox is denied unless a later, explicit allowlist is approved.
- Existing auth, RLS, and retrieval tests still pass.

---

## Milestone 6: Private beta and public release

**Goal:** Invite a small set of students (and optionally faculty) onto the hardened Idea Analyst product, then widen only after evidence.

### Private beta tasks

1. Complete Milestone 1 and the audit checklist in `PRODUCTION_READINESS_AUDIT.md` §16.
2. Invite-only signup or a allowlist; keep public marketing accurate.
3. Confirm Supabase backups and a restore drill.
4. Watch error rate, p95 Idea Analyst latency, provider failure mix, and cold-start frequency for two weeks of beta use.
5. Collect qualitative feedback on the three benchmark-style projects; fix integrity bugs before adding workspace/PDF scope.
6. Keep a rollback: previous Render deploy + Vercel deployment.

### Public release tasks (after beta)

1. General workspace (Milestone 2) if beta users need multi-chat.
2. Document intelligence (Milestone 3) before any public PDF claim.
3. Faculty review only with invite + role lock.
4. Status page or at least a public `/health` story for the AI host.
5. Abuse controls: per-user rate limits on chat and compare.

### Acceptance criteria — private beta

- All items in the audit private-beta checklist are checked.
- Zero known cases of fixture text presented as live AI.
- Zero known cross-user data leaks in the beta cohort.
- Live replies on the three benchmark ideas pass human integrity review (no invented citations or metrics).
- CI is required on `main`.
- On-call for the solo developer is a documented wake/timeout/rollback procedure, not tribal knowledge.

### Acceptance criteria — public release

- Beta criteria still hold under open signup load.
- Marketing matches shipped features.
- Document, experiment, and faculty features are either shipped against their milestone criteria or clearly marked unavailable.
- Cost stays within free-tier AI + existing hosting unless a paid dependency is explicitly approved.

---

## Sequencing notes

- Milestone 1 is the professional private-beta gate for the **current** product.
- Milestones 2–5 are product expansion. Starting them before Milestone 1 recreates reliability and honesty bugs on a larger surface.
- Open quality PRs #52 and #53 belong with Milestone 4, but they may merge earlier if they do not change auth, schema, or provider IDs and if live rematch confirms the fix.
- Every future change includes regression tests. Retrieval changes must keep the v15.1 suite green.
