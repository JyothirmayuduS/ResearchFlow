# Stage 5.3 — Universal Research Intelligence Architecture

Branch: `stage-5.3/universal-research-intelligence` (based on `origin/main` at `2fc5acd`)

## 1. Confirmed Root-Cause Analysis

Reproducing the exact failing user prompt against `origin/main` (`2fc5acd`):

> `"hi give me best paper ideas for my btech final year so that i can improve the existing ones with better accurcy and all"`

Traced output from the legacy pipeline:
- `requested_sections = ["literature"]` (triggered solely by substring `"paper"` in `"paper ideas"`)
- `exploratory = False` (`_EXPLORATION` regex missed `"give me best paper ideas"`, and `"literature" in sections` blocked exploratory mode)
- `domain = "best final year improve"`
- `search_terms = ["best", "final", "year", "improve", "ones", "better", "accurcy", "all"]`
- `plan_search_queries(...)` fired 6 external academic search queries using those filler/typo words
- `doi_verify.paper_passes_topic_gate(...)` kept any valid-DOI paper matching ≥2 filler words (`improve`, `better`, `best`, `final`, `year`, `all`, `ones`) — allowing unrelated papers (medical simulation, wildlife, dental students, school students, stock markets) through as `"verified"`
- `provider.coaching_for_asks(...)` + `RESEARCH_QUALITY_RULES` + `ADAPTIVE_COACHING` mandated a rigid literature-table/paper-report format with no domain specified, prompting the LLM to invent a domain (medical simulation), fabricate gaps from missing abstract metrics, promise unsupported accuracy targets, and propose recruiting 200 medical students
- `render.build_fact_block(...)` reinforced any irrelevant DOI that slipped past the filler topic gate
- `_llm_json_debate_critique(...)` unconditionally invoked multi-draft/judge/critique/revise across configured providers regardless of complexity, with no cross-request circuit breaker for dead/404/402 models and no post-revise independent response verifier

## 2. Stage 5.3 Architecture

```mermaid
flowchart LR
    U[User Request + History] --> P[semantic_planner.py<br/>Universal Understanding & Execution Plan]
    P -->|"run_literature_retrieval=false"| A[adaptive_prompts.py<br/>Plan-Driven Prompt Synthesis]
    P -->|"run_literature_retrieval=true"| R[retrieval_intelligence.py<br/>Multi-Source Search + Semantic Reranking]
    R --> A
    A --> G[provider_router.py<br/>Capability-Aware Free-Provider Router + Circuit Breakers]
    G --> V[response_verifier.py<br/>Deterministic + Independent Model Verifier]
    V -->|"major/critical (max 1 pass)"| REP[Targeted Repair / Deterministic Sanitization]
    REP --> O[Verified Adaptive Response + Safe _meta]
    V -->|"passed/minor"| O
```

### New Modules (`services/research-ai/app/`)
1. **`semantic_planner.py`** — Universal semantic understanding and dynamic execution planner. Produces structured internal `RequestUnderstanding` and `ExecutionPlan` (never exposed as private reasoning traces). Separates greetings, academic framing, constraints, and output preferences from scientific concepts. Uses the minimum sufficient plan. Combines fast LLM planning (in live mode) with deterministic safety guardrails and a domain-free fallback planner (in fixture mode or on planner failure).
2. **`retrieval_intelligence.py`** — Domain-free query generation, multi-signal document relevance evaluation (title anchor, bigram cohesion, substantive concept overlap, excluded/negated concept check, adversarial single-token rejection), optional LLM semantic reranking against the complete research objective, and structured `EvidencePackage` formatting. Never treats a valid DOI as sufficient proof of relevance; never pads empty pools; marks missing abstract metrics as `verify_full_text` (never as a research gap).
3. **`provider_router.py`** — Thread-safe capability-aware free-provider router with per-`(provider, model)` circuit breakers, provider-level auth/quota cooldowns, rolling latency EMA, half-open recovery, and tier-based routing (`fast`, `balanced`, `strong`). Preserves `PROVIDER_SPECS`, `PROVIDER_MODEL_FALLBACKS`, and `GROQ_UNAVAILABLE_MODELS` for backward compatibility.
4. **`adaptive_prompts.py`** — Dynamic prompt synthesis driven by `ExecutionPlan.response_mode` (`conversational`, `exploratory_ideas`, `collaborative_clarification`, `focused_answer`, `evidence_grounded`). Removes hardcoded domain templates and mandatory report outlines. Enforces epistemic distinction among established findings, published metrics, extracted abstract evidence, hypotheses, targets, assumptions, and unknowns.
5. **`response_verifier.py`** — Independent post-generation verification combining fast deterministic checks (DOI allowlist, unspecified-domain hijack, fabricated cohort recruitment, unsupported accuracy promises, missing-abstract gap inference, forced unrequested sections, empty/padded literature tables, internal meta/secret leaks, stub checks) with optional independent model-based verification (preferring a different provider than the generator), bounded to at most 1 targeted repair pass plus deterministic sanitization fallback.

### Integrated Touchpoints
- **`app/provider.py`**: Wires `provider_router` into `_call_provider` (skipping open-circuit models and recording latency/failures). Adds `_run_universal_chat`, `_call_routed_json`, `_retrieve_evidence_for_plan`, and `_adaptive_fixture_reply`. Guards `run_chat` behind `UNIVERSAL_INTELLIGENCE_MODE`. Updates `PROMPT_VERSION` to `idea-analyst-v16.0-universal-intelligence`. Prevents `_literature_block_for_user` from re-searching when universal evidence is already embedded.
- **`app/academic_hooks.py`**: Adds `search_literature_candidates(...)` reusing existing multi-source free retrieval resilience, dedupe, and abstract backfill without domain-pack bias. Also hardens legacy `search_literature(...)` against meta-only filler queries.
- **`app/model_roles.py`**: Replaces stale retired panel defaults (`google/gemma-2-9b-it:free`, `gemini-4-hydrogen`) with active configured free defaults.
- **`app/main.py`**: Exposes non-sensitive `universal_intelligence_mode` and `provider_router` health snapshot on `GET /health`.
- **No frontend redesign, no DB migrations, no RLS/auth changes, no paid AI dependencies, Stage 6 not started.**

## 3. Feature Flag & Instant Rollback

Controlled by environment variable `UNIVERSAL_INTELLIGENCE_MODE`:

| Value | Behavior |
|---|---|
| `on` (default) | Full Stage 5.3 pipeline (semantic planner, universal retrieval, routed generation, independent verifier). |
| `shadow` | Computes and logs safe non-sensitive planner telemetry, executes legacy chat path. |
| `off` | Instant rollback to pre-Stage-5.3 legacy chat path (`_run_legacy_chat`). |

Rollback requires **only** setting `UNIVERSAL_INTELLIGENCE_MODE=off` on the `research-ai` service (zero DB rollback, zero frontend rollback).

## 4. Measured Offline Evaluation Results

### Test Suites
- Python `services/research-ai`: **122 / 122 passed** (`1.594s`, `AI_MODE=fixture`):
  - All 95 existing regression tests (3 legacy-internal mock tests explicitly pin `UNIVERSAL_INTELLIGENCE_MODE=off` to keep testing the rollback path).
  - 27 new tests in `tests/test_stage53_universal_intelligence.py` covering the exact reported prompt (fixture + simulated rogue live generator), unseen disciplines, multilingual requests, typos/slang, multi-intent, code/writing-only turns, topic shifts, adversarial keyword overlap, DOI non-sufficiency, missing-abstract honesty, circuit breakers, latency EMA routing, independent verifier catching/repairing/sanitizing bad replies, and feature-flag modes.
- Frontend unit tests: **34 / 34 passed** (`305ms`).
- TypeScript check: `src/components/juice-workspace/juice-idea-chat-workspace.tsx` reported 2 pre-existing `TS2307` missing local module declarations (`react-markdown`, `remark-gfm`) because local `node_modules/` predates `origin/main`; no files in `src/` were modified.

### Held-Out Before-vs-After Benchmark (`scripts/eval_stage53_benchmark.py`)
13 held-out cases across unseen disciplines (paleoclimate, ultrasonic NDT, TiO2 photocatalysis), adversarial keyword overlap (`river salmon stock` vs `stock market`), multilingual (French), code, writing, ethics, multi-intent, topic shift, greetings, and unspecified exploratory prompts tested against a 5-paper adversarial valid-DOI pool:

| Metric | Legacy (`2fc5acd`) | Stage 5.3 |
|---|---:|---:|
| Unwanted external retrieval triggers | 7 | **0** |
| Adversarial unrelated DOI false-keeps | 4 | **0** |
| Unspecified-domain hallucination risk | 3 | **0** |
| Expectation match (domain/retrieval/mode) | n/a | **13 / 13** |
| Planning + gating CPU latency (13 cases) | 38.27 ms | **18.85 ms** |

## 5. Limitations, Trade-offs, and Remaining Verification

- **Live end-to-end provider verification NOT yet executed**: This environment has no live LLM API keys (`GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `HF_TOKEN`) and no Render deployment access. Do not claim production success until deployed and smoke-tested with real free-tier providers.
- **Extra live LLM calls on complex turns**: In live mode, semantic planning (`fast` tier, ≤18s cap) and independent verification (`fast` tier, ≤18s cap, different provider) add bounded overhead on complex/exploratory turns, while skipping retrieval and multi-draft debate on simple/conversational/exploratory turns **reduces** overall latency and free-tier quota usage compared to the legacy always-debate pipeline.
- **In-memory circuit breaker state**: Router health is process-local (resets on container restart/scale-out). This is intentional to avoid DB migrations or Redis dependencies in Stage 5.3.
- **Deterministic fallback vs live LLM planner**: Multilingual and deeply nuanced unseen prompts rely on the live LLM planner for full semantic fidelity; the deterministic fallback handles common patterns, typos, and safety guardrails offline.
- **Stage 6 has not been started.**
