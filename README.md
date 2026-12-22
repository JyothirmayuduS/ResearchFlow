# ResearchFlow

AI-powered **End-to-End Research Development & Evidence Verification Platform** — from research idea to evidence-backed publication.

Stage 1 ships auth + student dashboard + research project CRUD. It is **not** an AI paper generator; AI features arrive in later stages.

## Stack

- Next.js (App Router) + TypeScript + Tailwind CSS + Lucide
- Supabase (Auth + PostgreSQL + RLS)
- Vercel (recommended hosting)

## Supabase project

- **Project ref:** `guczobgfibksxgwjtwjn`
- **URL:** `https://guczobgfibksxgwjtwjn.supabase.co`

## Local setup

1. Copy env template and fill the anon key from the Supabase dashboard (Settings → API):

   ```bash
   cp .env.example .env.local
   ```

2. Required variables in `.env.local`:

   | Variable | Notes |
   | --- | --- |
   | `NEXT_PUBLIC_SUPABASE_URL` | `https://guczobgfibksxgwjtwjn.supabase.co` |
   | `NEXT_PUBLIC_SUPABASE_ANON_KEY` | Project anon (public) key |
   | `NEXT_PUBLIC_SITE_URL` | e.g. `http://localhost:3000` (password-reset / OAuth redirect base) |

3. Apply SQL migrations in the Supabase SQL Editor (or CLI), in order:

   - [`supabase/migrations/20260308000001_stage1_foundation.sql`](supabase/migrations/20260308000001_stage1_foundation.sql) — profiles, projects, members, audit_logs, RLS
   - [`supabase/migrations/20260308000002_stage2_idea_analyst.sql`](supabase/migrations/20260308000002_stage2_idea_analyst.sql) — Idea Analyst tables + `workflow_status`
   - [`supabase/migrations/20261222000003_stage4_rls_isolation.sql`](supabase/migrations/20261222000003_stage4_rls_isolation.sql) — ownership freeze and RLS isolation. See [`docs/APPLICATION_SECURITY.md`](docs/APPLICATION_SECURITY.md).
   - [`supabase/migrations/20261222000004_stage4_function_grants.sql`](supabase/migrations/20261222000004_stage4_function_grants.sql) — revoke anonymous EXECUTE on Stage 4 helpers and pin `set_updated_at` search_path.

4. Install and run:

   ```bash
   npm install
   npm run dev
   ```

Open [http://localhost:3000](http://localhost:3000).

## Social OAuth (Google, GitHub)

Login and signup show **Continue with Google / GitHub** buttons (plus email/password). The app calls `supabase.auth.signInWithOAuth`; `/auth/callback` exchanges the PKCE `code` for a session. Email/password auth is unchanged.

**Apple Sign In is deferred / not offered** — do not enable Apple in the Supabase dashboard.

Provider **Client ID / Secret are configured in the Supabase dashboard**, not as Next.js runtime env. Optional `GOOGLE_*` / `GITHUB_*` placeholders in `.env.example` are notes only — never commit secrets.

### 1. Supabase URL configuration

Dashboard → [Authentication → URL configuration](https://supabase.com/dashboard/project/guczobgfibksxgwjtwjn/auth/url-configuration):

| Setting | Value |
| --- | --- |
| Site URL | `https://researchflow-nine.vercel.app` (prod) or `http://localhost:3000` (local) |
| Redirect URLs | `https://researchflow-nine.vercel.app/auth/callback` |
| | `http://localhost:3000/auth/callback` |

Callback path used by the app: `/auth/callback` (PKCE code exchange).

### 2. Enable each provider

Dashboard → [Authentication → Providers](https://supabase.com/dashboard/project/guczobgfibksxgwjtwjn/auth/providers).

**Google**

1. [Google Cloud Console](https://console.cloud.google.com/) → APIs & Services → Credentials → Create **OAuth client ID** (Web application).
2. Authorized JavaScript origins: `https://guczobgfibksxgwjtwjn.supabase.co`, `http://localhost:3000`, `https://researchflow-nine.vercel.app`.
3. Authorized redirect URI (exact): `https://guczobgfibksxgwjtwjn.supabase.co/auth/v1/callback`
4. Copy **Client ID** + **Client secret** into Supabase → Providers → Google → Enable.

**GitHub**

1. GitHub → Settings → Developer settings → [OAuth Apps](https://github.com/settings/developers) → New OAuth App.
2. Homepage URL: `https://researchflow-nine.vercel.app`
3. Authorization callback URL (exact): `https://guczobgfibksxgwjtwjn.supabase.co/auth/v1/callback`
4. Copy **Client ID** + generate **Client secret** into Supabase → Providers → GitHub → Enable.

Until a provider’s Client ID/Secret are saved in Supabase, that button will redirect then fail at the provider/Supabase step. UI remains wired for Google and GitHub only.

### Values needed to go live

| Provider | Paste into Supabase Providers | From |
| --- | --- | --- |
| Google | Client ID, Client secret | Google Cloud OAuth Web client |
| GitHub | Client ID, Client secret | GitHub OAuth App |

A laptop session with Supabase dashboard access can enable providers once the OAuth apps exist. No database password is required for OAuth.

## Stage 2 — Idea Analyst

Transforms the project workspace into an intelligent research workspace with **one** Idea Analyst module (not a multi-agent swarm):

1. Capture idea → clarification questions  
2. Structured research brief (edit / approve / reject + versions)  
3. Research questions (edit / approve / reject)  

Literature search and later workflow steps remain locked.

FastAPI service: [`services/research-ai`](services/research-ai) exposes `/v1/idea/clarify|brief|questions` (+ `/health`). Set `RESEARCH_AI_URL` + `RESEARCH_AI_SERVICE_TOKEN` on Next.js to connect. Use `AI_MODE=fixture|live` on the FastAPI host; **live** uses a free-first cascade (Groq → Gemini → OpenRouter → optional paid) and fails loud if all providers fail. Free keys (`GROQ_API_KEY`, `GEMINI_API_KEY` / `GOOGLE_API_KEY`) live **only** on the FastAPI host — see [Groq](https://console.groq.com) and [Google AI Studio](https://aistudio.google.com/apikey). When `RESEARCH_AI_URL` is unset, Next may use an in-process fixture only in local/dev/test. Production and any configured live URL fail closed and never present fixture text as a live AI result. FastAPI `/v1/idea/*` requires `RESEARCH_AI_SERVICE_TOKEN`. See [`docs/research-ai-hosting.md`](docs/research-ai-hosting.md), `Dockerfile` / `render.yaml` / root `docker-compose.yml`.

## App routes

| Route | Purpose |
| --- | --- |
| `/signup` `/login` `/forgot-password` | Auth (email + Google / GitHub OAuth) |
| `/auth/callback` | PKCE / OAuth code exchange |
| `/home` | Student dashboard (Ask box creates a project and opens Idea Analyst) |
| `/projects` `/projects/new` `/projects/[id]` | Project list / create / workspace |
| `/projects/[id]/idea` | Idea capture + clarification |
| `/projects/[id]/brief` | Research brief review / approval |
| `/projects/[id]/questions` | Research questions review / approval |
| `/projects/[id]/history` | Brief / question / approval history |
| `/projects/[id]/edit` | Edit metadata |
| `/settings/profile` | Profile name + logout. Role is display-only and cannot be self-assigned. |

Faculty is a **profile role** only. Project access for faculty is via `project_members` membership — never “all faculty see all projects”. Profile role cannot be self-assigned. Ordinary project updates cannot change `user_id`.

## CI and operational checks

GitHub Actions runs frontend tests/build and the Python research-ai suite on pull requests to `main` and pushes to `main`. See [`docs/CI.md`](docs/CI.md). After a manual Vercel or Render deploy, follow [`docs/DEPLOYMENT_VERIFICATION.md`](docs/DEPLOYMENT_VERIFICATION.md). CI passing is not production readiness.

## Deploy (Vercel)

1. Import `JyothirmayuduS/ResearchFlow` in Vercel (Framework: Next.js).
2. Set the same env vars as `.env.example` in the Vercel project settings (`NEXT_PUBLIC_*` only for the app).
3. Confirm Auth redirect URLs include production + local `/auth/callback` (see Social OAuth above).

`NEXT_PUBLIC_*` values cannot be bound via Cursor `bind-app-secrets` (reserved). Configure them in Vercel / `.env.local` only.

## Completion checklist

### Stage 1
- [ ] New student can register
- [ ] Login / logout / session work
- [ ] Dashboard renders (monochrome shell)
- [ ] Create project → persists in Postgres
- [ ] Reopen + edit project
- [ ] Unauthorized project access denied (RLS)
- [ ] Deployed to a test environment (Vercel)
- [ ] Google / GitHub OAuth enabled in Supabase with console Client IDs (Apple deferred / not offered)

### Stage 2
- [ ] Stage 2 migration applied
- [ ] Idea → clarifications → brief draft
- [ ] Approve brief creates immutable version
- [ ] Questions require approved brief
- [ ] Approve questions; Literature UI still locked
- [ ] Optional `research-ai` reachable, or fixture fallback works

## License

Private / unpublished unless the owner states otherwise.
