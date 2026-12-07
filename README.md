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
   | `NEXT_PUBLIC_SITE_URL` | e.g. `http://localhost:3000` (password-reset redirect) |

3. Apply the Stage 1 SQL migration in the Supabase SQL Editor (or CLI):

   - File: [`supabase/migrations/20260308000001_stage1_foundation.sql`](supabase/migrations/20260308000001_stage1_foundation.sql)
   - Creates: `profiles`, `research_projects`, `project_members`, `audit_logs`, auth→profile trigger, RLS

4. Install and run:

   ```bash
   npm install
   npm run dev
   ```

Open [http://localhost:3000](http://localhost:3000).

## Stage 1 routes

| Route | Purpose |
| --- | --- |
| `/signup` `/login` `/forgot-password` | Auth |
| `/home` | Student dashboard (Ask box saves a draft project — no AI) |
| `/projects` `/projects/new` `/projects/[id]` | Project list / create / workspace |
| `/projects/[id]/edit` | Edit metadata |
| `/settings/profile` | Profile + role (`student` \| `faculty`) + logout |

Faculty is a **profile role** only in Stage 1. Project access for faculty is via `project_members` membership — never “all faculty see all projects”.

## Deploy (Vercel)

1. Import `JyothirmayuduS/ResearchFlow` in Vercel (Framework: Next.js).
2. Set the same env vars as `.env.example` in the Vercel project settings.
3. Set Auth redirect URLs in Supabase to your Vercel domain (`/auth/callback`).

`NEXT_PUBLIC_*` values cannot be bound via Cursor `bind-app-secrets` (reserved). Configure them in Vercel / `.env.local` only.

## Completion checklist (Stage 1)

- [ ] New student can register
- [ ] Login / logout / session work
- [ ] Dashboard renders (monochrome shell)
- [ ] Create project → persists in Postgres
- [ ] Reopen + edit project
- [ ] Unauthorized project access denied (RLS)
- [ ] Deployed to a test environment (Vercel)

## License

Private / unpublished unless the owner states otherwise.
