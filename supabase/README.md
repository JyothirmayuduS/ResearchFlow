# Supabase (Stage 1)

**Project ref:** `guczobgfibksxgwjtwjn`  
**URL:** `https://guczobgfibksxgwjtwjn.supabase.co`

## Apply migrations

1. Open [Supabase SQL Editor](https://supabase.com/dashboard/project/guczobgfibksxgwjtwjn/sql/new).
2. Paste and run migrations in order:
   - `migrations/20260308000001_stage1_foundation.sql`
   - `migrations/20260308000002_stage2_idea_analyst.sql`
   - `migrations/20261222000003_stage4_rls_isolation.sql`
   - `migrations/20261222000004_stage4_function_grants.sql`
3. Confirm tables exist under Table Editor: Stage 1 tables plus `project_inputs`, `idea_runs`, `clarification_items`, `research_briefs`, `research_brief_versions`, `research_question_sets`, `research_question_set_versions`, `research_questions`, `ai_runs`, `approvals`.

Or with the Supabase CLI (after `supabase link --project-ref guczobgfibksxgwjtwjn`):

```bash
supabase db push
```

## Auth settings

In Authentication → URL configuration, allow:

- `http://localhost:3000/auth/callback`
- `https://researchflow-nine.vercel.app/auth/callback`

### Social providers (Google, GitHub)

1. Create OAuth apps in Google Cloud / GitHub.
2. Provider callback URL for both: `https://guczobgfibksxgwjtwjn.supabase.co/auth/v1/callback`
3. Paste Client ID + Secret into Authentication → Providers and enable each.
4. App redirect after OAuth: `/auth/callback` (PKCE) on localhost and Vercel.

Apple Sign In is deferred / not offered — do not enable Apple in Supabase.

Full step-by-step: repo root [`README.md`](../README.md#social-oauth-google-github).

## Env vars (app)

See repo root `.env.example`. OAuth client secrets live in the Supabase dashboard, not Next.js. Never commit `.env.local`.
