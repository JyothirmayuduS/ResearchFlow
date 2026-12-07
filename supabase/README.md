# Supabase (Stage 1)

**Project ref:** `guczobgfibksxgwjtwjn`  
**URL:** `https://guczobgfibksxgwjtwjn.supabase.co`

## Apply migrations

1. Open [Supabase SQL Editor](https://supabase.com/dashboard/project/guczobgfibksxgwjtwjn/sql/new).
2. Paste and run the contents of `migrations/20260308000001_stage1_foundation.sql`.
3. Confirm tables exist under Table Editor: `profiles`, `research_projects`, `project_members`, `audit_logs`.

Or with the Supabase CLI (after `supabase link --project-ref guczobgfibksxgwjtwjn`):

```bash
supabase db push
```

## Auth settings

In Authentication → URL configuration, allow:

- `http://localhost:3000/auth/callback`
- Your Vercel production `/auth/callback` URL

## Env vars (app)

See repo root `.env.example`. Never commit `.env.local`.
