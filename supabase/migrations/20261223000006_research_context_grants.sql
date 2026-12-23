-- Hosted default privileges grant ALL on new public tables.
-- TRUNCATE is not restricted by RLS, so authenticated must not keep it.
-- Apply after 20261223000005_research_context.sql.

revoke all on table public.research_contexts from authenticated;
revoke all on table public.research_context_versions from authenticated;
grant select, insert, update on table public.research_contexts to authenticated;
grant select, insert on table public.research_context_versions to authenticated;
revoke all on table public.research_contexts from public, anon;
revoke all on table public.research_context_versions from public, anon;
