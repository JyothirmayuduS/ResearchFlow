-- Stage 4B: close leftover EXECUTE grants after Stage 4 isolation.
-- Hosted Supabase default privileges grant EXECUTE to anon/authenticated even
-- after REVOKE FROM PUBLIC. This migration keeps authenticated trigger/helper
-- access and removes anonymous RPC access. Signup keeps handle_new_user for
-- supabase_auth_admin.

create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = public
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

revoke all on function public.is_project_owner(uuid) from public, anon;
grant execute on function public.is_project_owner(uuid) to authenticated;

revoke all on function public.is_project_member(uuid) from public, anon;
grant execute on function public.is_project_member(uuid) to authenticated;

revoke all on function public.handle_new_project() from public, anon;
grant execute on function public.handle_new_project() to authenticated;

revoke all on function public.set_updated_at() from public, anon;
grant execute on function public.set_updated_at() to authenticated;

revoke all on function public.prevent_research_project_owner_change() from public, anon;
grant execute on function public.prevent_research_project_owner_change() to authenticated;

revoke all on function public.prevent_profile_privilege_change() from public, anon;
grant execute on function public.prevent_profile_privilege_change() to authenticated;

revoke all on function public.enforce_actor_is_auth_uid() from public, anon;
grant execute on function public.enforce_actor_is_auth_uid() to authenticated;

revoke all on function public.prevent_project_id_reassignment() from public, anon;
grant execute on function public.prevent_project_id_reassignment() to authenticated;

revoke all on function public.handle_new_user() from public, anon, authenticated;
do $$
begin
  if exists (select 1 from pg_roles where rolname = 'supabase_auth_admin') then
    grant execute on function public.handle_new_user() to supabase_auth_admin;
  end if;
end $$;

do $$
begin
  if to_regprocedure('public.rls_auto_enable()') is not null then
    execute 'revoke all on function public.rls_auto_enable() from public, anon, authenticated';
  end if;
end $$;
