-- Stage 4: project ownership freeze, membership isolation, audit/profile locks.
-- Apply after 20260308000001_stage1_foundation.sql and 20260308000002_stage2_idea_analyst.sql.
-- Non-destructive: no table drops, RLS stays enabled, existing rows preserved.

-- ---------------------------------------------------------------------------
-- Helpers
-- ---------------------------------------------------------------------------
create or replace function public.is_project_owner(p_project_id uuid)
returns boolean
language sql
stable
security definer
set search_path = public
as $$
  select exists (
    select 1
    from public.research_projects rp
    where rp.id = p_project_id
      and rp.user_id = auth.uid()
  );
$$;

revoke all on function public.is_project_owner(uuid) from public;
grant execute on function public.is_project_owner(uuid) to authenticated;

revoke all on function public.is_project_member(uuid) from public;
grant execute on function public.is_project_member(uuid) to authenticated;

-- Keep handle_new_user executable by the auth trigger role. Revoking PUBLIC
-- here can break signup on hosted Supabase if supabase_auth_admin is not granted.
revoke all on function public.handle_new_project() from public;
-- INSERT on research_projects fires this trigger as the authenticated caller.
grant execute on function public.handle_new_project() to authenticated;
grant execute on function public.set_updated_at() to authenticated;

-- Ordinary updates cannot transfer ownership.
create or replace function public.prevent_research_project_owner_change()
returns trigger
language plpgsql
set search_path = public
as $$
begin
  if new.user_id is distinct from old.user_id then
    raise exception 'project ownership cannot be changed through ordinary updates'
      using errcode = '42501';
  end if;
  if new.id is distinct from old.id then
    raise exception 'project id cannot be changed'
      using errcode = '42501';
  end if;
  return new;
end;
$$;

drop trigger if exists research_projects_prevent_owner_change on public.research_projects;
create trigger research_projects_prevent_owner_change
  before update on public.research_projects
  for each row
  execute function public.prevent_research_project_owner_change();

-- Profile role/email/id are not client-writable privileges.
create or replace function public.prevent_profile_privilege_change()
returns trigger
language plpgsql
set search_path = public
as $$
begin
  if new.id is distinct from old.id then
    raise exception 'profile id cannot be changed'
      using errcode = '42501';
  end if;
  if new.role is distinct from old.role then
    raise exception 'profile role cannot be changed through ordinary updates'
      using errcode = '42501';
  end if;
  if new.email is distinct from old.email then
    raise exception 'profile email cannot be changed through ordinary updates'
      using errcode = '42501';
  end if;
  return new;
end;
$$;

drop trigger if exists profiles_prevent_privilege_change on public.profiles;
create trigger profiles_prevent_privilege_change
  before update on public.profiles
  for each row
  execute function public.prevent_profile_privilege_change();

-- Pin Idea Analyst actor columns to the signed-in user.
create or replace function public.enforce_actor_is_auth_uid()
returns trigger
language plpgsql
set search_path = public
as $$
begin
  if tg_table_name = 'project_inputs' then
    if tg_op = 'INSERT' then
      if new.created_by is null then
        new.created_by := auth.uid();
      elsif new.created_by is distinct from auth.uid() then
        raise exception 'created_by must match the signed-in user'
          using errcode = '42501';
      end if;
    elsif new.created_by is distinct from old.created_by
       or new.project_id is distinct from old.project_id then
      raise exception 'project input ownership columns cannot be changed'
        using errcode = '42501';
    end if;
  elsif tg_table_name = 'idea_runs' then
    if tg_op = 'INSERT' then
      if new.created_by is null then
        new.created_by := auth.uid();
      elsif new.created_by is distinct from auth.uid() then
        raise exception 'created_by must match the signed-in user'
          using errcode = '42501';
      end if;
    elsif new.project_id is distinct from old.project_id
       or new.created_by is distinct from old.created_by then
      raise exception 'idea run ownership columns cannot be changed'
        using errcode = '42501';
    end if;
  elsif tg_table_name = 'approvals' then
    if new.decided_by is null then
      new.decided_by := auth.uid();
    elsif new.decided_by is distinct from auth.uid() then
      raise exception 'decided_by must match the signed-in user'
        using errcode = '42501';
    end if;
  end if;
  return new;
end;
$$;

drop trigger if exists project_inputs_enforce_actor on public.project_inputs;
create trigger project_inputs_enforce_actor
  before insert or update on public.project_inputs
  for each row
  execute function public.enforce_actor_is_auth_uid();

drop trigger if exists idea_runs_enforce_actor on public.idea_runs;
create trigger idea_runs_enforce_actor
  before insert or update on public.idea_runs
  for each row
  execute function public.enforce_actor_is_auth_uid();

drop trigger if exists approvals_enforce_actor on public.approvals;
create trigger approvals_enforce_actor
  before insert on public.approvals
  for each row
  execute function public.enforce_actor_is_auth_uid();

-- Idea Analyst rows cannot be moved onto another project_id.
create or replace function public.prevent_project_id_reassignment()
returns trigger
language plpgsql
set search_path = public
as $$
begin
  if new.project_id is distinct from old.project_id then
    raise exception 'project_id cannot be changed'
      using errcode = '42501';
  end if;
  return new;
end;
$$;

drop trigger if exists ai_runs_prevent_project_reassignment on public.ai_runs;
create trigger ai_runs_prevent_project_reassignment
  before update on public.ai_runs
  for each row
  execute function public.prevent_project_id_reassignment();

drop trigger if exists clarification_items_prevent_project_reassignment on public.clarification_items;
create trigger clarification_items_prevent_project_reassignment
  before update on public.clarification_items
  for each row
  execute function public.prevent_project_id_reassignment();

drop trigger if exists research_briefs_prevent_project_reassignment on public.research_briefs;
create trigger research_briefs_prevent_project_reassignment
  before update on public.research_briefs
  for each row
  execute function public.prevent_project_id_reassignment();

drop trigger if exists research_question_sets_prevent_project_reassignment on public.research_question_sets;
create trigger research_question_sets_prevent_project_reassignment
  before update on public.research_question_sets
  for each row
  execute function public.prevent_project_id_reassignment();

drop trigger if exists research_questions_prevent_project_reassignment on public.research_questions;
create trigger research_questions_prevent_project_reassignment
  before update on public.research_questions
  for each row
  execute function public.prevent_project_id_reassignment();

drop trigger if exists approvals_prevent_project_reassignment on public.approvals;
create trigger approvals_prevent_project_reassignment
  before update on public.approvals
  for each row
  execute function public.prevent_project_id_reassignment();

revoke all on function public.prevent_research_project_owner_change() from public;
revoke all on function public.prevent_profile_privilege_change() from public;
revoke all on function public.enforce_actor_is_auth_uid() from public;
revoke all on function public.prevent_project_id_reassignment() from public;
grant execute on function public.prevent_research_project_owner_change() to authenticated;
grant execute on function public.prevent_profile_privilege_change() to authenticated;
grant execute on function public.enforce_actor_is_auth_uid() to authenticated;
grant execute on function public.prevent_project_id_reassignment() to authenticated;

-- ---------------------------------------------------------------------------
-- Policy replacements
-- ---------------------------------------------------------------------------
drop policy if exists "projects_update_member" on public.research_projects;
create policy "projects_update_member"
  on public.research_projects for update
  to authenticated
  using (
    user_id = auth.uid()
    or public.is_project_member(id)
  )
  with check (
    user_id = auth.uid()
    or public.is_project_member(id)
  );

drop policy if exists "members_insert_owner" on public.project_members;
create policy "members_insert_owner"
  on public.project_members for insert
  to authenticated
  with check (
    public.is_project_owner(project_id)
    and member_role in ('faculty', 'collaborator')
    and user_id <> auth.uid()
  );

drop policy if exists "members_delete_owner" on public.project_members;
create policy "members_delete_owner"
  on public.project_members for delete
  to authenticated
  using (
    public.is_project_owner(project_id)
    and member_role <> 'owner'
  );

drop policy if exists "audit_insert_own" on public.audit_logs;
create policy "audit_insert_own"
  on public.audit_logs for insert
  to authenticated
  with check (
    user_id = auth.uid()
    and (
      project_id is null
      or public.is_project_member(project_id)
    )
  );

drop policy if exists "idea_runs_insert_member" on public.idea_runs;
create policy "idea_runs_insert_member"
  on public.idea_runs for insert
  to authenticated
  with check (
    public.is_project_member(project_id)
    and (created_by is null or created_by = auth.uid())
  );

drop policy if exists "project_inputs_update_member" on public.project_inputs;
create policy "project_inputs_update_member"
  on public.project_inputs for update
  to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

comment on function public.is_project_owner(uuid) is
  'True when auth.uid() owns the project. SECURITY DEFINER to avoid RLS recursion.';
comment on function public.prevent_research_project_owner_change() is
  'Blocks ordinary updates from changing research_projects.user_id.';
