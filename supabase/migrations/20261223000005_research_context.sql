-- Project research context: one current row per project, plus version history.
-- Apply after 20261222000004_stage4_function_grants.sql.
-- Non-destructive: does not modify approved briefs, question sets, or existing rows.

create table if not exists public.research_contexts (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null unique references public.research_projects (id) on delete cascade,
  current_version integer not null default 1 check (current_version >= 1),
  body jsonb not null default '{}'::jsonb,
  updated_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists research_contexts_project_id_idx
  on public.research_contexts (project_id);

drop trigger if exists research_contexts_set_updated_at on public.research_contexts;
create trigger research_contexts_set_updated_at
  before update on public.research_contexts
  for each row
  execute function public.set_updated_at();

drop trigger if exists research_contexts_prevent_project_reassignment on public.research_contexts;
create trigger research_contexts_prevent_project_reassignment
  before update on public.research_contexts
  for each row
  execute function public.prevent_project_id_reassignment();

create table if not exists public.research_context_versions (
  id uuid primary key default gen_random_uuid(),
  context_id uuid not null references public.research_contexts (id) on delete cascade,
  project_id uuid not null references public.research_projects (id) on delete cascade,
  version integer not null check (version >= 1),
  body jsonb not null default '{}'::jsonb,
  change_note text,
  created_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  unique (context_id, version)
);

create index if not exists research_context_versions_context_id_idx
  on public.research_context_versions (context_id, version desc);

create index if not exists research_context_versions_project_id_idx
  on public.research_context_versions (project_id, created_at desc);

drop trigger if exists research_context_versions_prevent_project_reassignment
  on public.research_context_versions;
create trigger research_context_versions_prevent_project_reassignment
  before update on public.research_context_versions
  for each row
  execute function public.prevent_project_id_reassignment();

alter table public.research_contexts enable row level security;
alter table public.research_context_versions enable row level security;

drop policy if exists "research_contexts_select_member" on public.research_contexts;
create policy "research_contexts_select_member"
  on public.research_contexts for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "research_contexts_insert_member" on public.research_contexts;
create policy "research_contexts_insert_member"
  on public.research_contexts for insert to authenticated
  with check (
    public.is_project_member(project_id)
    and updated_by = auth.uid()
  );

drop policy if exists "research_contexts_update_member" on public.research_contexts;
create policy "research_contexts_update_member"
  on public.research_contexts for update to authenticated
  using (public.is_project_member(project_id))
  with check (
    public.is_project_member(project_id)
    and updated_by = auth.uid()
  );

drop policy if exists "research_context_versions_select_member" on public.research_context_versions;
create policy "research_context_versions_select_member"
  on public.research_context_versions for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "research_context_versions_insert_member" on public.research_context_versions;
create policy "research_context_versions_insert_member"
  on public.research_context_versions for insert to authenticated
  with check (
    public.is_project_member(project_id)
    and created_by = auth.uid()
    and exists (
      select 1
      from public.research_contexts c
      where c.id = context_id
        and c.project_id = research_context_versions.project_id
    )
  );

revoke all on table public.research_contexts from public, anon;
revoke all on table public.research_context_versions from public, anon;
grant select, insert, update on table public.research_contexts to authenticated;
grant select, insert on table public.research_context_versions to authenticated;

create or replace function public.save_research_context(
  p_project_id uuid,
  p_expected_version integer,
  p_body jsonb,
  p_change_note text default null
)
returns public.research_contexts
language plpgsql
security invoker
set search_path = public
as $$
declare
  current_row public.research_contexts;
  next_version integer;
begin
  if auth.uid() is null then
    raise exception 'not authenticated' using errcode = '42501';
  end if;
  if not public.is_project_member(p_project_id) then
    raise exception 'not a project member' using errcode = '42501';
  end if;

  select * into current_row
  from public.research_contexts
  where project_id = p_project_id
  for update;

  if not found then
    if coalesce(p_expected_version, 0) <> 0 then
      raise exception 'research context version conflict' using errcode = '40001';
    end if;
    insert into public.research_contexts (
      project_id, current_version, body, updated_by
    ) values (
      p_project_id, 1, coalesce(p_body, '{}'::jsonb), auth.uid()
    )
    returning * into current_row;

    insert into public.research_context_versions (
      context_id, project_id, version, body, change_note, created_by
    ) values (
      current_row.id, p_project_id, 1, current_row.body, p_change_note, auth.uid()
    );
    return current_row;
  end if;

  if current_row.current_version <> p_expected_version then
    raise exception 'research context version conflict' using errcode = '40001';
  end if;

  next_version := current_row.current_version + 1;
  update public.research_contexts
  set
    body = coalesce(p_body, '{}'::jsonb),
    current_version = next_version,
    updated_by = auth.uid()
  where id = current_row.id
  returning * into current_row;

  insert into public.research_context_versions (
    context_id, project_id, version, body, change_note, created_by
  ) values (
    current_row.id, p_project_id, next_version, current_row.body, p_change_note, auth.uid()
  );

  return current_row;
end;
$$;

revoke all on function public.save_research_context(uuid, integer, jsonb, text) from public, anon;
grant execute on function public.save_research_context(uuid, integer, jsonb, text) to authenticated;
