-- Stage 1 Foundation schema for ResearchFlow
-- Project ref: guczobgfibksxgwjtwjn
-- Apply via Supabase SQL Editor or `supabase db push` once CLI is linked.

-- ---------------------------------------------------------------------------
-- profiles
-- ---------------------------------------------------------------------------
create table if not exists public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  full_name text,
  email text,
  role text not null default 'student' check (role in ('student', 'faculty')),
  created_at timestamptz not null default now()
);

comment on table public.profiles is 'User profile; id matches auth.users.id';
comment on column public.profiles.role is 'student | faculty — faculty dashboard deferred; access via project_members only';

-- ---------------------------------------------------------------------------
-- research_projects
-- ---------------------------------------------------------------------------
create table if not exists public.research_projects (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users (id) on delete cascade,
  title text not null,
  description text,
  domain text,
  project_type text,
  status text not null default 'draft' check (status in ('draft', 'active', 'archived')),
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists research_projects_user_id_idx on public.research_projects (user_id);
create index if not exists research_projects_updated_at_idx on public.research_projects (updated_at desc);

-- ---------------------------------------------------------------------------
-- project_members
-- ---------------------------------------------------------------------------
create table if not exists public.project_members (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  user_id uuid not null references auth.users (id) on delete cascade,
  member_role text not null check (member_role in ('owner', 'faculty', 'collaborator')),
  created_at timestamptz not null default now(),
  unique (project_id, user_id)
);

create index if not exists project_members_user_id_idx on public.project_members (user_id);
create index if not exists project_members_project_id_idx on public.project_members (project_id);

-- ---------------------------------------------------------------------------
-- audit_logs
-- ---------------------------------------------------------------------------
create table if not exists public.audit_logs (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references auth.users (id) on delete set null,
  project_id uuid references public.research_projects (id) on delete set null,
  action text not null,
  created_at timestamptz not null default now()
);

create index if not exists audit_logs_project_id_idx on public.audit_logs (project_id);
create index if not exists audit_logs_user_id_idx on public.audit_logs (user_id);
create index if not exists audit_logs_created_at_idx on public.audit_logs (created_at desc);

-- ---------------------------------------------------------------------------
-- Helpers
-- ---------------------------------------------------------------------------
create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists research_projects_set_updated_at on public.research_projects;
create trigger research_projects_set_updated_at
  before update on public.research_projects
  for each row
  execute function public.set_updated_at();

-- Membership helper (security definer to avoid RLS recursion)
create or replace function public.is_project_member(p_project_id uuid)
returns boolean
language sql
stable
security definer
set search_path = public
as $$
  select exists (
    select 1
    from public.project_members pm
    where pm.project_id = p_project_id
      and pm.user_id = auth.uid()
  );
$$;

revoke all on function public.is_project_member(uuid) from public;
grant execute on function public.is_project_member(uuid) to authenticated;

-- Auto-create profile on signup (default role = student)
create or replace function public.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.profiles (id, full_name, email, role)
  values (
    new.id,
    coalesce(new.raw_user_meta_data ->> 'full_name', ''),
    new.email,
    'student'
  )
  on conflict (id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_auth_user_created on auth.users;
create trigger on_auth_user_created
  after insert on auth.users
  for each row
  execute function public.handle_new_user();

-- When a project is created, insert owner membership
create or replace function public.handle_new_project()
returns trigger
language plpgsql
security definer
set search_path = public
as $$
begin
  insert into public.project_members (project_id, user_id, member_role)
  values (new.id, new.user_id, 'owner')
  on conflict (project_id, user_id) do nothing;
  return new;
end;
$$;

drop trigger if exists on_research_project_created on public.research_projects;
create trigger on_research_project_created
  after insert on public.research_projects
  for each row
  execute function public.handle_new_project();

-- ---------------------------------------------------------------------------
-- RLS
-- ---------------------------------------------------------------------------
alter table public.profiles enable row level security;
alter table public.research_projects enable row level security;
alter table public.project_members enable row level security;
alter table public.audit_logs enable row level security;

-- profiles: users read/update only their own row
drop policy if exists "profiles_select_own" on public.profiles;
create policy "profiles_select_own"
  on public.profiles for select
  to authenticated
  using (id = auth.uid());

drop policy if exists "profiles_update_own" on public.profiles;
create policy "profiles_update_own"
  on public.profiles for update
  to authenticated
  using (id = auth.uid())
  with check (id = auth.uid());

-- research_projects: owner or explicit member (faculty only via membership)
drop policy if exists "projects_select_member" on public.research_projects;
create policy "projects_select_member"
  on public.research_projects for select
  to authenticated
  using (
    user_id = auth.uid()
    or public.is_project_member(id)
  );

drop policy if exists "projects_insert_own" on public.research_projects;
create policy "projects_insert_own"
  on public.research_projects for insert
  to authenticated
  with check (user_id = auth.uid());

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

drop policy if exists "projects_delete_owner" on public.research_projects;
create policy "projects_delete_owner"
  on public.research_projects for delete
  to authenticated
  using (user_id = auth.uid());

-- project_members: visible if member of that project; owners manage members
drop policy if exists "members_select_own_projects" on public.project_members;
create policy "members_select_own_projects"
  on public.project_members for select
  to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "members_insert_owner" on public.project_members;
create policy "members_insert_owner"
  on public.project_members for insert
  to authenticated
  with check (
    exists (
      select 1
      from public.project_members pm
      where pm.project_id = project_members.project_id
        and pm.user_id = auth.uid()
        and pm.member_role = 'owner'
    )
    or (
      -- allow trigger path / first owner insert for own project
      user_id = auth.uid()
      and member_role = 'owner'
      and exists (
        select 1
        from public.research_projects rp
        where rp.id = project_members.project_id
          and rp.user_id = auth.uid()
      )
    )
  );

drop policy if exists "members_delete_owner" on public.project_members;
create policy "members_delete_owner"
  on public.project_members for delete
  to authenticated
  using (
    exists (
      select 1
      from public.project_members pm
      where pm.project_id = project_members.project_id
        and pm.user_id = auth.uid()
        and pm.member_role = 'owner'
    )
  );

-- audit_logs: insert own actions; read for accessible projects
drop policy if exists "audit_insert_own" on public.audit_logs;
create policy "audit_insert_own"
  on public.audit_logs for insert
  to authenticated
  with check (user_id = auth.uid());

drop policy if exists "audit_select_accessible" on public.audit_logs;
create policy "audit_select_accessible"
  on public.audit_logs for select
  to authenticated
  using (
    user_id = auth.uid()
    or (
      project_id is not null
      and public.is_project_member(project_id)
    )
  );
