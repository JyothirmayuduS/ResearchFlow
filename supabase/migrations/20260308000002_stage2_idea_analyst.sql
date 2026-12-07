-- Stage 2 Idea Analyst schema for ResearchFlow
-- Extends Stage 1; apply after 20260308000001_stage1_foundation.sql
-- Project ref: guczobgfibksxgwjtwjn

-- ---------------------------------------------------------------------------
-- research_projects.workflow_status
-- ---------------------------------------------------------------------------
alter table public.research_projects
  add column if not exists workflow_status text not null default 'overview';

alter table public.research_projects
  drop constraint if exists research_projects_workflow_status_check;

alter table public.research_projects
  add constraint research_projects_workflow_status_check
  check (
    workflow_status in (
      'overview',
      'idea_draft',
      'clarifying',
      'brief_draft',
      'brief_approved',
      'questions_draft',
      'questions_approved'
    )
  );

comment on column public.research_projects.workflow_status is
  'Stage 2 Idea Analyst progress; distinct from status draft|active|archived';

-- ---------------------------------------------------------------------------
-- project_inputs
-- ---------------------------------------------------------------------------
create table if not exists public.project_inputs (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  source text not null default 'manual'
    check (source in ('ask_box', 'manual', 'import')),
  raw_idea text not null,
  domain_hint text,
  created_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now()
);

create index if not exists project_inputs_project_id_idx
  on public.project_inputs (project_id, created_at desc);

-- ---------------------------------------------------------------------------
-- ai_runs
-- ---------------------------------------------------------------------------
create table if not exists public.ai_runs (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  module text not null default 'idea_analyst',
  provider text,
  model text,
  prompt_version text,
  latency_ms integer,
  input_tokens integer,
  output_tokens integer,
  cost_estimate numeric,
  request_hash text,
  response_hash text,
  created_at timestamptz not null default now()
);

create index if not exists ai_runs_project_id_idx
  on public.ai_runs (project_id, created_at desc);

-- ---------------------------------------------------------------------------
-- idea_runs
-- ---------------------------------------------------------------------------
create table if not exists public.idea_runs (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  phase text not null check (phase in ('clarify', 'brief', 'questions')),
  status text not null default 'queued'
    check (status in ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
  request_id text,
  input_snapshot jsonb,
  output_snapshot jsonb,
  error text,
  ai_run_id uuid references public.ai_runs (id) on delete set null,
  created_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  finished_at timestamptz,
  unique (project_id, request_id)
);

create index if not exists idea_runs_project_id_idx
  on public.idea_runs (project_id, created_at desc);

-- ---------------------------------------------------------------------------
-- clarification_items
-- ---------------------------------------------------------------------------
create table if not exists public.clarification_items (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  idea_run_id uuid references public.idea_runs (id) on delete set null,
  sort_order integer not null default 0,
  question text not null,
  answer text,
  required boolean not null default true,
  created_at timestamptz not null default now(),
  answered_at timestamptz
);

create index if not exists clarification_items_project_id_idx
  on public.clarification_items (project_id, sort_order);

-- ---------------------------------------------------------------------------
-- research_briefs + versions
-- ---------------------------------------------------------------------------
create table if not exists public.research_briefs (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  status text not null default 'draft'
    check (status in ('draft', 'pending_approval', 'approved', 'rejected', 'superseded')),
  title text,
  body jsonb not null default '{}'::jsonb,
  based_on_input_id uuid references public.project_inputs (id) on delete set null,
  based_on_run_id uuid references public.idea_runs (id) on delete set null,
  approved_at timestamptz,
  approved_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists research_briefs_project_id_idx
  on public.research_briefs (project_id, created_at desc);

drop trigger if exists research_briefs_set_updated_at on public.research_briefs;
create trigger research_briefs_set_updated_at
  before update on public.research_briefs
  for each row
  execute function public.set_updated_at();

create table if not exists public.research_brief_versions (
  id uuid primary key default gen_random_uuid(),
  brief_id uuid not null references public.research_briefs (id) on delete cascade,
  version integer not null,
  body jsonb not null default '{}'::jsonb,
  title text,
  status text not null default 'draft'
    check (status in ('draft', 'pending_approval', 'approved', 'rejected', 'superseded')),
  change_note text,
  created_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  unique (brief_id, version)
);

create index if not exists research_brief_versions_brief_id_idx
  on public.research_brief_versions (brief_id, version desc);

-- ---------------------------------------------------------------------------
-- research question sets + versions + questions
-- ---------------------------------------------------------------------------
create table if not exists public.research_question_sets (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  brief_version_id uuid references public.research_brief_versions (id) on delete set null,
  status text not null default 'draft'
    check (status in ('draft', 'pending_approval', 'approved', 'rejected', 'superseded')),
  based_on_run_id uuid references public.idea_runs (id) on delete set null,
  approved_at timestamptz,
  approved_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create index if not exists research_question_sets_project_id_idx
  on public.research_question_sets (project_id, created_at desc);

drop trigger if exists research_question_sets_set_updated_at on public.research_question_sets;
create trigger research_question_sets_set_updated_at
  before update on public.research_question_sets
  for each row
  execute function public.set_updated_at();

create table if not exists public.research_question_set_versions (
  id uuid primary key default gen_random_uuid(),
  question_set_id uuid not null references public.research_question_sets (id) on delete cascade,
  version integer not null,
  status text not null default 'draft'
    check (status in ('draft', 'pending_approval', 'approved', 'rejected', 'superseded')),
  change_note text,
  created_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now(),
  unique (question_set_id, version)
);

create index if not exists research_question_set_versions_set_id_idx
  on public.research_question_set_versions (question_set_id, version desc);

create table if not exists public.research_questions (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  set_version_id uuid not null references public.research_question_set_versions (id) on delete cascade,
  sort_order integer not null default 0,
  question text not null,
  rationale text,
  status text not null default 'draft'
    check (status in ('draft', 'approved', 'rejected', 'archived')),
  created_at timestamptz not null default now()
);

create index if not exists research_questions_set_version_id_idx
  on public.research_questions (set_version_id, sort_order);

-- ---------------------------------------------------------------------------
-- approvals
-- ---------------------------------------------------------------------------
create table if not exists public.approvals (
  id uuid primary key default gen_random_uuid(),
  project_id uuid not null references public.research_projects (id) on delete cascade,
  artifact_type text not null check (artifact_type in ('brief', 'question_set')),
  artifact_id uuid not null,
  artifact_version_id uuid,
  decision text not null check (decision in ('approved', 'rejected')),
  comment text,
  decided_by uuid references auth.users (id) on delete set null,
  created_at timestamptz not null default now()
);

create index if not exists approvals_project_id_idx
  on public.approvals (project_id, created_at desc);

-- ---------------------------------------------------------------------------
-- RLS
-- ---------------------------------------------------------------------------
alter table public.project_inputs enable row level security;
alter table public.ai_runs enable row level security;
alter table public.idea_runs enable row level security;
alter table public.clarification_items enable row level security;
alter table public.research_briefs enable row level security;
alter table public.research_brief_versions enable row level security;
alter table public.research_question_sets enable row level security;
alter table public.research_question_set_versions enable row level security;
alter table public.research_questions enable row level security;
alter table public.approvals enable row level security;

-- Helper macro pattern: member of project_id

-- project_inputs
drop policy if exists "project_inputs_select_member" on public.project_inputs;
create policy "project_inputs_select_member"
  on public.project_inputs for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "project_inputs_insert_member" on public.project_inputs;
create policy "project_inputs_insert_member"
  on public.project_inputs for insert to authenticated
  with check (public.is_project_member(project_id) and created_by = auth.uid());

drop policy if exists "project_inputs_update_member" on public.project_inputs;
create policy "project_inputs_update_member"
  on public.project_inputs for update to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

-- ai_runs
drop policy if exists "ai_runs_select_member" on public.ai_runs;
create policy "ai_runs_select_member"
  on public.ai_runs for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "ai_runs_insert_member" on public.ai_runs;
create policy "ai_runs_insert_member"
  on public.ai_runs for insert to authenticated
  with check (public.is_project_member(project_id));

-- idea_runs
drop policy if exists "idea_runs_select_member" on public.idea_runs;
create policy "idea_runs_select_member"
  on public.idea_runs for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "idea_runs_insert_member" on public.idea_runs;
create policy "idea_runs_insert_member"
  on public.idea_runs for insert to authenticated
  with check (public.is_project_member(project_id));

drop policy if exists "idea_runs_update_member" on public.idea_runs;
create policy "idea_runs_update_member"
  on public.idea_runs for update to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

-- clarification_items
drop policy if exists "clarification_items_select_member" on public.clarification_items;
create policy "clarification_items_select_member"
  on public.clarification_items for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "clarification_items_insert_member" on public.clarification_items;
create policy "clarification_items_insert_member"
  on public.clarification_items for insert to authenticated
  with check (public.is_project_member(project_id));

drop policy if exists "clarification_items_update_member" on public.clarification_items;
create policy "clarification_items_update_member"
  on public.clarification_items for update to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

drop policy if exists "clarification_items_delete_member" on public.clarification_items;
create policy "clarification_items_delete_member"
  on public.clarification_items for delete to authenticated
  using (public.is_project_member(project_id));

-- research_briefs
drop policy if exists "research_briefs_select_member" on public.research_briefs;
create policy "research_briefs_select_member"
  on public.research_briefs for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "research_briefs_insert_member" on public.research_briefs;
create policy "research_briefs_insert_member"
  on public.research_briefs for insert to authenticated
  with check (public.is_project_member(project_id));

drop policy if exists "research_briefs_update_member" on public.research_briefs;
create policy "research_briefs_update_member"
  on public.research_briefs for update to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

-- research_brief_versions (via brief membership)
drop policy if exists "research_brief_versions_select_member" on public.research_brief_versions;
create policy "research_brief_versions_select_member"
  on public.research_brief_versions for select to authenticated
  using (
    exists (
      select 1 from public.research_briefs b
      where b.id = brief_id and public.is_project_member(b.project_id)
    )
  );

drop policy if exists "research_brief_versions_insert_member" on public.research_brief_versions;
create policy "research_brief_versions_insert_member"
  on public.research_brief_versions for insert to authenticated
  with check (
    exists (
      select 1 from public.research_briefs b
      where b.id = brief_id and public.is_project_member(b.project_id)
    )
  );

drop policy if exists "research_brief_versions_update_member" on public.research_brief_versions;
create policy "research_brief_versions_update_member"
  on public.research_brief_versions for update to authenticated
  using (
    exists (
      select 1 from public.research_briefs b
      where b.id = brief_id and public.is_project_member(b.project_id)
    )
  )
  with check (
    exists (
      select 1 from public.research_briefs b
      where b.id = brief_id and public.is_project_member(b.project_id)
    )
  );

-- research_question_sets
drop policy if exists "research_question_sets_select_member" on public.research_question_sets;
create policy "research_question_sets_select_member"
  on public.research_question_sets for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "research_question_sets_insert_member" on public.research_question_sets;
create policy "research_question_sets_insert_member"
  on public.research_question_sets for insert to authenticated
  with check (public.is_project_member(project_id));

drop policy if exists "research_question_sets_update_member" on public.research_question_sets;
create policy "research_question_sets_update_member"
  on public.research_question_sets for update to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

-- research_question_set_versions
drop policy if exists "research_question_set_versions_select_member" on public.research_question_set_versions;
create policy "research_question_set_versions_select_member"
  on public.research_question_set_versions for select to authenticated
  using (
    exists (
      select 1 from public.research_question_sets s
      where s.id = question_set_id and public.is_project_member(s.project_id)
    )
  );

drop policy if exists "research_question_set_versions_insert_member" on public.research_question_set_versions;
create policy "research_question_set_versions_insert_member"
  on public.research_question_set_versions for insert to authenticated
  with check (
    exists (
      select 1 from public.research_question_sets s
      where s.id = question_set_id and public.is_project_member(s.project_id)
    )
  );

drop policy if exists "research_question_set_versions_update_member" on public.research_question_set_versions;
create policy "research_question_set_versions_update_member"
  on public.research_question_set_versions for update to authenticated
  using (
    exists (
      select 1 from public.research_question_sets s
      where s.id = question_set_id and public.is_project_member(s.project_id)
    )
  )
  with check (
    exists (
      select 1 from public.research_question_sets s
      where s.id = question_set_id and public.is_project_member(s.project_id)
    )
  );

-- research_questions
drop policy if exists "research_questions_select_member" on public.research_questions;
create policy "research_questions_select_member"
  on public.research_questions for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "research_questions_insert_member" on public.research_questions;
create policy "research_questions_insert_member"
  on public.research_questions for insert to authenticated
  with check (public.is_project_member(project_id));

drop policy if exists "research_questions_update_member" on public.research_questions;
create policy "research_questions_update_member"
  on public.research_questions for update to authenticated
  using (public.is_project_member(project_id))
  with check (public.is_project_member(project_id));

drop policy if exists "research_questions_delete_member" on public.research_questions;
create policy "research_questions_delete_member"
  on public.research_questions for delete to authenticated
  using (public.is_project_member(project_id));

-- approvals
drop policy if exists "approvals_select_member" on public.approvals;
create policy "approvals_select_member"
  on public.approvals for select to authenticated
  using (public.is_project_member(project_id));

drop policy if exists "approvals_insert_member" on public.approvals;
create policy "approvals_insert_member"
  on public.approvals for insert to authenticated
  with check (public.is_project_member(project_id) and decided_by = auth.uid());
