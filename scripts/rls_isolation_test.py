#!/usr/bin/env python3
"""Two-user RLS isolation tests against a local throwaway Postgres database.

Never points at production. Requires local `psql` and a running Postgres server.
Uses synthetic UUIDs only.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIGRATIONS = [
    ROOT / "supabase/migrations/20260308000001_stage1_foundation.sql",
    ROOT / "supabase/migrations/20260308000002_stage2_idea_analyst.sql",
    ROOT / "supabase/migrations/20261222000003_stage4_rls_isolation.sql",
    ROOT / "supabase/migrations/20261222000004_stage4_function_grants.sql",
    ROOT / "supabase/migrations/20261223000005_research_context.sql",
    ROOT / "supabase/migrations/20261223000006_research_context_grants.sql",
]
DB_NAME = os.environ.get("RF_RLS_TEST_DB", "researchflow_rls_test")
PROTECTED_TABLES = [
    "profiles",
    "research_projects",
    "project_members",
    "audit_logs",
    "project_inputs",
    "ai_runs",
    "idea_runs",
    "clarification_items",
    "research_briefs",
    "research_brief_versions",
    "research_question_sets",
    "research_question_set_versions",
    "research_questions",
    "approvals",
    "research_contexts",
    "research_context_versions",
]


def refuse_nonlocal_target() -> None:
    if not re.fullmatch(r"[a-z0-9_]+", DB_NAME):
        raise RuntimeError(f"Refusing unsafe database name: {DB_NAME}")
    for key in ("DATABASE_URL", "SUPABASE_DB_URL", "POSTGRES_URL"):
        value = os.environ.get(key, "")
        if "supabase.co" in value or "pooler.supabase.com" in value:
            raise RuntimeError(f"Refusing to run isolation tests against {key}")


def resolve_psql() -> list[str]:
    if os.environ.get("PSQL"):
        return os.environ["PSQL"].split()
    psql_bin = shutil.which("psql") or "psql"
    probe = subprocess.run(
        [psql_bin, "-d", "postgres", "-c", "select 1"],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PGHOST": os.environ.get("PGHOST", "/var/run/postgresql")},
    )
    if probe.returncode == 0:
        return [psql_bin]
    sudo_probe = subprocess.run(
        ["sudo", "-n", "-u", "postgres", psql_bin, "-d", "postgres", "-c", "select 1"],
        check=False,
        capture_output=True,
        text=True,
    )
    if sudo_probe.returncode == 0:
        return ["sudo", "-n", "-u", "postgres", psql_bin]
    raise RuntimeError(
        "Local Postgres is required for isolation tests. "
        f"psql error: {probe.stderr.strip() or sudo_probe.stderr.strip()}"
    )


PSQL_CMD = resolve_psql()


def psql(sql: str, db: str = DB_NAME, check: bool = True) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("PGHOST", "/var/run/postgresql")
    result = subprocess.run(
        [*PSQL_CMD, "-d", db, "-v", "ON_ERROR_STOP=1", "-q", "-t", "-A", "-c", sql],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr or result.stdout or f"psql failed: {sql}")
    return result


def psql_file(path: Path, db: str = DB_NAME) -> None:
    env = os.environ.copy()
    env.setdefault("PGHOST", "/var/run/postgresql")
    result = subprocess.run(
        [*PSQL_CMD, "-d", db, "-v", "ON_ERROR_STOP=1", "-f", str(path)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(f"{path.name} failed:\n{result.stderr}")


def bootstrap() -> None:
    env = os.environ.copy()
    env.setdefault("PGHOST", "/var/run/postgresql")
    subprocess.run(
        [
            *PSQL_CMD,
            "-d",
            "postgres",
            "-v",
            "ON_ERROR_STOP=1",
            "-c",
            f"SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = '{DB_NAME}' AND pid <> pg_backend_pid();",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    subprocess.run(
        [*PSQL_CMD, "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-c", f"DROP DATABASE IF EXISTS {DB_NAME};"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    subprocess.run(
        [*PSQL_CMD, "-d", "postgres", "-v", "ON_ERROR_STOP=1", "-c", f"CREATE DATABASE {DB_NAME};"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    psql(
        """
        DO $$ BEGIN
          CREATE ROLE authenticated NOINHERIT;
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$;
        DO $$ BEGIN
          CREATE ROLE anon NOINHERIT;
        EXCEPTION WHEN duplicate_object THEN NULL;
        END $$;
        CREATE SCHEMA IF NOT EXISTS auth;
        CREATE TABLE IF NOT EXISTS auth.users (
          id uuid PRIMARY KEY,
          email text,
          raw_user_meta_data jsonb DEFAULT '{}'::jsonb
        );
        CREATE OR REPLACE FUNCTION auth.uid()
        RETURNS uuid
        LANGUAGE sql
        STABLE
        AS $$
          SELECT NULLIF(current_setting('request.jwt.claim.sub', true), '')::uuid;
        $$;
        GRANT USAGE ON SCHEMA public TO authenticated, anon;
        GRANT USAGE ON SCHEMA auth TO authenticated, anon;
        GRANT EXECUTE ON FUNCTION auth.uid() TO authenticated, anon;
        """
    )
    for migration in MIGRATIONS:
        psql_file(migration)
    psql(
        """
        GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO authenticated;
        GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO authenticated;
        GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO authenticated;
        REVOKE ALL ON ALL TABLES IN SCHEMA public FROM anon;
        """
    )
    # The harness grant above is broader than the hosted context-table grants.
    psql_file(ROOT / "supabase/migrations/20261223000006_research_context_grants.sql")


def as_user(user_id: str, sql: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    wrapped = f"""
    SET ROLE authenticated;
    DO $$ BEGIN
      PERFORM set_config('request.jwt.claim.sub', '{user_id}', false);
    END $$;
    {sql}
    """
    return psql(wrapped, check=check)


def expect(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
    print(f"PASS {message}")


def scalar(result: subprocess.CompletedProcess[str]) -> str:
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def verify_rls_enabled() -> None:
    missing = []
    for table in PROTECTED_TABLES:
        enabled = psql(
            f"SELECT relrowsecurity FROM pg_class WHERE relname = '{table}' AND relnamespace = 'public'::regnamespace;"
        )
        if scalar(enabled) != "t":
            missing.append(table)
    expect(not missing, f"RLS enabled on protected tables ({', '.join(PROTECTED_TABLES)})")

    broad = psql(
        """
        SELECT count(*)
        FROM pg_policies
        WHERE schemaname = 'public'
          AND (
            qual = 'true'
            OR with_check = 'true'
            OR COALESCE(qual, '') ILIKE '%using (true)%'
          );
        """
    )
    expect(scalar(broad) == "0", "No unrestricted USING/WITH CHECK (true) policies")


def main() -> int:
    refuse_nonlocal_target()
    bootstrap()
    verify_rls_enabled()

    user_a = str(uuid.uuid4())
    user_b = str(uuid.uuid4())
    user_c = str(uuid.uuid4())
    psql(
        f"""
        INSERT INTO auth.users (id, email) VALUES
          ('{user_a}', 'a@example.test'),
          ('{user_b}', 'b@example.test'),
          ('{user_c}', 'c@example.test');
        """
    )

    created = as_user(
        user_a,
        "INSERT INTO public.research_projects (user_id, title, description) "
        "VALUES (auth.uid(), 'A private project', 'secret idea') RETURNING id;",
    )
    project_id = scalar(created)
    expect(bool(project_id), "User A creates their own project")

    forged_create = as_user(
        user_a,
        f"INSERT INTO public.research_projects (user_id, title) VALUES ('{user_b}', 'forged owner') RETURNING id;",
        check=False,
    )
    expect(forged_create.returncode != 0, "User A cannot create a project owned by User B")

    own = as_user(
        user_a,
        f"SELECT count(*) FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(scalar(own) == "1", "User A reads their own project")

    hidden = as_user(
        user_b,
        f"SELECT count(*) FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(scalar(hidden) == "0", "User B cannot read User A's private project")

    profile_b = as_user(
        user_b,
        f"SELECT count(*) FROM public.profiles WHERE id = '{user_a}';",
    )
    expect(scalar(profile_b) == "0", "User B cannot read User A's profile")

    profile_update_b = as_user(
        user_b,
        f"UPDATE public.profiles SET full_name = 'hijacked' WHERE id = '{user_a}' RETURNING id;",
        check=False,
    )
    profile_name = as_user(
        user_a,
        "SELECT coalesce(full_name, '') FROM public.profiles WHERE id = auth.uid();",
    )
    expect(
        scalar(profile_name) != "hijacked" and "hijacked" not in profile_update_b.stdout,
        "User B cannot modify User A's profile",
    )

    update_b = as_user(
        user_b,
        f"UPDATE public.research_projects SET title = 'hijacked' WHERE id = '{project_id}' RETURNING id;",
        check=False,
    )
    still_title = as_user(
        user_a,
        f"SELECT title FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(
        scalar(still_title) == "A private project" and "hijacked" not in update_b.stdout,
        "User B cannot update User A's project",
    )

    delete_b = as_user(
        user_b,
        f"DELETE FROM public.research_projects WHERE id = '{project_id}' RETURNING id;",
        check=False,
    )
    still_there = as_user(
        user_a,
        f"SELECT count(*) FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(
        scalar(still_there) == "1" and project_id not in delete_b.stdout,
        "User B cannot delete User A's project",
    )

    steal = as_user(
        user_a,
        f"UPDATE public.research_projects SET user_id = '{user_b}' WHERE id = '{project_id}' RETURNING id;",
        check=False,
    )
    owner = as_user(
        user_a,
        f"SELECT user_id FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(
        scalar(owner) == user_a and steal.returncode != 0,
        "Owner cannot change project user_id through an ordinary update",
    )

    steal_b = as_user(
        user_b,
        f"UPDATE public.research_projects SET user_id = '{user_b}' WHERE id = '{project_id}' RETURNING id;",
        check=False,
    )
    owner_after_b = as_user(
        user_a,
        f"SELECT user_id FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(
        scalar(owner_after_b) == user_a and user_b not in steal_b.stdout,
        "User B cannot change User A's project owner",
    )

    as_user(
        user_a,
        f"""
        INSERT INTO public.project_inputs (project_id, raw_idea, created_by)
        VALUES ('{project_id}', 'A private idea', auth.uid());
        INSERT INTO public.idea_runs (project_id, phase, status, created_by)
        VALUES ('{project_id}', 'clarify', 'succeeded', auth.uid());
        INSERT INTO public.research_briefs (project_id, title, body)
        VALUES ('{project_id}', 'A brief', '{{}}'::jsonb);
        """,
    )
    idea_b = as_user(
        user_b,
        f"SELECT count(*) FROM public.idea_runs WHERE project_id = '{project_id}';",
    )
    input_b = as_user(
        user_b,
        f"SELECT count(*) FROM public.project_inputs WHERE project_id = '{project_id}';",
    )
    brief_b = as_user(
        user_b,
        f"SELECT count(*) FROM public.research_briefs WHERE project_id = '{project_id}';",
    )
    expect(
        scalar(idea_b) == "0" and scalar(input_b) == "0" and scalar(brief_b) == "0",
        "User B cannot read User A's private Idea Analyst data",
    )

    write_idea_b = as_user(
        user_b,
        f"""
        INSERT INTO public.idea_runs (project_id, phase, status, created_by)
        VALUES ('{project_id}', 'clarify', 'succeeded', auth.uid()) RETURNING id;
        """,
        check=False,
    )
    expect(write_idea_b.returncode != 0, "User B cannot write User A's Idea Analyst data")

    add_self = as_user(
        user_b,
        f"""
        INSERT INTO public.project_members (project_id, user_id, member_role)
        VALUES ('{project_id}', '{user_b}', 'collaborator') RETURNING id;
        """,
        check=False,
    )
    expect(add_self.returncode != 0, "User B cannot add themselves to User A's project")

    add_owner = as_user(
        user_a,
        f"""
        INSERT INTO public.project_members (project_id, user_id, member_role)
        VALUES ('{project_id}', '{user_c}', 'owner') RETURNING id;
        """,
        check=False,
    )
    expect(add_owner.returncode != 0, "Owner cannot insert a second owner membership")

    add_faculty = as_user(
        user_a,
        f"""
        INSERT INTO public.project_members (project_id, user_id, member_role)
        VALUES ('{project_id}', '{user_c}', 'faculty') RETURNING id;
        """,
    )
    expect(bool(scalar(add_faculty)), "Owner can add a faculty member")

    member_read = as_user(
        user_c,
        f"SELECT count(*) FROM public.research_projects WHERE id = '{project_id}';",
    )
    member_idea = as_user(
        user_c,
        f"SELECT count(*) FROM public.idea_runs WHERE project_id = '{project_id}';",
    )
    expect(
        scalar(member_read) == "1" and scalar(member_idea) == "1",
        "Authorized project member reads permitted project data",
    )

    steal_member = as_user(
        user_c,
        f"UPDATE public.research_projects SET user_id = '{user_c}' WHERE id = '{project_id}' RETURNING id;",
        check=False,
    )
    owner_after_member = as_user(
        user_a,
        f"SELECT user_id FROM public.research_projects WHERE id = '{project_id}';",
    )
    expect(
        scalar(owner_after_member) == user_a,
        "Authorized member cannot take project ownership",
    )

    drop_owner_row = as_user(
        user_a,
        f"""
        DELETE FROM public.project_members
        WHERE project_id = '{project_id}' AND member_role = 'owner' RETURNING id;
        """,
        check=False,
    )
    owner_membership = as_user(
        user_a,
        f"SELECT count(*) FROM public.project_members WHERE project_id = '{project_id}' AND member_role = 'owner';",
    )
    expect(
        scalar(owner_membership) == "1" and project_id not in drop_owner_row.stdout,
        "Owner membership row cannot be deleted through ordinary API access",
    )

    a_again = as_user(
        user_a,
        f"UPDATE public.research_projects SET title = 'A private project updated' WHERE id = '{project_id}' RETURNING title;",
    )
    expect(
        "A private project updated" in a_again.stdout,
        "User A accesses and updates their own project normally",
    )

    role_change = as_user(
        user_a,
        "UPDATE public.profiles SET role = 'faculty' WHERE id = auth.uid() RETURNING role;",
        check=False,
    )
    expect(role_change.returncode != 0, "User A cannot self-assign faculty role")

    audit_b = as_user(
        user_b,
        f"""
        INSERT INTO public.audit_logs (user_id, project_id, action)
        VALUES (auth.uid(), '{project_id}', 'forged') RETURNING id;
        """,
        check=False,
    )
    expect(audit_b.returncode != 0, "User B cannot attach audit logs to User A's project")

    as_user(
        user_a,
        f"""
        INSERT INTO public.audit_logs (user_id, project_id, action)
        VALUES (auth.uid(), '{project_id}', 'project.updated');
        """,
    )
    audit_update = as_user(
        user_a,
        "UPDATE public.audit_logs SET action = 'tampered' WHERE user_id = auth.uid() RETURNING id;",
        check=False,
    )
    audit_action = as_user(
        user_a,
        "SELECT action FROM public.audit_logs WHERE user_id = auth.uid() ORDER BY created_at DESC LIMIT 1;",
    )
    expect(
        scalar(audit_action) == "project.updated" and "tampered" not in audit_update.stdout,
        "Audit logs cannot be updated by authenticated users",
    )

    as_user(
        user_a,
        f"""
        SELECT public.save_research_context(
          '{project_id}',
          0,
          '{{"sample_or_population":{{"status":"known","values":["seawater"]}}}}'::jsonb,
          'seed context'
        );
        """,
    )
    context_a = as_user(
        user_a,
        f"SELECT current_version FROM public.research_contexts WHERE project_id = '{project_id}';",
    )
    expect(scalar(context_a) == "1", "User A can create project research context")

    context_b = as_user(
        user_b,
        f"SELECT count(*) FROM public.research_contexts WHERE project_id = '{project_id}';",
    )
    versions_b = as_user(
        user_b,
        f"SELECT count(*) FROM public.research_context_versions WHERE project_id = '{project_id}';",
    )
    expect(
        scalar(context_b) == "0" and scalar(versions_b) == "0",
        "User B cannot read User A's research context",
    )

    write_context_b = as_user(
        user_b,
        f"""
        SELECT public.save_research_context(
          '{project_id}',
          1,
          '{{"sample_or_population":{{"status":"known","values":["stormwater"]}}}}'::jsonb,
          'stolen update'
        );
        """,
        check=False,
    )
    expect(write_context_b.returncode != 0, "User B cannot update User A's research context")

    as_user(
        user_a,
        f"""
        SELECT public.save_research_context(
          '{project_id}',
          1,
          '{{"sample_or_population":{{"status":"known","values":["stormwater"]}}}}'::jsonb,
          'corrected sample'
        );
        """,
    )
    version_after = as_user(
        user_a,
        f"SELECT current_version FROM public.research_contexts WHERE project_id = '{project_id}';",
    )
    history_count = as_user(
        user_a,
        f"SELECT count(*) FROM public.research_context_versions WHERE project_id = '{project_id}';",
    )
    expect(
        scalar(version_after) == "2" and scalar(history_count) == "2",
        "Context updates keep version history",
    )

    stale = as_user(
        user_a,
        f"""
        SELECT public.save_research_context(
          '{project_id}',
          1,
          '{{"sample_or_population":{{"status":"known","values":["stale"]}}}}'::jsonb,
          'stale write'
        );
        """,
        check=False,
    )
    current_body = as_user(
        user_a,
        f"SELECT body::text FROM public.research_contexts WHERE project_id = '{project_id}';",
    )
    expect(
        stale.returncode != 0 and "stormwater" in current_body.stdout and "stale" not in current_body.stdout,
        "Stale context writes are rejected",
    )

    member_context = as_user(
        user_c,
        f"SELECT count(*) FROM public.research_contexts WHERE project_id = '{project_id}';",
    )
    expect(scalar(member_context) == "1", "Authorized project member reads research context")

    truncate_priv = psql(
        """
        SELECT has_table_privilege('authenticated', 'public.research_contexts', 'TRUNCATE')
            OR has_table_privilege('authenticated', 'public.research_context_versions', 'TRUNCATE')
            OR has_table_privilege('authenticated', 'public.research_context_versions', 'DELETE')
            OR has_table_privilege('authenticated', 'public.research_context_versions', 'UPDATE');
        """
    )
    expect(
        scalar(truncate_priv) == "f",
        "Authenticated role cannot truncate context tables or rewrite version history",
    )

    print("All two-user isolation tests passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {exc}", file=sys.stderr)
        raise SystemExit(1)
