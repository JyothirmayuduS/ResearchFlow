# ResearchFlow application security

This document records the access model, Stage 4 hardening, and remaining limits. Passing automated tests does **not** mean the application is fully secure.

Baseline for Stage 4: `main` after PR #55 (`bfaf21b`). Schema before Stage 4: `20260308000001_stage1_foundation.sql` and `20260308000002_stage2_idea_analyst.sql`.

## Access model before Stage 4

Authentication is Supabase Auth. The Next.js app uses the user session and the anon key. There is no service-role key in the app.

| Table | Who can read | Who can write | Notes |
| --- | --- | --- | --- |
| `profiles` | Own row | Own row | No INSERT/DELETE policy. Signup trigger creates the row. |
| `research_projects` | Owner or `project_members` row | Insert if `user_id = auth.uid()`. Update if owner **or any member**. Delete if owner. | Update had no column lock on `user_id`. |
| `project_members` | Members of that project | Insert if caller is already an owner, or self-insert as owner of own project. Delete if owner. | No UPDATE policy. App has no invite UI. |
| `audit_logs` | Own rows or project members | Insert if `user_id = auth.uid()` | No project-membership check on insert. No UPDATE/DELETE. |
| Idea Analyst tables | Project members | Project members | `is_project_member` is membership existence, not `member_role`. |

Faculty is a profile label. Project access is membership-based. The running app never queries `project_members`; the only member created by the product is the owner trigger.

Verified against current code: server actions call `requireUser()`, then rely on RLS. `updateProject` does not send `user_id`. Direct PostgREST updates could still change `user_id` because `projects_update_member` allowed it.

## Ownership rules after Stage 4

- Project creation still requires `user_id = auth.uid()`.
- Ordinary updates cannot change `user_id`. A trigger restores rejection if a client tries.
- Delete remains owner-only.
- Guessing a project UUID does not grant access. RLS still filters by owner or membership.
- Server actions also treat a zero-row update/delete as failure.

## Membership permissions after Stage 4

- A user cannot add themselves to another user's project.
- Only the project owner can insert membership.
- Owners may add `faculty` or `collaborator` rows. They may not insert a second `owner` row through the API.
- Owners may remove `faculty` or `collaborator` rows. The owner membership row cannot be deleted through the API.
- Membership role cannot be updated through PostgREST (no UPDATE policy).
- Faculty access requires a legitimate `project_members` row. Self-assigning `profiles.role = faculty` is rejected.

## RLS policy design

- Keep RLS enabled. Do not add broad `TO authenticated USING (true)` policies.
- Prefer `SECURITY DEFINER` helpers with fixed `search_path` and `EXECUTE` revoked from `PUBLIC`.
- Avoid recursive policies: membership writes use `is_project_owner()` instead of selecting `project_members` from a `project_members` policy.
- Idea Analyst tables stay membership-scoped. Actor columns (`created_by`, `decided_by`) must match `auth.uid()` on insert.
- Audit inserts require membership when `project_id` is set. Audit rows remain append-only.

## Protected tables

`profiles`, `research_projects`, `project_members`, `audit_logs`, `project_inputs`, `ai_runs`, `idea_runs`, `clarification_items`, `research_briefs`, `research_brief_versions`, `research_question_sets`, `research_question_set_versions`, `research_questions`, `approvals`.

## Migration

Apply these files after the Stage 1 and Stage 2 migrations. Both are additive: no table drops, no RLS disable, existing rows preserved.

- `supabase/migrations/20261222000003_stage4_rls_isolation.sql`
- `supabase/migrations/20261222000004_stage4_function_grants.sql`

### Production apply

On 22 December 2026 (IST), both migrations were applied to hosted project `guczobgfibksxgwjtwjn` through the Supabase management API after an explicit request to implement Stage 4 in production.

Recorded hosted migration history after apply:

| Version | Name |
| --- | --- |
| `20261222142405` | `stage4_rls_isolation` |
| `20261222142742` | `stage4_function_grants` |

Post-apply schema checks:

- RLS remained enabled on all 14 protected tables.
- `is_project_owner` exists as `SECURITY DEFINER` with `search_path=public`.
- Owner-freeze, profile-lock, actor, and `project_id` reassignment triggers are present.
- Replaced policies match the Stage 4 migration, including owner-only membership writes and membership-checked audit inserts.
- Existing research data was preserved: 55 projects, 55 memberships, 193 audit rows, 110 idea runs. Original profiles remain. Dedicated isolation/signup-check accounts were added later for REST tests and are not real research users.
- After the grant migration, `anon` can no longer execute `is_project_owner`, `is_project_member`, `handle_new_project`, `handle_new_user`, or `rls_auto_enable`. Signup still creates a profile through `supabase_auth_admin`. `set_updated_at` now has `search_path=public`.

The grant migration exists because hosted default privileges still allowed `anon` to `EXECUTE` helper functions after `REVOKE FROM PUBLIC`.

### Rollback considerations

Rollback is manual. Recreate the previous `projects_update_member`, `members_insert_owner`, `members_delete_owner`, `audit_insert_own`, `idea_runs_insert_member`, and `project_inputs_update_member` policies from the Stage 1/2 migration files. Drop the Stage 4 triggers and functions (`is_project_owner`, owner/profile/actor/`project_id` guards). Restore previous function grants if the grant migration is rolled back. Leave table data in place. Do not disable RLS during rollback.

## Tests

Local isolation tests: `python3 scripts/rls_isolation_test.py` (also run by `npm test`). They create a throwaway local database, apply Stage 1/2/4 migrations, and use synthetic user IDs. They never use production data or weaken production RLS.

Recorded local results on 22 December 2026 (IST), throwaway Postgres 16:

| Scenario | Result |
| --- | --- |
| User A reads their own project | Allowed |
| User B reads User A's private project | Denied |
| User B updates User A's project | Denied |
| User B deletes User A's project | Denied |
| User B changes User A's project owner | Denied |
| Owner changes `user_id` through an ordinary update | Denied |
| User B reads User A's private Idea Analyst data | Denied |
| User B writes User A's Idea Analyst data | Denied |
| User B adds themselves to User A's project | Denied |
| Authorized faculty member reads permitted project data | Allowed |
| Authorized member takes project ownership | Denied |
| User A accesses and updates their own project | Allowed |
| User B reads or updates User A's profile | Denied |
| User A self-assigns `faculty` | Denied |
| User B attaches an audit log to User A's project | Denied |
| Authenticated user updates audit logs | Denied |
| RLS enabled on all protected tables | Confirmed |
| Unrestricted `USING (true)` policies | None found |

These local tests exercise direct SQL as the `authenticated` role with `auth.uid()` set.

### Production two-account REST results

On 22 December 2026 (IST), two dedicated Auth accounts signed up with the public anon key. Isolation checks used those user sessions over PostgREST. The service-role key was not used. Test projects were non-sensitive and deleted afterwards. Passwords are not recorded here.

| Scenario | Result |
| --- | --- |
| User A reads and updates own profile `full_name` | Allowed |
| User B reads or updates User A's profile | Denied |
| User A self-assigns `faculty` | Denied (`42501`) |
| User A creates, reads, and updates own project | Allowed |
| User A creates a project owned by User B | Denied |
| User B reads, updates, deletes, or takes User A's project | Denied |
| Owner changes `user_id` through an ordinary update | Denied (`42501`) |
| User B adds themselves to User A's project | Denied |
| Owner inserts a second owner membership | Denied |
| Owner adds a faculty member | Allowed |
| Authorized faculty member reads the project and Idea Analyst rows | Allowed |
| Authorized member takes project ownership | Denied (`42501`) |
| Owner membership row deleted through the API | Denied |
| Owner removes faculty membership | Allowed |
| User B loses project access after faculty removal | Confirmed |
| User B reads or writes User A's Idea Analyst rows | Denied |
| Idea run `created_by` spoof or `project_id` reassignment | Denied |
| User A inserts an audit row on own project | Allowed |
| User B attaches an audit log to User A's project | Denied |
| Authenticated user updates audit logs | Denied (0 rows) |
| Anonymous caller reads User A's project | Denied |
| User A deletes own test project | Allowed |

Production REST suite: 38 checks, 0 failures, both before and after the grant migration. A follow-up grant retest also confirmed signup, project insert/update/delete, and anonymous RPC denial.

Regression on the same change set:

- `npm test` — 20 Node tests passing, isolation suite passing
- `npx tsc --noEmit` — passing
- `python3 -m unittest discover -s tests` in `services/research-ai` — 49 passing

## Remaining limitations

- PR #56 is not merged yet, so the live Vercel app still runs the pre-Stage 4 profile form. Saving a profile without changing `role` still works because the trigger only rejects a changed role. A user who tries to self-assign faculty on the old form now gets a database error until the Stage 4 app code is deployed.
- The app still has no invite UI. Membership rows other than the owner exist only if inserted by an owner or by SQL.
- Any project member can still write Idea Analyst rows and approve briefs. Faculty-only approval is not implemented.
- Authenticated callers can still use `is_project_member` / `is_project_owner` as boolean oracles for a guessed UUID. Anonymous execute is revoked by the grant migration.
- `projects_update_member` still lets any project member update project metadata. Ownership transfer is blocked by trigger, not by making members read-only.
- Audit inserts with a null `project_id` are still allowed for the signed-in user.
- Compare endpoint quota abuse, open-redirect `next` handling, and FastAPI hosting are outside this Stage 4 change except where already shipped in PR #55.
- No storage/PDF isolation exists because uploads are not implemented.
- Leaked-password protection remains a dashboard Auth setting and was not changed here.
- Passing automated tests does not mean ResearchFlow is fully secure.
