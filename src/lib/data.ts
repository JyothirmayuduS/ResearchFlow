import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import type {
  AuditLog,
  ClarificationItem,
  IdeaChatMessage,
  Profile,
  ProjectInput,
  ResearchBrief,
  ResearchBriefVersion,
  ResearchProject,
  ResearchQuestion,
  ResearchQuestionSet,
} from "@/lib/types";

export async function requireUser() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) {
    // Layout-level gate: never render authenticated chrome without a session.
    redirect("/login");
  }
  return { supabase, user };
}

export async function getProfile(): Promise<Profile | null> {
  const { supabase, user } = await requireUser();
  const { data } = await supabase
    .from("profiles")
    .select("*")
    .eq("id", user.id)
    .maybeSingle();
  return data as Profile | null;
}

export async function listProjects(opts?: {
  q?: string;
  includeArchived?: boolean;
}): Promise<ResearchProject[]> {
  const { supabase } = await requireUser();
  let query = supabase
    .from("research_projects")
    .select("*")
    .order("updated_at", { ascending: false });

  if (!opts?.includeArchived) {
    query = query.neq("status", "archived");
  }
  if (opts?.q) {
    query = query.or(
      `title.ilike.%${opts.q}%,description.ilike.%${opts.q}%,domain.ilike.%${opts.q}%`,
    );
  }

  const { data, error } = await query;
  if (error) {
    console.error(error);
    return [];
  }
  return (data || []) as ResearchProject[];
}

export async function getProject(id: string): Promise<ResearchProject | null> {
  const { supabase } = await requireUser();
  const { data, error } = await supabase
    .from("research_projects")
    .select("*")
    .eq("id", id)
    .maybeSingle();

  if (error) {
    console.error(error);
    return null;
  }
  return data as ResearchProject | null;
}

export async function listActivity(limit = 8): Promise<AuditLog[]> {
  const { supabase, user } = await requireUser();
  const { data, error } = await supabase
    .from("audit_logs")
    .select("*")
    .eq("user_id", user.id)
    .order("created_at", { ascending: false })
    .limit(limit);

  if (error) {
    console.error(error);
    return [];
  }
  return (data || []) as AuditLog[];
}

export async function getLatestProjectInput(
  projectId: string,
): Promise<ProjectInput | null> {
  const { supabase } = await requireUser();
  const { data } = await supabase
    .from("project_inputs")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: false })
    .limit(1)
    .maybeSingle();
  return (data as ProjectInput | null) ?? null;
}

/** Full idea capture history for ChatGPT-style transcript (oldest → newest). */
export async function listProjectInputs(
  projectId: string,
): Promise<ProjectInput[]> {
  const { supabase } = await requireUser();
  const { data, error } = await supabase
    .from("project_inputs")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: true });
  if (error) {
    console.error(error);
    return [];
  }
  return (data || []) as ProjectInput[];
}

export async function listClarifications(
  projectId: string,
): Promise<ClarificationItem[]> {
  const { supabase } = await requireUser();
  const { data, error } = await supabase
    .from("clarification_items")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: true })
    .order("sort_order", { ascending: true });
  if (error) {
    console.error(error);
    return [];
  }
  return (data || []) as ClarificationItem[];
}

/** Coaching summary from the latest succeeded clarify run (ChatGPT-style prose). */
export async function getLatestClarifySummary(
  projectId: string,
): Promise<string | null> {
  const { supabase } = await requireUser();
  const { data } = await supabase
    .from("idea_runs")
    .select("output_snapshot")
    .eq("project_id", projectId)
    .eq("phase", "clarify")
    .eq("status", "succeeded")
    .order("created_at", { ascending: false })
    .limit(12);
  for (const row of data || []) {
    const snap = row.output_snapshot as
      | { chat?: boolean; output?: { summary?: string } }
      | null
      | undefined;
    if (snap?.chat) continue;
    const summary = snap?.output?.summary?.trim();
    if (summary) return summary;
  }
  return null;
}

/** Free-form Idea Analyst chat turns (user + assistant), oldest → newest. */
export async function listIdeaChatMessages(
  projectId: string,
): Promise<IdeaChatMessage[]> {
  const { supabase } = await requireUser();
  const { data, error } = await supabase
    .from("idea_runs")
    .select("id, project_id, created_at, input_snapshot, output_snapshot")
    .eq("project_id", projectId)
    .eq("phase", "clarify")
    .eq("status", "succeeded")
    .order("created_at", { ascending: true });
  if (error) {
    console.error(error);
    return [];
  }
  const messages: IdeaChatMessage[] = [];
  for (const row of data || []) {
    const snap = (row.input_snapshot || row.output_snapshot) as
      | { chat?: boolean; role?: string; content?: string }
      | null;
    if (!snap?.chat) continue;
    if (snap.role !== "user" && snap.role !== "assistant") continue;
    const content = String(snap.content || "").trim();
    if (!content) continue;
    messages.push({
      id: row.id as string,
      project_id: row.project_id as string,
      role: snap.role,
      content,
      created_at: row.created_at as string,
    });
  }
  return messages;
}

export async function getLatestBrief(
  projectId: string,
): Promise<ResearchBrief | null> {
  const { supabase } = await requireUser();
  const { data } = await supabase
    .from("research_briefs")
    .select("*")
    .eq("project_id", projectId)
    .not("status", "eq", "superseded")
    .order("created_at", { ascending: false })
    .limit(1)
    .maybeSingle();
  return (data as ResearchBrief | null) ?? null;
}

export async function listBriefVersions(
  briefId: string,
): Promise<ResearchBriefVersion[]> {
  const { supabase } = await requireUser();
  const { data, error } = await supabase
    .from("research_brief_versions")
    .select("*")
    .eq("brief_id", briefId)
    .order("version", { ascending: false });
  if (error) {
    console.error(error);
    return [];
  }
  return (data || []) as ResearchBriefVersion[];
}

export async function getLatestQuestionSet(
  projectId: string,
): Promise<ResearchQuestionSet | null> {
  const { supabase } = await requireUser();
  const { data } = await supabase
    .from("research_question_sets")
    .select("*")
    .eq("project_id", projectId)
    .not("status", "eq", "superseded")
    .order("created_at", { ascending: false })
    .limit(1)
    .maybeSingle();
  return (data as ResearchQuestionSet | null) ?? null;
}

export async function listQuestionsForLatestSetVersion(
  questionSetId: string,
): Promise<ResearchQuestion[]> {
  const { supabase } = await requireUser();
  const { data: version } = await supabase
    .from("research_question_set_versions")
    .select("id")
    .eq("question_set_id", questionSetId)
    .order("version", { ascending: false })
    .limit(1)
    .maybeSingle();
  if (!version) return [];

  const { data, error } = await supabase
    .from("research_questions")
    .select("*")
    .eq("set_version_id", version.id)
    .order("sort_order", { ascending: true });
  if (error) {
    console.error(error);
    return [];
  }
  return (data || []) as ResearchQuestion[];
}

export async function listProjectApprovals(projectId: string) {
  const { supabase } = await requireUser();
  const { data, error } = await supabase
    .from("approvals")
    .select("*")
    .eq("project_id", projectId)
    .order("created_at", { ascending: false });
  if (error) {
    console.error(error);
    return [];
  }
  return data || [];
}
