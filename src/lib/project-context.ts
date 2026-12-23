import { createClient } from "@/lib/supabase/server";
import {
  ResearchAiError,
  runContext,
  type ResearchContextBody,
} from "@/lib/research-ai";
import {
  asContextBody,
  contextFromModuleResult,
} from "@/lib/project-context-body";

type ServerClient = Awaited<ReturnType<typeof createClient>>;

export type ProjectContextRow = {
  id: string;
  project_id: string;
  current_version: number;
  body: ResearchContextBody;
};

export { contextFromModuleResult };

export async function loadProjectContext(
  supabase: ServerClient,
  projectId: string,
): Promise<ProjectContextRow | null> {
  const { data, error } = await supabase
    .from("research_contexts")
    .select("id, project_id, current_version, body")
    .eq("project_id", projectId)
    .maybeSingle();
  if (error) {
    throw new Error(error.message);
  }
  if (!data) return null;
  return {
    id: data.id as string,
    project_id: data.project_id as string,
    current_version: Number(data.current_version || 0),
    body: asContextBody(data.body) || {},
  };
}

export async function saveProjectContext(
  supabase: ServerClient,
  projectId: string,
  body: ResearchContextBody,
  changeNote: string,
  expectedVersion?: number,
): Promise<ProjectContextRow> {
  const current = await loadProjectContext(supabase, projectId);
  const version = expectedVersion ?? current?.current_version ?? 0;
  const { data, error } = await supabase.rpc("save_research_context", {
    p_project_id: projectId,
    p_expected_version: version,
    p_body: body,
    p_change_note: changeNote,
  });
  if (error) {
    throw new Error(error.message);
  }
  const row = Array.isArray(data) ? data[0] : data;
  if (!row) {
    throw new Error("Could not save project research context.");
  }
  return {
    id: row.id as string,
    project_id: row.project_id as string,
    current_version: Number(row.current_version || 0),
    body: asContextBody(row.body) || body,
  };
}

export async function persistReturnedContext(
  supabase: ServerClient,
  projectId: string,
  result: { research_context?: unknown; output?: unknown },
  changeNote: string,
  rebuild?: {
    text: string;
    idea?: string;
    history?: string[];
    domain?: string | null;
    artifact_text?: string | null;
  },
): Promise<void> {
  const body = contextFromModuleResult(result);
  if (!body) return;
  const current = await loadProjectContext(supabase, projectId);
  try {
    await saveProjectContext(
      supabase,
      projectId,
      body,
      changeNote,
      current?.current_version ?? 0,
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : "";
    if (!/version conflict|40001/i.test(message) || !rebuild) {
      throw err;
    }
    await refreshProjectContext(supabase, projectId, {
      ...rebuild,
      changeNote,
    });
  }
}

export async function refreshProjectContext(
  supabase: ServerClient,
  projectId: string,
  input: {
    text: string;
    idea?: string;
    history?: string[];
    domain?: string | null;
    artifact_text?: string | null;
    changeNote: string;
  },
): Promise<ResearchContextBody | null> {
  const current = await loadProjectContext(supabase, projectId);
  try {
    const { result } = await runContext({
      text: input.text,
      idea: input.idea || "",
      history: input.history || [],
      domain: input.domain,
      prior_context: current?.body ?? null,
      artifact_text: input.artifact_text,
    });
    const body = contextFromModuleResult(result);
    if (!body) return current?.body ?? null;
    await persistReturnedContext(supabase, projectId, result, input.changeNote);
    return body;
  } catch (err) {
    if (err instanceof ResearchAiError && err.category === "not_configured") {
      return current?.body ?? null;
    }
    throw err;
  }
}
