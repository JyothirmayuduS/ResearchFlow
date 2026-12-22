"use server";

import { revalidatePath } from "next/cache";
import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";

export type ProjectActionState = {
  error?: string;
  success?: string;
};

async function requireUser() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) {
    redirect("/login");
  }
  return { supabase, user };
}

async function writeAudit(
  supabase: Awaited<ReturnType<typeof createClient>>,
  userId: string,
  projectId: string | null,
  action: string,
) {
  await supabase.from("audit_logs").insert({
    user_id: userId,
    project_id: projectId,
    action,
  });
}

export async function createProject(
  _prev: ProjectActionState,
  formData: FormData,
): Promise<ProjectActionState> {
  const title = String(formData.get("title") || "").trim();
  const description = String(formData.get("description") || "").trim();
  const domain = String(formData.get("domain") || "").trim();
  const projectType = String(formData.get("project_type") || "").trim();
  const status = String(formData.get("status") || "draft");

  if (!title) {
    return { error: "Title is required." };
  }
  if (!["draft", "active", "archived"].includes(status)) {
    return { error: "Invalid status." };
  }

  const { supabase, user } = await requireUser();

  const { data, error } = await supabase
    .from("research_projects")
    .insert({
      user_id: user.id,
      title,
      description: description || null,
      domain: domain || null,
      project_type: projectType || null,
      status,
    })
    .select("id")
    .single();

  if (error || !data) {
    return { error: error?.message || "Could not create project." };
  }

  await writeAudit(supabase, user.id, data.id, "project.created");
  revalidatePath("/home");
  revalidatePath("/projects");
  redirect(`/projects/${data.id}`);
}

/** Home Ask box: create draft project + project_input, open Idea Analyst. */
export async function createProjectFromAsk(
  _prev: ProjectActionState,
  formData: FormData,
): Promise<ProjectActionState> {
  const idea = String(formData.get("ask") || "").trim();
  if (!idea) {
    return { error: "Describe your research idea first." };
  }

  const title =
    idea.length > 80 ? `${idea.slice(0, 77).trimEnd()}…` : idea;

  const { supabase, user } = await requireUser();
  const { data, error } = await supabase
    .from("research_projects")
    .insert({
      user_id: user.id,
      title,
      description: idea,
      domain: null,
      project_type: "idea",
      status: "draft",
      workflow_status: "idea_draft",
    })
    .select("id")
    .single();

  if (error || !data) {
    return { error: error?.message || "Could not save idea." };
  }

  await supabase.from("project_inputs").insert({
    project_id: data.id,
    source: "ask_box",
    raw_idea: idea,
    created_by: user.id,
  });

  await writeAudit(supabase, user.id, data.id, "project.created_from_ask");
  await writeAudit(supabase, user.id, data.id, "idea.input_saved");
  revalidatePath("/home");
  revalidatePath("/projects");
  redirect(`/projects/${data.id}/idea`);
}

export async function updateProject(
  _prev: ProjectActionState,
  formData: FormData,
): Promise<ProjectActionState> {
  const id = String(formData.get("id") || "");
  const title = String(formData.get("title") || "").trim();
  const description = String(formData.get("description") || "").trim();
  const domain = String(formData.get("domain") || "").trim();
  const projectType = String(formData.get("project_type") || "").trim();
  const status = String(formData.get("status") || "draft");

  if (!id || !title) {
    return { error: "Title is required." };
  }
  if (!["draft", "active", "archived"].includes(status)) {
    return { error: "Invalid status." };
  }

  const { supabase, user } = await requireUser();
  const { data, error } = await supabase
    .from("research_projects")
    .update({
      title,
      description: description || null,
      domain: domain || null,
      project_type: projectType || null,
      status,
    })
    .eq("id", id)
    .select("id")
    .maybeSingle();

  if (error) {
    return { error: error.message };
  }
  if (!data) {
    return { error: "Project not found or not accessible." };
  }

  await writeAudit(supabase, user.id, id, "project.updated");
  revalidatePath("/home");
  revalidatePath("/projects");
  revalidatePath(`/projects/${id}`);
  redirect(`/projects/${id}`);
}

export async function archiveProject(projectId: string) {
  const { supabase, user } = await requireUser();
  const { data, error } = await supabase
    .from("research_projects")
    .update({ status: "archived" })
    .eq("id", projectId)
    .select("id")
    .maybeSingle();

  if (error) {
    return { error: error.message };
  }
  if (!data) {
    return { error: "Project not found or not accessible." };
  }

  await writeAudit(supabase, user.id, projectId, "project.archived");
  revalidatePath("/home");
  revalidatePath("/projects");
  revalidatePath(`/projects/${projectId}`);
  return { success: "Project archived." };
}

export async function deleteProject(projectId: string) {
  const { supabase, user } = await requireUser();
  const { data: existing } = await supabase
    .from("research_projects")
    .select("id, user_id")
    .eq("id", projectId)
    .maybeSingle();
  if (!existing || existing.user_id !== user.id) {
    return { error: "Project not found or not accessible." };
  }

  await writeAudit(supabase, user.id, projectId, "project.deleted");
  const { data, error } = await supabase
    .from("research_projects")
    .delete()
    .eq("id", projectId)
    .select("id")
    .maybeSingle();

  if (error) {
    return { error: error.message };
  }
  if (!data) {
    return { error: "Project not found or not accessible." };
  }

  revalidatePath("/home");
  revalidatePath("/projects");
  redirect("/projects");
}
