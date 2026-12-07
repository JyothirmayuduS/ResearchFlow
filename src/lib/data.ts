import { redirect } from "next/navigation";
import { createClient } from "@/lib/supabase/server";
import type { AuditLog, Profile, ResearchProject } from "@/lib/types";

export async function requireUser() {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) {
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
