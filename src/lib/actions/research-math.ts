"use server";

import { z } from "zod";
import { createClient } from "@/lib/supabase/server";
import { ResearchMathContractSchema, type ResearchMathResult } from "@/lib/research-math-contracts";
import { requestResearchMath } from "@/lib/research-math-client";
import { researchAiFetchTimeoutMs } from "@/lib/research-ai";

/** Authenticated, read-only tool; one request contains confirmed operands only. */
export async function calculateProjectResearchMath(
  projectId: string,
  inputs: unknown,
  confirmed: boolean,
): Promise<{ result?: ResearchMathResult; error?: string }> {
  if (confirmed !== true) return { error: "Confirm the calculation inputs first." };
  if (!z.uuid().safeParse(projectId).success) return { error: "Project not found." };
  const contract = ResearchMathContractSchema.safeParse(inputs);
  if (!contract.success) return { error: "Invalid calculation inputs." };
  try {
    const supabase = await createClient();
    const { data: { user }, error: authError } = await supabase.auth.getUser();
    if (!user || authError) return { error: "Sign in to verify a calculation." };
    // Same project RLS as the Idea Analyst route: no service-role bypass.
    const { data: project, error } = await supabase.from("research_projects")
      .select("id").eq("id", projectId).maybeSingle();
    if (!project || error) return { error: "Project not found or access denied." };
    const result = await requestResearchMath(contract.data, {
      base: process.env.RESEARCH_AI_URL || "",
      token: process.env.RESEARCH_AI_SERVICE_TOKEN?.trim() || "",
      timeoutMs: researchAiFetchTimeoutMs(),
    });
    return { result };
  } catch (error) {
    // Only known client errors are exposed, never Supabase/remote raw messages.
    const message = error instanceof Error ? error.message : "";
    const allowed = [
      "Invalid calculation inputs.",
      "The calculation service is not configured.",
      "Too many calculation inputs. Use fewer groups.",
      "The verified calculator is not available on this backend yet.",
      "The calculation service could not authenticate the request.",
      "The calculation service is unavailable. No calculation was verified.",
      "The calculation service did not return a matching deterministic result.",
      "The calculation service timed out. No calculation was verified.",
      "Could not reach or validate the calculation service. No calculation was verified.",
    ];
    return { error: allowed.includes(message) ? message : "Could not verify the calculation. No result was saved." };
  }
}
