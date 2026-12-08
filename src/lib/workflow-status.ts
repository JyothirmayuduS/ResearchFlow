import type { WorkflowStatus } from "@/lib/types";

export const WORKFLOW_STATUS_LABELS: Record<WorkflowStatus, string> = {
  overview: "Overview",
  idea_draft: "Idea saved",
  clarifying: "Clarifying",
  brief_draft: "Brief in review",
  brief_approved: "Brief approved",
  questions_draft: "Questions in review",
  questions_approved: "Questions approved",
};

export type WorkflowStatusTone = "neutral" | "active" | "review" | "success";

export function workflowStatusTone(
  status: WorkflowStatus | undefined,
): WorkflowStatusTone {
  const s = status || "overview";
  if (s === "clarifying" || s === "idea_draft") return "active";
  if (s === "brief_draft" || s === "questions_draft") return "review";
  if (s === "brief_approved" || s === "questions_approved") return "success";
  return "neutral";
}