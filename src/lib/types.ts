export type UserRole = "student" | "faculty";
export type ProjectStatus = "draft" | "active" | "archived";
export type MemberRole = "owner" | "faculty" | "collaborator";

export type Profile = {
  id: string;
  full_name: string | null;
  email: string | null;
  role: UserRole;
  created_at: string;
};

export type WorkflowStatus =
  | "overview"
  | "idea_draft"
  | "clarifying"
  | "brief_draft"
  | "brief_approved"
  | "questions_draft"
  | "questions_approved";

export type ResearchProject = {
  id: string;
  user_id: string;
  title: string;
  description: string | null;
  domain: string | null;
  project_type: string | null;
  status: ProjectStatus;
  workflow_status?: WorkflowStatus;
  created_at: string;
  updated_at: string;
};

export type ProjectInput = {
  id: string;
  project_id: string;
  source: "ask_box" | "manual" | "import";
  raw_idea: string;
  domain_hint: string | null;
  created_by: string | null;
  created_at: string;
};

/** ChatGPT-style Idea Analyst turns (stored via idea_runs chat snapshots). */
export type IdeaChatMessage = {
  id: string;
  project_id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
};

export type ClarificationItem = {
  id: string;
  project_id: string;
  idea_run_id: string | null;
  sort_order: number;
  question: string;
  answer: string | null;
  required: boolean;
  created_at: string;
  answered_at: string | null;
};

export type ResearchBrief = {
  id: string;
  project_id: string;
  status: "draft" | "pending_approval" | "approved" | "rejected" | "superseded";
  title: string | null;
  body: Record<string, unknown>;
  based_on_input_id: string | null;
  based_on_run_id: string | null;
  approved_at: string | null;
  approved_by: string | null;
  created_at: string;
  updated_at: string;
};

export type ResearchBriefVersion = {
  id: string;
  brief_id: string;
  version: number;
  body: Record<string, unknown>;
  title: string | null;
  status: string;
  change_note: string | null;
  created_by: string | null;
  created_at: string;
};

export type ResearchQuestionSet = {
  id: string;
  project_id: string;
  brief_version_id: string | null;
  status: "draft" | "pending_approval" | "approved" | "rejected" | "superseded";
  based_on_run_id: string | null;
  approved_at: string | null;
  approved_by: string | null;
  created_at: string;
  updated_at: string;
};

export type ResearchQuestion = {
  id: string;
  project_id: string;
  set_version_id: string;
  sort_order: number;
  question: string;
  rationale: string | null;
  status: string;
  created_at: string;
};

export type AuditLog = {
  id: string;
  user_id: string | null;
  project_id: string | null;
  action: string;
  created_at: string;
};

export const WORKFLOW_STEPS = [
  { id: "idea", label: "Idea", stage: 2, href: "idea" },
  { id: "brief", label: "Brief", stage: 2, href: "brief" },
  { id: "questions", label: "Questions", stage: 2, href: "questions" },
  { id: "literature", label: "Literature", stage: 3, href: null },
  { id: "gaps", label: "Gaps", stage: 5, href: null },
  { id: "methods", label: "Methods", stage: 5, href: null },
  { id: "experiments", label: "Experiments", stage: 6, href: null },
  { id: "paper", label: "Paper", stage: 6, href: null },
] as const;

export function isWorkflowStepUnlocked(
  stepId: string,
  workflowStatus: WorkflowStatus | undefined,
): boolean {
  const status = workflowStatus || "overview";
  if (stepId === "idea") return true;
  if (stepId === "brief") {
    return [
      "clarifying",
      "brief_draft",
      "brief_approved",
      "questions_draft",
      "questions_approved",
    ].includes(status);
  }
  if (stepId === "questions") {
    return ["brief_approved", "questions_draft", "questions_approved"].includes(
      status,
    );
  }
  return false;
}
