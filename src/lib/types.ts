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

export type ResearchProject = {
  id: string;
  user_id: string;
  title: string;
  description: string | null;
  domain: string | null;
  project_type: string | null;
  status: ProjectStatus;
  created_at: string;
  updated_at: string;
};

export type AuditLog = {
  id: string;
  user_id: string | null;
  project_id: string | null;
  action: string;
  created_at: string;
};

export const WORKFLOW_STEPS = [
  { id: "idea", label: "Idea", stage: 2 },
  { id: "brief", label: "Brief", stage: 2 },
  { id: "literature", label: "Literature", stage: 3 },
  { id: "gaps", label: "Gaps", stage: 5 },
  { id: "methods", label: "Methods", stage: 5 },
  { id: "experiments", label: "Experiments", stage: 6 },
  { id: "paper", label: "Paper", stage: 6 },
] as const;
