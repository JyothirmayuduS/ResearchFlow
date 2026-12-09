import Link from "next/link";
import { Lock } from "lucide-react";
import {
  WORKFLOW_STEPS,
  isWorkflowStepUnlocked,
  type WorkflowStatus,
} from "@/lib/types";

const STAGE2 = WORKFLOW_STEPS.filter((s) => s.stage === 2);
const LATER = WORKFLOW_STEPS.filter((s) => s.stage > 2);

export function ProjectWorkflowNav({
  projectId,
  workflowStatus,
  current,
}: {
  projectId: string;
  workflowStatus?: WorkflowStatus;
  current: "overview" | "idea" | "brief" | "questions" | "history";
}) {
  return (
    <section className="rf-workflow" aria-label="Research workflow">
      <div className="rf-workflow-head">
        <h2>Research workflow</h2>
        <Link href={`/projects/${projectId}/history`}>Version history</Link>
      </div>

      <ol className="rf-pills">
        <li className={`rf-pill${current === "overview" ? " on" : ""}`}>
          <Link href={`/projects/${projectId}`}>Overview</Link>
        </li>
        {STAGE2.map((step) => {
          const unlocked = isWorkflowStepUnlocked(step.id, workflowStatus);
          const isCurrent = current === step.id;
          if (!unlocked || !step.href) {
            return (
              <li key={step.id} className="rf-pill locked" title="Complete earlier steps to unlock">
                <span>
                  <Lock strokeWidth={2} />
                  {step.label}
                </span>
              </li>
            );
          }
          return (
            <li key={step.id} className={`rf-pill${isCurrent ? " on" : ""}`}>
              <Link href={`/projects/${projectId}/${step.href}`}>{step.label}</Link>
            </li>
          );
        })}
      </ol>

      <div className="rf-later">
        Later
        {LATER.map((step) => (
          <span key={step.id}>{step.label}</span>
        ))}
      </div>
    </section>
  );
}
