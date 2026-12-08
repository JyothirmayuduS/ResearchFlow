import Link from "next/link";
import {
  WORKFLOW_STEPS,
  isWorkflowStepUnlocked,
  type WorkflowStatus,
} from "@/lib/types";
import { WORKFLOW_STATUS_LABELS } from "@/lib/workflow-status";

const LOCK_SVG = (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
    <rect x="3" y="11" width="18" height="11" rx="2" />
    <path d="M7 11V7a5 5 0 0 1 10 0v4" />
  </svg>
);

export function JuiceWorkflowRail({
  projectId,
  workflowStatus,
  current,
}: {
  projectId: string;
  workflowStatus?: WorkflowStatus;
  current: "overview" | "idea" | "brief" | "questions" | "history";
}) {
  const status = workflowStatus || "overview";
  const ideaStageLabel =
    status === "clarifying"
      ? "Clarifying"
      : status === "idea_draft"
        ? "Draft"
        : WORKFLOW_STATUS_LABELS[status];

  const steps: {
    id: string;
    name: string;
    stage: string;
    href: string | null;
    locked: boolean;
    current: boolean;
    kicker: string;
    complete?: boolean;
  }[] = [
    {
      id: "overview",
      name: "Overview",
      stage: "Ready",
      href: `/projects/${projectId}`,
      locked: false,
      current: current === "overview",
      kicker: current === "overview" ? "Current" : "Step",
      complete: status !== "overview",
    },
    {
      id: "idea",
      name: "Idea",
      stage: ideaStageLabel,
      href: `/projects/${projectId}/idea`,
      locked: false,
      current: current === "idea",
      kicker: current === "idea" ? "Current" : "Open",
    },
    ...WORKFLOW_STEPS.filter((s) => s.id !== "idea").map((step) => {
      const unlocked = isWorkflowStepUnlocked(step.id, workflowStatus);
      return {
        id: step.id,
        name: step.label,
        stage: `Stage ${step.stage}${step.stage > 2 ? "+" : ""}`,
        href:
          unlocked && step.href ? `/projects/${projectId}/${step.href}` : null,
        locked: !unlocked || !step.href,
        current: current === step.id,
        kicker: unlocked && step.href ? "Open" : "Locked",
      };
    }),
  ];

  return (
    <section className="workflow-card" aria-label="Research workflow">
      <div className="workflow-top">
        <div className="workflow-heading">
          <h2 className="workflow-title">Research workflow</h2>
          <span className="workflow-sub">
            Stage 2 unlocks Idea Analyst → Brief → Questions with student approval.
            Literature and later steps stay locked.
          </span>
        </div>
        <span className="workflow-meta">Step 2 of 9</span>
      </div>

      <div className="workflow-rail">
        {steps.map((step) => {
          const nodeClass = [
            "step-node",
            step.current ? "current" : "",
            step.locked ? "locked" : "clickable",
          ]
            .filter(Boolean)
            .join(" ");

          const inner = (
            <>
              <span className="step-kicker">
                <span>{step.kicker}</span>
                {step.complete ? (
                  <svg viewBox="0 0 24 24" fill="none" stroke="#10b981" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                    <polyline points="20 6 9 17 4 12" />
                  </svg>
                ) : step.current ? (
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                    <circle cx="12" cy="12" r="4" fill="currentColor" />
                  </svg>
                ) : step.locked ? (
                  LOCK_SVG
                ) : null}
              </span>
              <span className="step-name">{step.name}</span>
              <span className="step-stage">{step.stage}</span>
            </>
          );

          if (step.locked || !step.href) {
            return (
              <div key={step.id} className={nodeClass} aria-disabled="true">
                {inner}
              </div>
            );
          }
          if (step.current) {
            return (
              <div key={step.id} className={nodeClass} aria-current="step">
                {inner}
              </div>
            );
          }
          return (
            <Link key={step.id} href={step.href} className={nodeClass}>
              {inner}
            </Link>
          );
        })}
      </div>
    </section>
  );
}