import Link from "next/link";
import { Lock } from "lucide-react";
import {
  WORKFLOW_STEPS,
  isWorkflowStepUnlocked,
  type WorkflowStatus,
} from "@/lib/types";
import { cn } from "@/lib/utils";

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
    <section className="mb-10">
      <div className="mb-3 flex flex-wrap items-end justify-between gap-2">
        <div>
          <h2 className="text-sm font-semibold">Research workflow</h2>
          <p className="mt-1 text-sm text-neutral-600">
            Stage 2 unlocks Idea Analyst → Brief → Questions with student approval.
            Literature and later steps stay locked.
          </p>
        </div>
        <Link
          href={`/projects/${projectId}/history`}
          className="text-sm font-medium text-neutral-700 underline-offset-4 hover:underline"
        >
          Version history
        </Link>
      </div>
      <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
        <li
          className={cn(
            "rounded-2xl border px-4 py-4",
            current === "overview"
              ? "border-neutral-950 bg-neutral-950 text-white"
              : "border-neutral-200 bg-white",
          )}
        >
          <Link href={`/projects/${projectId}`} className="block">
            <div
              className={cn(
                "text-xs font-medium uppercase tracking-wide",
                current === "overview" ? "text-neutral-300" : "text-neutral-500",
              )}
            >
              {current === "overview" ? "Current" : "Step"}
            </div>
            <div className="mt-1 font-semibold">Overview</div>
          </Link>
        </li>
        {WORKFLOW_STEPS.map((step) => {
          const unlocked = isWorkflowStepUnlocked(step.id, workflowStatus);
          const isCurrent = current === step.id;
          if (!unlocked || !step.href) {
            return (
              <li
                key={step.id}
                className="rounded-2xl border border-neutral-200 bg-neutral-50 px-4 py-4 text-neutral-400"
                title={
                  step.href
                    ? "Complete earlier Idea Analyst steps to unlock"
                    : `Unlocks in Stage ${step.stage}`
                }
              >
                <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide">
                  <Lock className="size-3.5" />
                  Locked
                </div>
                <div className="mt-1 font-semibold text-neutral-500">{step.label}</div>
                <p className="mt-1 text-xs">Stage {step.stage}+</p>
              </li>
            );
          }
          return (
            <li
              key={step.id}
              className={cn(
                "rounded-2xl border px-4 py-4",
                isCurrent
                  ? "border-neutral-950 bg-neutral-950 text-white"
                  : "border-neutral-200 bg-white hover:bg-neutral-50",
              )}
            >
              <Link href={`/projects/${projectId}/${step.href}`} className="block">
                <div
                  className={cn(
                    "text-xs font-medium uppercase tracking-wide",
                    isCurrent ? "text-neutral-300" : "text-neutral-500",
                  )}
                >
                  {isCurrent ? "Current" : "Open"}
                </div>
                <div className="mt-1 font-semibold">{step.label}</div>
              </Link>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
