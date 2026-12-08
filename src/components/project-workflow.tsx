import Link from "next/link";
import { Lock } from "lucide-react";
import {
  WORKFLOW_STEPS,
  isWorkflowStepUnlocked,
  type WorkflowStatus,
} from "@/lib/types";
import { cn } from "@/lib/utils";

const STAGE2_NAV = [
  { id: "overview" as const, label: "Overview", href: null as string | null },
  ...WORKFLOW_STEPS.filter((s) => s.stage === 2 && s.href).map((s) => ({
    id: s.id as "idea" | "brief" | "questions",
    label: s.label,
    href: s.href as string,
  })),
];

const LATER_STEPS = WORKFLOW_STEPS.filter((s) => s.stage > 2);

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
    <section className="mb-8">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <h2 className="text-[12px] font-semibold uppercase tracking-[0.1em] text-[var(--grey-888)]">
          Research workflow
        </h2>
        <Link
          href={`/projects/${projectId}/history`}
          className={cn(
            "text-[13px] font-medium text-[var(--grey-666)] underline-offset-4 hover:text-[var(--ink-primary)] hover:underline",
            current === "history" && "text-[var(--ink-primary)] underline",
          )}
        >
          Version history
        </Link>
      </div>

      <nav
        aria-label="Stage 2 workflow"
        className="flex flex-wrap items-center gap-1 rounded-xl border border-[var(--line-eee)] bg-[var(--bg-fcfcfc)] p-1"
      >
        {STAGE2_NAV.map((step) => {
          const isOverview = step.id === "overview";
          const unlocked = isOverview
            ? true
            : isWorkflowStepUnlocked(step.id, workflowStatus);
          const isCurrent = current === step.id;
          const href = isOverview
            ? `/projects/${projectId}`
            : unlocked && step.href
              ? `/projects/${projectId}/${step.href}`
              : null;

          const pill = (
            <span
              className={cn(
                "inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-[13px] font-medium transition-colors",
                isCurrent &&
                  "bg-[var(--ink-primary)] text-white shadow-[var(--shadow-card)]",
                !isCurrent && unlocked && "text-[var(--ink-ui)] hover:bg-white",
                !isCurrent &&
                  !unlocked &&
                  "cursor-not-allowed text-[var(--grey-aaa)]",
              )}
            >
              {!unlocked && !isOverview ? (
                <Lock className="size-3.5 shrink-0" aria-hidden />
              ) : null}
              {step.label}
            </span>
          );

          return href ? (
            <Link
              key={step.id}
              href={href}
              className="block"
              aria-current={isCurrent ? "page" : undefined}
            >
              {pill}
            </Link>
          ) : (
            <span key={step.id} title="Complete earlier steps to unlock">
              {pill}
            </span>
          );
        })}
      </nav>

      <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
        <span className="mr-1 text-[11px] font-medium text-[var(--grey-aaa)]">
          Later
        </span>
        {LATER_STEPS.map((step) => (
          <span
            key={step.id}
            className="inline-flex items-center gap-1 rounded-md border border-[var(--line-eee)] bg-white px-2 py-0.5 text-[11px] font-medium text-[var(--grey-aaa)]"
            title={`Unlocks in Stage ${step.stage}`}
          >
            <Lock className="size-3" aria-hidden />
            {step.label}
          </span>
        ))}
      </div>
    </section>
  );
}