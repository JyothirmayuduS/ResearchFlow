import Link from "next/link";
import { IntegrityCallout } from "@/components/integrity-callout";
import { WorkflowStatusBadge } from "@/components/workflow-status-badge";
import type { WorkflowStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

export function ProjectStageShell({
  projectId,
  projectTitle,
  title,
  workflowStatus,
  description,
  integrityNote,
  children,
  className,
}: {
  projectId: string;
  projectTitle: string;
  title: string;
  workflowStatus?: WorkflowStatus;
  description?: string;
  integrityNote?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("rf-workspace-stage relative px-5 py-6 md:px-8 md:py-8", className)}>
      <div
        className="rf-dot-grid pointer-events-none absolute inset-0 -z-0"
        aria-hidden
      />
      <div className="relative z-10 mx-auto w-full max-w-[1120px]">
        <nav className="mb-5 flex flex-wrap items-center gap-2 text-[13px] text-[var(--grey-777)]">
          <Link
            href={`/projects/${projectId}`}
            className="font-medium text-[var(--grey-666)] transition-colors hover:text-[var(--ink-primary)]"
          >
            ← {projectTitle}
          </Link>
        </nav>

        <header className="mb-6 border-b border-[var(--line-eee)] pb-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 flex-1">
              <p className="mb-1 text-[11px] font-semibold uppercase tracking-[0.12em] text-[var(--grey-888)]">
                Stage 2 · Idea Analyst
              </p>
              <h1 className="font-serif text-[clamp(1.75rem,3vw,2.25rem)] font-normal leading-tight tracking-tight text-[var(--ink-primary)]">
                {title}
              </h1>
              {description ? (
                <p className="mt-2 max-w-2xl text-[14px] leading-relaxed text-[var(--grey-666)]">
                  {description}
                </p>
              ) : null}
            </div>
            <WorkflowStatusBadge status={workflowStatus} className="shrink-0" />
          </div>
          {integrityNote ? (
            <IntegrityCallout className="mt-4 max-w-3xl">
              {integrityNote}
            </IntegrityCallout>
          ) : null}
        </header>

        {children}
      </div>
    </div>
  );
}