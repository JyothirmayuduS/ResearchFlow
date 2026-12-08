import {
  WORKFLOW_STATUS_LABELS,
  workflowStatusTone,
} from "@/lib/workflow-status";
import type { WorkflowStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

export function WorkflowStatusBadge({
  status,
  className,
}: {
  status?: WorkflowStatus;
  className?: string;
}) {
  const key = status || "overview";
  const tone = workflowStatusTone(status);

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold tracking-wide",
        tone === "active" &&
          "border border-[color-mix(in_srgb,var(--accent-ai)_35%,transparent)] bg-[color-mix(in_srgb,var(--accent-ai)_10%,white)] text-[var(--accent-ai)]",
        tone === "review" &&
          "border border-amber-200 bg-amber-50 text-amber-900",
        tone === "success" &&
          "border border-emerald-200 bg-emerald-50 text-emerald-900",
        tone === "neutral" &&
          "border border-[var(--line-eee)] bg-[var(--bg-f8f8f8)] text-[var(--grey-666)]",
        className,
      )}
    >
      {tone === "active" ? (
        <span
          className="size-1.5 shrink-0 rounded-full bg-[var(--accent-ai)]"
          aria-hidden
        />
      ) : null}
      {WORKFLOW_STATUS_LABELS[key]}
    </span>
  );
}