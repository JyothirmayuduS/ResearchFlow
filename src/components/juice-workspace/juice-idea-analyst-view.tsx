"use client";

import { useState } from "react";
import {
  JuiceHistoryDrawer,
  type JuiceHistoryItem,
} from "@/components/juice-workspace/juice-history-drawer";
import {
  JuiceCaptureIdeaPanel,
  JuiceClarificationPanel,
  JuiceIdeaHeaderActions,
} from "@/components/juice-workspace/juice-idea-forms";
import { JuiceProjectTitleSync } from "@/components/juice-workspace/juice-workspace-context";
import { JuiceWorkflowRail } from "@/components/juice-workspace/juice-workflow-rail";
import { WORKFLOW_STATUS_LABELS } from "@/lib/workflow-status";
import type { ClarificationItem, WorkflowStatus } from "@/lib/types";

export function JuiceIdeaAnalystView({
  projectId,
  projectTitle,
  workflowStatus,
  initialIdea,
  domain,
  clarifications,
  historyItems,
}: {
  projectId: string;
  projectTitle: string;
  workflowStatus?: WorkflowStatus;
  initialIdea: string;
  domain: string | null;
  clarifications: ClarificationItem[];
  historyItems: JuiceHistoryItem[];
}) {
  const [historyOpen, setHistoryOpen] = useState(false);
  const statusKey = workflowStatus || "overview";
  const statusLabel = WORKFLOW_STATUS_LABELS[statusKey];

  return (
    <>
      <JuiceProjectTitleSync title={projectTitle} />
      <main className="workspace-content">
        <section className="page-header">
          <div>
            <div className="page-title-row">
              <h1 className="page-title">Idea Analyst</h1>
              <span className="status-pill">
                <span className="status-dot" />
                <span>{statusLabel}</span>
              </span>
              <span className="stage-chip">Project: {projectTitle} · Stage 2</span>
            </div>
          </div>
          <JuiceIdeaHeaderActions
            projectId={projectId}
            onOpenHistory={() => setHistoryOpen(true)}
          />
        </section>

        <div className="integrity-bar" role="note">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
            <path d="m9 12 2 2 4-4" />
          </svg>
          <span>
            <strong>Research integrity:</strong> One Idea Analyst module clarifies your idea
            before drafting a research brief. Outputs are provisional — not novelty claims
            or literature-backed findings.
          </span>
        </div>

        <JuiceWorkflowRail
          projectId={projectId}
          workflowStatus={workflowStatus}
          current="idea"
        />

        <section className="workspace-grid">
          <JuiceCaptureIdeaPanel
            projectId={projectId}
            initialIdea={initialIdea}
            domain={domain}
          />
          <JuiceClarificationPanel projectId={projectId} items={clarifications} />
        </section>
      </main>

      <JuiceHistoryDrawer
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        projectId={projectId}
        items={historyItems}
      />
    </>
  );
}