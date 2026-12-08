import { notFound } from "next/navigation";
import { JuiceIdeaAnalystView } from "@/components/juice-workspace/juice-idea-analyst-view";
import type { JuiceHistoryItem } from "@/components/juice-workspace/juice-history-drawer";
import {
  getLatestBrief,
  getLatestProjectInput,
  getProject,
  listBriefVersions,
  listClarifications,
} from "@/lib/data";
import { WORKFLOW_STATUS_LABELS } from "@/lib/workflow-status";

export default async function ProjectIdeaPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) notFound();

  const latestInput = await getLatestProjectInput(id);
  const clarifications = await listClarifications(id);
  const initialIdea =
    latestInput?.raw_idea || project.description || "";

  const brief = await getLatestBrief(id);
  const briefVersions = brief ? await listBriefVersions(brief.id) : [];

  const historyItems: JuiceHistoryItem[] = [];
  if (clarifications.length) {
    historyItems.push({
      id: "clarify",
      title: `Clarifying (${WORKFLOW_STATUS_LABELS[project.workflow_status || "clarifying"]})`,
      time: "Current",
      description: `Generated ${clarifications.length} provisional scoping questions.`,
      active: true,
    });
  }
  if (latestInput) {
    historyItems.push({
      id: "idea",
      title: "Initial idea captured",
      time: new Date(latestInput.created_at).toLocaleString(),
      description: `Research idea saved for project “${project.title}”.`,
    });
  }
  for (const v of briefVersions.slice(0, 3)) {
    historyItems.push({
      id: v.id,
      title: `Brief v${v.version}`,
      time: new Date(v.created_at).toLocaleString(),
      description: v.change_note || v.title || "Brief version",
    });
  }

  return (
    <JuiceIdeaAnalystView
      projectId={project.id}
      projectTitle={project.title}
      workflowStatus={project.workflow_status}
      initialIdea={initialIdea}
      domain={project.domain}
      clarifications={clarifications}
      historyItems={historyItems}
    />
  );
}