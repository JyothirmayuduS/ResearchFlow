import { notFound } from "next/navigation";
import type { JuiceHistoryItem } from "@/components/juice-workspace/juice-history-drawer";
import { JuiceIdeaChatWorkspace } from "@/components/juice-workspace/juice-idea-chat-workspace";
import { JuiceProjectTitleSync } from "@/components/juice-workspace/juice-workspace-context";
import {
  getLatestProjectInput,
  getProfile,
  getProject,
  listClarifications,
} from "@/lib/data";

export default async function ProjectIdeaPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) notFound();

  const [latestInput, clarifications, profile] = await Promise.all([
    getLatestProjectInput(id),
    listClarifications(id),
    getProfile(),
  ]);

  const initialIdea =
    latestInput?.raw_idea || project.description || "";
  const studentName = profile?.full_name || profile?.email || "You";

  const historyItems: JuiceHistoryItem[] = [
    {
      id: "current",
      title: `v${clarifications.length ? 2 : 1} · ${project.workflow_status === "clarifying" ? "Clarifying (Current)" : "Idea (Current)"}`,
      time: "Current session",
      description:
        clarifications.length > 0
          ? `${clarifications.filter((c) => c.answer).length} answers saved · Idea Analyst chat`
          : "Initial idea capture in Idea Analyst chat",
      active: true,
    },
    {
      id: "history",
      title: "Full audit trail",
      time: "",
      description: "Open version history for brief and approval records.",
    },
  ];

  return (
    <>
      <JuiceProjectTitleSync title={project.title} />
      <JuiceIdeaChatWorkspace
        project={project}
        initialIdea={initialIdea}
        clarifications={clarifications}
        studentName={studentName}
        historyItems={historyItems}
      />
    </>
  );
}