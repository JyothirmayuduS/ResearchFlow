import { notFound } from "next/navigation";
import type { JuiceHistoryItem } from "@/components/juice-workspace/juice-history-drawer";
import { JuiceIdeaChatWorkspace } from "@/components/juice-workspace/juice-idea-chat-workspace";
import { JuiceProjectTitleSync } from "@/components/juice-workspace/juice-workspace-context";
import { BriefBodySchema } from "@/lib/idea-contracts";
import {
  getLatestBrief,
  getLatestClarifySummary,
  getLatestProjectInput,
  getLatestQuestionSet,
  getProfile,
  getProject,
  listClarifications,
  listIdeaChatMessages,
  listProjectInputs,
  listQuestionsForLatestSetVersion,
} from "@/lib/data";

/** Server actions on this page wait for live FastAPI debate replies. Hobby max is 300s. */
export const maxDuration = 300;

export default async function ProjectIdeaPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) notFound();

  const [
    latestInput,
    projectInputs,
    chatMessages,
    clarifications,
    profile,
    clarifySummary,
    brief,
    questionSet,
  ] = await Promise.all([
    getLatestProjectInput(id),
    listProjectInputs(id),
    listIdeaChatMessages(id),
    listClarifications(id),
    getProfile(),
    getLatestClarifySummary(id),
    getLatestBrief(id),
    getLatestQuestionSet(id),
  ]);

  const questions = questionSet
    ? await listQuestionsForLatestSetVersion(questionSet.id)
    : [];

  const briefBody = brief ? BriefBodySchema.safeParse(brief.body) : null;

  const initialIdea = latestInput?.raw_idea || project.description || "";
  const studentName = profile?.full_name || profile?.email || "You";

  const historyItems: JuiceHistoryItem[] = [
    {
      id: "current",
      title: `v${clarifications.length ? 2 : 1} · ${project.workflow_status === "clarifying" ? "Clarifying (Current)" : "Idea (Current)"}`,
      time: "Current session",
      description:
        clarifications.length > 0
          ? `${clarifications.filter((c) => c.answer).length} replies in Idea Analyst chat`
          : "Idea coaching chat",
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
        projectInputs={projectInputs}
        chatMessages={chatMessages}
        clarifications={clarifications}
        clarifySummary={clarifySummary}
        studentName={studentName}
        historyItems={historyItems}
        brief={brief}
        briefBody={briefBody?.success ? briefBody.data : null}
        questionSet={questionSet}
        questions={questions}
      />
    </>
  );
}
