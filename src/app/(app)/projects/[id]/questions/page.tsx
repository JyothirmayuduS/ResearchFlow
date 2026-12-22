import Link from "next/link";
import { notFound } from "next/navigation";
import {
  GenerateQuestionsForm,
  QuestionsEditorForm,
} from "@/components/idea-forms";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import { Badge } from "@/components/ui/badge";
import {
  getLatestQuestionSet,
  getProject,
  listQuestionsForLatestSetVersion,
} from "@/lib/data";

export const maxDuration = 300;

export default async function ProjectQuestionsPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) notFound();

  const questionSet = await getLatestQuestionSet(id);
  const questions = questionSet
    ? await listQuestionsForLatestSetVersion(questionSet.id)
    : [];

  return (
    <div className="mx-auto w-full max-w-5xl px-6 py-8">
      <div className="mb-2">
        <Link
          href={`/projects/${project.id}`}
          className="text-sm text-neutral-600 hover:text-neutral-950"
        >
          ← {project.title}
        </Link>
      </div>

      <div className="mb-6 flex flex-wrap items-center gap-2">
        <h1 className="text-3xl font-bold tracking-tight">Research questions</h1>
        {questionSet ? (
          <Badge className="capitalize">{questionSet.status}</Badge>
        ) : null}
      </div>
      <p className="mb-8 max-w-2xl text-sm text-neutral-600">
        Advanced editor for research questions. Prefer drafting in{" "}
        <Link href={`/projects/${project.id}/idea`} className="font-semibold underline-offset-4 hover:underline">
          Idea Analyst chat
        </Link>
        . Literature search stays locked until a later stage.
      </p>

      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="questions"
      />

      {!questionSet || !questions.length ? (
        <section className="rounded-2xl border border-neutral-200 bg-white p-6 space-y-4">
          <p className="text-sm text-neutral-600">
            {project.workflow_status === "brief_approved" ||
            project.workflow_status === "questions_draft" ||
            project.workflow_status === "questions_approved"
              ? "Generate questions from your approved brief."
              : "Approve a research brief before generating questions."}
          </p>
          {project.workflow_status === "brief_approved" ||
          project.workflow_status === "questions_draft" ? (
            <GenerateQuestionsForm projectId={project.id} />
          ) : (
            <Link
              href={`/projects/${project.id}/brief`}
              className="inline-flex text-sm font-semibold underline-offset-4 hover:underline"
            >
              Go to research brief →
            </Link>
          )}
        </section>
      ) : (
        <section className="rounded-2xl border border-neutral-200 bg-white p-6">
          <QuestionsEditorForm
            projectId={project.id}
            questionSet={questionSet}
            questions={questions}
          />
        </section>
      )}
    </div>
  );
}
