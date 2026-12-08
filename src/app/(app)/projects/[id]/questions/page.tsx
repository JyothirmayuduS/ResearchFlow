import Link from "next/link";
import { notFound } from "next/navigation";
import {
  GenerateQuestionsForm,
  QuestionsEditorForm,
} from "@/components/idea-forms";
import { ProjectStageShell } from "@/components/project-stage-shell";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import {
  getLatestQuestionSet,
  getProject,
  listQuestionsForLatestSetVersion,
} from "@/lib/data";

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
    <ProjectStageShell
      projectId={project.id}
      projectTitle={project.title}
      title="Research questions"
      workflowStatus={project.workflow_status}
      description="Edit and approve research questions derived from your brief."
      integrityNote="Literature search and gap analysis stay locked until a later stage — questions here are still provisional until evidence-backed."
    >
      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="questions"
      />

      {!questionSet || !questions.length ? (
        <section className="rf-doc-panel max-w-2xl space-y-4 p-6">
          <p className="text-[14px] text-[var(--grey-666)]">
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
              className="inline-flex text-[13px] font-semibold text-[var(--accent-ai)] underline-offset-4 hover:underline"
            >
              Go to research brief →
            </Link>
          )}
        </section>
      ) : (
        <section className="rf-doc-panel p-5 md:p-6">
          <div className="rf-editor-field">
            <QuestionsEditorForm
              projectId={project.id}
              questionSet={questionSet}
              questions={questions}
            />
          </div>
        </section>
      )}
    </ProjectStageShell>
  );
}