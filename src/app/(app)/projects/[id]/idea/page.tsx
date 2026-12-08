import Link from "next/link";
import { notFound } from "next/navigation";
import {
  ClarificationAnswersForm,
  SaveIdeaForm,
  StartClarificationForm,
} from "@/components/idea-forms";
import { ProjectStageShell } from "@/components/project-stage-shell";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import {
  getLatestProjectInput,
  getProject,
  listClarifications,
} from "@/lib/data";
import { cn } from "@/lib/utils";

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
  const hasClarifications = clarifications.length > 0;

  return (
    <ProjectStageShell
      projectId={project.id}
      projectTitle={project.title}
      title="Idea Analyst"
      workflowStatus={project.workflow_status}
      description="Clarify your research idea before drafting a structured brief. You stay in control of every approval."
      integrityNote="Outputs here are provisional framing — not novelty claims or literature-backed findings until you verify evidence in later stages."
    >
      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="idea"
      />

      <div
        className={cn(
          "grid gap-6",
          hasClarifications
            ? "lg:grid-cols-[minmax(0,1fr)_minmax(280px,360px)] lg:items-start"
            : "max-w-3xl",
        )}
      >
        <section className="rf-doc-panel p-5 md:p-6">
          <h2 className="rf-doc-section-title mb-4">1 · Capture idea</h2>
          <div className="rf-editor-field">
            <SaveIdeaForm
              projectId={project.id}
              initialIdea={initialIdea}
              domain={project.domain}
            />
          </div>
        </section>

        <section
          className={cn(
            "rf-doc-panel p-5 md:p-6",
            hasClarifications && "lg:sticky lg:top-6",
          )}
        >
          <h2 className="rf-doc-section-title mb-4">2 · Clarification</h2>
          <StartClarificationForm
            projectId={project.id}
            hasClarifications={hasClarifications}
          />
          {hasClarifications ? (
            <div className="mt-6 border-t border-[var(--line-eee)] pt-6">
              <h3 className="mb-3 text-[13px] font-semibold text-[var(--ink-ui)]">
                Answer questions
              </h3>
              <div className="rf-editor-field">
                <ClarificationAnswersForm
                  projectId={project.id}
                  items={clarifications}
                />
              </div>
            </div>
          ) : (
            <p className="mt-3 text-[13px] leading-relaxed text-[var(--grey-888)]">
              Save your idea, then run Idea Analyst to generate focused clarification
              questions.
            </p>
          )}
        </section>
      </div>

      {hasClarifications ? (
        <p className="mt-6 text-center text-[12px] text-[var(--grey-aaa)] lg:hidden">
          <Link
            href={`/projects/${project.id}/brief`}
            className="font-medium text-[var(--grey-666)] underline-offset-4 hover:underline"
          >
            Continue to brief after clarifications →
          </Link>
        </p>
      ) : null}
    </ProjectStageShell>
  );
}