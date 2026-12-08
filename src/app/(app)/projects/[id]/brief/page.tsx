import Link from "next/link";
import { notFound } from "next/navigation";
import {
  BriefEditorForm,
  GenerateQuestionsForm,
} from "@/components/idea-forms";
import { ProjectStageShell } from "@/components/project-stage-shell";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import { BriefBodySchema } from "@/lib/idea-contracts";
import { getLatestBrief, getProject } from "@/lib/data";

export default async function ProjectBriefPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) notFound();

  const brief = await getLatestBrief(id);
  const body = brief ? BriefBodySchema.safeParse(brief.body) : null;

  return (
    <ProjectStageShell
      projectId={project.id}
      projectTitle={project.title}
      title="Research brief"
      workflowStatus={project.workflow_status}
      description="Review and edit the structured brief, then approve. Approved versions are immutable snapshots."
      integrityNote="Reject to revise without losing history — approved briefs cannot be silently overwritten."
    >
      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="brief"
      />

      {!brief || !body?.success ? (
        <section className="rf-doc-panel max-w-2xl p-6">
          <p className="text-[14px] text-[var(--grey-666)]">
            No brief yet. Complete clarification on the Idea page, then generate a
            brief.
          </p>
          <Link
            href={`/projects/${project.id}/idea`}
            className="mt-4 inline-flex text-[13px] font-semibold text-[var(--accent-ai)] underline-offset-4 hover:underline"
          >
            Go to Idea Analyst →
          </Link>
        </section>
      ) : (
        <div className="space-y-6">
          <section className="rf-doc-panel p-5 md:p-6">
            <div className="rf-editor-field">
              <BriefEditorForm
                projectId={project.id}
                brief={brief}
                body={body.data}
              />
            </div>
          </section>
          {brief.status === "approved" ? (
            <section className="rf-doc-panel max-w-2xl p-5 md:p-6">
              <h2 className="rf-doc-section-title mb-2">Next step</h2>
              <p className="mb-4 text-[14px] text-[var(--grey-666)]">
                Generate candidate research questions from the approved brief.
              </p>
              <GenerateQuestionsForm projectId={project.id} />
            </section>
          ) : null}
        </div>
      )}
    </ProjectStageShell>
  );
}