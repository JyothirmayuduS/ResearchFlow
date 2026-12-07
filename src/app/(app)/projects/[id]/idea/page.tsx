import Link from "next/link";
import { notFound } from "next/navigation";
import {
  ClarificationAnswersForm,
  SaveIdeaForm,
  StartClarificationForm,
} from "@/components/idea-forms";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import { Badge } from "@/components/ui/badge";
import {
  getLatestProjectInput,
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

  const latestInput = await getLatestProjectInput(id);
  const clarifications = await listClarifications(id);
  const initialIdea =
    latestInput?.raw_idea || project.description || "";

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
        <h1 className="text-3xl font-bold tracking-tight">Idea Analyst</h1>
        <Badge>{project.workflow_status || "overview"}</Badge>
      </div>
      <p className="mb-8 max-w-2xl text-sm text-neutral-600">
        One Idea Analyst module clarifies your idea before drafting a research brief.
        Outputs are provisional — not novelty claims or literature-backed findings.
      </p>

      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="idea"
      />

      <div className="grid gap-8 lg:grid-cols-2">
        <section className="rounded-2xl border border-neutral-200 bg-white p-6">
          <h2 className="mb-4 text-sm font-semibold">1. Capture idea</h2>
          <SaveIdeaForm
            projectId={project.id}
            initialIdea={initialIdea}
            domain={project.domain}
          />
        </section>

        <section className="rounded-2xl border border-neutral-200 bg-white p-6">
          <h2 className="mb-4 text-sm font-semibold">2. Clarification</h2>
          <StartClarificationForm projectId={project.id} />
          {clarifications.length ? (
            <div className="mt-6 border-t border-neutral-200 pt-6">
              <h3 className="mb-3 text-sm font-semibold">Answer questions</h3>
              <ClarificationAnswersForm
                projectId={project.id}
                items={clarifications}
              />
            </div>
          ) : (
            <p className="mt-4 text-sm text-neutral-500">
              Save an idea, then run Idea Analyst to generate clarification questions.
            </p>
          )}
        </section>
      </div>
    </div>
  );
}
