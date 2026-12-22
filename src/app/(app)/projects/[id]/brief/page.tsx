import Link from "next/link";
import { notFound } from "next/navigation";
import {
  BriefEditorForm,
  GenerateQuestionsForm,
} from "@/components/idea-forms";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import { Badge } from "@/components/ui/badge";
import { BriefBodySchema } from "@/lib/idea-contracts";
import { getLatestBrief, getProject } from "@/lib/data";

export const maxDuration = 300;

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
        <h1 className="text-3xl font-bold tracking-tight">Research brief</h1>
        {brief ? <Badge className="capitalize">{brief.status}</Badge> : null}
      </div>
      <p className="mb-8 max-w-2xl text-sm text-neutral-600">
        Advanced editor for the research brief. Prefer drafting and approving in{" "}
        <Link href={`/projects/${project.id}/idea`} className="font-semibold underline-offset-4 hover:underline">
          Idea Analyst chat
        </Link>{" "}
        (ChatGPT-style). Approved versions here stay immutable snapshots.
      </p>

      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="brief"
      />

      {!brief || !body?.success ? (
        <section className="rounded-2xl border border-neutral-200 bg-white p-6">
          <p className="text-sm text-neutral-600">
            No brief yet. Complete clarification on the Idea page, then generate a
            brief.
          </p>
          <Link
            href={`/projects/${project.id}/idea`}
            className="mt-4 inline-flex text-sm font-semibold underline-offset-4 hover:underline"
          >
            Go to Idea Analyst →
          </Link>
        </section>
      ) : (
        <div className="space-y-8">
          <section className="rounded-2xl border border-neutral-200 bg-white p-6">
            <BriefEditorForm
              projectId={project.id}
              brief={brief}
              body={body.data}
            />
          </section>
          {brief.status === "approved" ? (
            <section className="rounded-2xl border border-neutral-200 bg-white p-6">
              <h2 className="mb-3 text-sm font-semibold">Next: research questions</h2>
              <p className="mb-4 text-sm text-neutral-600">
                Generate candidate research questions from the approved brief.
              </p>
              <GenerateQuestionsForm projectId={project.id} />
            </section>
          ) : null}
        </div>
      )}
    </div>
  );
}
