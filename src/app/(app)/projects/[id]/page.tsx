import Link from "next/link";
import { notFound } from "next/navigation";
import { Lock } from "lucide-react";
import { getProject } from "@/lib/data";
import { Badge } from "@/components/ui/badge";
import { ProjectActions } from "@/components/project-actions";
import { WORKFLOW_STEPS } from "@/lib/types";

export default async function ProjectWorkspacePage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) {
    notFound();
  }

  return (
    <div className="mx-auto w-full max-w-5xl px-6 py-8">
      <div className="mb-2">
        <Link
          href="/projects"
          className="text-sm text-neutral-600 hover:text-neutral-950"
        >
          ← My Projects
        </Link>
      </div>

      <div className="mb-8 flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="mb-2 flex flex-wrap items-center gap-2">
            <Badge className="capitalize">{project.status}</Badge>
            {project.domain ? <Badge>{project.domain}</Badge> : null}
            {project.project_type ? (
              <Badge>{project.project_type}</Badge>
            ) : null}
          </div>
          <h1 className="text-3xl font-bold tracking-tight">{project.title}</h1>
          {project.description ? (
            <p className="mt-3 max-w-2xl text-sm leading-relaxed text-neutral-600">
              {project.description}
            </p>
          ) : null}
          <p className="mt-3 text-xs text-neutral-400">
            Updated {new Date(project.updated_at).toLocaleString()}
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <Link
            href={`/projects/${project.id}/edit`}
            className="inline-flex h-10 items-center rounded-full border border-neutral-300 bg-white px-5 text-sm font-semibold hover:bg-neutral-50"
          >
            Edit details
          </Link>
          <ProjectActions projectId={project.id} status={project.status} />
        </div>
      </div>

      <section className="mb-10">
        <h2 className="mb-3 text-sm font-semibold">Research workflow</h2>
        <p className="mb-4 text-sm text-neutral-600">
          Later stages unlock Idea Analyst, literature search, and evidence tools.
          Stage 1 keeps these steps locked.
        </p>
        <ol className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
          <li className="rounded-2xl border border-neutral-950 bg-neutral-950 px-4 py-4 text-white">
            <div className="text-xs font-medium uppercase tracking-wide text-neutral-300">
              Current
            </div>
            <div className="mt-1 font-semibold">Overview</div>
            <p className="mt-1 text-xs text-neutral-300">
              Project metadata &amp; ownership
            </p>
          </li>
          {WORKFLOW_STEPS.map((step) => (
            <li
              key={step.id}
              className="rounded-2xl border border-neutral-200 bg-neutral-50 px-4 py-4 text-neutral-400"
              title={`Unlocks in Stage ${step.stage}`}
            >
              <div className="flex items-center gap-1.5 text-xs font-medium uppercase tracking-wide">
                <Lock className="size-3.5" />
                Locked
              </div>
              <div className="mt-1 font-semibold text-neutral-500">
                {step.label}
              </div>
              <p className="mt-1 text-xs">Stage {step.stage}+</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="rounded-2xl border border-neutral-200 bg-white p-6">
        <h2 className="text-sm font-semibold">Workspace overview</h2>
        <dl className="mt-4 grid gap-4 sm:grid-cols-2">
          <div>
            <dt className="text-xs text-neutral-500">Title</dt>
            <dd className="text-sm font-medium">{project.title}</dd>
          </div>
          <div>
            <dt className="text-xs text-neutral-500">Status</dt>
            <dd className="text-sm font-medium capitalize">{project.status}</dd>
          </div>
          <div>
            <dt className="text-xs text-neutral-500">Domain</dt>
            <dd className="text-sm font-medium">{project.domain || "—"}</dd>
          </div>
          <div>
            <dt className="text-xs text-neutral-500">Type</dt>
            <dd className="text-sm font-medium">
              {project.project_type || "—"}
            </dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
