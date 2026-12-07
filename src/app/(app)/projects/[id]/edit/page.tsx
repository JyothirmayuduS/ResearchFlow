import Link from "next/link";
import { notFound } from "next/navigation";
import { ProjectForm } from "@/components/project-form";
import { updateProject } from "@/lib/actions/projects";
import { getProject } from "@/lib/data";

export default async function EditProjectPage({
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
    <div className="px-6 py-8">
      <div className="mx-auto mb-8 max-w-2xl">
        <Link
          href={`/projects/${project.id}`}
          className="text-sm text-neutral-600 hover:text-neutral-950"
        >
          ← Back to workspace
        </Link>
        <h1 className="mt-3 text-2xl font-bold tracking-tight">Edit project</h1>
      </div>
      <ProjectForm
        project={project}
        action={updateProject}
        submitLabel="Save changes"
      />
    </div>
  );
}
