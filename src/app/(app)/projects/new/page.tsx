import Link from "next/link";
import { ProjectForm } from "@/components/project-form";
import { createProject } from "@/lib/actions/projects";

export default function NewProjectPage() {
  return (
    <div className="px-6 py-8">
      <div className="mx-auto mb-8 max-w-2xl">
        <Link
          href="/projects"
          className="text-sm text-neutral-600 hover:text-neutral-950"
        >
          ← My Projects
        </Link>
        <h1 className="mt-3 text-2xl font-bold tracking-tight">
          Create research project
        </h1>
        <p className="mt-1 text-sm text-neutral-600">
          Stage 1 saves your idea and metadata only — no AI analysis yet.
        </p>
      </div>
      <ProjectForm action={createProject} submitLabel="Create project" />
    </div>
  );
}
