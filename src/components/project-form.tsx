"use client";

import { useActionState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import type { ProjectActionState } from "@/lib/actions/projects";
import type { ResearchProject } from "@/lib/types";

export function ProjectForm({
  project,
  action,
  submitLabel,
}: {
  project?: ResearchProject;
  action: (
    prev: ProjectActionState,
    formData: FormData,
  ) => Promise<ProjectActionState>;
  submitLabel: string;
}) {
  const [state, formAction, pending] = useActionState(action, {} as ProjectActionState);

  return (
    <form action={formAction} className="mx-auto max-w-2xl space-y-5">
      {project ? <input type="hidden" name="id" value={project.id} /> : null}

      <div className="space-y-2">
        <Label htmlFor="title">Title</Label>
        <Input
          id="title"
          name="title"
          required
          defaultValue={project?.title || ""}
          placeholder="e.g. Fake Review Detection"
        />
      </div>

      <div className="space-y-2">
        <Label htmlFor="description">Description</Label>
        <Textarea
          id="description"
          name="description"
          defaultValue={project?.description || ""}
          placeholder="What research question or idea are you exploring?"
          rows={5}
        />
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        <div className="space-y-2">
          <Label htmlFor="domain">Domain</Label>
          <Input
            id="domain"
            name="domain"
            defaultValue={project?.domain || ""}
            placeholder="e.g. NLP, Computer Vision"
          />
        </div>
        <div className="space-y-2">
          <Label htmlFor="project_type">Project type</Label>
          <Input
            id="project_type"
            name="project_type"
            defaultValue={project?.project_type || ""}
            placeholder="e.g. thesis, course, personal"
          />
        </div>
      </div>

      <div className="space-y-2">
        <Label htmlFor="status">Status</Label>
        <select
          id="status"
          name="status"
          defaultValue={project?.status || "draft"}
          className="flex h-11 w-full rounded-xl border border-neutral-200 bg-white px-3.5 text-sm"
        >
          <option value="draft">Draft</option>
          <option value="active">Active</option>
          <option value="archived">Archived</option>
        </select>
      </div>

      {state.error ? (
        <p className="rounded-xl bg-red-50 px-3 py-2 text-sm text-red-700">
          {state.error}
        </p>
      ) : null}

      <Button type="submit" disabled={pending}>
        {pending ? "Saving…" : submitLabel}
      </Button>
    </form>
  );
}
