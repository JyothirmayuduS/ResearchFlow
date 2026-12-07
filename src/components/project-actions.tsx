"use client";

import { useTransition } from "react";
import { archiveProject, deleteProject } from "@/lib/actions/projects";
import { Button } from "@/components/ui/button";

export function ProjectActions({
  projectId,
  status,
}: {
  projectId: string;
  status: string;
}) {
  const [pending, start] = useTransition();

  return (
    <div className="flex flex-wrap gap-2">
      {status !== "archived" ? (
        <Button
          type="button"
          variant="outline"
          disabled={pending}
          onClick={() =>
            start(async () => {
              await archiveProject(projectId);
            })
          }
        >
          Archive
        </Button>
      ) : null}
      <Button
        type="button"
        variant="ghost"
        disabled={pending}
        className="text-red-700 hover:bg-red-50"
        onClick={() => {
          if (!confirm("Delete this project permanently?")) return;
          start(async () => {
            await deleteProject(projectId);
          });
        }}
      >
        Delete
      </Button>
    </div>
  );
}
