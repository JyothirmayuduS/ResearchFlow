"use client";

import { useTransition } from "react";
import { archiveProject, deleteProject } from "@/lib/actions/projects";

export function ProjectActions({
  projectId,
  status,
}: {
  projectId: string;
  status: string;
}) {
  const [pending, start] = useTransition();

  return (
    <>
      {status !== "archived" ? (
        <button
          type="button"
          className="rf-btn rf-btn-outline"
          disabled={pending}
          onClick={() =>
            start(async () => {
              await archiveProject(projectId);
            })
          }
        >
          Archive
        </button>
      ) : null}
      <button
        type="button"
        className="rf-btn rf-btn-danger"
        disabled={pending}
        onClick={() => {
          if (!confirm("Delete this project permanently?")) return;
          start(async () => {
            await deleteProject(projectId);
          });
        }}
      >
        Delete
      </button>
    </>
  );
}
