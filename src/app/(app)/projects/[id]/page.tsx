import Link from "next/link";
import { notFound } from "next/navigation";
import { getProject } from "@/lib/data";
import { ProjectActions } from "@/components/project-actions";
import { ProjectWorkflowNav } from "@/components/project-workflow";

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
    <div className="rf-dash rf-overview">
      <div className="rf-overview-grid" aria-hidden="true" />
      <div className="rf-overview-wrap">
        <Link href="/projects" className="rf-back">
          ← My Projects
        </Link>

        <div className="rf-ov-header">
          <div>
            <div className="rf-kicker">Project workspace</div>
            <h1 className="rf-ov-title">{project.title}</h1>
            {project.description ? (
              <p className="rf-ov-desc">{project.description}</p>
            ) : (
              <p className="rf-ov-desc">
                Continue in Idea Analyst to clarify this idea and draft a research brief.
              </p>
            )}
            <div className="rf-meta-row">
              <span className="rf-status">
                <span className="rf-status-dot" />
                {project.status}
              </span>
              <span className="rf-chip">{project.workflow_status || "overview"}</span>
              {project.domain ? <span className="rf-chip">{project.domain}</span> : null}
              {project.project_type ? (
                <span className="rf-chip">{project.project_type}</span>
              ) : null}
              <span className="rf-chip">
                Updated {new Date(project.updated_at).toLocaleString()}
              </span>
            </div>
          </div>
          <div className="rf-ov-actions">
            <Link href={`/projects/${project.id}/idea`} className="rf-btn rf-btn-black">
              Open Idea Analyst
            </Link>
            <Link href={`/projects/${project.id}/edit`} className="rf-btn rf-btn-outline">
              Edit details
            </Link>
            <ProjectActions projectId={project.id} status={project.status} />
          </div>
        </div>

        <div className="rf-integrity">
          <p>
            <strong>Research integrity.</strong> Workspace metadata and Stage 2 framing are
            provisional until you approve a brief and gather evidence-backed sources.
          </p>
        </div>

        <ProjectWorkflowNav
          projectId={project.id}
          workflowStatus={project.workflow_status}
          current="overview"
        />

        <section className="rf-doc-panel">
          <h3>Workspace overview</h3>
          <dl className="rf-doc-grid">
            <div>
              <dt>Title</dt>
              <dd>{project.title}</dd>
            </div>
            <div>
              <dt>Status</dt>
              <dd>{project.status}</dd>
            </div>
            <div>
              <dt>Workflow</dt>
              <dd>{project.workflow_status || "overview"}</dd>
            </div>
            <div>
              <dt>Domain</dt>
              <dd>{project.domain || "—"}</dd>
            </div>
            <div>
              <dt>Type</dt>
              <dd>{project.project_type || "—"}</dd>
            </div>
          </dl>
        </section>
      </div>
    </div>
  );
}
