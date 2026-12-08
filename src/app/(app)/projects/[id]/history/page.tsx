import { notFound } from "next/navigation";
import { ProjectStageShell } from "@/components/project-stage-shell";
import { ProjectWorkflowNav } from "@/components/project-workflow";
import { Badge } from "@/components/ui/badge";
import {
  getLatestBrief,
  getLatestQuestionSet,
  getProject,
  listBriefVersions,
  listProjectApprovals,
  listQuestionsForLatestSetVersion,
} from "@/lib/data";

export default async function ProjectHistoryPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const project = await getProject(id);
  if (!project) notFound();

  const brief = await getLatestBrief(id);
  const briefVersions = brief ? await listBriefVersions(brief.id) : [];
  const questionSet = await getLatestQuestionSet(id);
  const questions = questionSet
    ? await listQuestionsForLatestSetVersion(questionSet.id)
    : [];
  const approvals = await listProjectApprovals(id);

  return (
    <ProjectStageShell
      projectId={project.id}
      projectTitle={project.title}
      title="Version history"
      workflowStatus={project.workflow_status}
      description="Approved artifacts are preserved as snapshots. Restoring creates a new draft."
      integrityNote="Approved history is never silently overwritten — every change is auditable."
    >
      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="history"
      />

      <div className="grid gap-6 lg:grid-cols-2">
        <section className="rf-doc-panel p-5 md:p-6">
          <h2 className="rf-doc-section-title mb-4">Brief versions</h2>
          {!briefVersions.length ? (
            <p className="text-[13px] text-[var(--grey-888)]">No brief versions yet.</p>
          ) : (
            <ul className="space-y-3">
              {briefVersions.map((v) => (
                <li
                  key={v.id}
                  className="rounded-xl border border-[var(--line-eee)] px-4 py-3"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold">v{v.version}</span>
                    <Badge className="capitalize">{v.status}</Badge>
                  </div>
                  <p className="mt-1 text-sm text-[var(--ink-ui)]">
                    {v.title || "Untitled brief"}
                  </p>
                  <p className="mt-1 text-xs text-[var(--grey-aaa)]">
                    {v.change_note || "—"} ·{" "}
                    {new Date(v.created_at).toLocaleString()}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="rf-doc-panel p-5 md:p-6">
          <h2 className="rf-doc-section-title mb-4">Question set</h2>
          {!questionSet ? (
            <p className="text-[13px] text-[var(--grey-888)]">No question set yet.</p>
          ) : (
            <div>
              <div className="mb-3 flex items-center gap-2">
                <Badge className="capitalize">{questionSet.status}</Badge>
                <span className="text-xs text-[var(--grey-aaa)]">
                  {questions.length} questions in latest version
                </span>
              </div>
              <ul className="space-y-2">
                {questions.map((q, i) => (
                  <li key={q.id} className="text-sm text-[var(--ink-ui)]">
                    <span className="font-medium">{i + 1}.</span> {q.question}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      <section className="rf-doc-panel mt-6 p-5 md:p-6">
        <h2 className="rf-doc-section-title mb-4">Approvals</h2>
        {!approvals.length ? (
          <p className="text-[13px] text-[var(--grey-888)]">No approval decisions yet.</p>
        ) : (
          <ul className="space-y-2">
            {approvals.map((a) => (
              <li
                key={a.id as string}
                className="flex flex-wrap items-center gap-2 text-sm"
              >
                <Badge className="capitalize">{String(a.decision)}</Badge>
                <span className="font-medium">{String(a.artifact_type)}</span>
                <span className="text-[var(--grey-aaa)]">
                  {new Date(String(a.created_at)).toLocaleString()}
                </span>
                {a.comment ? (
                  <span className="text-[var(--grey-666)]">— {String(a.comment)}</span>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </section>
    </ProjectStageShell>
  );
}