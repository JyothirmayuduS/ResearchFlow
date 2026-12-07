import Link from "next/link";
import { notFound } from "next/navigation";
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
    <div className="mx-auto w-full max-w-5xl px-6 py-8">
      <div className="mb-2">
        <Link
          href={`/projects/${project.id}`}
          className="text-sm text-neutral-600 hover:text-neutral-950"
        >
          ← {project.title}
        </Link>
      </div>

      <h1 className="mb-2 text-3xl font-bold tracking-tight">Version history</h1>
      <p className="mb-8 max-w-2xl text-sm text-neutral-600">
        Approved artifacts are preserved as snapshots. Restoring creates a new draft —
        approved history is never silently overwritten.
      </p>

      <ProjectWorkflowNav
        projectId={project.id}
        workflowStatus={project.workflow_status}
        current="history"
      />

      <div className="grid gap-8 lg:grid-cols-2">
        <section className="rounded-2xl border border-neutral-200 bg-white p-6">
          <h2 className="mb-4 text-sm font-semibold">Brief versions</h2>
          {!briefVersions.length ? (
            <p className="text-sm text-neutral-500">No brief versions yet.</p>
          ) : (
            <ul className="space-y-3">
              {briefVersions.map((v) => (
                <li
                  key={v.id}
                  className="rounded-xl border border-neutral-200 px-4 py-3"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold">v{v.version}</span>
                    <Badge className="capitalize">{v.status}</Badge>
                  </div>
                  <p className="mt-1 text-sm text-neutral-700">
                    {v.title || "Untitled brief"}
                  </p>
                  <p className="mt-1 text-xs text-neutral-400">
                    {v.change_note || "—"} ·{" "}
                    {new Date(v.created_at).toLocaleString()}
                  </p>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="rounded-2xl border border-neutral-200 bg-white p-6">
          <h2 className="mb-4 text-sm font-semibold">Question set</h2>
          {!questionSet ? (
            <p className="text-sm text-neutral-500">No question set yet.</p>
          ) : (
            <div>
              <div className="mb-3 flex items-center gap-2">
                <Badge className="capitalize">{questionSet.status}</Badge>
                <span className="text-xs text-neutral-400">
                  {questions.length} questions in latest version
                </span>
              </div>
              <ul className="space-y-2">
                {questions.map((q, i) => (
                  <li key={q.id} className="text-sm text-neutral-700">
                    <span className="font-medium">{i + 1}.</span> {q.question}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>
      </div>

      <section className="mt-8 rounded-2xl border border-neutral-200 bg-white p-6">
        <h2 className="mb-4 text-sm font-semibold">Approvals</h2>
        {!approvals.length ? (
          <p className="text-sm text-neutral-500">No approval decisions yet.</p>
        ) : (
          <ul className="space-y-2">
            {approvals.map((a) => (
              <li
                key={a.id as string}
                className="flex flex-wrap items-center gap-2 text-sm"
              >
                <Badge className="capitalize">{String(a.decision)}</Badge>
                <span className="font-medium">{String(a.artifact_type)}</span>
                <span className="text-neutral-400">
                  {new Date(String(a.created_at)).toLocaleString()}
                </span>
                {a.comment ? (
                  <span className="text-neutral-600">— {String(a.comment)}</span>
                ) : null}
              </li>
            ))}
          </ul>
        )}
      </section>
    </div>
  );
}
