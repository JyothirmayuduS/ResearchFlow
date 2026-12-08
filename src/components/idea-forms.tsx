"use client";

import { useActionState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import {
  approveBrief,
  approveQuestions,
  generateBrief,
  generateQuestions,
  rejectBrief,
  rejectQuestions,
  saveIdea,
  startClarification,
  submitClarificationAnswers,
  updateBriefDraft,
  updateQuestionsDraft,
  type IdeaActionState,
} from "@/lib/actions/idea";
import type {
  ClarificationItem,
  ResearchBrief,
  ResearchQuestion,
  ResearchQuestionSet,
} from "@/lib/types";
import type { BriefBody } from "@/lib/idea-contracts";

function Feedback({ state }: { state: IdeaActionState }) {
  if (state.error) {
    return (
      <p className="rounded-lg border border-red-200/80 bg-red-50 px-3 py-2.5 text-[13px] text-red-800">
        {state.error}
      </p>
    );
  }
  if (state.success) {
    return (
      <p className="rounded-lg border border-emerald-200/80 bg-emerald-50 px-3 py-2.5 text-[13px] text-emerald-900">
        {state.success}
      </p>
    );
  }
  return null;
}

export function SaveIdeaForm({
  projectId,
  initialIdea,
  domain,
}: {
  projectId: string;
  initialIdea: string;
  domain: string | null;
}) {
  const [state, action, pending] = useActionState(saveIdea, {} as IdeaActionState);
  return (
    <form action={action} className="space-y-4">
      <input type="hidden" name="project_id" value={projectId} />
      <div>
        <label className="mb-1.5 block text-sm font-medium">Research idea</label>
        <Textarea
          name="raw_idea"
          defaultValue={initialIdea}
          required
          className="min-h-[140px]"
          placeholder="Describe the research idea you want to develop…"
        />
      </div>
      <div>
        <label className="mb-1.5 block text-sm font-medium">Domain hint (optional)</label>
        <Input name="domain_hint" defaultValue={domain || ""} placeholder="e.g. NLP" />
      </div>
      <Feedback state={state} />
      <Button type="submit" disabled={pending}>
        {pending ? "Saving…" : "Save idea"}
      </Button>
    </form>
  );
}

export function StartClarificationForm({
  projectId,
  hasClarifications = false,
}: {
  projectId: string;
  hasClarifications?: boolean;
}) {
  const [state, action, pending] = useActionState(
    startClarification,
    {} as IdeaActionState,
  );
  return (
    <form action={action} className="space-y-3">
      <input type="hidden" name="project_id" value={projectId} />
      {hasClarifications && !state.error ? (
        <p className="rounded-lg border border-emerald-200/80 bg-emerald-50/90 px-3 py-2.5 text-[13px] font-medium text-emerald-900">
          Clarification questions are ready — answer below to continue.
        </p>
      ) : null}
      <Feedback state={state} />
      <Button type="submit" variant={hasClarifications ? "outline" : "default"} disabled={pending}>
        {pending
          ? "Running Idea Analyst…"
          : hasClarifications
            ? "Regenerate clarifications"
            : "Run Idea Analyst"}
      </Button>
    </form>
  );
}

export function ClarificationAnswersForm({
  projectId,
  items,
}: {
  projectId: string;
  items: ClarificationItem[];
}) {
  const [state, action, pending] = useActionState(
    submitClarificationAnswers,
    {} as IdeaActionState,
  );
  const [briefState, briefAction, briefPending] = useActionState(
    generateBrief,
    {} as IdeaActionState,
  );

  return (
    <div className="space-y-6">
      <form action={action} className="space-y-4">
        <input type="hidden" name="project_id" value={projectId} />
        {items.map((item) => (
          <div key={item.id}>
            <label className="mb-1.5 block text-sm font-medium">
              {item.question}
              {item.required ? (
                <span className="text-red-600"> *</span>
              ) : (
                <span className="text-neutral-400"> (optional)</span>
              )}
            </label>
            <Textarea
              name={`answer_${item.id}`}
              defaultValue={item.answer || ""}
              required={item.required}
              className="min-h-[88px]"
            />
          </div>
        ))}
        <Feedback state={state} />
        <Button type="submit" variant="outline" disabled={pending}>
          {pending ? "Saving…" : "Save answers"}
        </Button>
      </form>

      <form action={briefAction} className="space-y-3 border-t border-neutral-200 pt-4">
        <input type="hidden" name="project_id" value={projectId} />
        <p className="text-sm text-neutral-600">
          After answers are saved, generate a structured research brief for review.
        </p>
        <Feedback state={briefState} />
        <Button type="submit" disabled={briefPending}>
          {briefPending ? "Generating brief…" : "Generate research brief"}
        </Button>
      </form>
    </div>
  );
}

export function BriefEditorForm({
  projectId,
  brief,
  body,
}: {
  projectId: string;
  brief: ResearchBrief;
  body: BriefBody;
}) {
  const [editState, editAction, editPending] = useActionState(
    updateBriefDraft,
    {} as IdeaActionState,
  );
  const [approveState, approveAction, approvePending] = useActionState(
    approveBrief,
    {} as IdeaActionState,
  );
  const [rejectState, rejectAction, rejectPending] = useActionState(
    rejectBrief,
    {} as IdeaActionState,
  );
  const locked = brief.status === "approved";

  return (
    <div className="space-y-6">
      <form action={editAction} className="space-y-4">
        <input type="hidden" name="project_id" value={projectId} />
        <input type="hidden" name="brief_id" value={brief.id} />
        <div>
          <label className="mb-1.5 block text-sm font-medium">Title</label>
          <Input name="title" defaultValue={brief.title || ""} required disabled={locked} />
        </div>
        {(
          [
            ["problem", "Problem", body.problem],
            ["motivation", "Motivation", body.motivation],
            ["scope", "Scope", body.scope],
          ] as const
        ).map(([name, label, value]) => (
          <div key={name}>
            <label className="mb-1.5 block text-sm font-medium">{label}</label>
            <Textarea
              name={name}
              defaultValue={value}
              className="min-h-[88px]"
              disabled={locked}
            />
          </div>
        ))}
        {(
          [
            ["assumptions", "Assumptions (one per line)", body.assumptions],
            ["constraints", "Constraints (one per line)", body.constraints],
            [
              "candidate_directions",
              "Candidate directions (one per line)",
              body.candidate_directions,
            ],
            ["risks", "Risks (one per line)", body.risks],
            ["open_questions", "Open questions (one per line)", body.open_questions],
          ] as const
        ).map(([name, label, values]) => (
          <div key={name}>
            <label className="mb-1.5 block text-sm font-medium">{label}</label>
            <Textarea
              name={name}
              defaultValue={values.join("\n")}
              className="min-h-[88px]"
              disabled={locked}
            />
          </div>
        ))}
        <Feedback state={editState} />
        {!locked ? (
          <Button type="submit" variant="outline" disabled={editPending}>
            {editPending ? "Saving…" : "Save draft version"}
          </Button>
        ) : null}
      </form>

      <div className="grid gap-4 border-t border-neutral-200 pt-4 sm:grid-cols-2">
        <form action={approveAction} className="space-y-3">
          <input type="hidden" name="project_id" value={projectId} />
          <input type="hidden" name="brief_id" value={brief.id} />
          <Input name="comment" placeholder="Approval note (optional)" />
          <Feedback state={approveState} />
          <Button type="submit" disabled={approvePending || locked}>
            {locked ? "Approved" : approvePending ? "Approving…" : "Approve brief"}
          </Button>
        </form>
        <form action={rejectAction} className="space-y-3">
          <input type="hidden" name="project_id" value={projectId} />
          <input type="hidden" name="brief_id" value={brief.id} />
          <Input name="comment" placeholder="Rejection / revise note (optional)" />
          <Feedback state={rejectState} />
          <Button type="submit" variant="outline" disabled={rejectPending}>
            {rejectPending ? "Rejecting…" : "Reject / revise"}
          </Button>
        </form>
      </div>
    </div>
  );
}

export function GenerateQuestionsForm({ projectId }: { projectId: string }) {
  const [state, action, pending] = useActionState(
    generateQuestions,
    {} as IdeaActionState,
  );
  return (
    <form action={action} className="space-y-3">
      <input type="hidden" name="project_id" value={projectId} />
      <Feedback state={state} />
      <Button type="submit" disabled={pending}>
        {pending ? "Generating…" : "Generate research questions"}
      </Button>
    </form>
  );
}

export function QuestionsEditorForm({
  projectId,
  questionSet,
  questions,
}: {
  projectId: string;
  questionSet: ResearchQuestionSet;
  questions: ResearchQuestion[];
}) {
  const [editState, editAction, editPending] = useActionState(
    updateQuestionsDraft,
    {} as IdeaActionState,
  );
  const [approveState, approveAction, approvePending] = useActionState(
    approveQuestions,
    {} as IdeaActionState,
  );
  const [rejectState, rejectAction, rejectPending] = useActionState(
    rejectQuestions,
    {} as IdeaActionState,
  );
  const locked = questionSet.status === "approved";

  return (
    <div className="space-y-6">
      <form action={editAction} className="space-y-4">
        <input type="hidden" name="project_id" value={projectId} />
        <input type="hidden" name="question_set_id" value={questionSet.id} />
        <input type="hidden" name="question_count" value={questions.length} />
        {questions.map((q, index) => (
          <div key={q.id} className="rounded-2xl border border-neutral-200 p-4">
            <label className="mb-1.5 block text-sm font-medium">
              Question {index + 1}
            </label>
            <Textarea
              name={`question_${index}`}
              defaultValue={q.question}
              className="min-h-[72px]"
              disabled={locked}
            />
            <label className="mb-1.5 mt-3 block text-sm font-medium">Rationale</label>
            <Textarea
              name={`rationale_${index}`}
              defaultValue={q.rationale || ""}
              className="min-h-[64px]"
              disabled={locked}
            />
          </div>
        ))}
        <Feedback state={editState} />
        {!locked ? (
          <Button type="submit" variant="outline" disabled={editPending}>
            {editPending ? "Saving…" : "Save draft version"}
          </Button>
        ) : null}
      </form>

      <div className="grid gap-4 border-t border-neutral-200 pt-4 sm:grid-cols-2">
        <form action={approveAction} className="space-y-3">
          <input type="hidden" name="project_id" value={projectId} />
          <input type="hidden" name="question_set_id" value={questionSet.id} />
          <Input name="comment" placeholder="Approval note (optional)" />
          <Feedback state={approveState} />
          <Button type="submit" disabled={approvePending || locked}>
            {locked
              ? "Approved"
              : approvePending
                ? "Approving…"
                : "Approve questions"}
          </Button>
        </form>
        <form action={rejectAction} className="space-y-3">
          <input type="hidden" name="project_id" value={projectId} />
          <input type="hidden" name="question_set_id" value={questionSet.id} />
          <Input name="comment" placeholder="Rejection / revise note (optional)" />
          <Feedback state={rejectState} />
          <Button type="submit" variant="outline" disabled={rejectPending}>
            {rejectPending ? "Rejecting…" : "Reject / revise"}
          </Button>
        </form>
      </div>
    </div>
  );
}
