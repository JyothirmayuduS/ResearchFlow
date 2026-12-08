"use client";

import Link from "next/link";
import { useActionState, useEffect, useMemo, useState } from "react";
import {
  generateBrief,
  saveIdea,
  startClarification,
  submitClarificationAnswers,
  type IdeaActionState,
} from "@/lib/actions/idea";
import type { ClarificationItem } from "@/lib/types";

function JuiceFeedback({ state }: { state: IdeaActionState }) {
  if (state.error) {
    return (
      <p className="ready-banner" style={{ background: "#fef2f2", borderColor: "#fecaca", color: "#991b1b" }}>
        {state.error}
      </p>
    );
  }
  if (state.success) {
    return (
      <p className="ready-banner">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
          <polyline points="22 4 12 14.01 9 11.01" />
        </svg>
        <div>
          <div className="ready-banner-title">{state.success}</div>
        </div>
      </p>
    );
  }
  return null;
}

export function JuiceCaptureIdeaPanel({
  projectId,
  initialIdea,
  domain,
}: {
  projectId: string;
  initialIdea: string;
  domain: string | null;
}) {
  const [state, action, pending] = useActionState(saveIdea, {} as IdeaActionState);
  const [text, setText] = useState(initialIdea);
  const [saveStatus, setSaveStatus] = useState("Saved");

  const words = useMemo(
    () => text.trim().split(/\s+/).filter(Boolean).length,
    [text],
  );

  useEffect(() => {
    if (state.success) setSaveStatus("Saved just now");
  }, [state.success]);

  return (
    <article className="panel-card">
      <JuiceForm action={action}>
        <input type="hidden" name="project_id" value={projectId} />
        <input type="hidden" name="domain_hint" value={domain || ""} />

        <div className="panel-header">
          <div className="panel-title-wrap">
            <span className="step-num">1</span>
            <h2 className="panel-title">Capture idea</h2>
          </div>
          <span className="panel-meta">{saveStatus}</span>
        </div>

        <div className="panel-body">
          <JuiceFeedback state={state} />
          <div>
            <label className="field-label" htmlFor="ideaInput">
              <span>Research idea</span>
              <span className="field-hint">Editable draft</span>
            </label>
            <textarea
              id="ideaInput"
              name="raw_idea"
              className="idea-textarea"
              required
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                setSaveStatus("Unsaved edits");
              }}
              placeholder="Describe the problem you want to investigate..."
            />
          </div>

          <div className="extracted-signals">
            <div className="signals-title">Provisional scope signals</div>
            <div className="signal-tags">
              {domain ? (
                <span className="tag-pill">
                  <span>Domain:</span> {domain}
                </span>
              ) : null}
              <span className="tag-pill">
                <span>Evidence:</span> Unverified (Stage 2)
              </span>
            </div>
          </div>
        </div>

        <div className="panel-footer">
          <span className="word-count">
            {words} {words === 1 ? "word" : "words"}
          </span>
          <button className="btn-pill btn-outline" type="submit" disabled={pending}>
            {pending ? "Saving…" : "Update & re-analyze"}
          </button>
        </div>
      </JuiceForm>
    </article>
  );
}

export function JuiceClarificationPanel({
  projectId,
  items,
}: {
  projectId: string;
  items: ClarificationItem[];
}) {
  const hasItems = items.length > 0;
  const [runState, runAction, runPending] = useActionState(
    startClarification,
    {} as IdeaActionState,
  );
  const [answerState, answerAction, answerPending] = useActionState(
    submitClarificationAnswers,
    {} as IdeaActionState,
  );
  const [briefState, briefAction, briefPending] = useActionState(
    generateBrief,
    {} as IdeaActionState,
  );

  const answered = items.filter((i) => (i.answer || "").trim().length > 0).length;

  return (
    <article className="panel-card">
      <div className="panel-header">
        <div className="panel-title-wrap">
          <span className="step-num">2</span>
          <h2 className="panel-title">Clarification</h2>
        </div>
        <span className="panel-meta">
          {hasItems ? `${answered} of ${items.length} answered` : "Not started"}
        </span>
      </div>

      <div className="panel-body">
        {!hasItems ? (
          <>
            <p className="question-prompt">
              Save your idea, then run Idea Analyst to generate focused clarification
              questions.
            </p>
            <form action={runAction} className="panel-body" style={{ padding: 0 }}>
              <input type="hidden" name="project_id" value={projectId} />
              <JuiceFeedback state={runState} />
              <button className="btn-pill btn-black" type="submit" disabled={runPending}>
                {runPending ? "Running Idea Analyst…" : "Run Idea Analyst"}
              </button>
            </form>
          </>
        ) : (
          <>
            <div className="ready-banner" role="status">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14" />
                <polyline points="22 4 12 14.01 9 11.01" />
              </svg>
              <div>
                <div className="ready-banner-title">Clarification questions ready.</div>
                <div className="ready-banner-copy">
                  Answer these targeted scoping questions so ResearchFlow can structure a
                  grounded research brief for your approval.
                </div>
              </div>
            </div>

            <JuiceFeedback state={runState} />
            <form action={runAction}>
              <input type="hidden" name="project_id" value={projectId} />
              <button className="btn-pill btn-ghost" type="submit" disabled={runPending} style={{ marginBottom: 12 }}>
                {runPending ? "Regenerating…" : "Regenerate clarifications"}
              </button>
            </form>

            <JuiceFeedback state={answerState} />
            <JuiceFeedback state={briefState} />

            <form action={answerAction} className="question-list">
              <input type="hidden" name="project_id" value={projectId} />
              {items.map((item, index) => (
                <LabelledQuestion key={item.id} item={item} index={index} />
              ))}
              <button className="btn-pill btn-outline" type="submit" disabled={answerPending}>
                {answerPending ? "Saving…" : "Save answers"}
              </button>
            </form>
          </>
        )}
      </div>

      {hasItems ? (
        <JuiceForm action={briefAction} className="panel-footer">
          <input type="hidden" name="project_id" value={projectId} />
          <span className="word-count">
            Provisional scoping · Student approval required before Stage 3
          </span>
          <button className="btn-pill btn-black" type="submit" disabled={briefPending}>
            {briefPending ? "Generating…" : "Save answers & Draft Brief →"}
          </button>
        </JuiceForm>
      ) : null}
    </article>
  );
}

function LabelledQuestion({
  item,
  index,
}: {
  item: ClarificationItem;
  index: number;
}) {
  return (
    <div className="question-item">
      <div className="question-head">
        <label className="question-label" htmlFor={`clarify-${item.id}`}>
          {index + 1}. {item.question}
        </label>
        <span className="question-tag">{item.required ? "Required" : "Optional"}</span>
      </div>
      <textarea
        id={`clarify-${item.id}`}
        name={`answer_${item.id}`}
        className="question-input"
        defaultValue={item.answer || ""}
        required={item.required}
        rows={2}
        style={{ resize: "vertical", minHeight: 40 }}
      />
    </div>
  );
}

function JuiceForm({
  action,
  children,
  className,
}: {
  action: (payload: FormData) => void;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <form action={action} className={className}>
      {children}
    </form>
  );
}

export function JuiceIdeaHeaderActions({
  projectId,
  onOpenHistory,
}: {
  projectId: string;
  onOpenHistory: () => void;
}) {
  return (
    <div className="header-actions">
      <button className="btn-pill btn-outline" type="button" onClick={onOpenHistory}>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
          <circle cx="12" cy="12" r="10" />
          <polyline points="12 6 12 12 16 14" />
        </svg>
        <span>Version history</span>
      </button>
      <Link href={`/projects/${projectId}/brief`} className="btn-pill btn-black">
        <span>Continue to Brief</span>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
          <line x1="5" y1="12" x2="19" y2="12" />
          <polyline points="12 5 19 12 12 19" />
        </svg>
      </Link>
    </div>
  );
}