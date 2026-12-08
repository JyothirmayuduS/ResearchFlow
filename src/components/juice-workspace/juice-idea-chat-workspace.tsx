"use client";

import Link from "next/link";
import {
  Fragment,
  useActionState,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  JuiceHistoryDrawer,
  type JuiceHistoryItem,
} from "@/components/juice-workspace/juice-history-drawer";
import { useJuiceWorkspace } from "@/components/juice-workspace/juice-workspace-context";
import {
  answerClarificationItem,
  beginIdeaAnalystChat,
  generateBrief,
  skipClarificationItem,
  startClarification,
  type IdeaActionState,
} from "@/lib/actions/idea";
import {
  getActiveClarificationItem,
  isClarificationAnswered,
  isClarificationPending,
  isClarificationSkipped,
} from "@/lib/clarification";
import type { ClarificationItem, ResearchProject } from "@/lib/types";

const emptyState: IdeaActionState = {};

function AiAvatar() {
  return (
    <div className="msg-avatar ai" aria-hidden="true">
      <svg width="16" height="16" viewBox="0 0 24 24">
        <path
          d="M6 16h5v-4h5V8"
          fill="none"
          stroke="#ffffff"
          strokeWidth="2.2"
          strokeLinecap="square"
        />
      </svg>
    </div>
  );
}

function questionTag(question: string, index: number): string {
  const q = question.toLowerCase();
  if (q.includes("domain") || q.includes("application")) return "Scope";
  if (q.includes("hardware") || q.includes("latency") || q.includes("constraint")) {
    return "Constraints";
  }
  if (q.includes("metric") || q.includes("baseline") || q.includes("eval")) {
    return "Evaluation";
  }
  if (index === 0) return "Scope";
  if (index === 1) return "Constraints";
  return "Clarification";
}

export function JuiceIdeaChatWorkspace({
  project,
  initialIdea,
  clarifications,
  studentName,
  historyItems,
}: {
  project: ResearchProject;
  initialIdea: string;
  clarifications: ClarificationItem[];
  studentName: string;
  historyItems: JuiceHistoryItem[];
}) {
  const workspace = useJuiceWorkspace();
  const chatScrollRef = useRef<HTMLElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const [draft, setDraft] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [focusComposer, setFocusComposer] = useState(false);

  const [beginState, beginAction, beginPending] = useActionState(
    beginIdeaAnalystChat,
    emptyState,
  );
  const [clarifyState, clarifyAction, clarifyPending] = useActionState(
    startClarification,
    emptyState,
  );
  const [answerState, answerAction, answerPending] = useActionState(
    answerClarificationItem,
    emptyState,
  );
  const [skipState, skipAction, skipPending] = useActionState(
    skipClarificationItem,
    emptyState,
  );
  const [briefState, briefAction, briefPending] = useActionState(
    generateBrief,
    emptyState,
  );

  const totalQuestions = clarifications.length;
  const activeItem = useMemo(
    () => getActiveClarificationItem(clarifications),
    [clarifications],
  );
  const clarifiedCount = useMemo(
    () =>
      clarifications.filter(
        (i) => isClarificationAnswered(i) || isClarificationSkipped(i),
      ).length,
    [clarifications],
  );

  const statusText =
    project.workflow_status === "clarifying"
      ? "Clarifying"
      : project.workflow_status === "brief_draft"
        ? "Brief Ready"
        : project.workflow_status === "idea_draft"
          ? "Idea draft"
          : "Idea Analyst";

  const statusReady =
    project.workflow_status === "brief_draft" ||
    project.workflow_status === "brief_approved";

  const pending =
    beginPending ||
    clarifyPending ||
    answerPending ||
    skipPending ||
    briefPending;

  const composerMode = !initialIdea.trim()
    ? "capture"
    : activeItem
      ? "answer"
      : totalQuestions === 0
        ? "revise"
        : "done";

  const placeholder =
    composerMode === "capture"
      ? "Describe your research idea to begin…"
      : composerMode === "revise"
        ? "Reply to Idea Analyst, or add scoping details..."
        : composerMode === "answer"
          ? "Reply to Idea Analyst, or add scoping details..."
          : "All questions addressed — use Analyze now when ready.";

  useEffect(() => {
    const el = chatScrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [clarifications, initialIdea, beginState, answerState, skipState]);

  useEffect(() => {
    if (focusComposer && composerRef.current) {
      composerRef.current.focus();
      setFocusComposer(false);
    }
  }, [focusComposer]);

  function handleSend(e?: React.FormEvent) {
    e?.preventDefault();
    const text = draft.trim();
    if (!text || pending || composerMode === "done") return;

    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("raw_idea", text);
    if (project.domain) formData.set("domain_hint", project.domain);

    if (composerMode === "capture" || composerMode === "revise") {
      beginAction(formData);
      setDraft("");
      return;
    }

    if (composerMode === "answer" && activeItem) {
      formData.set("item_id", activeItem.id);
      formData.set("answer", text);
      answerAction(formData);
      setDraft("");
    }
  }

  function handleComposerSkip() {
    if (!activeItem || pending) return;
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("item_id", activeItem.id);
    skipAction(formData);
  }

  const feedback =
    beginState.error ||
    beginState.success ||
    clarifyState.error ||
    clarifyState.success ||
    answerState.error ||
    answerState.success ||
    skipState.error ||
    skipState.success ||
    briefState.error ||
    briefState.success;

  return (
    <>
      <header className="topbar">
        <div className="topbar-left">
          <button
            className="mobile-menu-btn"
            type="button"
            aria-label="Toggle navigation"
            onClick={() => workspace?.setMobileNavOpen((v) => !v)}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round">
              <line x1="3" y1="6" x2="21" y2="6" />
              <line x1="3" y1="12" x2="21" y2="12" />
              <line x1="3" y1="18" x2="21" y2="18" />
            </svg>
          </button>
          <nav className="breadcrumb" aria-label="Breadcrumb">
            <Link href="/projects">My Projects</Link>
            <span className="breadcrumb-sep">/</span>
            <Link href={`/projects/${project.id}`}>{project.title}</Link>
            <span className="breadcrumb-sep">/</span>
            <span className="breadcrumb-current">Idea Analyst</span>
          </nav>
          <span className={`status-pill${statusReady ? " ready" : ""}`}>
            <span className="status-dot" />
            <span>{statusText}</span>
          </span>
        </div>
        <div className="topbar-right">
          <button
            className="btn-pill btn-outline"
            type="button"
            onClick={() => setHistoryOpen(true)}
          >
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
              <circle cx="12" cy="12" r="10" />
              <polyline points="12 6 12 12 16 14" />
            </svg>
            <span className="btn-label-hide-sm">Version history</span>
          </button>
          <form action={briefAction}>
            <input type="hidden" name="project_id" value={project.id} />
            <input type="hidden" name="allow_partial" value="1" />
            <button
              className="btn-pill btn-black"
              type="submit"
              disabled={briefPending || !initialIdea.trim()}
            >
              <span>{briefPending ? "Analyzing…" : "Analyze now"}</span>
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                <line x1="5" y1="12" x2="19" y2="12" />
                <polyline points="12 5 19 12 12 19" />
              </svg>
            </button>
          </form>
        </div>
      </header>

      <main className="chat-scroll" ref={chatScrollRef}>
        <div className="chat-thread">
          <div className="thread-intro">
            <div className="thread-title-row">
              <h1 className="thread-title">Idea Analyst</h1>
              <span className="stage-chip">
                Project: {project.title} · Stage 2 of 6
              </span>
            </div>
            <div className="integrity-bar" role="note">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                <path d="m9 12 2 2 4-4" />
              </svg>
              <span>
                <strong>Research integrity:</strong> Idea Analyst clarifies your
                research scope through conversation before drafting a provisional
                brief. You can skip any question or run <strong>Analyze now</strong>{" "}
                at any point. Outputs are scoping drafts — not literature-backed
                findings.
              </span>
            </div>
          </div>

          {feedback ? (
            <div className="integrity-bar" role="status">
              <span>{feedback}</span>
            </div>
          ) : null}

          {!initialIdea.trim() ? (
            <div className="msg-row assistant">
              <AiAvatar />
              <div className="msg-body">
                <div className="msg-meta">
                  <span className="msg-sender">ResearchFlow · Idea Analyst</span>
                </div>
                <div className="ai-prose">
                  <p>
                    Share your research idea below. I&apos;ll ask short clarification
                    questions — you can skip any question or use{" "}
                    <strong>Analyze now</strong> to draft a brief with the context you
                    provide.
                  </p>
                </div>
              </div>
            </div>
          ) : (
            <>
              <div className="msg-row student">
                <div className="msg-body">
                  <div className="msg-meta">
                    <span className="msg-sender">{studentName}</span>
                  </div>
                  <div className="student-bubble">{initialIdea}</div>
                </div>
              </div>

              {totalQuestions === 0 ? (
                <div className="msg-row assistant">
                  <AiAvatar />
                  <div className="msg-body">
                    <div className="msg-meta">
                      <span className="msg-sender">ResearchFlow · Idea Analyst</span>
                    </div>
                    <div className="ai-prose">
                      <p>
                        I can ask clarification questions to sharpen your brief, or you
                        can go straight to <strong>Analyze now</strong>.
                      </p>
                    </div>
                    <form action={clarifyAction} className="msg-actions">
                      <input type="hidden" name="project_id" value={project.id} />
                      <button
                        type="submit"
                        className="btn-pill btn-outline"
                        disabled={clarifyPending}
                      >
                        {clarifyPending
                          ? "Generating questions…"
                          : "Ask clarification questions"}
                      </button>
                    </form>
                  </div>
                </div>
              ) : (
                <div className="msg-row assistant">
                  <AiAvatar />
                  <div className="msg-body">
                    <div className="msg-meta">
                      <span className="msg-sender">ResearchFlow · Idea Analyst</span>
                    </div>
                    <div className="ai-prose">
                      <p>
                        I have <strong>{totalQuestions} clarifying questions</strong> —
                        answer in your own words, skip any question, or click{" "}
                        <strong>Analyze now</strong> whenever you&apos;re ready.
                      </p>
                    </div>
                  </div>
                </div>
              )}

              {clarifications.map((item, index) => {
                const answered = isClarificationAnswered(item);
                const skipped = isClarificationSkipped(item);
                const pendingQ = isClarificationPending(item);
                const statusLabel = answered
                  ? "Answered"
                  : skipped
                    ? "Skipped"
                    : activeItem?.id === item.id
                      ? "Active"
                      : "Pending";

                return (
                  <Fragment key={item.id}>
                    <div className="msg-row assistant">
                      <AiAvatar />
                      <div className="msg-body">
                        <div className="question-box">
                          <div className="question-box-head">
                            <span className="question-kicker">
                              Question {index + 1} of {totalQuestions}
                              {statusLabel !== "Pending" ? ` · ${statusLabel}` : ""}
                            </span>
                            <span className="question-tag">
                              {questionTag(item.question, index)}
                            </span>
                          </div>
                          <div className="question-title">{item.question}</div>
                          {!item.required ? (
                            <div className="question-sub">Optional — you may skip.</div>
                          ) : null}
                        </div>
                        {pendingQ ? (
                          <div className="msg-actions">
                            <form action={skipAction}>
                              <input type="hidden" name="project_id" value={project.id} />
                              <input type="hidden" name="item_id" value={item.id} />
                              <button type="submit" className="msg-action-btn skip-btn" disabled={skipPending}>
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                                  <polygon points="5 4 15 12 5 20 5 4" />
                                  <line x1="19" y1="5" x2="19" y2="19" />
                                </svg>
                                <span>Skip this question</span>
                              </button>
                            </form>
                            <button
                              type="button"
                              className="msg-action-btn primary-link"
                              onClick={() => setFocusComposer(true)}
                            >
                              <span>Answer in chat</span>
                            </button>
                            <form action={briefAction}>
                              <input type="hidden" name="project_id" value={project.id} />
                              <input type="hidden" name="allow_partial" value="1" />
                              <button type="submit" className="msg-action-btn primary-link inline-analyze-btn" disabled={briefPending}>
                                <span>Analyze now &amp; draft brief</span>
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                                  <line x1="5" y1="12" x2="19" y2="12" />
                                  <polyline points="12 5 19 12 12 19" />
                                </svg>
                              </button>
                            </form>
                          </div>
                        ) : null}
                      </div>
                    </div>
                    {answered ? (
                      <div className="msg-row student">
                        <div className="msg-body">
                          <div className="msg-meta">
                            <span className="msg-sender">{studentName}</span>
                          </div>
                          <div className="student-bubble">{item.answer}</div>
                        </div>
                      </div>
                    ) : null}
                    {skipped ? (
                      <div className="msg-row student">
                        <div className="msg-body">
                          <div className="skipped-pill">Skipped this question</div>
                        </div>
                      </div>
                    ) : null}
                  </Fragment>
                );
              })}
            </>
          )}
        </div>
      </main>

      <div className="composer-area">
        <div className="composer-inner">
          <div className="composer-box">
            <textarea
              ref={composerRef}
              className="composer-textarea"
              rows={1}
              placeholder={placeholder}
              aria-label="Message Idea Analyst"
              value={draft}
              disabled={pending || composerMode === "done"}
              onChange={(e) => {
                setDraft(e.target.value);
                e.target.style.height = "auto";
                e.target.style.height = `${Math.min(e.target.scrollHeight, 140)}px`;
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
            />
            <div className="composer-toolbar">
              <div className="composer-left">
                <span className="progress-badge">
                  {totalQuestions
                    ? `${clarifiedCount} of ${totalQuestions} clarified`
                    : initialIdea.trim()
                      ? "Idea captured"
                      : "Start your idea"}
                </span>
                {activeItem ? (
                  <button
                    type="button"
                    className="msg-action-btn"
                    style={{ padding: "4px 10px", fontSize: "11.5px" }}
                    disabled={pending}
                    onClick={handleComposerSkip}
                  >
                    <span>Skip question</span>
                  </button>
                ) : null}
              </div>
              <div className="composer-right">
                <form action={briefAction}>
                  <input type="hidden" name="project_id" value={project.id} />
                  <input type="hidden" name="allow_partial" value="1" />
                  <button
                    type="submit"
                    className="btn-pill btn-outline"
                    style={{ padding: "7px 13px", fontSize: "12px" }}
                    disabled={briefPending || !initialIdea.trim()}
                  >
                    <span>Analyze now</span>
                  </button>
                </form>
                <button
                  type="button"
                  className="send-btn"
                  aria-label="Send message"
                  disabled={pending || composerMode === "done" || !draft.trim()}
                  onClick={() => handleSend()}
                >
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                    <line x1="12" y1="19" x2="12" y2="5" />
                    <polyline points="5 12 12 5 19 12" />
                  </svg>
                </button>
              </div>
            </div>
          </div>
          <div className="composer-disclaimer">
            Provisional scoping · Student approval required before Stage 3 Literature.
          </div>
        </div>
      </div>

      <JuiceHistoryDrawer
        open={historyOpen}
        onClose={() => setHistoryOpen(false)}
        projectId={project.id}
        items={historyItems}
      />
    </>
  );
}