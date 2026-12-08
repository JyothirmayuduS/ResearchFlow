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

const STARTERS = [
  "I want to study small-object detection on edge devices for real-time video.",
  "I need a research framing for LLM evaluation in low-resource clinical NLP.",
  "Help me scope a study comparing retrieval methods for long-document QA.",
];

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

function TypingDots() {
  return (
    <div className="msg-row assistant" aria-live="polite">
      <AiAvatar />
      <div className="msg-body">
        <div className="msg-meta">
          <span className="msg-sender">ResearchFlow · Idea Analyst</span>
          <span>Working…</span>
        </div>
        <div className="typing-bubble" aria-label="Idea Analyst is working">
          <span />
          <span />
          <span />
        </div>
      </div>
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
  const activeQuestionRef = useRef<HTMLDivElement>(null);
  const [draft, setDraft] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [integrityOpen, setIntegrityOpen] = useState(true);
  const [toast, setToast] = useState<string | null>(null);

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
  const activeIndex = useMemo(
    () =>
      activeItem
        ? clarifications.findIndex((c) => c.id === activeItem.id)
        : -1,
    [activeItem, clarifications],
  );
  const clarifiedCount = useMemo(
    () =>
      clarifications.filter(
        (i) => isClarificationAnswered(i) || isClarificationSkipped(i),
      ).length,
    [clarifications],
  );
  const progressPct = totalQuestions
    ? Math.round((clarifiedCount / totalQuestions) * 100)
    : initialIdea.trim()
      ? 20
      : 0;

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
        ? "Refine your idea, or ask for clarifying questions…"
        : composerMode === "answer"
          ? "Type your answer… (Enter to send, Shift+Enter for new line)"
          : "Questions complete — hit Analyze now to draft your brief.";

  useEffect(() => {
    const el = chatScrollRef.current;
    if (!el) return;
    if (activeQuestionRef.current) {
      activeQuestionRef.current.scrollIntoView({
        behavior: "smooth",
        block: "center",
      });
      return;
    }
    el.scrollTop = el.scrollHeight;
  }, [clarifications, initialIdea, pending]);

  useEffect(() => {
    if (composerMode === "answer" || composerMode === "capture") {
      composerRef.current?.focus();
    }
  }, [composerMode, activeItem?.id]);

  useEffect(() => {
    const msg =
      beginState.error ||
      clarifyState.error ||
      answerState.error ||
      skipState.error ||
      briefState.error ||
      (skipState.success ? "Skipped — next question" : null) ||
      (answerState.success ? "Answer saved" : null) ||
      (beginState.success ? "Questions ready" : null) ||
      (clarifyState.success ? "Clarification started" : null);
    if (!msg) return;
    setToast(msg);
    const t = setTimeout(() => setToast(null), 2600);
    return () => clearTimeout(t);
  }, [
    beginState,
    clarifyState,
    answerState,
    skipState,
    briefState,
  ]);

  function handleSend() {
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

  function applyStarter(text: string) {
    setDraft(text);
    requestAnimationFrame(() => {
      const el = composerRef.current;
      if (!el) return;
      el.focus();
      el.style.height = "auto";
      el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
    });
  }

  const showEmptyHero = !initialIdea.trim() && !pending;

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
              title="Draft a provisional brief with whatever you’ve shared so far"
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
          {!showEmptyHero ? (
            <div className="thread-intro thread-intro--compact">
              <div className="thread-title-row">
                <h1 className="thread-title">Idea Analyst</h1>
                <span className="stage-chip">
                  Project: {project.title} · Stage 2 of 6
                </span>
              </div>
              {integrityOpen ? (
                <div className="integrity-bar" role="note">
                  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                    <path d="m9 12 2 2 4-4" />
                  </svg>
                  <span>
                    <strong>Research integrity:</strong> Clarifies scope before a
                    provisional brief. Skip any question or run{" "}
                    <strong>Analyze now</strong> anytime. Drafts only — not
                    literature-backed findings.
                  </span>
                  <button
                    type="button"
                    className="integrity-dismiss"
                    aria-label="Dismiss integrity notice"
                    onClick={() => setIntegrityOpen(false)}
                  >
                    ×
                  </button>
                </div>
              ) : null}
            </div>
          ) : null}

          {showEmptyHero ? (
            <div className="empty-hero">
              <div className="empty-hero-mark" aria-hidden="true">
                <svg width="28" height="28" viewBox="0 0 24 24">
                  <path
                    d="M6 16h5v-4h5V8"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.2"
                    strokeLinecap="square"
                  />
                </svg>
              </div>
              <h1 className="thread-title empty-hero-title">Idea Analyst</h1>
              <p className="empty-hero-copy">
                Describe your research idea. I&apos;ll ask a few clarifying questions —
                skip any of them, or jump to <strong>Analyze now</strong> when you
                want a provisional brief.
              </p>
              <div className="signal-tags empty-hero-tags">
                <span className="tag-pill">Stage 2 · Scoping</span>
                <span className="tag-pill">Provisional outputs</span>
                <span className="tag-pill">Not evidence-backed</span>
              </div>
              <div className="starter-list" aria-label="Suggested starting points">
                {STARTERS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="starter-chip"
                    onClick={() => applyStarter(s)}
                  >
                    {s}
                  </button>
                ))}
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

              {totalQuestions === 0 && !pending ? (
                <div className="msg-row assistant">
                  <AiAvatar />
                  <div className="msg-body">
                    <div className="msg-meta">
                      <span className="msg-sender">ResearchFlow · Idea Analyst</span>
                    </div>
                    <div className="ai-prose">
                      <p>
                        Nice start. I can ask a few clarifying questions to sharpen
                        the brief, or you can go straight to{" "}
                        <strong>Analyze now</strong> with this idea alone.
                      </p>
                    </div>
                    <div className="msg-actions">
                      <form action={clarifyAction}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <button
                          type="submit"
                          className="btn-pill btn-black"
                          disabled={clarifyPending}
                        >
                          {clarifyPending
                            ? "Generating…"
                            : "Ask clarifying questions"}
                        </button>
                      </form>
                      <form action={briefAction}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <input type="hidden" name="allow_partial" value="1" />
                        <button
                          type="submit"
                          className="btn-pill btn-outline"
                          disabled={briefPending}
                        >
                          Analyze now
                        </button>
                      </form>
                    </div>
                  </div>
                </div>
              ) : null}

              {totalQuestions > 0 ? (
                <div className="msg-row assistant">
                  <AiAvatar />
                  <div className="msg-body">
                    <div className="msg-meta">
                      <span className="msg-sender">ResearchFlow · Idea Analyst</span>
                    </div>
                    <div className="ai-prose">
                      <p>
                        I have <strong>{totalQuestions} clarifying questions</strong>.
                        Answer in your own words, skip any question, or use{" "}
                        <strong>Analyze now</strong> whenever you&apos;re ready.
                      </p>
                    </div>
                  </div>
                </div>
              ) : null}

              {clarifications.map((item, index) => {
                const answered = isClarificationAnswered(item);
                const skipped = isClarificationSkipped(item);
                const isActive = activeItem?.id === item.id;
                const pendingQ = isClarificationPending(item);
                const isFuture =
                  pendingQ && !isActive && activeIndex >= 0 && index > activeIndex;

                // Focus mode: only render active + completed Qs; park futures as muted stubs
                if (isFuture) {
                  return (
                    <div
                      key={item.id}
                      className="msg-row assistant question-future"
                      aria-hidden="true"
                    >
                      <AiAvatar />
                      <div className="msg-body">
                        <div className="question-box question-box--muted">
                          <div className="question-box-head">
                            <span className="question-kicker">
                              Question {index + 1} of {totalQuestions} · Up next
                            </span>
                          </div>
                          <div className="question-title question-title--muted">
                            {item.question}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                }

                return (
                  <Fragment key={item.id}>
                    <div
                      className={`msg-row assistant${isActive ? " question-active" : ""}`}
                      ref={isActive ? activeQuestionRef : undefined}
                    >
                      <AiAvatar />
                      <div className="msg-body">
                        <div
                          className={`question-box${isActive ? " question-box--active" : ""}${answered || skipped ? " question-box--done" : ""}`}
                        >
                          <div className="question-box-head">
                            <span className="question-kicker">
                              Question {index + 1} of {totalQuestions}
                              {answered
                                ? " · Answered"
                                : skipped
                                  ? " · Skipped"
                                  : isActive
                                    ? item.required
                                      ? " · Your turn"
                                      : " · Optional"
                                    : ""}
                            </span>
                            <span className="question-tag">
                              {questionTag(item.question, index)}
                            </span>
                          </div>
                          <div className="question-title">{item.question}</div>
                          {!item.required && isActive ? (
                            <div className="question-sub">
                              Optional — skip if this isn&apos;t relevant yet.
                            </div>
                          ) : null}
                        </div>
                        {isActive ? (
                          <div className="msg-actions">
                            <form action={skipAction}>
                              <input type="hidden" name="project_id" value={project.id} />
                              <input type="hidden" name="item_id" value={item.id} />
                              <button
                                type="submit"
                                className="msg-action-btn skip-btn"
                                disabled={skipPending}
                              >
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
                              onClick={() => composerRef.current?.focus()}
                            >
                              <span>Answer below ↓</span>
                            </button>
                            <form action={briefAction}>
                              <input type="hidden" name="project_id" value={project.id} />
                              <input type="hidden" name="allow_partial" value="1" />
                              <button
                                type="submit"
                                className="msg-action-btn primary-link inline-analyze-btn"
                                disabled={briefPending}
                              >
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

              {composerMode === "done" && !pending ? (
                <div className="msg-row assistant">
                  <AiAvatar />
                  <div className="msg-body">
                    <div className="msg-meta">
                      <span className="msg-sender">ResearchFlow · Idea Analyst</span>
                    </div>
                    <div className="ai-prose">
                      <p>
                        You&apos;ve addressed every clarification. Ready to draft a
                        provisional research brief?
                      </p>
                    </div>
                    <form action={briefAction} className="msg-actions">
                      <input type="hidden" name="project_id" value={project.id} />
                      <input type="hidden" name="allow_partial" value="1" />
                      <button
                        type="submit"
                        className="btn-pill btn-black"
                        disabled={briefPending}
                      >
                        {briefPending ? "Analyzing…" : "Analyze now & draft brief"}
                      </button>
                    </form>
                  </div>
                </div>
              ) : null}

              {pending ? <TypingDots /> : null}
            </>
          )}
        </div>
      </main>

      <div className="composer-area">
        <div className="composer-inner">
          {composerMode === "answer" && activeItem ? (
            <div className="composer-context">
              <span className="composer-context-label">
                Answering Q{activeIndex + 1} of {totalQuestions}
              </span>
              <span className="composer-context-q">{activeItem.question}</span>
            </div>
          ) : null}
          <div className={`composer-box${pending ? " composer-box--busy" : ""}`}>
            <div
              className="composer-progress"
              style={{ width: `${progressPct}%` }}
              aria-hidden="true"
            />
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
                {composerMode !== "capture" ? (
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
                ) : null}
                <button
                  type="button"
                  className="send-btn"
                  aria-label="Send message"
                  disabled={pending || composerMode === "done" || !draft.trim()}
                  onClick={() => handleSend()}
                >
                  {pending ? (
                    <span className="send-spinner" aria-hidden="true" />
                  ) : (
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                      <line x1="12" y1="19" x2="12" y2="5" />
                      <polyline points="5 12 12 5 19 12" />
                    </svg>
                  )}
                </button>
              </div>
            </div>
          </div>
          <div className="composer-disclaimer">
            Provisional scoping · Student approval required before Stage 3 Literature.
          </div>
        </div>
      </div>

      <div className={`toast${toast ? " show" : ""}`} role="status" aria-live="polite">
        {toast}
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