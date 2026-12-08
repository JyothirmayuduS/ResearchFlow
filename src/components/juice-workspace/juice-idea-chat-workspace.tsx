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
  "Help me frame an LLM evaluation study for low-resource clinical NLP.",
  "Scope a comparison of retrieval methods for long-document QA.",
];

function AiMark({ small }: { small?: boolean }) {
  return (
    <div
      className={`gpt-avatar${small ? " gpt-avatar--sm" : ""}`}
      aria-hidden="true"
    >
      <svg width={small ? 14 : 16} height={small ? 14 : 16} viewBox="0 0 24 24">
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

function TypingRow() {
  return (
    <div className="gpt-turn gpt-turn--assistant" aria-live="polite">
      <AiMark />
      <div className="gpt-turn-body">
        <div className="gpt-typing" aria-label="Idea Analyst is thinking">
          <span />
          <span />
          <span />
        </div>
      </div>
    </div>
  );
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
  const scrollRef = useRef<HTMLElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const [draft, setDraft] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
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
      activeItem ? clarifications.findIndex((c) => c.id === activeItem.id) : -1,
    [activeItem, clarifications],
  );
  const clarifiedCount = useMemo(
    () =>
      clarifications.filter(
        (i) => isClarificationAnswered(i) || isClarificationSkipped(i),
      ).length,
    [clarifications],
  );

  // ChatGPT-style: only reveal questions up through the active one
  const visibleQuestions = useMemo(() => {
    if (!clarifications.length) return [];
    if (!activeItem) return clarifications;
    return clarifications.slice(0, activeIndex + 1);
  }, [clarifications, activeItem, activeIndex]);

  const pending =
    beginPending ||
    clarifyPending ||
    answerPending ||
    skipPending ||
    briefPending;

  const isEmpty = !initialIdea.trim();
  const composerMode = isEmpty
    ? "capture"
    : activeItem
      ? "answer"
      : totalQuestions === 0
        ? "revise"
        : "done";

  const placeholder =
    composerMode === "capture"
      ? "Message Idea Analyst…"
      : composerMode === "answer"
        ? "Reply…"
        : composerMode === "revise"
          ? "Add detail, or ask for clarifying questions…"
          : "Message Idea Analyst…";

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [clarifications, initialIdea, pending, draft.length === 0]);

  useEffect(() => {
    if (!pending) composerRef.current?.focus();
  }, [composerMode, activeItem?.id, pending]);

  useEffect(() => {
    const msg =
      beginState.error ||
      clarifyState.error ||
      answerState.error ||
      skipState.error ||
      briefState.error;
    if (!msg) return;
    setToast(msg);
    const t = setTimeout(() => setToast(null), 2800);
    return () => clearTimeout(t);
  }, [beginState, clarifyState, answerState, skipState, briefState]);

  function resizeComposer() {
    const el = composerRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 24), 200)}px`;
  }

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

  function skipActive() {
    if (!activeItem || pending) return;
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("item_id", activeItem.id);
    skipAction(formData);
  }

  function applyStarter(text: string) {
    setDraft(text);
    requestAnimationFrame(() => {
      resizeComposer();
      composerRef.current?.focus();
    });
  }

  const footerHint =
    totalQuestions > 0
      ? `${clarifiedCount}/${totalQuestions} clarified · Skip anytime · Analyze when ready`
      : "Provisional scoping · not literature-backed findings";

  return (
    <div className="gpt-shell">
      <header className="gpt-topbar">
        <div className="gpt-topbar-left">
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
          <div className="gpt-model-menu">
            <span className="gpt-model-name">Idea Analyst</span>
            <span className="gpt-model-sub">{project.title}</span>
          </div>
        </div>
        <div className="gpt-topbar-right">
          <button
            type="button"
            className="gpt-ghost-btn"
            onClick={() => setHistoryOpen(true)}
          >
            History
          </button>
          <Link href={`/projects/${project.id}`} className="gpt-ghost-btn">
            Project
          </Link>
          <form action={briefAction}>
            <input type="hidden" name="project_id" value={project.id} />
            <input type="hidden" name="allow_partial" value="1" />
            <button
              type="submit"
              className="gpt-analyze-btn"
              disabled={briefPending || isEmpty}
            >
              {briefPending ? "Analyzing…" : "Analyze now"}
            </button>
          </form>
        </div>
      </header>

      <main className="gpt-scroll" ref={scrollRef}>
        <div className={`gpt-thread${isEmpty ? " gpt-thread--empty" : ""}`}>
          {isEmpty && !pending ? (
            <div className="gpt-empty">
              <AiMark />
              <h1 className="gpt-empty-title">What&apos;s your research idea?</h1>
              <p className="gpt-empty-sub">
                Chat with Idea Analyst like ChatGPT — answer, skip, or analyze
                whenever you&apos;re ready.
              </p>
              <div className="gpt-starters">
                {STARTERS.map((s) => (
                  <button
                    key={s}
                    type="button"
                    className="gpt-starter"
                    onClick={() => applyStarter(s)}
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <>
              {!isEmpty ? (
                <div className="gpt-turn gpt-turn--user">
                  <div className="gpt-user-bubble">{initialIdea}</div>
                  <div className="gpt-user-avatar" title={studentName}>
                    {studentName.slice(0, 1).toUpperCase()}
                  </div>
                </div>
              ) : null}

              {totalQuestions === 0 && !isEmpty && !pending ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      Got it. I can ask a few clarifying questions to sharpen the
                      brief — or you can jump straight to a provisional research brief.
                    </p>
                    <div className="gpt-inline-actions">
                      <form action={clarifyAction}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <button
                          type="submit"
                          className="gpt-chip gpt-chip--primary"
                          disabled={clarifyPending}
                        >
                          {clarifyPending ? "Thinking…" : "Ask clarifying questions"}
                        </button>
                      </form>
                      <form action={briefAction}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <input type="hidden" name="allow_partial" value="1" />
                        <button
                          type="submit"
                          className="gpt-chip"
                          disabled={briefPending}
                        >
                          Analyze now
                        </button>
                      </form>
                    </div>
                  </div>
                </div>
              ) : null}

              {totalQuestions > 0 && clarifiedCount === 0 && activeIndex === 0 ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      I&apos;ll ask {totalQuestions} short questions. Reply in the box
                      below, skip any question, or hit <strong>Analyze now</strong>{" "}
                      whenever you want a brief.
                    </p>
                  </div>
                </div>
              ) : null}

              {visibleQuestions.map((item, index) => {
                const answered = isClarificationAnswered(item);
                const skipped = isClarificationSkipped(item);
                const isActive = activeItem?.id === item.id;

                return (
                  <Fragment key={item.id}>
                    <div className="gpt-turn gpt-turn--assistant">
                      <AiMark />
                      <div className="gpt-turn-body">
                        {index > 0 &&
                        (isClarificationAnswered(clarifications[index - 1]) ||
                          isClarificationSkipped(clarifications[index - 1])) ? (
                          <p className="gpt-prose gpt-prose--soft">
                            {isClarificationSkipped(clarifications[index - 1])
                              ? "No problem — skipping that one."
                              : "Thanks — next question:"}
                          </p>
                        ) : null}
                        <p className="gpt-prose gpt-prose--question">
                          <span className="gpt-q-num">
                            {index + 1}/{totalQuestions}
                          </span>
                          {item.question}
                          {!item.required ? (
                            <span className="gpt-optional"> · optional</span>
                          ) : null}
                        </p>
                        {isActive ? (
                          <div className="gpt-inline-actions">
                            <button
                              type="button"
                              className="gpt-chip"
                              disabled={skipPending}
                              onClick={skipActive}
                            >
                              Skip
                            </button>
                            <form action={briefAction}>
                              <input type="hidden" name="project_id" value={project.id} />
                              <input type="hidden" name="allow_partial" value="1" />
                              <button
                                type="submit"
                                className="gpt-chip"
                                disabled={briefPending}
                              >
                                Analyze now
                              </button>
                            </form>
                          </div>
                        ) : null}
                      </div>
                    </div>
                    {answered ? (
                      <div className="gpt-turn gpt-turn--user">
                        <div className="gpt-user-bubble">{item.answer}</div>
                        <div className="gpt-user-avatar" title={studentName}>
                          {studentName.slice(0, 1).toUpperCase()}
                        </div>
                      </div>
                    ) : null}
                    {skipped ? (
                      <div className="gpt-turn gpt-turn--user">
                        <div className="gpt-user-bubble gpt-user-bubble--muted">
                          Skipped
                        </div>
                        <div className="gpt-user-avatar" title={studentName}>
                          {studentName.slice(0, 1).toUpperCase()}
                        </div>
                      </div>
                    ) : null}
                  </Fragment>
                );
              })}

              {composerMode === "done" && !pending ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      That covers the clarifications. Want me to draft a provisional
                      research brief from what we have?
                    </p>
                    <form action={briefAction} className="gpt-inline-actions">
                      <input type="hidden" name="project_id" value={project.id} />
                      <input type="hidden" name="allow_partial" value="1" />
                      <button
                        type="submit"
                        className="gpt-chip gpt-chip--primary"
                        disabled={briefPending}
                      >
                        {briefPending ? "Analyzing…" : "Analyze now"}
                      </button>
                    </form>
                  </div>
                </div>
              ) : null}

              {pending ? <TypingRow /> : null}
            </>
          )}
        </div>
      </main>

      <div className="gpt-composer-wrap">
        <div className="gpt-composer">
          <textarea
            ref={composerRef}
            className="gpt-composer-input"
            rows={1}
            placeholder={placeholder}
            aria-label="Message Idea Analyst"
            value={draft}
            disabled={pending || composerMode === "done"}
            onChange={(e) => {
              setDraft(e.target.value);
              resizeComposer();
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
          />
          <div className="gpt-composer-bar">
            <div className="gpt-composer-tools">
              {activeItem ? (
                <button
                  type="button"
                  className="gpt-tool-btn"
                  disabled={pending}
                  onClick={skipActive}
                >
                  Skip
                </button>
              ) : null}
              {!isEmpty ? (
                <form action={briefAction}>
                  <input type="hidden" name="project_id" value={project.id} />
                  <input type="hidden" name="allow_partial" value="1" />
                  <button
                    type="submit"
                    className="gpt-tool-btn"
                    disabled={briefPending}
                  >
                    Analyze
                  </button>
                </form>
              ) : null}
            </div>
            <button
              type="button"
              className="gpt-send"
              aria-label="Send message"
              disabled={pending || composerMode === "done" || !draft.trim()}
              onClick={() => handleSend()}
            >
              {pending ? (
                <span className="send-spinner" aria-hidden="true" />
              ) : (
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M12 19V5" />
                  <path d="m5 12 7-7 7 7" />
                </svg>
              )}
            </button>
          </div>
        </div>
        <p className="gpt-footer-hint">{footerHint}</p>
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
    </div>
  );
}