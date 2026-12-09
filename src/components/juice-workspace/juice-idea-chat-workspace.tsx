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
  wakeIdeaAnalystService,
  type IdeaActionState,
} from "@/lib/actions/idea";
import {
  getActiveClarificationItem,
  isClarificationAnswered,
  isClarificationPending,
  isClarificationSkipped,
} from "@/lib/clarification";
import type { ClarificationItem, ResearchProject } from "@/lib/types";
import { LogoMark } from "@/components/logo-mark";

const emptyState: IdeaActionState = {};
/** Brief visible thinking beat — short so the chat stays snappy. */
const THINK_MS_MIN = 350;
const THINK_MS_MAX = 700;

const STARTERS = [
  "I want to study small-object detection on edge devices for real-time video.",
  "Help me frame an LLM evaluation study for low-resource clinical NLP.",
  "Scope a comparison of retrieval methods for long-document QA.",
];

function AiMark({ small }: { small?: boolean }) {
  return (
    <div
      className={`gpt-avatar gpt-avatar--logo${small ? " gpt-avatar--sm" : ""}`}
      aria-hidden="true"
    >
      <LogoMark size={small ? 18 : 20} />
    </div>
  );
}

function ThinkingRow() {
  return (
    <div className="gpt-turn gpt-turn--assistant" aria-live="polite">
      <AiMark />
      <div className="gpt-turn-body">
        <div className="gpt-thinking" aria-label="Idea Analyst is thinking">
          <span className="gpt-thinking-label">Thinking</span>
          <span className="gpt-typing" aria-hidden="true">
            <span />
            <span />
            <span />
          </span>
        </div>
      </div>
    </div>
  );
}

function thinkDelayMs() {
  return THINK_MS_MIN + Math.floor(Math.random() * (THINK_MS_MAX - THINK_MS_MIN));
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
  const pendingWas = useRef(false);
  const revealTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const heldRef = useRef({
    idea: initialIdea,
    items: clarifications,
  });

  const [draft, setDraft] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [thinking, setThinking] = useState(false);
  const [heldIdea, setHeldIdea] = useState(initialIdea);
  const [heldItems, setHeldItems] = useState(clarifications);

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

  const pending =
    beginPending ||
    clarifyPending ||
    answerPending ||
    skipPending ||
    briefPending;

  function beginThinking() {
    if (revealTimer.current) clearTimeout(revealTimer.current);
    const snapIdea = pending || thinking ? heldIdea : initialIdea;
    const snapItems = pending || thinking ? heldItems : clarifications;
    heldRef.current = { idea: snapIdea, items: snapItems };
    setHeldIdea(snapIdea);
    setHeldItems(snapItems);
    setThinking(true);
  }

  // Wake cold research-ai host as soon as the Idea Analyst chat mounts.
  useEffect(() => {
    void wakeIdeaAnalystService();
  }, []);

  useEffect(() => {
    if (pending) {
      pendingWas.current = true;
      setThinking(true);
      return;
    }
    if (!pendingWas.current) {
      // Initial / silent sync when not in a user turn
      if (!thinking) {
        setHeldIdea(initialIdea);
        setHeldItems(clarifications);
        heldRef.current = { idea: initialIdea, items: clarifications };
      }
      return;
    }
    pendingWas.current = false;
    // Hold previous transcript, keep "Thinking…", then reveal
    const wait = thinkDelayMs();
    revealTimer.current = setTimeout(() => {
      setHeldIdea(initialIdea);
      setHeldItems(clarifications);
      heldRef.current = { idea: initialIdea, items: clarifications };
      setThinking(false);
      revealTimer.current = null;
    }, wait);
    return () => {
      if (revealTimer.current) clearTimeout(revealTimer.current);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- deliberate: only gate on pending edge + latest props when pending clears
  }, [pending, initialIdea, clarifications]);

  // Hold prior transcript while pending + post-pending think delay
  const idea = pending || thinking ? heldIdea : initialIdea;
  const items = pending || thinking ? heldItems : clarifications;

  const totalQuestions = items.length;
  const activeItem = useMemo(
    () => getActiveClarificationItem(items),
    [items],
  );
  const activeIndex = useMemo(
    () => (activeItem ? items.findIndex((c) => c.id === activeItem.id) : -1),
    [activeItem, items],
  );
  const clarifiedCount = useMemo(
    () =>
      items.filter(
        (i) => isClarificationAnswered(i) || isClarificationSkipped(i),
      ).length,
    [items],
  );

  // ChatGPT-style: only reveal questions up through the active one
  const visibleQuestions = useMemo(() => {
    if (!items.length) return [];
    if (!activeItem) return items;
    return items.slice(0, activeIndex + 1);
  }, [items, activeItem, activeIndex]);

  const isEmpty = !idea.trim();
  const composerMode = isEmpty
    ? "capture"
    : activeItem
      ? "answer"
      : totalQuestions === 0
        ? "revise"
        : "done";
  const showThinking = thinking || pending;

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
  }, [items, idea, showThinking, draft.length === 0]);

  useEffect(() => {
    if (!showThinking) composerRef.current?.focus();
  }, [composerMode, activeItem?.id, showThinking]);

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
    if (!text || showThinking || composerMode === "done") return;

    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("raw_idea", text);
    if (project.domain) formData.set("domain_hint", project.domain);

    beginThinking();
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
    if (!activeItem || showThinking) return;
    beginThinking();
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
            <span className="gpt-model-lockup">
              <LogoMark size={18} />
              <span className="gpt-model-name">Idea Analyst</span>
            </span>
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
          <form action={briefAction} onSubmit={() => beginThinking()}>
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
          {isEmpty && !showThinking ? (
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
                  <div className="gpt-user-bubble">{idea}</div>
                  <div className="gpt-user-avatar" title={studentName}>
                    {studentName.slice(0, 1).toUpperCase()}
                  </div>
                </div>
              ) : null}

              {totalQuestions === 0 && !isEmpty && !showThinking ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      Got it. I can ask a few clarifying questions to sharpen the
                      brief — or you can jump straight to a provisional research brief.
                    </p>
                    <div className="gpt-inline-actions">
                      <form action={clarifyAction} onSubmit={() => beginThinking()}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <button
                          type="submit"
                          className="gpt-chip gpt-chip--primary"
                          disabled={clarifyPending}
                        >
                          {clarifyPending ? "Thinking…" : "Ask clarifying questions"}
                        </button>
                      </form>
                      <form action={briefAction} onSubmit={() => beginThinking()}>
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
                        {isActive && !showThinking ? (
                          <div className="gpt-inline-actions">
                            <button
                              type="button"
                              className="gpt-chip"
                              disabled={showThinking}
                              onClick={skipActive}
                            >
                              Skip
                            </button>
                            <form action={briefAction} onSubmit={() => beginThinking()}>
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

              {composerMode === "done" && !showThinking ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      That covers the clarifications. Want me to draft a provisional
                      research brief from what we have?
                    </p>
                    <form action={briefAction} className="gpt-inline-actions" onSubmit={() => beginThinking()}>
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

              {showThinking ? <ThinkingRow /> : null}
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
            disabled={showThinking || composerMode === "done"}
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
                <form action={briefAction} onSubmit={() => beginThinking()}>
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
              disabled={showThinking || composerMode === "done" || !draft.trim()}
              onClick={() => handleSend()}
            >
              {showThinking ? (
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