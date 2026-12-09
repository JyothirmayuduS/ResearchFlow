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
  approveBrief,
  approveQuestions,
  beginIdeaAnalystChat,
  generateBrief,
  generateQuestions,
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
import type { BriefBody } from "@/lib/idea-contracts";
import type {
  ClarificationItem,
  ResearchBrief,
  ResearchProject,
  ResearchQuestion,
  ResearchQuestionSet,
} from "@/lib/types";
import { LogoMark } from "@/components/logo-mark";

const emptyState: IdeaActionState = {};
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

function BriefChatCard({
  title,
  body,
}: {
  title: string;
  body: BriefBody;
}) {
  return (
    <div className="gpt-artifact">
      <div className="gpt-artifact-kicker">Provisional research brief</div>
      <h2 className="gpt-artifact-title">{title}</h2>
      <div className="gpt-artifact-section">
        <h3>Problem</h3>
        <p>{body.problem}</p>
      </div>
      <div className="gpt-artifact-section">
        <h3>Motivation</h3>
        <p>{body.motivation}</p>
      </div>
      <div className="gpt-artifact-section">
        <h3>Scope</h3>
        <p>{body.scope}</p>
      </div>
      {body.candidate_directions?.length ? (
        <div className="gpt-artifact-section">
          <h3>Directions we could take</h3>
          <ul>
            {body.candidate_directions.map((d) => (
              <li key={d}>{d}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {body.constraints?.length ? (
        <div className="gpt-artifact-section">
          <h3>Constraints</h3>
          <ul>
            {body.constraints.map((c) => (
              <li key={c}>{c}</li>
            ))}
          </ul>
        </div>
      ) : null}
      {body.open_questions?.length ? (
        <div className="gpt-artifact-section">
          <h3>Still open</h3>
          <ul>
            {body.open_questions.map((q) => (
              <li key={q}>{q}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

export function JuiceIdeaChatWorkspace({
  project,
  initialIdea,
  clarifications,
  clarifySummary,
  studentName,
  historyItems,
  brief,
  briefBody,
  questionSet,
  questions,
}: {
  project: ResearchProject;
  initialIdea: string;
  clarifications: ClarificationItem[];
  clarifySummary: string | null;
  studentName: string;
  historyItems: JuiceHistoryItem[];
  brief: ResearchBrief | null;
  briefBody: BriefBody | null;
  questionSet: ResearchQuestionSet | null;
  questions: ResearchQuestion[];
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
  const [approveBriefState, approveBriefAction, approveBriefPending] =
    useActionState(approveBrief, emptyState);
  const [questionsState, questionsAction, questionsPending] = useActionState(
    generateQuestions,
    emptyState,
  );
  const [approveQsState, approveQsAction, approveQsPending] = useActionState(
    approveQuestions,
    emptyState,
  );

  const pending =
    beginPending ||
    clarifyPending ||
    answerPending ||
    skipPending ||
    briefPending ||
    approveBriefPending ||
    questionsPending ||
    approveQsPending;

  function beginThinking() {
    if (revealTimer.current) clearTimeout(revealTimer.current);
    const snapIdea = pending || thinking ? heldIdea : initialIdea;
    const snapItems = pending || thinking ? heldItems : clarifications;
    heldRef.current = { idea: snapIdea, items: snapItems };
    setHeldIdea(snapIdea);
    setHeldItems(snapItems);
    setThinking(true);
  }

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
      if (!thinking) {
        setHeldIdea(initialIdea);
        setHeldItems(clarifications);
        heldRef.current = { idea: initialIdea, items: clarifications };
      }
      return;
    }
    pendingWas.current = false;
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
    // eslint-disable-next-line react-hooks/exhaustive-deps -- deliberate pending-edge reveal
  }, [pending, initialIdea, clarifications]);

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
        : "open";
  const showThinking = thinking || pending;
  const showBriefInChat = Boolean(brief && briefBody);
  const showQuestionsInChat = Boolean(questionSet && questions.length);

  const placeholder =
    composerMode === "capture"
      ? "Describe your research idea — rough is fine…"
      : composerMode === "answer"
        ? "Reply in your own words…"
        : "Tell me more, or ask me to reshape the idea…";

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [
    items,
    idea,
    showThinking,
    draft.length === 0,
    brief?.id,
    questionSet?.id,
    clarifySummary,
  ]);

  useEffect(() => {
    if (!showThinking) composerRef.current?.focus();
  }, [composerMode, activeItem?.id, showThinking]);

  useEffect(() => {
    const msg =
      beginState.error ||
      clarifyState.error ||
      answerState.error ||
      skipState.error ||
      briefState.error ||
      approveBriefState.error ||
      questionsState.error ||
      approveQsState.error;
    if (!msg) return;
    setToast(msg);
    const t = setTimeout(() => setToast(null), 3200);
    return () => clearTimeout(t);
  }, [
    beginState,
    clarifyState,
    answerState,
    skipState,
    briefState,
    approveBriefState,
    questionsState,
    approveQsState,
  ]);

  function resizeComposer() {
    const el = composerRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(Math.max(el.scrollHeight, 24), 200)}px`;
  }

  function handleSend() {
    const text = draft.trim();
    if (!text || showThinking) return;

    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("raw_idea", text);
    if (project.domain) formData.set("domain_hint", project.domain);

    beginThinking();
    if (composerMode === "capture" || composerMode === "revise" || composerMode === "open") {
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

  const footerHint = showBriefInChat
    ? "Brief stays in this chat · edit form is optional under Project → Brief"
    : totalQuestions > 0
      ? `${clarifiedCount}/${totalQuestions} replies · Skip anytime · Analyze drafts a brief here`
      : "Chat like ChatGPT — we shape the idea together, not a quiz";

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
              {briefPending ? "Drafting…" : "Draft brief"}
            </button>
          </form>
        </div>
      </header>

      <main className="gpt-scroll" ref={scrollRef}>
        <div className={`gpt-thread${isEmpty ? " gpt-thread--empty" : ""}`}>
          {isEmpty && !showThinking ? (
            <div className="gpt-empty">
              <AiMark />
              <h1 className="gpt-empty-title">What are you trying to figure out?</h1>
              <p className="gpt-empty-sub">
                You do not need a finished research plan. Dump the rough idea —
                Idea Analyst coaches like ChatGPT and helps you discover what you
                are building.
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

              {totalQuestions === 0 && !isEmpty && !showThinking && !showBriefInChat ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      Got it — that is enough to start. I can coach you through a
                      couple of optional prompts, or draft a provisional brief from
                      what you already wrote.
                    </p>
                    <div className="gpt-inline-actions">
                      <form action={clarifyAction} onSubmit={() => beginThinking()}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <button
                          type="submit"
                          className="gpt-chip gpt-chip--primary"
                          disabled={clarifyPending}
                        >
                          {clarifyPending ? "Thinking…" : "Help me shape it"}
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
                          Draft a brief now
                        </button>
                      </form>
                    </div>
                  </div>
                </div>
              ) : null}

              {clarifySummary && totalQuestions > 0 && !showThinking ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    {clarifySummary.split(/\n\n+/).map((para) => (
                      <p key={para.slice(0, 48)} className="gpt-prose">
                        {para}
                      </p>
                    ))}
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
                        (isClarificationAnswered(items[index - 1]) ||
                          isClarificationSkipped(items[index - 1])) ? (
                          <p className="gpt-prose gpt-prose--soft">
                            {isClarificationSkipped(items[index - 1])
                              ? "Totally fine — we can leave that open."
                              : "Nice — building on that:"}
                          </p>
                        ) : null}
                        <p className="gpt-prose gpt-prose--question">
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
                                Draft brief from what we have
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
                          Skipped for now
                        </div>
                        <div className="gpt-user-avatar" title={studentName}>
                          {studentName.slice(0, 1).toUpperCase()}
                        </div>
                      </div>
                    ) : null}
                  </Fragment>
                );
              })}

              {!activeItem && totalQuestions > 0 && !showThinking && !showBriefInChat ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      We have enough to draft a provisional brief in this chat.
                      You can still refine it after.
                    </p>
                    <form
                      action={briefAction}
                      className="gpt-inline-actions"
                      onSubmit={() => beginThinking()}
                    >
                      <input type="hidden" name="project_id" value={project.id} />
                      <input type="hidden" name="allow_partial" value="1" />
                      <button
                        type="submit"
                        className="gpt-chip gpt-chip--primary"
                        disabled={briefPending}
                      >
                        {briefPending ? "Drafting…" : "Draft the brief here"}
                      </button>
                    </form>
                  </div>
                </div>
              ) : null}

              {showBriefInChat && brief && briefBody && !showThinking ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      Here is a provisional brief based on our chat — treat it as a
                      working draft of what you are building, not a final exam answer.
                    </p>
                    <BriefChatCard
                      title={brief.title || "Research brief"}
                      body={briefBody}
                    />
                    <div className="gpt-inline-actions">
                      {brief.status !== "approved" ? (
                        <form
                          action={approveBriefAction}
                          onSubmit={() => beginThinking()}
                        >
                          <input type="hidden" name="project_id" value={project.id} />
                          <input type="hidden" name="brief_id" value={brief.id} />
                          <button
                            type="submit"
                            className="gpt-chip gpt-chip--primary"
                            disabled={approveBriefPending}
                          >
                            {approveBriefPending
                              ? "Saving…"
                              : "Looks good — keep this brief"}
                          </button>
                        </form>
                      ) : (
                        <form
                          action={questionsAction}
                          onSubmit={() => beginThinking()}
                        >
                          <input type="hidden" name="project_id" value={project.id} />
                          <button
                            type="submit"
                            className="gpt-chip gpt-chip--primary"
                            disabled={questionsPending}
                          >
                            {questionsPending
                              ? "Drafting questions…"
                              : "Draft research questions here"}
                          </button>
                        </form>
                      )}
                      <Link
                        href={`/projects/${project.id}/brief`}
                        className="gpt-chip"
                      >
                        Open editor
                      </Link>
                      <form action={briefAction} onSubmit={() => beginThinking()}>
                        <input type="hidden" name="project_id" value={project.id} />
                        <input type="hidden" name="allow_partial" value="1" />
                        <button
                          type="submit"
                          className="gpt-chip"
                          disabled={briefPending}
                        >
                          Regenerate
                        </button>
                      </form>
                    </div>
                  </div>
                </div>
              ) : null}

              {showQuestionsInChat && !showThinking ? (
                <div className="gpt-turn gpt-turn--assistant">
                  <AiMark />
                  <div className="gpt-turn-body">
                    <p className="gpt-prose">
                      Candidate research questions from the brief — pick what
                      resonates; we can refine later.
                    </p>
                    <div className="gpt-artifact">
                      <div className="gpt-artifact-kicker">Research questions</div>
                      <ol className="gpt-rq-list">
                        {questions.map((q) => (
                          <li key={q.id}>
                            <strong>{q.question}</strong>
                            {q.rationale ? (
                              <span className="gpt-rq-why">{q.rationale}</span>
                            ) : null}
                          </li>
                        ))}
                      </ol>
                    </div>
                    <div className="gpt-inline-actions">
                      {questionSet && questionSet.status !== "approved" ? (
                        <form
                          action={approveQsAction}
                          onSubmit={() => beginThinking()}
                        >
                          <input type="hidden" name="project_id" value={project.id} />
                          <input
                            type="hidden"
                            name="question_set_id"
                            value={questionSet.id}
                          />
                          <button
                            type="submit"
                            className="gpt-chip gpt-chip--primary"
                            disabled={approveQsPending}
                          >
                            {approveQsPending ? "Saving…" : "Approve these questions"}
                          </button>
                        </form>
                      ) : null}
                      <Link
                        href={`/projects/${project.id}/questions`}
                        className="gpt-chip"
                      >
                        Open editor
                      </Link>
                    </div>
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
            disabled={showThinking}
            onChange={(e) => {
              setDraft(e.target.value);
              resizeComposer();
            }}
            onKeyDown={(e) => {
              // Enter = send; Shift+Enter = newline (ChatGPT-style).
              if (e.key !== "Enter" || e.shiftKey) return;
              if (e.nativeEvent.isComposing || e.keyCode === 229) return;
              e.preventDefault();
              handleSend();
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
                    Draft brief
                  </button>
                </form>
              ) : null}
            </div>
            <button
              type="button"
              className="gpt-send"
              aria-label="Send message (Enter)"
              title="Enter to send · Shift+Enter for new line"
              disabled={showThinking || !draft.trim()}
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
        <p className="gpt-footer-hint">
          Enter to send · Shift+Enter for new line
          {footerHint ? ` · ${footerHint}` : ""}
        </p>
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
