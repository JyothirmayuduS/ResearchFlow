"use client";

import Link from "next/link";
import {
  startTransition,
  useActionState,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  JuiceHistoryDrawer,
  type JuiceHistoryItem,
} from "@/components/juice-workspace/juice-history-drawer";
import { useJuiceWorkspace } from "@/components/juice-workspace/juice-workspace-context";
import {
  approveBrief,
  approveQuestions,
  beginIdeaAnalystChat,
  generateBrief,
  generateQuestions,
  sendIdeaChatMessage,
  startClarification,
  wakeIdeaAnalystService,
  type IdeaActionState,
} from "@/lib/actions/idea";
import type { BriefBody } from "@/lib/idea-contracts";
import type {
  ClarificationItem,
  IdeaChatMessage,
  ProjectInput,
  ResearchBrief,
  ResearchProject,
  ResearchQuestion,
  ResearchQuestionSet,
} from "@/lib/types";
import { LogoMark } from "@/components/logo-mark";
import { ResearchMathPanel } from "@/components/juice-workspace/research-math-panel";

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

function briefCopyText(title: string, body: BriefBody) {
  const lines = [
    title,
    "",
    `Problem\n${body.problem}`,
    "",
    `Motivation\n${body.motivation}`,
    "",
    `Scope\n${body.scope}`,
  ];
  if (body.candidate_directions?.length) {
    lines.push("", "Directions", ...body.candidate_directions.map((d) => `• ${d}`));
  }
  if (body.constraints?.length) {
    lines.push("", "Constraints", ...body.constraints.map((c) => `• ${c}`));
  }
  if (body.open_questions?.length) {
    lines.push("", "Still open", ...body.open_questions.map((q) => `• ${q}`));
  }
  return lines.join("\n");
}

async function copyToClipboard(text: string) {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.left = "-9999px";
  document.body.appendChild(area);
  area.select();
  document.execCommand("copy");
  document.body.removeChild(area);
}

function MessageActions({
  copyText,
  shareTitle,
  onRetry,
  onToast,
  disabled,
}: {
  copyText: string;
  shareTitle?: string;
  onRetry?: () => void;
  onToast: (msg: string) => void;
  disabled?: boolean;
}) {
  async function handleCopy() {
    try {
      await copyToClipboard(copyText);
      onToast("Copied to clipboard");
    } catch {
      onToast("Could not copy");
    }
  }

  async function handleShare() {
    const url = typeof window !== "undefined" ? window.location.href : "";
    try {
      if (navigator.share) {
        await navigator.share({
          title: shareTitle || "ResearchFlow Idea Analyst",
          text: copyText.slice(0, 500),
          url,
        });
        return;
      }
      await copyToClipboard(url || copyText);
      onToast(url ? "Link copied" : "Copied to clipboard");
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      onToast("Could not share");
    }
  }

  return (
    <div className="gpt-msg-actions" role="group" aria-label="Message actions">
      <button
        type="button"
        className="gpt-msg-action"
        title="Copy"
        aria-label="Copy"
        disabled={disabled || !copyText.trim()}
        onClick={() => void handleCopy()}
      >
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <rect x="9" y="9" width="13" height="13" rx="2" />
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
        </svg>
      </button>
      <button
        type="button"
        className="gpt-msg-action"
        title="Share"
        aria-label="Share"
        disabled={disabled || !copyText.trim()}
        onClick={() => void handleShare()}
      >
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M4 12v7a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-7" />
          <path d="M12 3v12" />
          <path d="m7 8 5-5 5 5" />
        </svg>
      </button>
      {onRetry ? (
        <button
          type="button"
          className="gpt-msg-action"
          title="Retry"
          aria-label="Retry"
          disabled={disabled}
          onClick={onRetry}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M21 12a9 9 0 1 1-2.6-6.3" />
            <path d="M21 3v6h-6" />
          </svg>
        </button>
      ) : null}
    </div>
  );
}

function AssistantTurn({
  children,
  actions,
}: {
  children: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="gpt-turn gpt-turn--assistant">
      <AiMark />
      <div className="gpt-turn-body">
        {children}
        {actions}
      </div>
    </div>
  );
}

function UserTurn({
  text,
  studentName,
}: {
  text: string;
  studentName: string;
}) {
  return (
    <div className="gpt-turn gpt-turn--user">
      <div className="gpt-user-bubble">{text}</div>
      <div className="gpt-user-avatar" title={studentName}>
        {studentName.slice(0, 1).toUpperCase()}
      </div>
    </div>
  );
}

function BriefChatCard({ title, body }: { title: string; body: BriefBody }) {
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
  projectInputs,
  chatMessages,
  clarifications,
  studentName,
  historyItems,
  brief,
  briefBody,
  questionSet,
  questions,
}: {
  project: ResearchProject;
  initialIdea: string;
  projectInputs: ProjectInput[];
  chatMessages: IdeaChatMessage[];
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
  const endRef = useRef<HTMLDivElement>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  const calculatorButtonRef = useRef<HTMLButtonElement>(null);
  const pendingWas = useRef(false);
  const sendLockRef = useRef(false);
  const autoBootRef = useRef(false);
  const revealTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const latestChatRef = useRef(chatMessages);

  const [draft, setDraft] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [calculatorOpen, setCalculatorOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [thinking, setThinking] = useState(false);
  const [heldChat, setHeldChat] = useState(chatMessages);

  const [beginState, beginAction, beginPending] = useActionState(
    beginIdeaAnalystChat,
    emptyState,
  );
  const [chatState, chatAction, chatPending] = useActionState(
    sendIdeaChatMessage,
    emptyState,
  );
  const [clarifyState, clarifyAction, clarifyPending] = useActionState(
    startClarification,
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
    chatPending ||
    clarifyPending ||
    briefPending ||
    approveBriefPending ||
    questionsPending ||
    approveQsPending;

  const showThinking = thinking || pending;
  const chatError = beginState.error || chatState.error || "";
  // The mount effects can briefly clear heldChat before an auto-started
  // action publishes its persisted turns. Keep the original project seed
  // visible during that window, without creating an extra database turn.
  const bootPreview: IdeaChatMessage[] = initialIdea.trim() && !chatMessages.length
    ? [{
        id: `boot-preview-${project.id}`,
        project_id: project.id,
        role: "user",
        content: initialIdea.trim(),
        created_at: project.created_at,
      }]
    : [];
  const thread = showThinking
    ? (heldChat.length ? heldChat : chatMessages.length ? chatMessages : bootPreview)
    : chatMessages;
  const hasIdea = Boolean(initialIdea.trim() || projectInputs.length || thread.length);
  const isEmpty = !hasIdea && thread.length === 0;
  const showBriefInChat = Boolean(brief && briefBody);
  const showQuestionsInChat = Boolean(questionSet && questions.length);

  function flashToast(msg: string) {
    setToast(msg);
    window.setTimeout(() => setToast(null), 2800);
  }

  useEffect(() => {
    void wakeIdeaAnalystService();
  }, []);

  // Home → /idea already saved the idea: start ChatGPT-style first reply automatically.
  useEffect(() => {
    if (autoBootRef.current) return;
    if (chatMessages.length > 0) return;
    const seed = initialIdea.trim();
    if (!seed) return;
    autoBootRef.current = true;
    sendLockRef.current = true;
    setHeldChat([
      {
        id: `boot-${Date.now()}`,
        project_id: project.id,
        role: "user",
        content: seed,
        created_at: new Date().toISOString(),
      },
    ]);
    setThinking(true);
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("message", seed);
    formData.set("raw_idea", seed);
    startTransition(() => {
      chatAction(formData);
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- boot once on mount
  }, []);

  useEffect(() => {
    latestChatRef.current = chatMessages;
    if (!pending && !thinking) {
      if (chatMessages.length > 0 || !chatError) setHeldChat(chatMessages);
    }
  }, [chatMessages, pending, thinking, chatError]);

  useEffect(() => {
    if (!pending && !thinking) sendLockRef.current = false;
  }, [pending, thinking]);

  useEffect(() => {
    if (pending) {
      pendingWas.current = true;
      setThinking(true);
      return;
    }
    if (!pendingWas.current) return;
    const wait = thinkDelayMs();
    revealTimer.current = setTimeout(() => {
      setHeldChat(latestChatRef.current);
      pendingWas.current = false;
      setThinking(false);
      revealTimer.current = null;
    }, wait);
    return () => {
      if (revealTimer.current) {
        clearTimeout(revealTimer.current);
        revealTimer.current = null;
      }
    };
  }, [pending]);

  useEffect(() => {
    if (!thinking || pending) return;
    const t = window.setTimeout(() => {
      setHeldChat(latestChatRef.current);
      pendingWas.current = false;
      setThinking(false);
    }, 8000);
    return () => window.clearTimeout(t);
  }, [thinking, pending]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [thread.length, showThinking, brief?.id, questionSet?.id]);

  useEffect(() => {
    if (!calculatorOpen) composerRef.current?.focus();
  }, [thread.length, calculatorOpen]);

  useEffect(() => {
    const msg =
      beginState.error ||
      chatState.error ||
      clarifyState.error ||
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
    chatState,
    clarifyState,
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

  function isSendEnter(e: KeyboardEvent) {
    if (e.shiftKey) return false;
    if (e.nativeEvent.isComposing) return false;
    return e.key === "Enter" || e.code === "Enter";
  }

  function handleSend() {
    const text = draft.trim();
    if (!text || showThinking || sendLockRef.current) return;
    sendLockRef.current = true;
    setDraft("");
    requestAnimationFrame(() => resizeComposer());

    const optimistic: IdeaChatMessage = {
      id: `local-${Date.now()}`,
      project_id: project.id,
      role: "user",
      content: text,
      created_at: new Date().toISOString(),
    };
    const base = thinking ? heldChat : chatMessages;
    setHeldChat([...base, optimistic]);
    setThinking(true);

    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("raw_idea", text);
    formData.set("message", text);
    if (project.domain) formData.set("domain_hint", project.domain);

    // First idea on an empty project: save + chat. Later turns: chat only.
    // Dispatch inside a transition so the optimistic message can paint before
    // the server action finishes. Calling the action directly holds the UI
    // until the reply returns, and pending never becomes true.
    startTransition(() => {
      if (!hasIdea) beginAction(formData);
      else chatAction(formData);
    });
  }

  function draftBriefNow() {
    if (pending || isEmpty) return;
    setThinking(true);
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("allow_partial", "1");
    startTransition(() => {
      briefAction(formData);
    });
  }

  function retryLast() {
    if (pending) return;
    const lastUser = [...thread].reverse().find((m) => m.role === "user");
    if (!lastUser) return;
    sendLockRef.current = true;
    setThinking(true);
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("message", lastUser.content);
    formData.set("raw_idea", lastUser.content);
    startTransition(() => {
      chatAction(formData);
    });
  }

  function applyStarter(text: string) {
    setDraft(text);
    requestAnimationFrame(() => {
      resizeComposer();
      composerRef.current?.focus();
    });
  }

  const placeholder = isEmpty
    ? "Describe your research idea — rough is fine…"
    : "Ask anything about this idea — uniqueness, methods, accuracy, next steps…";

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
          <button
            type="button"
            className="gpt-analyze-btn"
            disabled={briefPending || isEmpty || pending}
            onClick={draftBriefNow}
          >
            {briefPending ? "Drafting…" : "Draft brief"}
          </button>
        </div>
      </header>

      <main className="gpt-scroll" ref={scrollRef}>
        <div className={`gpt-thread${isEmpty ? " gpt-thread--empty" : ""}`}>
          {isEmpty && !showThinking ? (
            <div className="gpt-empty">
              <AiMark />
              <h1 className="gpt-empty-title">What are you trying to figure out?</h1>
              <p className="gpt-empty-sub">
                Start a new chat with any rough idea. You’ll see your message,
                get a real reply, then ask follow-ups — like ChatGPT.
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
              {thread.map((msg) =>
                msg.role === "user" ? (
                  <UserTurn
                    key={msg.id}
                    text={msg.content}
                    studentName={studentName}
                  />
                ) : (
                  <AssistantTurn
                    key={msg.id}
                    actions={
                      <MessageActions
                        copyText={msg.content}
                        shareTitle={`${project.title} · Idea Analyst`}
                        onRetry={retryLast}
                        onToast={flashToast}
                        disabled={pending}
                      />
                    }
                  >
                    <div className="gpt-prose gpt-md">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {msg.content}
                      </ReactMarkdown>
                    </div>
                  </AssistantTurn>
                ),
              )}

              {!showThinking && thread.at(-1)?.role === "user" ? (
                <AssistantTurn>
                  <p className="gpt-prose gpt-prose--soft" role="status">
                    {chatError
                      ? chatError
                      : "The reply has not arrived yet. You can retry."}
                  </p>
                  <div className="gpt-inline-actions">
                    <button
                      type="button"
                      className="gpt-chip"
                      disabled={pending}
                      onClick={retryLast}
                    >
                      Retry
                    </button>
                  </div>
                </AssistantTurn>
              ) : null}

              {!isEmpty && thread.length > 0 && !showThinking ? (
                <div className="gpt-inline-actions" style={{ marginLeft: 46 }}>
                  <form action={clarifyAction} onSubmit={() => setThinking(true)}>
                    <input type="hidden" name="project_id" value={project.id} />
                    <button
                      type="submit"
                      className="gpt-chip"
                      disabled={clarifyPending || pending}
                    >
                      Optional: coaching prompts
                    </button>
                  </form>
                  <button
                    type="button"
                    className="gpt-chip"
                    disabled={briefPending || pending}
                    onClick={draftBriefNow}
                  >
                    Draft a brief
                  </button>
                </div>
              ) : null}

              {showBriefInChat && brief && briefBody ? (
                <AssistantTurn
                  actions={
                    <MessageActions
                      copyText={briefCopyText(
                        brief.title || "Research brief",
                        briefBody,
                      )}
                      shareTitle={brief.title || project.title}
                      onRetry={draftBriefNow}
                      onToast={flashToast}
                      disabled={pending}
                    />
                  }
                >
                  <p className="gpt-prose">
                    Optional artifact — a provisional brief you can keep refining in chat.
                  </p>
                  <BriefChatCard
                    title={brief.title || "Research brief"}
                    body={briefBody}
                  />
                  <div className="gpt-inline-actions">
                    {brief.status !== "approved" ? (
                      <form
                        action={approveBriefAction}
                        onSubmit={() => setThinking(true)}
                      >
                        <input type="hidden" name="project_id" value={project.id} />
                        <input type="hidden" name="brief_id" value={brief.id} />
                        <button
                          type="submit"
                          className="gpt-chip gpt-chip--primary"
                          disabled={approveBriefPending || pending}
                        >
                          {approveBriefPending ? "Saving…" : "Keep this brief"}
                        </button>
                      </form>
                    ) : (
                      <form
                        action={questionsAction}
                        onSubmit={() => setThinking(true)}
                      >
                        <input type="hidden" name="project_id" value={project.id} />
                        <button
                          type="submit"
                          className="gpt-chip gpt-chip--primary"
                          disabled={questionsPending || pending}
                        >
                          {questionsPending
                            ? "Drafting…"
                            : "Draft research questions"}
                        </button>
                      </form>
                    )}
                    <Link
                      href={`/projects/${project.id}/brief`}
                      className="gpt-chip"
                    >
                      Open editor
                    </Link>
                  </div>
                </AssistantTurn>
              ) : null}

              {showQuestionsInChat ? (
                <AssistantTurn>
                  <p className="gpt-prose">Candidate research questions:</p>
                  <div className="gpt-artifact">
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
                  {questionSet && questionSet.status !== "approved" ? (
                    <form
                      action={approveQsAction}
                      className="gpt-inline-actions"
                      onSubmit={() => setThinking(true)}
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
                        disabled={approveQsPending || pending}
                      >
                        Approve these questions
                      </button>
                    </form>
                  ) : null}
                </AssistantTurn>
              ) : null}

              {showThinking ? <ThinkingRow /> : null}
              <div ref={endRef} aria-hidden="true" />
            </>
          )}
        </div>
      </main>

      <div className="gpt-composer-wrap">
        {calculatorOpen ? (
          <ResearchMathPanel projectId={project.id} onClose={() => {
            setCalculatorOpen(false);
            requestAnimationFrame(() => calculatorButtonRef.current?.focus());
          }} />
        ) : null}
        <form
          className="gpt-composer"
          onSubmit={(e: FormEvent<HTMLFormElement>) => {
            e.preventDefault();
            handleSend();
          }}
        >
          <textarea
            ref={composerRef}
            className="gpt-composer-input"
            rows={1}
            name="message"
            placeholder={placeholder}
            aria-label="Message Idea Analyst"
            aria-busy={showThinking || undefined}
            value={draft}
            onChange={(e) => {
              setDraft(e.target.value);
              resizeComposer();
            }}
            onKeyDown={(e) => {
              if (!isSendEnter(e)) return;
              e.preventDefault();
              e.stopPropagation();
              e.currentTarget.form?.requestSubmit();
            }}
          />
          <div className="gpt-composer-bar">
            <div className="gpt-composer-tools">
              <button type="button" ref={calculatorButtonRef} className="gpt-tool-btn"
                aria-expanded={calculatorOpen} disabled={calculatorOpen}
                onClick={() => setCalculatorOpen(true)}>
                Research calculator
              </button>
              {!isEmpty ? (
                <button
                  type="button"
                  className="gpt-tool-btn"
                  disabled={briefPending || pending}
                  onClick={draftBriefNow}
                >
                  Draft brief
                </button>
              ) : null}
            </div>
            <button
              type="submit"
              className="gpt-send"
              aria-label="Send message (Enter)"
              title="Enter to send · Shift+Enter for new line"
              disabled={showThinking || !draft.trim()}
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
        </form>
        <p className="gpt-footer-hint">
          Enter to send · Shift+Enter for new line · ChatGPT-style Q&amp;A on your idea
          {clarifications.length
            ? " · older coaching prompts stay optional"
            : ""}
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
