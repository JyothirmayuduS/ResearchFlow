"use client";

import Link from "next/link";
import {
  useActionState,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type ReactNode,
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
  getActiveRoundItems,
  getLatestClarificationRunId,
  getVisibleClarificationItems,
  isClarificationAnswered,
  isClarificationSkipped,
} from "@/lib/clarification";
import type { BriefBody } from "@/lib/idea-contracts";
import type {
  ClarificationItem,
  ProjectInput,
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

function questionsCopyText(questions: ResearchQuestion[]) {
  return questions
    .map((q, i) => {
      const why = q.rationale ? `\n   ${q.rationale}` : "";
      return `${i + 1}. ${q.question}${why}`;
    })
    .join("\n\n");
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
    const payload = {
      title: shareTitle || "ResearchFlow Idea Analyst",
      text: copyText.slice(0, 500),
      url,
    };
    try {
      if (navigator.share) {
        await navigator.share(payload);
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
  muted,
}: {
  text: string;
  studentName: string;
  muted?: boolean;
}) {
  return (
    <div className="gpt-turn gpt-turn--user">
      <div className={`gpt-user-bubble${muted ? " gpt-user-bubble--muted" : ""}`}>
        {text}
      </div>
      <div className="gpt-user-avatar" title={studentName}>
        {studentName.slice(0, 1).toUpperCase()}
      </div>
    </div>
  );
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

type TimelineEvent =
  | { kind: "idea"; key: string; at: string; text: string }
  | { kind: "summary"; key: string; at: string; text: string }
  | {
      kind: "question";
      key: string;
      at: string;
      item: ClarificationItem;
      bridge: "skip" | "answer" | null;
      isActive: boolean;
    }
  | { kind: "answer"; key: string; at: string; text: string }
  | { kind: "skip"; key: string; at: string };

export function JuiceIdeaChatWorkspace({
  project,
  initialIdea,
  projectInputs,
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
  projectInputs: ProjectInput[];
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
  const sendLockRef = useRef(false);
  const revealTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const heldRef = useRef({
    inputs: projectInputs,
    items: clarifications,
    idea: initialIdea,
  });
  // Keep server props in a ref so the reveal timer is not cancelled by
  // revalidation array identity changes (that bug left the composer disabled).
  const latestServerRef = useRef({
    initialIdea,
    projectInputs,
    clarifications,
  });

  const [draft, setDraft] = useState("");
  const [historyOpen, setHistoryOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [thinking, setThinking] = useState(false);
  const [heldIdea, setHeldIdea] = useState(initialIdea);
  const [heldInputs, setHeldInputs] = useState(projectInputs);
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

  function flashToast(msg: string) {
    setToast(msg);
    window.setTimeout(() => setToast(null), 2800);
  }

  function beginThinking() {
    if (revealTimer.current) {
      clearTimeout(revealTimer.current);
      revealTimer.current = null;
    }
    const snapIdea = pending || thinking ? heldIdea : initialIdea;
    const snapInputs = pending || thinking ? heldInputs : projectInputs;
    const snapItems = pending || thinking ? heldItems : clarifications;
    heldRef.current = { idea: snapIdea, inputs: snapInputs, items: snapItems };
    setHeldIdea(snapIdea);
    setHeldInputs(snapInputs);
    setHeldItems(snapItems);
    setThinking(true);
  }

  useEffect(() => {
    void wakeIdeaAnalystService();
  }, []);

  useEffect(() => {
    latestServerRef.current = {
      initialIdea,
      projectInputs,
      clarifications,
    };
    if (!pending && !thinking) {
      setHeldIdea(initialIdea);
      setHeldInputs(projectInputs);
      setHeldItems(clarifications);
      heldRef.current = {
        idea: initialIdea,
        inputs: projectInputs,
        items: clarifications,
      };
    }
  }, [initialIdea, projectInputs, clarifications, pending, thinking]);

  // Only watch `pending`. Depending on projectInputs/clarifications here used to
  // cancel the reveal timer on every RSC refresh and leave thinking=true forever,
  // which disabled the composer (no typing / Enter / paste / backspace).
  useEffect(() => {
    if (pending) {
      pendingWas.current = true;
      setThinking(true);
      return;
    }
    if (!pendingWas.current) return;

    const wait = thinkDelayMs();
    revealTimer.current = setTimeout(() => {
      const latest = latestServerRef.current;
      setHeldIdea(latest.initialIdea);
      setHeldInputs(latest.projectInputs);
      setHeldItems(latest.clarifications);
      heldRef.current = {
        idea: latest.initialIdea,
        inputs: latest.projectInputs,
        items: latest.clarifications,
      };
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

  // Unlock send after the in-flight action finishes (or never started).
  useEffect(() => {
    if (!pending) sendLockRef.current = false;
  }, [pending]);

  // Safety net: never leave the thread blank behind a stuck "Thinking…" row.
  useEffect(() => {
    if (!thinking || pending) return;
    const t = window.setTimeout(() => {
      const latest = latestServerRef.current;
      setHeldIdea(latest.initialIdea);
      setHeldInputs(latest.projectInputs);
      setHeldItems(latest.clarifications);
      heldRef.current = {
        idea: latest.initialIdea,
        inputs: latest.projectInputs,
        items: latest.clarifications,
      };
      pendingWas.current = false;
      setThinking(false);
    }, 8000);
    return () => window.clearTimeout(t);
  }, [thinking, pending]);

  const idea = pending || thinking ? heldIdea : initialIdea;
  const inputs = pending || thinking ? heldInputs : projectInputs;
  const items = pending || thinking ? heldItems : clarifications;

  const displayInputs = useMemo(() => {
    if (inputs.length) return inputs;
    if (idea.trim()) {
      return [
        {
          id: "legacy-idea",
          project_id: project.id,
          source: "manual" as const,
          raw_idea: idea,
          domain_hint: project.domain || null,
          created_by: null,
          created_at: project.created_at || "",
        },
      ];
    }
    return [];
  }, [inputs, idea, project.id, project.domain, project.created_at]);

  const activeItem = useMemo(
    () => getActiveClarificationItem(items),
    [items],
  );
  const activeRound = useMemo(() => getActiveRoundItems(items), [items]);
  const latestRunId = useMemo(
    () => getLatestClarificationRunId(items),
    [items],
  );
  const visibleQuestions = useMemo(
    () => getVisibleClarificationItems(items),
    [items],
  );

  const clarifiedCount = useMemo(
    () =>
      activeRound.filter(
        (i) => isClarificationAnswered(i) || isClarificationSkipped(i),
      ).length,
    [activeRound],
  );
  const roundTotal = activeRound.length;
  const totalQuestions = items.length;

  const timeline = useMemo(() => {
    const events: Array<TimelineEvent & { seq: number }> = [];
    let seq = 0;
    for (const input of displayInputs) {
      events.push({
        kind: "idea",
        key: `idea-${input.id}`,
        at: input.created_at || "",
        text: input.raw_idea,
        seq: seq++,
      });
    }

    let summaryInserted = false;
    visibleQuestions.forEach((item, index) => {
      const prev = index > 0 ? visibleQuestions[index - 1] : null;
      const bridge =
        prev && isClarificationSkipped(prev)
          ? "skip"
          : prev && isClarificationAnswered(prev)
            ? "answer"
            : null;

      if (
        !summaryInserted &&
        clarifySummary &&
        latestRunId &&
        item.idea_run_id === latestRunId
      ) {
        events.push({
          kind: "summary",
          key: `summary-${latestRunId}`,
          at: item.created_at,
          text: clarifySummary,
          seq: seq++,
        });
        summaryInserted = true;
      }

      events.push({
        kind: "question",
        key: `q-${item.id}`,
        at: item.created_at,
        item,
        bridge,
        isActive: activeItem?.id === item.id,
        seq: seq++,
      });

      if (isClarificationAnswered(item)) {
        events.push({
          kind: "answer",
          key: `a-${item.id}`,
          at: item.answered_at || item.created_at,
          text: String(item.answer || ""),
          seq: seq++,
        });
      } else if (isClarificationSkipped(item)) {
        events.push({
          kind: "skip",
          key: `s-${item.id}`,
          at: item.answered_at || item.created_at,
          seq: seq++,
        });
      }
    });

    events.sort((a, b) => {
      const byTime = (a.at || "").localeCompare(b.at || "");
      if (byTime !== 0) return byTime;
      return a.seq - b.seq;
    });
    return events;
  }, [
    displayInputs,
    visibleQuestions,
    clarifySummary,
    latestRunId,
    activeItem?.id,
  ]);

  const isEmpty = displayInputs.length === 0;
  const lastInputAt = displayInputs[displayInputs.length - 1]?.created_at || "";
  const hasCoachingAfterLatestIdea = items.some(
    (item) => !lastInputAt || item.created_at >= lastInputAt,
  );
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
  const showKickoff =
    !isEmpty &&
    !showBriefInChat &&
    !hasCoachingAfterLatestIdea &&
    !activeItem;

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
    timeline.length,
    showThinking,
    draft.length === 0,
    brief?.id,
    questionSet?.id,
    clarifySummary,
  ]);

  useEffect(() => {
    // Keep the box usable while the assistant is thinking — ChatGPT does this too.
    composerRef.current?.focus();
  }, [composerMode, activeItem?.id]);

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

  function isSendEnter(e: KeyboardEvent) {
    if (e.shiftKey) return false;
    // Grammarly / IME: only skip while composing — not every keyCode 229.
    if (e.nativeEvent.isComposing) return false;
    return e.key === "Enter" || e.code === "Enter";
  }

  function handleSend() {
    const text = draft.trim();
    // Sync lock beats React pending (Enter key-repeat was firing 3× before pending flipped).
    if (!text || pending || sendLockRef.current) return;
    sendLockRef.current = true;
    setDraft("");
    requestAnimationFrame(() => resizeComposer());

    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("raw_idea", text);
    if (project.domain) formData.set("domain_hint", project.domain);

    if (composerMode === "answer" && activeItem) {
      const snapIdea = thinking ? heldIdea : initialIdea;
      const snapInputs = thinking ? heldInputs : projectInputs;
      const baseItems = thinking ? heldItems : clarifications;
      const nextItems = baseItems.map((item) =>
        item.id === activeItem.id
          ? {
              ...item,
              answer: text,
              answered_at: new Date().toISOString(),
            }
          : item,
      );
      if (revealTimer.current) {
        clearTimeout(revealTimer.current);
        revealTimer.current = null;
      }
      heldRef.current = { idea: snapIdea, inputs: snapInputs, items: nextItems };
      setHeldIdea(snapIdea);
      setHeldInputs(snapInputs);
      setHeldItems(nextItems);
      setThinking(true);
      formData.set("item_id", activeItem.id);
      formData.set("answer", text);
      answerAction(formData);
      return;
    }

    // capture / revise / open — append idea and keep the full transcript on screen.
    const baseInputs = thinking ? heldInputs : projectInputs;
    const optimistic: ProjectInput = {
      id: `local-${Date.now()}`,
      project_id: project.id,
      source: "manual",
      raw_idea: text,
      domain_hint: project.domain || null,
      created_by: null,
      created_at: new Date().toISOString(),
    };
    const nextInputs = [...baseInputs, optimistic];
    const snapItems = thinking ? heldItems : clarifications;
    if (revealTimer.current) {
      clearTimeout(revealTimer.current);
      revealTimer.current = null;
    }
    heldRef.current = { idea: text, inputs: nextInputs, items: snapItems };
    setHeldIdea(text);
    setHeldInputs(nextInputs);
    setHeldItems(snapItems);
    setThinking(true);
    beginAction(formData);
  }

  function draftBriefNow() {
    if (pending || isEmpty) return;
    beginThinking();
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("allow_partial", "1");
    briefAction(formData);
  }

  function skipActive() {
    if (!activeItem || pending) return;
    beginThinking();
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("item_id", activeItem.id);
    skipAction(formData);
  }

  function retryClarify() {
    if (pending) return;
    beginThinking();
    const formData = new FormData();
    formData.set("project_id", project.id);
    clarifyAction(formData);
  }

  function retryBrief() {
    if (pending) return;
    beginThinking();
    const formData = new FormData();
    formData.set("project_id", project.id);
    formData.set("allow_partial", "1");
    briefAction(formData);
  }

  function retryQuestions() {
    if (pending) return;
    beginThinking();
    const formData = new FormData();
    formData.set("project_id", project.id);
    questionsAction(formData);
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
    : roundTotal > 0
      ? `${clarifiedCount}/${roundTotal} replies · Skip anytime · Draft brief anytime`
      : "Chat like ChatGPT — prior turns stay · Copy / Share on replies";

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
              {timeline.map((event) => {
                if (event.kind === "idea") {
                  return (
                    <UserTurn
                      key={event.key}
                      text={event.text}
                      studentName={studentName}
                    />
                  );
                }
                if (event.kind === "summary") {
                  return (
                    <AssistantTurn
                      key={event.key}
                      actions={
                        <MessageActions
                          copyText={event.text}
                          shareTitle={`${project.title} · coaching notes`}
                          onRetry={retryClarify}
                          onToast={flashToast}
                          disabled={showThinking}
                        />
                      }
                    >
                      {event.text.split(/\n\n+/).map((para) => (
                        <p key={para.slice(0, 48)} className="gpt-prose">
                          {para}
                        </p>
                      ))}
                    </AssistantTurn>
                  );
                }
                if (event.kind === "question") {
                  return (
                    <AssistantTurn
                      key={event.key}
                      actions={
                        <MessageActions
                          copyText={event.item.question}
                          shareTitle={`${project.title} · coaching prompt`}
                          onToast={flashToast}
                          disabled={showThinking}
                        />
                      }
                    >
                      {event.bridge === "skip" ? (
                        <p className="gpt-prose gpt-prose--soft">
                          Totally fine — we can leave that open.
                        </p>
                      ) : null}
                      {event.bridge === "answer" ? (
                        <p className="gpt-prose gpt-prose--soft">
                          Nice — building on that:
                        </p>
                      ) : null}
                      <p className="gpt-prose gpt-prose--question">
                        {event.item.question}
                        {!event.item.required ? (
                          <span className="gpt-optional"> · optional</span>
                        ) : null}
                      </p>
                      {event.isActive ? (
                        <div className="gpt-inline-actions">
                          <button
                            type="button"
                            className="gpt-chip"
                            disabled={pending}
                            onClick={skipActive}
                          >
                            Skip
                          </button>
                          <button
                            type="button"
                            className="gpt-chip"
                            disabled={briefPending || pending}
                            onClick={draftBriefNow}
                          >
                            Draft brief from what we have
                          </button>
                        </div>
                      ) : null}
                    </AssistantTurn>
                  );
                }
                if (event.kind === "answer") {
                  return (
                    <UserTurn
                      key={event.key}
                      text={event.text}
                      studentName={studentName}
                    />
                  );
                }
                return (
                  <UserTurn
                    key={event.key}
                    text="Skipped for now"
                    studentName={studentName}
                    muted
                  />
                );
              })}

              {showKickoff ? (
                <AssistantTurn
                  actions={
                    <MessageActions
                      copyText="Got it — that is enough to start. I can coach you through a couple of optional prompts, or draft a provisional brief from what you already wrote."
                      shareTitle={`${project.title} · Idea Analyst`}
                      onRetry={retryClarify}
                      onToast={flashToast}
                      disabled={showThinking}
                    />
                  }
                >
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
                </AssistantTurn>
              ) : null}

              {!activeItem &&
              totalQuestions > 0 &&
              !showBriefInChat &&
              hasCoachingAfterLatestIdea ? (
                <AssistantTurn
                  actions={
                    <MessageActions
                      copyText="We have enough to draft a provisional brief in this chat. You can still refine it after."
                      shareTitle={`${project.title} · Idea Analyst`}
                      onRetry={retryBrief}
                      onToast={flashToast}
                      disabled={pending}
                    />
                  }
                >
                  <p className="gpt-prose">
                    We have enough to draft a provisional brief in this chat.
                    You can still refine it after.
                  </p>
                  <div className="gpt-inline-actions">
                    <button
                      type="button"
                      className="gpt-chip gpt-chip--primary"
                      disabled={briefPending || pending}
                      onClick={draftBriefNow}
                    >
                      {briefPending ? "Drafting…" : "Draft the brief here"}
                    </button>
                  </div>
                </AssistantTurn>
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
                      onRetry={retryBrief}
                      onToast={flashToast}
                      disabled={pending}
                    />
                  }
                >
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
                          disabled={approveBriefPending || pending}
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
                          disabled={questionsPending || pending}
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
                    <button
                      type="button"
                      className="gpt-chip"
                      disabled={briefPending || pending}
                      onClick={draftBriefNow}
                    >
                      Regenerate
                    </button>
                  </div>
                </AssistantTurn>
              ) : null}

              {showQuestionsInChat ? (
                <AssistantTurn
                  actions={
                    <MessageActions
                      copyText={questionsCopyText(questions)}
                      shareTitle={`${project.title} · research questions`}
                      onRetry={retryQuestions}
                      onToast={flashToast}
                      disabled={showThinking}
                    />
                  }
                >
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
                </AssistantTurn>
              ) : null}

              {showThinking ? <ThinkingRow /> : null}
            </>
          )}
        </div>
      </main>

      <div className="gpt-composer-wrap">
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
              // Enter = send; Shift+Enter = newline (ChatGPT-style).
              // Prefer form requestSubmit so Grammarly / extensions are less likely
              // to swallow the handler.
              if (!isSendEnter(e)) return;
              e.preventDefault();
              e.stopPropagation();
              e.currentTarget.form?.requestSubmit();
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
              disabled={pending || !draft.trim()}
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
