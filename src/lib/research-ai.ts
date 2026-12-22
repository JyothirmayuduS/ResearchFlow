import {
  BriefOutputSchema,
  ChatOutputSchema,
  ClarifyOutputSchema,
  QuestionsOutputSchema,
  fixtureBrief,
  fixtureChat,
  fixtureClarify,
  fixtureQuestions,
  type BriefBody,
  type BriefOutput,
  type ChatOutput,
  type ClarifyOutput,
  type QuestionsOutput,
} from "@/lib/idea-contracts";

type ClarifyRequest = {
  raw_idea: string;
  domain?: string | null;
  project_title?: string | null;
};

type BriefRequest = {
  raw_idea: string;
  domain?: string | null;
  answers: { question: string; answer: string }[];
};

type QuestionsRequest = {
  brief_title: string;
  brief_body: BriefBody;
};

type ChatRequest = {
  raw_idea: string;
  domain?: string | null;
  project_title?: string | null;
  messages: { role: "user" | "assistant"; content: string }[];
  user_message: string;
};

export type AiFailureCategory =
  | "not_configured"
  | "auth"
  | "rate_limit"
  | "timeout"
  | "unavailable"
  | "invalid_response"
  | "not_found"
  | "model_unavailable"
  | "client_cancelled"
  | "internal_error"
  | "unknown";

export class ResearchAiError extends Error {
  readonly category: AiFailureCategory;
  readonly status: number | null;
  readonly requestId: string;

  constructor(
    message: string,
    category: AiFailureCategory,
    status: number | null = null,
    requestId = "",
  ) {
    super(message);
    this.name = "ResearchAiError";
    this.category = category;
    this.status = status;
    this.requestId = requestId;
  }
}

type RemoteEnvelope<T> = {
  result: T;
  provider: string;
  model: string;
  prompt_version: string;
  latency_ms: number;
  request_id: string;
  fallback_attempts: number;
};

type RunResult<T> = {
  result: T;
  provider: string;
  model: string;
  prompt_version: string;
  latency_ms: number;
  request_id: string;
};

const WAKE_TIMEOUT_MS = 8_000;

/** Default Next.js → FastAPI wait. Production debate turns have completed near 186s. */
export const DEFAULT_RESEARCH_AI_FETCH_TIMEOUT_MS = 240_000;

/**
 * Stay under the Vercel Hobby 300s function maximum, leaving room for
 * auth, persistence, and response overhead around the FastAPI call.
 */
export const MAX_RESEARCH_AI_FETCH_TIMEOUT_MS = 290_000;

export function researchAiFetchTimeoutMs(): number {
  const raw = process.env.RESEARCH_AI_FETCH_TIMEOUT_MS?.trim();
  const parsed = raw ? Number.parseInt(raw, 10) : NaN;
  if (Number.isFinite(parsed) && parsed >= 5_000) {
    return Math.min(parsed, MAX_RESEARCH_AI_FETCH_TIMEOUT_MS);
  }
  return DEFAULT_RESEARCH_AI_FETCH_TIMEOUT_MS;
}

/** Never surface provider API keys / query tokens in UI error toasts. */
export function redactSecrets(text: string): string {
  return text
    .replace(/([?&]key=)[^&\s"']+/gi, "$1[REDACTED]")
    .replace(/(api[_-]?key=)[^&\s"']+/gi, "$1[REDACTED]")
    .replace(/(Bearer\s+)[A-Za-z0-9._-]+/gi, "$1[REDACTED]")
    .replace(/\bgsk_[A-Za-z0-9]+/g, "[REDACTED]")
    .replace(/\bAIza[A-Za-z0-9_-]+/g, "[REDACTED]")
    .replace(/\bAQ\.[A-Za-z0-9_-]+/g, "[REDACTED]")
    .replace(/\bsk-[A-Za-z0-9_-]{8,}/g, "[REDACTED]")
    .replace(/https?:\/\/\S+/g, "[url]");
}

function researchAiUrl(): string {
  return process.env.RESEARCH_AI_URL?.replace(/\/$/, "") || "";
}

function researchAiToken(): string {
  return process.env.RESEARCH_AI_SERVICE_TOKEN?.trim() || "";
}

function researchAiConfigured(): boolean {
  return Boolean(researchAiUrl());
}

/**
 * Fixture coaching is allowed only when no live FastAPI URL is configured
 * and the process is not a production deploy. Production must fail closed.
 */
export function allowLocalFixtureFallback(): boolean {
  if (researchAiConfigured()) return false;
  if (process.env.NODE_ENV === "production") return false;
  if (process.env.RESEARCH_AI_ALLOW_FIXTURE === "1") return true;
  if (process.env.NODE_ENV === "test") return true;
  return true;
}

function newRequestId(): string {
  return `rf-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function logAiEvent(event: Record<string, unknown>): void {
  console.info(JSON.stringify({ event: "research_ai_request", ...event }));
}

function classifyHttpStatus(status: number): AiFailureCategory {
  if (status === 401 || status === 403) return "auth";
  if (status === 404) return "not_found";
  if (status === 429) return "rate_limit";
  if (status === 499) return "client_cancelled";
  if (status === 504) return "timeout";
  if (status === 500) return "internal_error";
  if (status >= 500) return "unavailable";
  return "unknown";
}

const BODY_FAILURE_CATEGORIES = new Set<AiFailureCategory>([
  "not_configured",
  "auth",
  "rate_limit",
  "timeout",
  "unavailable",
  "invalid_response",
  "not_found",
  "model_unavailable",
  "client_cancelled",
  "internal_error",
  "unknown",
]);

function categoryFromBody(
  status: number,
  bodyCategory: string | undefined,
): AiFailureCategory {
  if (bodyCategory && BODY_FAILURE_CATEGORIES.has(bodyCategory as AiFailureCategory)) {
    return bodyCategory as AiFailureCategory;
  }
  return classifyHttpStatus(status);
}

function messageForCategory(
  category: AiFailureCategory,
  path: string,
  status: number | null,
  detail: string,
): string {
  const suffix = detail ? `: ${detail}` : "";
  switch (category) {
    case "not_configured":
      return `Research AI is not configured${suffix}`;
    case "auth":
      return `Research AI authentication failed (${status ?? "auth"})${suffix}`;
    case "rate_limit":
      return `Research AI rate limited the request${suffix}`;
    case "timeout":
      return `Research AI request timed out. The reply was not saved. You can retry.${suffix}`;
    case "not_found":
      return `Research AI endpoint ${path} was not found${suffix}`;
    case "invalid_response":
      return `Research AI returned a malformed response${suffix}`;
    case "model_unavailable":
      return `Research AI model unavailable${suffix}`;
    case "client_cancelled":
      return `Research AI request was cancelled. The reply was not saved.${suffix}`;
    case "internal_error":
      return `Research AI internal error${suffix}`;
    case "unavailable":
      return `Research AI upstream failure (${status ?? "5xx"})${suffix}`;
    default:
      return `research-ai ${path} failed${status ? `: ${status}` : ""}${suffix}`;
  }
}

function requireLiveConfig(): { base: string; token: string } {
  const base = researchAiUrl();
  const token = researchAiToken();
  if (!base) {
    throw new ResearchAiError(
      "RESEARCH_AI_URL is not configured.",
      "not_configured",
    );
  }
  if (!token) {
    throw new ResearchAiError(
      "RESEARCH_AI_SERVICE_TOKEN is not configured.",
      "not_configured",
    );
  }
  return { base, token };
}

/**
 * Best-effort /health ping to wake a cold Render/Fly free-tier host before the
 * user clicks Ask clarifying questions / Analyze now.
 */
export async function wakeResearchAi(): Promise<void> {
  const base = researchAiUrl();
  if (!base) return;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), WAKE_TIMEOUT_MS);
  try {
    await fetch(`${base}/health`, {
      method: "GET",
      cache: "no-store",
      signal: controller.signal,
    });
  } catch {
    /* ignore — warm-up is opportunistic */
  } finally {
    clearTimeout(timer);
  }
}

async function callResearchAi<T>(
  path: string,
  body: unknown,
  schema: { parse: (data: unknown) => T },
  requestType: string,
): Promise<RemoteEnvelope<T>> {
  const { base, token } = requireLiveConfig();
  const requestId = newRequestId();
  const started = Date.now();
  const timeoutMs = researchAiFetchTimeoutMs();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${base}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
        "X-Request-ID": requestId,
      },
      body: JSON.stringify(body),
      cache: "no-store",
      signal: controller.signal,
    });

    const latency = Date.now() - started;
    if (!res.ok) {
      let detail = "";
      let bodyCategory: string | undefined;
      try {
        const errBody = (await res.json()) as {
          detail?: string;
          failure_category?: string;
        };
        if (errBody?.detail) detail = redactSecrets(String(errBody.detail));
        if (errBody?.failure_category) bodyCategory = String(errBody.failure_category);
      } catch {
        /* ignore */
      }
      const category = categoryFromBody(res.status, bodyCategory);
      logAiEvent({
        request_id: requestId,
        request_type: requestType,
        latency_ms: latency,
        success: false,
        failure_category: category,
        status: res.status,
        delivery: "not_delivered",
      });
      throw new ResearchAiError(
        messageForCategory(category, path, res.status, detail),
        category,
        res.status,
        requestId,
      );
    }

    let json: Record<string, unknown>;
    try {
      json = (await res.json()) as Record<string, unknown>;
    } catch {
      logAiEvent({
        request_id: requestId,
        request_type: requestType,
        latency_ms: latency,
        success: false,
        failure_category: "invalid_response",
      });
      throw new ResearchAiError(
        messageForCategory("invalid_response", path, res.status, ""),
        "invalid_response",
        res.status,
        requestId,
      );
    }

    const meta = (json._meta as Record<string, string> | undefined) || {};
    const rest = { ...json };
    delete rest._meta;
    const liveProvider = String(meta.provider || "").trim().toLowerCase();
    const liveModel = String(meta.model || "").trim().toLowerCase();
    const liveMode = String(meta.ai_mode || "").trim().toLowerCase();
    if (
      process.env.NODE_ENV === "production" &&
      (liveProvider === "fixture" ||
        liveModel === "deterministic" ||
        liveMode === "fixture")
    ) {
      logAiEvent({
        request_id: meta.request_id || requestId,
        request_type: requestType,
        provider: meta.provider || "",
        model: meta.model || "",
        latency_ms: latency,
        success: false,
        failure_category: "invalid_response",
      });
      throw new ResearchAiError(
        "Research AI returned a fixture result on a live production path.",
        "invalid_response",
        res.status,
        requestId,
      );
    }
    let parsed: T;
    try {
      parsed = schema.parse(rest);
    } catch {
      logAiEvent({
        request_id: requestId,
        request_type: requestType,
        provider: meta.provider || "",
        model: meta.model || "",
        latency_ms: latency,
        success: false,
        failure_category: "invalid_response",
      });
      throw new ResearchAiError(
        messageForCategory("invalid_response", path, res.status, ""),
        "invalid_response",
        res.status,
        requestId,
      );
    }

    const latencyMs = Number.parseInt(meta.latency_ms || "", 10);
    logAiEvent({
      request_id: meta.request_id || requestId,
      request_type: requestType,
      provider: meta.provider || "research-ai",
      model: meta.model || "remote",
      latency_ms: Number.isFinite(latencyMs) ? latencyMs : latency,
      success: true,
      failure_category: "",
      fallback_attempts: Number.parseInt(meta.fallback_attempts || "0", 10) || 0,
      delivery: "received",
    });
    return {
      result: parsed,
      provider: meta.provider || "research-ai",
      model: meta.model || "remote",
      prompt_version: meta.prompt_version || "idea-analyst-v1",
      latency_ms: Number.isFinite(latencyMs) ? latencyMs : latency,
      request_id: meta.request_id || requestId,
      fallback_attempts: Number.parseInt(meta.fallback_attempts || "0", 10) || 0,
    };
  } catch (err) {
    if (err instanceof ResearchAiError) throw err;
    const aborted =
      (err instanceof Error && err.name === "AbortError") ||
      (typeof err === "object" &&
        err !== null &&
        "name" in err &&
        (err as { name?: string }).name === "AbortError");
    const category: AiFailureCategory = aborted ? "timeout" : "unavailable";
    logAiEvent({
      request_id: requestId,
      request_type: requestType,
      latency_ms: Date.now() - started,
      success: false,
      failure_category: category,
      timeout_ms: timeoutMs,
      aborted,
      delivery: aborted ? "not_delivered" : "unknown",
    });
    throw new ResearchAiError(
      messageForCategory(
        category,
        path,
        null,
        requestId ? ` Request ${requestId}` : "",
      ),
      category,
      aborted ? 504 : 502,
      requestId,
    );
  } finally {
    clearTimeout(timer);
  }
}

function fixtureMeta(promptVersion: string): Omit<RunResult<never>, "result"> {
  return {
    provider: "fixture",
    model: "deterministic",
    prompt_version: promptVersion,
    latency_ms: 0,
    request_id: "fixture",
  };
}

function asRunResult<T>(remote: RemoteEnvelope<T>): RunResult<T> {
  return {
    result: remote.result,
    provider: remote.provider,
    model: remote.model,
    prompt_version: remote.prompt_version,
    latency_ms: remote.latency_ms,
    request_id: remote.request_id,
  };
}

async function runLiveOrFixture<T>(
  path: string,
  body: unknown,
  schema: { parse: (data: unknown) => T },
  requestType: string,
  fixture: () => T,
  fixturePrompt: string,
): Promise<RunResult<T>> {
  if (!researchAiConfigured()) {
    if (!allowLocalFixtureFallback()) {
      throw new ResearchAiError(
        "RESEARCH_AI_URL is not configured.",
        "not_configured",
      );
    }
    return { result: fixture(), ...fixtureMeta(fixturePrompt) };
  }
  return asRunResult(await callResearchAi(path, body, schema, requestType));
}

export async function runChat(input: ChatRequest): Promise<RunResult<ChatOutput>> {
  return runLiveOrFixture(
    "/v1/idea/chat",
    input,
    ChatOutputSchema,
    "chat",
    () =>
      fixtureChat(
        input.raw_idea,
        input.user_message,
        input.messages.some((m) => m.role === "assistant"),
      ),
    "idea-chat-fixture-v1",
  );
}

export async function runClarify(
  input: ClarifyRequest,
): Promise<RunResult<ClarifyOutput>> {
  return runLiveOrFixture(
    "/v1/idea/clarify",
    input,
    ClarifyOutputSchema,
    "clarify",
    () => fixtureClarify(input.raw_idea, input.domain),
    "idea-clarify-fixture-v1",
  );
}

export async function runBrief(input: BriefRequest): Promise<RunResult<BriefOutput>> {
  return runLiveOrFixture(
    "/v1/idea/brief",
    input,
    BriefOutputSchema,
    "brief",
    () => fixtureBrief(input.raw_idea, input.answers, input.domain),
    "idea-brief-fixture-v1",
  );
}

export async function runQuestions(
  input: QuestionsRequest,
): Promise<RunResult<QuestionsOutput>> {
  return runLiveOrFixture(
    "/v1/idea/questions",
    input,
    QuestionsOutputSchema,
    "questions",
    () => fixtureQuestions(input.brief_title, input.brief_body),
    "idea-questions-fixture-v1",
  );
}
