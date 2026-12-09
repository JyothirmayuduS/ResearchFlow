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

type RemoteEnvelope<T> = {
  result: T;
  provider: string;
  model: string;
  prompt_version: string;
};

/**
 * Cap Next→FastAPI wait. Default ~55s so `ORCHESTRATION_MODE=debate`
 * (parallel collect + synthesizer) can finish; override with
 * RESEARCH_AI_FETCH_TIMEOUT_MS (e.g. 90000 on Vercel for debate).
 */
const FETCH_TIMEOUT_MS = (() => {
  const raw = process.env.RESEARCH_AI_FETCH_TIMEOUT_MS?.trim();
  const parsed = raw ? Number.parseInt(raw, 10) : NaN;
  if (Number.isFinite(parsed) && parsed >= 5_000) return parsed;
  return 55_000;
})();
const WAKE_TIMEOUT_MS = 8_000;

/** Never surface provider API keys / query tokens in UI error toasts. */
function redactSecrets(text: string): string {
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

function researchAiConfigured(): boolean {
  return Boolean(process.env.RESEARCH_AI_URL?.replace(/\/$/, ""));
}

/**
 * When RESEARCH_AI_URL is set, Next must talk to FastAPI and must not silently
 * fall back to in-process fixtures (production live path). Offline/dev without
 * the URL still uses local fixtures.
 */
function allowLocalFixtureFallback(): boolean {
  return !researchAiConfigured();
}

/**
 * Best-effort /health ping to wake a cold Render/Fly free-tier host before the
 * user clicks Ask clarifying questions / Analyze now.
 */
export async function wakeResearchAi(): Promise<void> {
  const base = process.env.RESEARCH_AI_URL?.replace(/\/$/, "");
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
): Promise<RemoteEnvelope<T> | null> {
  const base = process.env.RESEARCH_AI_URL?.replace(/\/$/, "");
  if (!base) return null;

  const token = process.env.RESEARCH_AI_SERVICE_TOKEN || "";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
  try {
    const res = await fetch(`${base}${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
      },
      body: JSON.stringify(body),
      cache: "no-store",
      signal: controller.signal,
    });

    if (!res.ok) {
      let detail = "";
      try {
        const errBody = (await res.json()) as { detail?: string };
        if (errBody?.detail) detail = `: ${redactSecrets(errBody.detail)}`;
      } catch {
        /* ignore */
      }
      throw new Error(`research-ai ${path} failed: ${res.status}${detail}`);
    }
    const json = (await res.json()) as Record<string, unknown>;
    const meta = (json._meta as Record<string, string> | undefined) || {};
    const { _meta: _ignored, ...rest } = json;
    return {
      result: schema.parse(rest),
      provider: meta.provider || "research-ai",
      model: meta.model || "remote",
      prompt_version: meta.prompt_version || "idea-analyst-v1",
    };
  } finally {
    clearTimeout(timer);
  }
}

export async function runChat(input: ChatRequest): Promise<{
  result: ChatOutput;
  provider: string;
  model: string;
  prompt_version: string;
}> {
  try {
    const remote = await callResearchAi(
      "/v1/idea/chat",
      input,
      ChatOutputSchema,
    );
    if (remote) return remote;
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    // Before research-ai is redeployed, /v1/idea/chat may 404 — still coach locally.
    if (msg.includes("404") || allowLocalFixtureFallback()) {
      console.warn("research-ai chat fallback:", err);
      return {
        result: fixtureChat(
          input.raw_idea,
          input.user_message,
          input.messages.some((m) => m.role === "assistant"),
        ),
        provider: "fixture",
        model: "deterministic",
        prompt_version: "idea-chat-fixture-v1",
      };
    }
    throw err instanceof Error ? err : new Error("research-ai chat failed");
  }

  return {
    result: fixtureChat(
      input.raw_idea,
      input.user_message,
      input.messages.some((m) => m.role === "assistant"),
    ),
    provider: "fixture",
    model: "deterministic",
    prompt_version: "idea-chat-fixture-v1",
  };
}

export async function runClarify(input: ClarifyRequest): Promise<{
  result: ClarifyOutput;
  provider: string;
  model: string;
  prompt_version: string;
}> {
  try {
    const remote = await callResearchAi(
      "/v1/idea/clarify",
      input,
      ClarifyOutputSchema,
    );
    if (remote) return remote;
  } catch (err) {
    if (!allowLocalFixtureFallback()) {
      throw err instanceof Error
        ? err
        : new Error("research-ai clarify failed");
    }
    console.warn("research-ai clarify fallback:", err);
  }

  return {
    result: fixtureClarify(input.raw_idea, input.domain),
    provider: "fixture",
    model: "deterministic",
    prompt_version: "idea-clarify-fixture-v1",
  };
}

export async function runBrief(input: BriefRequest): Promise<{
  result: BriefOutput;
  provider: string;
  model: string;
  prompt_version: string;
}> {
  try {
    const remote = await callResearchAi("/v1/idea/brief", input, BriefOutputSchema);
    if (remote) return remote;
  } catch (err) {
    if (!allowLocalFixtureFallback()) {
      throw err instanceof Error ? err : new Error("research-ai brief failed");
    }
    console.warn("research-ai brief fallback:", err);
  }

  return {
    result: fixtureBrief(input.raw_idea, input.answers, input.domain),
    provider: "fixture",
    model: "deterministic",
    prompt_version: "idea-brief-fixture-v1",
  };
}

export async function runQuestions(input: QuestionsRequest): Promise<{
  result: QuestionsOutput;
  provider: string;
  model: string;
  prompt_version: string;
}> {
  try {
    const remote = await callResearchAi(
      "/v1/idea/questions",
      input,
      QuestionsOutputSchema,
    );
    if (remote) return remote;
  } catch (err) {
    if (!allowLocalFixtureFallback()) {
      throw err instanceof Error
        ? err
        : new Error("research-ai questions failed");
    }
    console.warn("research-ai questions fallback:", err);
  }

  return {
    result: fixtureQuestions(input.brief_title, input.brief_body),
    provider: "fixture",
    model: "deterministic",
    prompt_version: "idea-questions-fixture-v1",
  };
}
