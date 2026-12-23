import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import {
  DEFAULT_RESEARCH_AI_FETCH_TIMEOUT_MS,
  MAX_RESEARCH_AI_FETCH_TIMEOUT_MS,
  ResearchAiError,
  researchAiFetchTimeoutMs,
  runChat,
  runClarify,
} from "./research-ai.ts";
import { mock } from "node:test";

const originalEnv = { ...process.env };
const originalFetch = globalThis.fetch;

function restoreEnv() {
  for (const key of Object.keys(process.env)) {
    if (!(key in originalEnv)) delete process.env[key];
  }
  Object.assign(process.env, originalEnv);
}

afterEach(() => {
  restoreEnv();
  globalThis.fetch = originalFetch;
});

const chatInput = {
  raw_idea: "Monitor hostel tank turbidity",
  user_message: "Which papers should I read?",
  messages: [] as { role: "user" | "assistant"; content: string }[],
};

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function abortError(): Error {
  const err = new Error("aborted");
  err.name = "AbortError";
  return err;
}

const liveChatBody = {
  status: "ok",
  evidence_refs: [],
  warnings: [],
  confidence: 0.7,
  output: { reply: "Live coaching reply about turbidity sensors." },
  _meta: {
    provider: "debate:gemini",
    model: "gemini-3.5-flash",
    prompt_version: "idea-analyst-v15.1-retrieval-coverage",
    latency_ms: "185000",
    request_id: "req-slow-live",
  },
};

function delayedLiveFetch(delayMs: number, onLateResolve?: () => void) {
  return (async (_url: string | URL | Request, init?: RequestInit) => {
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        onLateResolve?.();
        resolve();
      }, delayMs);
      init?.signal?.addEventListener("abort", () => {
        clearTimeout(timer);
        reject(abortError());
      });
    });
    return jsonResponse(200, liveChatBody);
  }) as typeof fetch;
}

describe("research-ai live path", () => {
  it("uses fixtures only when URL is unset outside production", async () => {
    delete process.env.RESEARCH_AI_URL;
    delete process.env.RESEARCH_AI_SERVICE_TOKEN;
    process.env.NODE_ENV = "test";
    const out = await runChat(chatInput);
    assert.equal(out.provider, "fixture");
    assert.equal(out.model, "deterministic");
    assert.match(out.result.output.reply, /hostel tank turbidity|research/i);
  });

  it("fails closed when the service URL is missing in production", async () => {
    delete process.env.RESEARCH_AI_URL;
    process.env.RESEARCH_AI_SERVICE_TOKEN = "secret";
    process.env.NODE_ENV = "production";
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "not_configured" &&
        /RESEARCH_AI_URL/.test(err.message),
    );
  });

  it("fails closed when the service token is missing", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    delete process.env.RESEARCH_AI_SERVICE_TOKEN;
    process.env.NODE_ENV = "production";
    await assert.rejects(
      () => runClarify({ raw_idea: "soil moisture" }),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "not_configured" &&
        /RESEARCH_AI_SERVICE_TOKEN/.test(err.message),
    );
  });

  it("returns a live chat response and sends the service token", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    let auth = "";
    globalThis.fetch = (async (_url, init) => {
      auth = String((init?.headers as Record<string, string>).Authorization || "");
      return jsonResponse(200, {
        status: "ok",
        evidence_refs: [],
        warnings: [],
        confidence: 0.7,
        output: { reply: "Live coaching reply about turbidity sensors." },
        _meta: {
          provider: "groq",
          model: "openai/gpt-oss-20b",
          prompt_version: "idea-analyst-v15.1-retrieval-coverage",
          latency_ms: "42",
          request_id: "req-live-1",
        },
      });
    }) as typeof fetch;

    const out = await runChat(chatInput);
    assert.equal(auth, "Bearer live-token");
    assert.equal(out.provider, "groq");
    assert.equal(out.latency_ms, 42);
    assert.equal(out.request_id, "req-live-1");
    assert.match(out.result.output.reply, /Live coaching/);
    assert.notEqual(out.provider, "fixture");
  });

  it("does not return fixture text on HTTP 404", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () => jsonResponse(404, { detail: "Not Found" })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "not_found" &&
        err.status === 404 &&
        !/Great seed idea/.test(err.message),
    );
  });

  it("classifies HTTP 401 and 403 as authentication failures", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    for (const status of [401, 403]) {
      globalThis.fetch = (async () =>
        jsonResponse(status, { detail: "Unauthorized" })) as typeof fetch;
      await assert.rejects(
        () => runChat(chatInput),
        (err: unknown) =>
          err instanceof ResearchAiError &&
          err.category === "auth" &&
          err.status === status,
      );
    }
  });

  it("classifies HTTP 429 as rate limiting", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () =>
      jsonResponse(429, { detail: "Too Many Requests" })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError && err.category === "rate_limit",
    );
  });

  it("classifies HTTP 5xx as upstream failure", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () =>
      jsonResponse(502, { detail: "bad gateway" })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "unavailable" &&
        /upstream failure \(502\)/.test(err.message),
    );
  });

  it("keeps model_unavailable distinct from a generic 502", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () =>
      jsonResponse(503, {
        detail: "model missing",
        failure_category: "model_unavailable",
      })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "model_unavailable" &&
        /model unavailable/.test(err.message),
    );
  });

  it("classifies timeouts as controlled errors", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () => {
      const err = new Error("aborted");
      err.name = "AbortError";
      throw err;
    }) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError && err.category === "timeout",
    );
  });

  it("does not show groq model ids when a live timeout includes provider detail", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () =>
      jsonResponse(504, {
        detail:
          "All configured live providers failed. [model_unavailable] groq: HTTP 404 The model `llama-3.1-8b-instant` does not exist | [timeout] request deadline exhausted",
        failure_category: "timeout",
      })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "timeout" &&
        /timed out/.test(err.message) &&
        !/llama-3\.1-8b-instant/.test(err.message) &&
        !/HTTP 404/.test(err.message) &&
        !/deadline exhausted/.test(err.message),
    );
  });

  it("rejects fixture results from a live production URL", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    globalThis.fetch = (async () =>
      jsonResponse(200, {
        status: "ok",
        evidence_refs: [],
        warnings: [],
        confidence: 0.7,
        output: { reply: "Fixture coaching must not be shown as live AI." },
        _meta: {
          provider: "fixture",
          model: "deterministic",
          ai_mode: "fixture",
          prompt_version: "idea-chat-fixture-v1",
        },
      })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "invalid_response" &&
        /fixture result/.test(err.message),
    );
  });

  it("rejects malformed live responses without fixture fallback", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    globalThis.fetch = (async () =>
      jsonResponse(200, { status: "ok", output: {} })) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError && err.category === "invalid_response",
    );
  });

  it("defaults the FastAPI wait to 240s and keeps it configurable", () => {
    delete process.env.RESEARCH_AI_FETCH_TIMEOUT_MS;
    assert.equal(researchAiFetchTimeoutMs(), DEFAULT_RESEARCH_AI_FETCH_TIMEOUT_MS);
    assert.equal(DEFAULT_RESEARCH_AI_FETCH_TIMEOUT_MS, 240_000);

    process.env.RESEARCH_AI_FETCH_TIMEOUT_MS = "180000";
    assert.equal(researchAiFetchTimeoutMs(), 180_000);

    process.env.RESEARCH_AI_FETCH_TIMEOUT_MS = "400000";
    assert.equal(researchAiFetchTimeoutMs(), MAX_RESEARCH_AI_FETCH_TIMEOUT_MS);
  });

  it("accepts a live reply that arrives after about 185 seconds", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    delete process.env.RESEARCH_AI_FETCH_TIMEOUT_MS;
    mock.timers.enable({ apis: ["setTimeout"] });
    try {
      let fetchStarted!: () => void;
      const fetchStartedPromise = new Promise<void>((resolve) => {
        fetchStarted = resolve;
      });
      const delayed = delayedLiveFetch(185_000);
      globalThis.fetch = (async (url, init) => {
        fetchStarted();
        return delayed(url, init);
      }) as typeof fetch;
      const pending = runChat(chatInput);
      await fetchStartedPromise;
      mock.timers.tick(185_000);
      const out = await pending;
      assert.equal(out.provider, "debate:gemini");
      assert.equal(out.model, "gemini-3.5-flash");
      assert.match(out.result.output.reply, /Live coaching/);
      assert.notEqual(out.provider, "fixture");
    } finally {
      mock.timers.reset();
    }
  });

  it("times out when the live request exceeds the configured wait", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    process.env.RESEARCH_AI_FETCH_TIMEOUT_MS = "240000";
    mock.timers.enable({ apis: ["setTimeout"] });
    try {
      let fetchStarted!: () => void;
      const fetchStartedPromise = new Promise<void>((resolve) => {
        fetchStarted = resolve;
      });
      const delayed = delayedLiveFetch(300_000);
      globalThis.fetch = (async (url, init) => {
        fetchStarted();
        return delayed(url, init);
      }) as typeof fetch;
      const pending = runChat(chatInput);
      await fetchStartedPromise;
      mock.timers.tick(240_000);
      await assert.rejects(
        pending,
        (err: unknown) =>
          err instanceof ResearchAiError &&
          err.category === "timeout" &&
          /timed out/.test(err.message) &&
          /not saved/.test(err.message) &&
          !/Great seed idea|fixture/i.test(err.message),
      );
    } finally {
      mock.timers.reset();
    }
  });

  it("does not return fixture coaching when FastAPI finishes after the Next.js client disconnects", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    process.env.RESEARCH_AI_FETCH_TIMEOUT_MS = "120000";
    mock.timers.enable({ apis: ["setTimeout"] });
    let fastapiFinished = false;
    try {
      let fetchStarted!: () => void;
      const fetchStartedPromise = new Promise<void>((resolve) => {
        fetchStarted = resolve;
      });
      globalThis.fetch = (async (_url, init) => {
        fetchStarted();
        const completed = new Promise<Response>((resolve) => {
          setTimeout(() => {
            fastapiFinished = true;
            resolve(jsonResponse(200, liveChatBody));
          }, 185_000);
        });
        return await new Promise<Response>((resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(abortError());
          });
          void completed.then(resolve, reject);
        });
      }) as typeof fetch;
      const pending = runChat(chatInput);
      await fetchStartedPromise;
      mock.timers.tick(120_000);
      await assert.rejects(
        pending,
        (err: unknown) =>
          err instanceof ResearchAiError &&
          err.category === "timeout" &&
          Boolean(err.requestId) &&
          !/Great seed idea|fixture/i.test(err.message),
      );
      mock.timers.tick(65_000);
      assert.equal(fastapiFinished, true);
    } finally {
      mock.timers.reset();
    }
  });

  it("aborts a 120s caller while a 186s backend reply would still be in flight", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    process.env.RESEARCH_AI_FETCH_TIMEOUT_MS = "120000";
    mock.timers.enable({ apis: ["setTimeout"] });
    try {
      let fetchStarted!: () => void;
      const fetchStartedPromise = new Promise<void>((resolve) => {
        fetchStarted = resolve;
      });
      globalThis.fetch = (async (_url, init) => {
        fetchStarted();
        return await new Promise<Response>((resolve, reject) => {
          init?.signal?.addEventListener("abort", () => {
            reject(abortError());
          });
          setTimeout(() => resolve(jsonResponse(200, liveChatBody)), 186_000);
        });
      }) as typeof fetch;
      const pending = runChat(chatInput);
      await fetchStartedPromise;
      mock.timers.tick(120_000);
      await assert.rejects(
        pending,
        (err: unknown) =>
          err instanceof ResearchAiError &&
          err.category === "timeout" &&
          /not saved/.test(err.message),
      );
    } finally {
      mock.timers.reset();
    }
  });

  it("does not fall back to fixtures after a live timeout", async () => {
    process.env.RESEARCH_AI_URL = "http://research-ai.test";
    process.env.RESEARCH_AI_SERVICE_TOKEN = "live-token";
    process.env.NODE_ENV = "production";
    globalThis.fetch = (async () => {
      throw abortError();
    }) as typeof fetch;
    await assert.rejects(
      () => runChat(chatInput),
      (err: unknown) =>
        err instanceof ResearchAiError &&
        err.category === "timeout" &&
        !/Great seed idea/.test(err.message),
    );
  });
});
