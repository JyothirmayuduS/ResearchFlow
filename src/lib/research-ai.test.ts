import assert from "node:assert/strict";
import { afterEach, describe, it } from "node:test";
import {
  ResearchAiError,
  runChat,
  runClarify,
} from "./research-ai.ts";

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
        err instanceof ResearchAiError && err.category === "unavailable",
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
});
