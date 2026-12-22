import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";
import { redactSecrets } from "@/lib/research-ai";

export const runtime = "nodejs";
export const maxDuration = 60;

type CompareBody = {
  raw_idea?: string;
  user_message?: string;
  domain?: string | null;
};

/**
 * Signed-in proxy: runs the same Idea Analyst chat prompt on every
 * configured research-ai provider (Groq / Gemini / OpenRouter / HF / …).
 */
export async function POST(req: Request) {
  const supabase = await createClient();
  const {
    data: { user },
  } = await supabase.auth.getUser();
  if (!user) {
    return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
  }

  const base = process.env.RESEARCH_AI_URL?.replace(/\/$/, "");
  if (!base) {
    return NextResponse.json(
      { error: "RESEARCH_AI_URL is not configured on this host." },
      { status: 503 },
    );
  }

  const token = process.env.RESEARCH_AI_SERVICE_TOKEN?.trim() || "";
  if (!token) {
    return NextResponse.json(
      { error: "RESEARCH_AI_SERVICE_TOKEN is not configured on this host." },
      { status: 503 },
    );
  }

  let body: CompareBody = {};
  try {
    body = (await req.json()) as CompareBody;
  } catch {
    body = {};
  }

  const rawIdea =
    String(body.raw_idea || "").trim() ||
    "low-cost soil moisture sensors for small farms using LoRa and edge ML";
  const userMessage =
    String(body.user_message || "").trim() ||
    "what makes this unique vs other agri IoT projects and what accuracy should I target?";

  const requestId = `rf-compare-${Date.now().toString(36)}`;
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 55_000);
  try {
    const res = await fetch(`${base}/v1/idea/chat/compare`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${token}`,
        "X-Request-ID": requestId,
      },
      body: JSON.stringify({
        raw_idea: rawIdea,
        domain: body.domain || "agriculture / IoT",
        project_title: "Model compare",
        messages: [],
        user_message: userMessage,
      }),
      cache: "no-store",
      signal: controller.signal,
    });

    const text = await res.text();
    let json: unknown = null;
    try {
      json = JSON.parse(text);
    } catch {
      json = { raw: redactSecrets(text).slice(0, 300) };
    }

    if (!res.ok) {
      const category =
        res.status === 401 || res.status === 403
          ? "auth"
          : res.status === 429
            ? "rate_limit"
            : res.status === 404
              ? "not_found"
              : res.status >= 500
                ? "unavailable"
                : "unknown";
      return NextResponse.json(
        {
          error: `research-ai compare failed: ${res.status}`,
          failure_category: category,
          request_id: requestId,
          detail: json,
        },
        { status: res.status },
      );
    }

    if (process.env.NODE_ENV === "production" && json && typeof json === "object") {
      const payload = json as {
        results?: { provider?: string; model?: string }[];
        _meta?: { provider?: string; model?: string; ai_mode?: string };
      };
      const fixtureMeta =
        payload._meta?.provider === "fixture" ||
        payload._meta?.model === "deterministic" ||
        payload._meta?.ai_mode === "fixture";
      const fixtureOnly =
        Array.isArray(payload.results) &&
        payload.results.length > 0 &&
        payload.results.every(
          (row) => row.provider === "fixture" || row.model === "deterministic",
        );
      if (fixtureMeta || fixtureOnly) {
        return NextResponse.json(
          {
            error: "Research AI returned a fixture result on a live production path.",
            failure_category: "invalid_response",
            request_id: requestId,
          },
          { status: 502 },
        );
      }
    }

    return NextResponse.json(json);
  } catch (err) {
    const aborted = err instanceof Error && err.name === "AbortError";
    return NextResponse.json(
      {
        error: aborted
          ? "Research AI compare request timed out"
          : err instanceof Error
            ? redactSecrets(err.message)
            : "Compare request failed",
        failure_category: aborted ? "timeout" : "unavailable",
        request_id: requestId,
      },
      { status: aborted ? 504 : 502 },
    );
  } finally {
    clearTimeout(timer);
  }
}
