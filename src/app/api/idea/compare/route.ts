import { NextResponse } from "next/server";
import { createClient } from "@/lib/supabase/server";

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

  const token = process.env.RESEARCH_AI_SERVICE_TOKEN || "";
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 55_000);
  try {
    const res = await fetch(`${base}/v1/idea/chat/compare`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(token ? { Authorization: `Bearer ${token}` } : {}),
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
      json = { raw: text };
    }

    if (!res.ok) {
      return NextResponse.json(
        {
          error: `research-ai compare failed: ${res.status}`,
          detail: json,
        },
        { status: res.status },
      );
    }

    return NextResponse.json(json);
  } catch (err) {
    return NextResponse.json(
      {
        error:
          err instanceof Error ? err.message : "Compare request failed",
      },
      { status: 502 },
    );
  } finally {
    clearTimeout(timer);
  }
}
