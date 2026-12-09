"use client";

import { useState } from "react";

type CompareResult = {
  provider: string;
  brand: string;
  model: string;
  ok: boolean;
  latency_ms: number;
  reply: string;
  error: string | null;
};

type CompareResponse = {
  prompt?: string;
  raw_idea?: string;
  results?: CompareResult[];
  missing_brands?: string[];
  error?: string;
  detail?: unknown;
};

const DEFAULT_IDEA =
  "low-cost soil moisture sensors for small farms using LoRa and edge ML";
const DEFAULT_QUESTION =
  "what makes this unique vs other agri IoT projects and what accuracy should I target?";

export default function ModelComparePage() {
  const [idea, setIdea] = useState(DEFAULT_IDEA);
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<CompareResponse | null>(null);

  async function runCompare() {
    setLoading(true);
    setData(null);
    try {
      const res = await fetch("/api/idea/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raw_idea: idea,
          user_message: question,
          domain: "agriculture / IoT",
        }),
      });
      const json = (await res.json()) as CompareResponse;
      if (!res.ok) {
        setData({
          error: json.error || `HTTP ${res.status}`,
          detail: json.detail,
        });
        return;
      }
      setData(json);
    } catch (err) {
      setData({
        error: err instanceof Error ? err.message : "Request failed",
      });
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ maxWidth: 960, margin: "0 auto", padding: "24px 16px 48px" }}>
      <h1 style={{ fontSize: 28, fontWeight: 700, marginBottom: 8 }}>
        Model compare
      </h1>
      <p style={{ color: "#555", marginBottom: 20, lineHeight: 1.5 }}>
        Same prompt on every live provider configured on research-ai (Groq, Gemini,
        OpenRouter, Hugging Face, …). ChatGPT/Claude appear only if those API keys
        are set on the Render host.
      </p>
      <p style={{ color: "#777", marginBottom: 20, lineHeight: 1.5, fontSize: 14 }}>
        If a card fails: OpenRouter needs a current free model id; Gemini may 503 under
        load (we auto-fallback); Hugging Face Inference Providers need prepaid credits
        (HTTP 402). On Render, clear stale{" "}
        <code>OPENROUTER_MODEL</code> / <code>GEMINI_MODEL</code> env overrides so code
        defaults apply.
      </p>

      <label style={{ display: "block", fontWeight: 600, marginBottom: 6 }}>
        Research idea
      </label>
      <textarea
        value={idea}
        onChange={(e) => setIdea(e.target.value)}
        rows={3}
        style={{
          width: "100%",
          padding: 12,
          borderRadius: 12,
          border: "1px solid #ddd",
          marginBottom: 14,
          font: "inherit",
        }}
      />

      <label style={{ display: "block", fontWeight: 600, marginBottom: 6 }}>
        Same question for every model
      </label>
      <textarea
        value={question}
        onChange={(e) => setQuestion(e.target.value)}
        rows={3}
        style={{
          width: "100%",
          padding: 12,
          borderRadius: 12,
          border: "1px solid #ddd",
          marginBottom: 16,
          font: "inherit",
        }}
      />

      <button
        type="button"
        onClick={() => void runCompare()}
        disabled={loading || !idea.trim() || !question.trim()}
        style={{
          background: "#111",
          color: "#fff",
          border: 0,
          borderRadius: 999,
          padding: "10px 18px",
          fontWeight: 600,
          cursor: loading ? "wait" : "pointer",
          opacity: loading ? 0.7 : 1,
        }}
      >
        {loading ? "Racing models…" : "Compare all models"}
      </button>

      {data?.error ? (
        <pre
          style={{
            marginTop: 20,
            padding: 14,
            background: "#fff5f5",
            borderRadius: 12,
            whiteSpace: "pre-wrap",
          }}
        >
          {data.error}
          {data.detail ? `\n${JSON.stringify(data.detail, null, 2)}` : ""}
        </pre>
      ) : null}

      {data?.missing_brands?.length ? (
        <p style={{ marginTop: 16, color: "#666" }}>
          Not configured on host: {data.missing_brands.join(", ")}
        </p>
      ) : null}

      <div style={{ display: "grid", gap: 16, marginTop: 24 }}>
        {(data?.results || []).map((r) => (
          <article
            key={`${r.provider}-${r.model}`}
            style={{
              border: "1px solid #e5e5e5",
              borderRadius: 16,
              padding: 16,
              background: "#fff",
            }}
          >
            <header
              style={{
                display: "flex",
                flexWrap: "wrap",
                gap: 8,
                justifyContent: "space-between",
                marginBottom: 10,
              }}
            >
              <div>
                <strong style={{ fontSize: 16 }}>{r.brand}</strong>
                <div style={{ color: "#777", fontSize: 13 }}>
                  {r.provider} · {r.model}
                </div>
              </div>
              <div style={{ color: "#555", fontSize: 13 }}>
                {r.ok ? `${r.latency_ms} ms` : "failed"}
              </div>
            </header>
            {r.ok ? (
              <pre
                style={{
                  whiteSpace: "pre-wrap",
                  fontFamily: "inherit",
                  margin: 0,
                  lineHeight: 1.55,
                  fontSize: 14,
                }}
              >
                {r.reply}
              </pre>
            ) : (
              <p style={{ color: "#b00020", margin: 0 }}>{r.error}</p>
            )}
          </article>
        ))}
      </div>
    </div>
  );
}
