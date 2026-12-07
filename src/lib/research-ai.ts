import {
  BriefOutputSchema,
  ClarifyOutputSchema,
  QuestionsOutputSchema,
  fixtureBrief,
  fixtureClarify,
  fixtureQuestions,
  type BriefBody,
  type BriefOutput,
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

type RemoteEnvelope<T> = {
  result: T;
  provider: string;
  model: string;
  prompt_version: string;
};

async function callResearchAi<T>(
  path: string,
  body: unknown,
  schema: { parse: (data: unknown) => T },
): Promise<RemoteEnvelope<T> | null> {
  const base = process.env.RESEARCH_AI_URL?.replace(/\/$/, "");
  if (!base) return null;

  const token = process.env.RESEARCH_AI_SERVICE_TOKEN || "";
  const res = await fetch(`${base}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    },
    body: JSON.stringify(body),
    cache: "no-store",
  });

  if (!res.ok) {
    throw new Error(`research-ai ${path} failed: ${res.status}`);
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
    console.warn("research-ai questions fallback:", err);
  }

  return {
    result: fixtureQuestions(input.brief_title, input.brief_body),
    provider: "fixture",
    model: "deterministic",
    prompt_version: "idea-questions-fixture-v1",
  };
}
