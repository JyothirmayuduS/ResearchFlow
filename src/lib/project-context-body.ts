export type ResearchContextBody = Record<string, unknown>;

function asContextBody(value: unknown): ResearchContextBody | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) return null;
  return value as ResearchContextBody;
}

export function contextFromModuleResult(result: {
  research_context?: unknown;
  output?: unknown;
}): ResearchContextBody | null {
  const output =
    result.output && typeof result.output === "object"
      ? (result.output as { research_context?: unknown })
      : null;
  return asContextBody(result.research_context) || asContextBody(output?.research_context);
}

export { asContextBody };
