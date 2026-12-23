import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { ChatOutputSchema, ContextOutputSchema } from "./idea-contracts.ts";
import { contextFromModuleResult } from "./project-context-body.ts";

describe("project context contracts", () => {
  it("keeps research_context on chat results instead of stripping it", () => {
    const parsed = ChatOutputSchema.parse({
      status: "ok",
      evidence_refs: [],
      warnings: [],
      confidence: 0.7,
      output: { reply: "Keep the established sample in view." },
      research_context: {
        sample_or_population: { status: "known", values: ["seawater"] },
      },
    });
    assert.equal(
      (parsed.research_context?.sample_or_population as { values: string[] }).values[0],
      "seawater",
    );
  });

  it("reads context from either the module root or the context endpoint output", () => {
    const fromRoot = contextFromModuleResult({
      research_context: { targets: { status: "known", values: ["nitrate"] } },
    });
    const fromOutput = contextFromModuleResult({
      output: {
        research_context: { targets: { status: "known", values: ["nitrate"] } },
      },
    });
    assert.deepEqual(fromRoot, fromOutput);
  });

  it("accepts a context endpoint payload", () => {
    const parsed = ContextOutputSchema.parse({
      status: "ok",
      evidence_refs: [],
      warnings: [],
      confidence: 0.7,
      output: {
        research_context: {
          datasets: { status: "unknown", values: [] },
        },
      },
      research_context: {
        datasets: { status: "unknown", values: [] },
      },
    });
    assert.equal(
      (parsed.output.research_context.datasets as { status: string }).status,
      "unknown",
    );
  });
});
