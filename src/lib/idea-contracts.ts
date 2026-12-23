import { z } from "zod";

export const ResearchContextSchema = z.record(z.string(), z.unknown());

export const ModuleResponseMeta = z.object({
  status: z.enum(["ok", "needs_input", "failed"]),
  evidence_refs: z.array(z.string()).default([]),
  warnings: z.array(z.string()).default([]),
  confidence: z.number().min(0).max(1).default(0.5),
  research_context: ResearchContextSchema.optional(),
});

export const ClarificationQuestionSchema = z.object({
  sort_order: z.number().int().nonnegative(),
  question: z.string().min(1),
  required: z.boolean().default(true),
});

export const ClarifyOutputSchema = ModuleResponseMeta.extend({
  output: z.object({
    summary: z.string(),
    questions: z.array(ClarificationQuestionSchema).min(1).max(12),
  }),
});

export const BriefBodySchema = z.object({
  problem: z.string(),
  motivation: z.string(),
  scope: z.string(),
  assumptions: z.array(z.string()).default([]),
  constraints: z.array(z.string()).default([]),
  candidate_directions: z.array(z.string()).default([]),
  risks: z.array(z.string()).default([]),
  open_questions: z.array(z.string()).default([]),
});

export const BriefOutputSchema = ModuleResponseMeta.extend({
  output: z.object({
    title: z.string(),
    body: BriefBodySchema,
  }),
});

export const ResearchQuestionItemSchema = z.object({
  sort_order: z.number().int().nonnegative(),
  question: z.string().min(1),
  rationale: z.string().default(""),
});

export const QuestionsOutputSchema = ModuleResponseMeta.extend({
  output: z.object({
    questions: z.array(ResearchQuestionItemSchema).min(1).max(20),
  }),
});

export const ChatOutputSchema = ModuleResponseMeta.extend({
  output: z.object({
    reply: z.string().min(1),
  }),
});

export const ContextOutputSchema = ModuleResponseMeta.extend({
  output: z.object({
    research_context: ResearchContextSchema,
  }),
});

export type BriefBody = z.infer<typeof BriefBodySchema>;
export type ClarifyOutput = z.infer<typeof ClarifyOutputSchema>;
export type BriefOutput = z.infer<typeof BriefOutputSchema>;
export type QuestionsOutput = z.infer<typeof QuestionsOutputSchema>;
export type ChatOutput = z.infer<typeof ChatOutputSchema>;
export type ContextOutput = z.infer<typeof ContextOutputSchema>;
export type ResearchContextBody = z.infer<typeof ResearchContextSchema>;

export function fixtureChat(
  rawIdea: string,
  userMessage: string,
  hasAssistantHistory: boolean,
): ChatOutput {
  const topic = rawIdea.trim().slice(0, 120) || "this research idea";
  const reply = hasAssistantHistory
    ? `On “${topic}”, about: ${userMessage.trim().slice(0, 200)}\n\n` +
      "Here’s a concrete take: uniqueness usually comes from the combination of setting, " +
      "signals/features, and evaluation protocol — not a vague claim of being first. " +
      "Pick a metric that matches the decision (e.g. sensitivity for safety-critical cases, " +
      "F1 for imbalance) and name a simple baseline before chasing high accuracy.\n\n" +
      "Share constraints (time, sensors, data) and I can suggest methods and a realistic " +
      "student-project target range."
    : `Great seed idea — “${topic}”. Here’s a useful way to think about it.\n\n` +
      "As research (not just an app), define who is helped, what you can measure, and what " +
      "“better” means in one sentence. That framing unlocks methods, datasets, and evaluation.\n\n" +
      "Ask me about uniqueness, accuracy targets, related work angles, ethics, or a first experiment — " +
      "I’ll answer specifically for your idea.";
  return {
    status: "ok",
    evidence_refs: [],
    warnings: [
      "Fixture conversational coach — not literature-backed.",
    ],
    confidence: 0.5,
    output: { reply },
  };
}

/** Deterministic fixture Idea Analyst — used when FastAPI is offline or in fixture mode. */
export function fixtureClarify(rawIdea: string, domain?: string | null): ClarifyOutput {
  const topic = rawIdea.trim().slice(0, 120) || "this research idea";
  return {
    status: "needs_input",
    evidence_refs: [],
    warnings: [
      "Fixture Idea Analyst — provisional framing only; not evidence-backed.",
      "No academic sources were consulted in Stage 2.",
    ],
    confidence: 0.45,
    output: {
      summary:
        `I hear you wanting to explore “${topic}”${domain ? ` in ${domain}` : ""}. ` +
        "That is a real research seed — you do not need a perfect plan yet. We can shape it " +
        "together in chat: start from what you care about, then tighten scope.\n\n" +
        "A promising first cut is often: one setting, one measurable outcome, and one constraint. " +
        "Reply with whatever you know — rough guesses are fine — or skip and we can draft a " +
        "provisional brief from the idea alone.",
      questions: [
        {
          sort_order: 0,
          question:
            "If you had to pick one person or group this should help first, who feels closest?",
          required: false,
        },
        {
          sort_order: 1,
          question:
            "What would a small win look like for a first study (even if imperfect)?",
          required: false,
        },
        {
          sort_order: 2,
          question:
            "Any hard limits I should respect (weeks available, no GPU, ethics, classroom data)?",
          required: false,
        },
      ],
    },
  };
}

export function fixtureBrief(
  rawIdea: string,
  answers: { question: string; answer: string }[],
  domain?: string | null,
): BriefOutput {
  const answerBlurb = answers
    .filter((a) => a.answer.trim())
    .map((a) => `- ${a.question} → ${a.answer.trim()}`)
    .join("\n");

  return {
    status: "ok",
    evidence_refs: [],
    warnings: [
      "Candidate research brief only — not a claim of novelty or publication readiness.",
      "Literature discovery is deferred to a later stage.",
    ],
    confidence: 0.5,
    output: {
      title: rawIdea.trim().slice(0, 80) || "Research brief draft",
      body: {
        problem: rawIdea.trim(),
        motivation:
          answers.find((a) => /stakeholder|beneficiary|problem|failure/i.test(a.question))
            ?.answer ||
          "Student-stated motivation captured during clarification; pending literature grounding.",
        scope: domain
          ? `Initial scope focused on ${domain}. Boundaries will tighten after literature review.`
          : "Scope is provisional pending literature review and faculty feedback.",
        assumptions: [
          "Accessible data/code mentioned by the student can be used under applicable licenses.",
          "Stage 2 outputs are hypotheses, not verified research results.",
        ],
        constraints: answers
          .filter((a) => /constraint/i.test(a.question) && a.answer.trim())
          .map((a) => a.answer.trim()),
        candidate_directions: [
          "Clarify measurable research questions before searching literature.",
          "Map existing methods after academic discovery (later stage).",
        ],
        risks: [
          "Without literature, overlap with prior work is unknown.",
          "Success criteria may be underspecified until experiments are designed.",
        ],
        open_questions: answers
          .filter((a) => !a.answer.trim())
          .map((a) => a.question)
          .concat(
            answerBlurb
              ? []
              : ["Clarification answers were sparse — brief may need another revision cycle."],
          ),
      },
    },
  };
}

export function fixtureQuestions(briefTitle: string, body: BriefBody): QuestionsOutput {
  const base = briefTitle || "the proposed study";
  return {
    status: "ok",
    evidence_refs: [],
    warnings: [
      "Research questions are student-editable drafts — not validated against literature yet.",
    ],
    confidence: 0.48,
    output: {
      questions: [
        {
          sort_order: 0,
          question: `How can we precisely define and measure the core problem addressed by “${base}”?`,
          rationale: "Forces operationalization before method selection.",
        },
        {
          sort_order: 1,
          question:
            "Which existing approaches attempt this problem, and where do they fail under the stated constraints?",
          rationale: "Sets up later literature comparison (Stage 3+).",
        },
        {
          sort_order: 2,
          question:
            "What candidate method or system design is most suitable given available data/code and constraints?",
          rationale: body.constraints?.[0]
            ? `Respects stated constraint: ${body.constraints[0]}`
            : "Links direction choice to student constraints.",
        },
        {
          sort_order: 3,
          question:
            "How will we evaluate success using evidence that can later be traced (metrics, artifacts, baselines)?",
          rationale: "Aligns with evidence-traceability principles.",
        },
      ],
    },
  };
}
