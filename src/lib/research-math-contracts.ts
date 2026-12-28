import { z } from "zod";

export const mathOperations = [
  "relative_change", "absolute_difference", "both_changes", "pooled_mean", "ci_halfwidth",
] as const;
export type MathOperation = typeof mathOperations[number];

const decimal = z.string().max(26).regex(/^[+-]?(?:\d{1,12}(?:\.\d{1,12})?|\.\d{1,12})$/).nullable();
const count = z.string().max(12).regex(/^\d{1,12}$/).nullable();
const unit = z.string().max(24).regex(/^(?:%|[A-Za-zµμ°][A-Za-z0-9µμ°/·^ -]{0,23})$/).nullable();

const changeFields = { baseline: decimal, after: decimal, unit };
const GroupSchema = z.object({ n: count, mean: decimal, unit }).strict();
export const ResearchMathContractSchema = z.discriminatedUnion("operation", [
  z.object({ operation: z.literal("relative_change"), ...changeFields }).strict(),
  z.object({ operation: z.literal("absolute_difference"), ...changeFields, unit: z.literal("%") }).strict(),
  z.object({ operation: z.literal("both_changes"), ...changeFields, unit: z.literal("%") }).strict(),
  z.object({ operation: z.literal("pooled_mean"), groups: z.array(GroupSchema).min(2).max(32) }).strict(),
  z.object({
    operation: z.literal("ci_halfwidth"),
    method: z.enum(["normal", "student_t"]),
    confidence_pct: decimal, unit, n: count.optional(), sd: decimal.optional(),
    se: decimal.optional(), critical_value: decimal.optional(),
  }).strict().superRefine((data, ctx) => {
    if (data.sd !== undefined && data.se !== undefined) {
      ctx.addIssue({ code: "custom", message: "Choose SD and sample size, or standard error, not both." });
    }
    if (data.method === "normal" && data.critical_value !== undefined) {
      ctx.addIssue({ code: "custom", message: "The normal critical value is derived from the confidence level." });
    }
  }),
]);

export type ResearchMathContract = z.infer<typeof ResearchMathContractSchema>;
export const ResearchMathResultSchema = z.object({
  source: z.literal("deterministic_research_math_v1"),
  model_used: z.literal(false),
  operation: z.enum([...mathOperations, "unknown"]),
  status: z.enum(["computed", "undefined", "insufficient", "invalid"]),
  reply: z.string().min(1).max(10000),
  warnings: z.array(z.string().max(1000)).max(5),
}).strict();
export type ResearchMathResult = z.infer<typeof ResearchMathResultSchema>;

function scalar(value: FormDataEntryValue | null): string | null {
  if (value === null) return null;
  if (typeof value !== "string") throw new Error("Only typed values are accepted.");
  return value.trim() || null; // never turn missing values into zero
}

/** Read only fields the user can inspect on the selected calculation form. */
export function contractFromForm(form: FormData): ResearchMathContract {
  const operation = scalar(form.get("operation"));
  const get = (name: string) => scalar(form.get(name));
  let raw: unknown;
  if (operation === "relative_change") {
    raw = { operation, baseline: get("baseline"), after: get("after"), unit: get("unit") };
  } else if (operation === "absolute_difference" || operation === "both_changes") {
    raw = { operation, baseline: get("baseline"), after: get("after"), unit: "%" };
  } else if (operation === "pooled_mean") {
    const counts = form.getAll("group_n");
    const means = form.getAll("group_mean");
    const units = form.getAll("group_unit");
    if (counts.length !== means.length || counts.length !== units.length) {
      throw new Error("Provide one sample size, mean and unit per group.");
    }
    raw = { operation, groups: counts.map((value, i) => ({
      n: scalar(value), mean: scalar(means[i]), unit: scalar(units[i]),
    })) };
  } else if (operation === "ci_halfwidth") {
    const method = get("method");
    const inputKind = get("uncertainty_kind");
    if (inputKind !== "sd_n" && inputKind !== "se") throw new Error("Select an uncertainty input.");
    raw = {
      operation, method, confidence_pct: get("confidence_pct"), unit: get("unit"),
      ...(inputKind === "sd_n" ? { sd: get("sd"), n: get("n") } : { se: get("se"), ...(method === "student_t" ? { n: get("n") } : {}) }),
      ...(method === "student_t" ? { critical_value: get("critical_value") } : {}),
    };
  } else {
    throw new Error("Select a supported calculation.");
  }
  const parsed = ResearchMathContractSchema.safeParse(raw);
  if (!parsed.success) {
    throw new Error("Use decimal values without formulas, whole numbers for sample sizes, and explicit measurement units (maximum 24 characters).");
  }
  return parsed.data;
}
