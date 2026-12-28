# Stage 5.8: bounded research arithmetic (draft)

This is a deterministic calculation tool, not a newly trained language model.
The existing authenticated `POST /v1/idea/chat` universal path routes complete
standalone contracts to it before retrieval or generation. The live metadata
reports `provider=researchflow-local`, `model=not_used`, and
`answer_source=deterministic_research_math`. It returns no evidence references
and does not use conversation history as numerical operands. It does not claim
independent model or scientific review. Custom endpoint configuration and
authentication checks remain intact, and the legacy noncustom rollback path
remains unchanged. Compare-model mode is not overridden.

## What it can calculate

| Operation | Required operands | Behavior |
|---|---|---|
| Relative change | Baseline, after, same explicit unit | (after − baseline) / baseline × 100. Undefined if baseline = 0. Negative baseline interpretation explicitly cautioned. |
| Absolute rate difference | Baseline and after rates in % | Signed after − baseline in percentage points, not a relative percentage. |
| Both changes | Same two rates | Percentage-point answer remains defined when the relative ratio is undefined. |
| Pooled mean | Each group's sample size, mean, unit | Exact sample-size weighting; no unweighted average when counts are missing. |
| Two-sided confidence interval half-width | Method, confidence level, unit, SE or SD and sample size | Normal critical value from the specified confidence level. Student-t requires explicitly supplied multiplier and n; that multiplier's appropriateness is not verified. |

Ratios and weighted means use exact rational arithmetic; the normal inverse CDF
and square root use numerical approximation. Final values use two decimal
places, round-half-up, not arbitrary tolerances. An invalid, missing,
contradictory, or incompatible operand is declined rather than guessed.
Units are case-sensitive apart from a tiny explicit alias set; conversions
are not inferred. A percentage rate is bounded to 0–100. Finite decimal
operands, positive integer counts, group count, and request length are bounded.
The parser never evaluates arbitrary formulas or source instructions.

## Standalone chat examples

- A rate changes from 12% to 0%. Report both the absolute difference in percentage points and relative percentage change. Explain if either is undefined.
- Calculate the relative percentage change from 4% to 5%.
- Group A has 10 observations and mean 12 units; group B has 30 observations and mean 18 units. Calculate the pooled mean.
- Group A has 10 observations and mean 12 units; group B has mean 18 units but sample count is missing. Can the pooled mean be computed unambiguously?
- Using a two-sided normal approximation at 95% confidence, with sample standard deviation 6 units and sample size 36, calculate the confidence interval half-width.

Reliable programmatic or UI callers can use a strict JSON object after the
literal `Calculate research math:` prefix. Example current-turn messages:

```text
Calculate research math: {"operation":"relative_change","baseline":"12","after":"0","unit":"%"}
Calculate research math: {"operation":"absolute_difference","baseline":"0","after":"12","unit":"%"}
Calculate research math: {"operation":"both_changes","baseline":"8","after":"12","unit":"%"}
Calculate research math: {"operation":"pooled_mean","groups":[{"n":10,"mean":"12","unit":"mg/L"},{"n":30,"mean":"18","unit":"mg/L"}]}
Calculate research math: {"operation":"ci_halfwidth","method":"normal","confidence_pct":"95","sd":"6","n":36,"unit":"mg/L"}
Calculate research math: {"operation":"ci_halfwidth","method":"normal","confidence_pct":"95","se":"0.5","unit":"mg/L"}
Calculate research math: {"operation":"ci_halfwidth","method":"student_t","confidence_pct":"95","sd":"2","n":4,"critical_value":"3.182","unit":"mg/L"}
```

Use decimal strings or integer/decimal JSON numbers, not formulas. Unknown or
duplicate keys, nonfinite values, missing inputs, mixed units, and conflicting
SD/SE fields are rejected or reported insufficient. No external service call
is necessary for supported standalone contracts.

## Scope and release gates

Natural-language recognition is deliberately narrow: whole-message
standalone English forms only. Compound research requests, arbitrary
paraphrases, multilingual turns, references to earlier turns, attached source
materials and unsupported statistics remain on the existing model pipeline.
A model response outside this deterministic path is not certified by these
checks. A future typed calculator UI or operand-binding interface is needed
for broad natural-language coverage, and must be tested independently.
The calculator does not verify that the input values are correct, that group
samples do not overlap, that group means refer to comparable measurements,
or that a confidence interval is methodologically justified.

Known V0.4 failures in the development contrasts are repaired for this
explicit standalone path: both zero-baseline examples, reverse rate
12% → 0%, 8% → 12%, weighted mean 16.50, and incomplete group counts.
These are development regressions, not an independent evaluation or a
claim of end-to-end model accuracy. The test suite also covers independent
exact rational oracle cases, rounding edges, malformed input, non-hijacking
of compound tasks, a real authenticated FastAPI entrypoint with no generation or
retrieval, and preservation of authentication/configuration/rollback gates.

This is draft-only code work: no model weights modified, model promotion, live
provider use, deployment or production user traffic. Independent blind
source-separated testing, broad operand routing and human review remain
necessary.
