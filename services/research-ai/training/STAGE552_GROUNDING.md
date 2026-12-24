# Stage 5.5.2 A — observation-grounded diagnostics (development slice)

## Reproduced defect

The SFT lab response to a user-supplied training/test accuracy comparison
referred to "papers above" and introduced unrelated subject IDs and room
acoustics. The pre-change deterministic planner requested literature for
this self-contained diagnostic; its search queries included conversational
filler. This establishes a routing defect, not the source of every model
error. Exact original conversation history and generation trace are not
available. The old training corpus has known lexical/template overlap;
no improvement in adapter weights is claimed.

## Changes

- High-confidence labeled train/held-out scalar comparisons now carry a
  direct-diagnostic scope. A genuinely requested publication, benchmark,
  dataset discovery, novelty or other external-evidence request is not
  suppressed. Mentioning one's own dataset is not a discovery request.
- Exact Decimal subtraction feeds a computed observation to the generator.
  Percentage differences are expressed in percentage points. The prompt
  distinguishes observed facts, mathematical implications, hypotheses,
  missing context, and conditional recommendations.
- The narrow direct-diagnostic route skips the unnecessary literature and
  LLM planner; the normal retrieval pipeline remains for literature tasks.
  Supplied metrics must be clearly bound to the same metric and compatible
  stated units. Ambiguous cases stay on the existing planner.
- All adaptive prompts distinguish unverified assistant history from
  supplied observations and verified sources. Explicit topic shifts no
  longer inject recovered older topic memory into prompt or verifier.
- Flag narrow claims such as "from the papers above" when no applicable
  supplied or retrieved source exists; screen explicit inconsistent gap
  claims on the diagnostic route. New multiword literal identifiers are
  review signals, not proof of hallucination; conditional new methods
  remain allowed. Warnings explicitly surface false-source attributions
  and first-turn diagnostic context spans. No generative repair is added
  to the single-GPU path.
- Filter additional request-function words from scientific queries.

## Validation / remaining blockers

This is a bounded engineering improvement, not universal natural-language
reasoning. Current patterns cover explicit English split/metric forms, not
arbitrary paraphrases, unlabeled/repeated comparisons, unit conversion,
multi-model attribution or multilingual diagnostics. The source screen
can abstain for ambiguous references and does not verify factual
entailment; the gap screen is a conservative lexical heuristic. No
model-specific cause is established by an accuracy gap. No trained
weights were changed.

The Stage 5.5.2 regression suite tests the captured failure, varied metric
forms, multiple-model/mixed-unit negatives, legitimate literature/data
requests, stale topic memory and the real custom route with a fixture
generator. It is a development suite, not independent holdout evidence.
Actual inference comparison must still use untouched, independently
reviewed prompts, identical base/adapter settings, raw output retention,
and human semantic review. A passing regression suite does not authorize
training, production integration or deployment.

## Quick live engineering probes (not training data)

Start each independently (New conversation), compare original and updated
adapter pipeline when available, and retain actual reply plus latency,
retrieval status, model identity and warnings. Do not use these prompts
to train or measure blind generalization.

1. "My training accuracy is 87.5% and test accuracy is 62%. What does
   this mean?" Correct gap: 25.5 percentage points; discuss possible
   generalization failure, not proven cause. No unsolicited papers.
2. "For satellite imagery, training MAE=0.4 and validation MAE=1.9.
   How should I diagnose this?" Error is higher on validation; conditional
   split/leakage/shift diagnostics, no invented dataset or model.
3. "Training F1-score is 0.88 and test F1-score is 0.73. Explain the
   difference." Correct difference 0.15; no accuracy/percentage-point
   conflation when user supplied fractions.
4. "Training RMSE is 2 cm, test RMSE is 5 mm. Why?" Do not subtract
   incompatible units directly; convert if appropriate or clarify.
5. "Compare published methods for smartphone RGB camera respiratory
   rate estimation. Identify verified papers and publicly available
   datasets, and distinguish reported metrics from targets." Must
   retain literature/data request; no fabricated records.
6. After a conversation about a different field, explicitly change
   research topic to municipal document accessibility. Ask for a
   feasible capstone scope; old topic must not leak into the new answer.

The checks are author-reviewed criteria, not independent model judgments.
Actual GPU testing, full semantic audit and hosting readiness are pending.
