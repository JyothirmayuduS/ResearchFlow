# Stage 5.6.1 — generalization and reasoning reliability, first increment

Draft-only, no training or deployment. The live 3-question exploratory test on SFT v0.1 exposed: wrong multi-model confusion calculations and costs; group-validation advice not isolating individual sources; an unrelated named dataset and broad literature retrieval after the user disclosed a missing literature review.

## Implemented

- Exact multi-model binary classification comparison using fractions; explicit named TP/FP/FN/TN blocks or a shared cohort with explicitly class-bound detections and false alarms. Checks same class totals, valid nonnegative counts, optional matched-currency per-error costs. Gives class-specific metrics and a cost-based decision under the supplied assumptions. Rejects ambiguous inputs rather than guessing.
- Named-matrix numeric checker distinguishes model-specific metric claims and coverage. It deliberately does not verify arbitrary explanations, tables, cost recommendation phrasing or every mathematical expression.
- For bounded standalone comparison tasks, the actual model request still occurs, but the returned arithmetic is computed independently and the replacement is disclosed. Mixed design/writing/lookup requests retain model assistance and receive computed context when applicable. No claim that the adapter itself learned these calculations.
- Supplied grouping counts preserved across research domains, with a conservative positive-evidence check for individual-source grouping. Add a conditional validation anchor and warn if the draft does not explicitly establish isolation. This does not prove every model recommendation is correct or all dataset leakage is prevented.
- Distinguish missing-literature declarations from explicit requests to retrieve papers. The local integrity-planning path does not fetch papers or datasets unless requested. If a narrow ungrounded named-dataset directive is detected, replace the draft with a transparent conditional planning scaffold; this is a task-fit guard, not a finding that a dataset is fabricated.
- Avoid appending generic timelines that imply retrieved evidence for scoped supplied-data analysis. Clear scope-specific prompts and retain existing verifier.
- Tests on the observed failure and structurally different scenarios are regression fixtures, not independent model benchmarks. The published model weights remain unchanged.

## Boundaries

English-language patterns, named model labels, binary classification only, explicit common sample totals or counts and a simple fixed additive error cost. Not an arbitrary natural-language math engine; ambiguous/unsupported, multi-class, unequal cohorts, indirect costs, and arbitrary currency conversions require clarification or separate calculation. Different model phrasing may evade the narrow claim and directive screens. Group rules are for explicitly repeated observations with source units, not arbitrary experimental design. Named dataset recommendations without inline literals or URLs, and implicit retrieval intent, need further semantic validation. The generalization of the underlying model, full live retrieval quality, and independent human-reviewed curriculum remain unvalidated.

## Notebook retest

After closing any existing model lab, restart the kernel to release GPU memory. Update the draft branch via git pull --ff-only, run the complete unittest suite, then relaunch the pinned lab as described in STAGE551_MODEL_LAB.md. Retest the same three prompts to verify backend fixes (these are now known regression cases, not independent evidence). Then use independently authored unfamiliar tasks, with privately recorded ground truth and domain-appropriate reviewer judgments. Compare raw model responses separately from the augmented backend; never count deterministic corrections as improved model weights. Retain the revision, raw outputs, backend warnings, time, and review results. Do not train, merge or deploy until independent validation and owner approval.
