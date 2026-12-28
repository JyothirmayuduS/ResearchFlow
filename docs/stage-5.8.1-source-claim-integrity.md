# Stage 5.8.1: bounded causal and supplied-source integrity

**Status: experimental, draft; no new checkpoint or production deployment.**

The preceding 90-case cross-domain evidence challenge (30 fresh published papers, 15 domains) returned V0.1 71/90, V0.2 69/90, V0.3 69/90, and V0.4 58/90 under strict scoring. All four passed 2/15 unsupported causal/extrapolation status cases. V0.4 passed 0/15 missing-value cases. These are benchmark-specific observations, not universal accuracy estimates. A failed strict status/format screen is not by itself proof that the explanation hallucinated. The frozen benchmark is not a training dataset.

## What changes

- A bounded current-turn causal-sufficiency route responds without a model when the user explicitly asks whether a stated observational association alone establishes causation. It scopes the answer to the supplied information. Compound asks, negated questions, and explicit causal identification strategies are excluded. Observational causal inference can be valid with justified identification assumptions.
- A second bounded route recognizes a current-turn single-group before/after or explicitly stated association premise followed by a causal sufficiency question. It can give one methodological validation improvement while preserving mixed requests, causal-identification strategies, and wider research planning on the model route. It does not infer causal conclusions from hypothetical or real results.
- The verification pipeline withholds drafts with a high-confidence detected causal overclaim when repair fails, including when the live catalog path is disabled. It no longer returns the original unsafe conclusion with only a warning attached. Local-clause checks distinguish a randomized or identified-design discussion from an association-only claim.
- For a single explicitly labelled supplied excerpt and exact-value question, no external literature/dataset search is run. A generated number is never accepted merely because it appears in the source. A literal source quotation may be shown with a visible scope/measurement caveat; the model's proposed value/interpretation is not presented as independently verified. If a quote cannot be bound, the result abstains, without claiming that the full paper omitted the metric. The answer is `needs_input` and has no verified external evidence references. The scope does not hijack mixed research requests.
- Prompt guidance separates unsupported causal inference, unverified/missing concrete values, and full-paper absence. The independent verifier is not used as proof of semantic correctness for an edited response.

## Verified locally

- Full service suite: **462 tests passed**, including 15 new test methods with cross-domain subcases.
- 15 distinct invented domain examples exercised the actual chat dispatcher for explicit observational sufficiency, with no retrieval/model call. 60 compound, identification, and negation controls declined that route.
- Six additional invented natural-language study-design cases and ten non-routing controls exercised the expanded contract. A **post-hoc diagnostic**, not a blind evaluation or model score, confirmed that all 15 prior natural causal scenarios now route through the actual deterministic chat dispatcher with zero generative/retrieval calls; none of the other 105 prior cases enter this causal route. The previous narrow route covered 0/15.
- 15 invented exact-source cases with invented numbers and 15 with misleading nearby numbers exercised fail-closed checks and quotation projection. These are developer-authored regression fixtures, **not** blind held-out model tests and not model training material.
- Authenticated HTTP chat test confirms the causal route and rejects unauthorized access; the integration test exercises mock model output for supplied-source numeric handling, confirms no retrieval, withholds an unverified metric, and preserves `needs_input`.
- Existing 447 tests remain green. The production frontend was not changed in this substage. Prior PR86 frontend/build tests were performed before this commit.

## Release limitations and next validation

This is deliberately not a general-language semantic entailment system or a universal causal-inference classifier. Unrecognized, multi-source, multilingual and compound questions retain the existing path; they are not covered by these bounded guarantees. A source quotation can be genuine but irrelevant to the requested metric, population, or condition; therefore the projection explicitly does not certify the interpretation. Novel language and causal identification designs remain subject to independent review. Legacy rollback mode bypasses the universal chat route. No retraining, checkpoint replacement, production deployment, or new claim of model accuracy occurred.

Keep the V0.1 baseline. Future training should use newly reviewed licensed published sources and separate development/evaluation source families; the existing 111 training-proposed candidates remain quarantined until publication rights, source family and substantive relevance reviews are complete. A release requires independent source/claim review, a fresh natural-language benchmark not used to develop the checks, end-to-end staging, and actual model evaluation. Avoid optimizing the old frozen score.
