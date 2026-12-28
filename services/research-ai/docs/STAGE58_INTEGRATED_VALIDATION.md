# Stage 5.8 ResearchFlow integrated candidate (draft, not release)

## Components

- Verified math: PR #83 (`004cf7f`), bounded exact arithmetic from explicit current-turn operands, no model invocation for supported contracts.
- Live published evidence: PR #85 (`0a151bf`), publication catalog attestation, conservative text-use licensing, citation/metric attribution and withholding of unsupported evidence claims.
- Published corpus: PR #84 (`4c3ebb8`), source intake, provenance, exclusions and quarantined source-family split planning.

This is a software candidate using the existing research model architecture, not newly fine-tuned weights. V0.4 remains a separately backed-up experimental adapter. No automatic model promotion or production configuration changes.

## Integrated validation

All three changes were applied to the exact PR #82 base (`796aa07`) with no conflicts. The combined Python unittest suite passed **423/423** (baseline 343 + 80 new). Individual development suites are not independent model benchmarks. Provider live smoke was limited to three domains; network interruptions yielded honestly empty results rather than fabricated evidence. Catalog metadata is not independent full-text entailment proof.

A separately frozen 120-scenario synthetic challenge across 15 broad domains (no published-paper facts) assessed actual authenticated chat entry-point routing. It tested 105 numerical/guard questions and 15 methodology questions. The private question/key files were not supplied to implementers or committed. Exact prompt SHA-256 `542ed2b6e70a6992d54ca257a8dadeccc8618cbf09b6d08d43ac91907a141da4`; key SHA-256 `57ba114c25935b00a125dbf582a5b1b00afd7ea4663f3fb70d39b281cfc7165b`.

- **105/105** tester-bound structured calculator requests correctly calculated or declined missing inputs. 15 confidence-interval structured requests used explicitly supplied 95% confidence and the engine's derived normal critical value (not exactly the frozen natural-language question's stated 1.96). This is deterministic calculator validity conditional on correct binding, not model accuracy.
- **0/105** broader natural-language math questions qualified for the strict calculator router. All proceeded to the ordinary research path; the live model was not invoked and answers were not scored. This is a major usability and coverage blocker, not evidence of wrong calculations by the calculator. All 15 causal methodology questions also correctly avoided calculator interception; their answers were not evaluated.

## Paper-source readiness

527 unique candidates across 15 domains passed automated Crossref metadata, declared CC BY version-of-record, publication date and retraction screening. After conservative historical exclusion screening and within-pool family and nonresearch checks, 171 proposals remained (111 training-proposed + 60 heldout-proposed; four heldout proposals per domain). All are quarantined, not approved data. Possible Bloom positives were treated as exclusions, not proven duplicates; the V01-V04 historical export was verified against content hashes and replay identifiers, but not a complete base-pretraining or source-family inventory. Editorial metadata and domain relevance need independent checking. No private source contents or test answers committed here.

## Release gates

Do not deploy this draft or claim universal research expertise. Required: accessible validated calculation controls, wider natural-language grounding and mixed-task handling with uncertainty, source-separate heldout evaluation, independent expert review of evidence and reported results, end-to-end model integration and failure testing, frontend build/hosted CI, and a verified rollback. A calculation that cannot bind operands must not be presented as verified. A paper that cannot be confirmed must not be invented.

## Follow-up integration (December 28)

- Added student-facing calculator UI and dedicated authenticated endpoint from draft #87 (`436d865`). The endpoint operates only on explicit, user-reviewed operands with a deterministic engine and no provider fallback. All 45 frontend tests, TypeScript typechecking and a local production build with synthetic environment values passed; the actual deployed Supabase RLS and interactive browser flow remain unverified.
- Added adversarial gates from draft #88 (`9118c97`). They prevent mismatched catalog-location DOIs, malformed provider objects from crashing valid sibling retrieval, fabricated titles, incorrect table-column metric attribution, unsupported metadata-only findings, and certain recognized but unroutable arithmetic requests from returning unmarked numerical claims. Mixed tasks that are recognized as unverified calculations are visibly flagged. Not a semantic entailment prover.
- Final combined backend suite: **447/447 tests passed** (343 baseline + 104 new). Frontend code is unchanged by the backend-only adversarial patch; 45 frontend tests, TypeScript and production build passed on the calculator UI integration. No database, hosted CI, provisioned inference service or production deployment verified.
- Frozen private challenge rerun after integration: **105/105** explicitly bound calculator contracts still correct; **0/105** natural-language numerical scenarios intercepted by the bounded calculator or standalone clarification recognizer as instrumented; all 120 natural prompts flowed into the normal research route, whose model answers were deliberately not evaluated. This demonstrates the remaining routing limitation despite the additional targeted adversarial guards. Neither the original nor repeated route-coverage audit is independent expert review or broad math accuracy. The UI avoids requiring students to write JSON; wider semantic binding and verification are still necessary. Do not train on the private cases and do not optimize this same suite then call it blind.
- A fresh 90-case four-checkpoint evidence validation, 30 selected licensed published sources (two per domain, 15 domains), is running separately. The 30 source records were re-fetched and the frozen prompt package recreated byte-identically; keys are separate and never read during inference. No claim about results before scoring.
