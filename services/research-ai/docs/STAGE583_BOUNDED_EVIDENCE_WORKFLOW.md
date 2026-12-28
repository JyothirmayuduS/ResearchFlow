# Stage 5.8.3 – bounded evidence generation (draft)

This draft addresses the observed Stage 5.8.2 failure mode, not model weights.
In the frozen 75-case service challenge, 75 requests returned HTTP 200 but
only 43 strictly completed the task; the calculator and missing numerical
evidence contracts passed, while all positive source and workflow tasks
failed. No production deployment was justified.

## Changes
- Published-research intent recognizes evidence requests even when combined with
  method/validation instructions. The publication gate remains active with an
  empty evidence allowlist if retrieval is skipped. Published finding headings,
  including a following unsupported section, cannot manufacture attribution.
- A current-turn explicit single-excerpt factual question uses opaque passage
  IDs in a dedicated selection prompt. The selected text is rendered literally
  from the excerpt, never from the generated answer. Wrong IDs, unqualified
  numeric candidates, unsupported or malformed answers abstain without implying
  full-paper absence. No source metadata is promoted to verified citation.
- A bounded one-finding-plus-follow-up request uses catalog-confirmed,
  permissively licensed, hash-matched abstract passages with canonical DOI.
  Rejected records, restricted text and retraction flags cannot supply claims.
  Background evidence is labeled and never treated as direct completion.
  The proposal is independently structured into baseline, candidate, metric,
  validation and feasibility. Unbound numerical results and unsupported
  citations are not displayed. The original model reply is not rendered.
- Other complex requests retain the normal research workflow and strengthened
  publication gate. This is not a comprehensive semantic entailment verifier;
  candidate spans can be irrelevant within an accepted paper, and proposals
  can be scientifically inappropriate even when structurally valid. Scope is
  intentionally bounded. No full-paper or citation resolver verification is
  implied by catalog metadata alone.

## Required release gates
Run the backend regression suite and new contract tests. This is structural
validation, not independent model accuracy. Retest the existing frozen cases
only as regressions; use distinct licensed published source families for the
next held-out challenge. Inspect safety and usefulness separately, including
abstention on missing evidence and actual relevance of selected passages.
Test natural phrasing, compound tasks outside this limited route, paraphrase,
adversarial source text, real external discovery, frontend rendering, and
independent human evaluation before any release. Preserve the exact V0.1
model and previous research calculator. No model training or deployment in
this change.
