# Stage 5.7.3 — evidence-linked manuscript draft assembly (prototype)

## Scope

This is a CPU-only draft compiler, not a research writer, model training run, production endpoint, or submission approval system. It extends the Stage 5.7.2 branch with a minimal, testable contract for future academic writing agents. The existing acquisition, independent benchmark and V0.1 adapter are unchanged.

The compiler consumes supplied manuscript sections, source snapshots and run observations. It renders editable Markdown and a JSON evidence ledger. Every export is deliberately marked **UNREVIEWED ... DRAFT — NOT FOR SUBMISSION**. References are numbered by first use; only cited source records are printed. Original results are rendered from structured run observations rather than free text. Proposal mode omits Results and rejects run records; review mode supports literature summaries, not original observations. Missing original results are explicitly pending.

## Run

From services/research-ai, in an environment with requirements installed:

```bash
python -m app.manuscript < /private/manuscript-input.json > /private/manuscript-draft.json
python -m app.manuscript --format markdown < /private/manuscript-input.json > /private/manuscript-draft.md
python -m unittest discover -s tests -p 'test_manuscript.py' -v
```

Input uses the Pydantic contract in app/manuscript.py. An intentionally incomplete proposal requires no invented evidence:

```json
{
  "title": "My proposed research",
  "mode": "proposal",
  "sources": [],
  "observations": [],
  "sections": [
    {
      "name": "methodology",
      "paragraphs": [
        {
          "id": "method-1",
          "kind": "proposal",
          "text": "Evaluate a baseline on a held-out dataset."
        }
      ]
    }
  ]
}
```

- A source includes id, title, authors, year, optional DOI, locator, supplied UTF-8 snapshot, its SHA-256 and declared publication status. A literature paragraph requires one or more source IDs with exact excerpt and section/page. Citation existence and excerpt membership are checked; no automatic semantic entailment is asserted.
- An observation includes its ID, run_id, dataset, method, metric, value (decimal string), unit, protocol, artifact_snapshot (UTF-8 JSON object with those same run fields), and artifact_sha256. SHA-256 and exact fields must match. The ledger preserves observation provenance fields, excluding the raw snapshot. This artifact is currently operator supplied, not independently authenticated or produced by a trusted runner.
- Observation paragraphs refer to exactly one observation and may not supply free-text results. Original Results may contain only observation paragraphs; evidence-backed literature comparisons belong elsewhere. Discussion interpretations must reference supplied evidence or a displayed original result. All text remains unreviewed.
- All snapshots and drafts may contain private or licensed information; keep inputs and results in a private operator-controlled location. The compiler performs no network requests and does not upload data.
- Inputs are bounded at the CLI; only one input JSON object is accepted. Writes are via shell redirection (use new private output filenames). This is not a multi-tenant service and no API endpoint is exposed.

## Release boundary

The compiler validates structure, digest consistency, and linked excerpt membership, not truth, novelty, correct units, research ethics, human authorship, real experimental execution, manuscript acceptance, or content reuse rights. A malicious operator can manufacture internally consistent source and run records. An AI can supply an unsupported assertion in a literature, proposal, limitation or interpretation paragraph. Human review remains mandatory. It cannot guarantee the absence of scientific misconduct or hallucination. Never send its drafts directly to venues.

No model inference, experiment execution or actual manuscript generation from unknown facts was run. Test fixtures are deliberately fictional and must not enter training or independent evaluation. This stage does not lift the existing release blockers.

## Next integration sequence

1. Complete Stage 5.7.2 independent evaluation and extend real-document acquisition on rights-cleared research. Establish source identity, publication status, and permissions before providing snapshots.
2. Build a domain-adaptive research plan and evidence retrieval loop. Candidate manuscript paragraphs must carry explicit evidence links, and reviewers must evaluate claim entailment, numerical conditions and contradictory evidence.
3. Isolate experiment execution and capture immutable code/data/environment provenance plus raw metrics. Never treat generated results as observed. Add statistical checks and reviewer inspection.
4. Generate manuscript sections with retrieval and verified experiment context, then pass typed blocks through this compiler. Split long sections for smaller local models; compare model configurations using independent evaluation, not training loss.
5. Build an authenticated workspace with version history, claim-to-source navigation, per-section approval, reference management, export, and venue-specific templates. Require academic authorship/ethics and disclosure checks, plus human author review. No claim of universal acceptance.
6. Evaluate end-to-end with independently reviewed proposal, survey and original-research manuscripts, real experimental artifacts, unseen topics, adversarial fabricated sources, unsupported claims and cross-tenant isolation. Only then consider staged release with rollback.

Target: reliable and reproducible submission preparation, not guaranteed acceptance or replacing the student's research responsibility.
