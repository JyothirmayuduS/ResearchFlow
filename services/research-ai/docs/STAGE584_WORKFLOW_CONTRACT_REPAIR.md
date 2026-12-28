# Stage 5.8.4 — separate evidence selection and proposed experiment

## Why

The Stage 5.8.3 fresh 45-case GPU challenge returned 45 HTTP successes but
only 27 strict task passes: 12/15 positive source-only, 15/15 missing
source-only, 0/15 compound workflows. The compound task reached retrieval
9/15 times. All nine bounded workflow completions used valid JSON with the
adapter's historical `output.reply` prose rather than the internal typed
fields; no complete workflow was projected. Two of six missed-retrieval
workflows exposed unsupported prior-work claims. This is an integration
failure, not evidence that more repetitions of the existing training data
will improve the model.

## Change

- Recognize explicit dependence on existing/published literature and a
  prospective study-design objective as separate signals. Preserve no-search
  instructions, negative intent, local diagnostics, and full literature
  review requests. Do not require an exact "one documented method and
  propose a follow-up experiment" phrasing. For this bounded route, a hybrid
  planner cannot drop the guarded deterministic decision. Remove bounded
  request scaffolding from subject concepts without a scientific domain list.
- Use two bounded generations instead of one monolithic contract:
  1. Select a literal catalog passage via an exact opaque ID inside the
     historical `output.reply` field. Never accept a raw value, title, nearby
     number, explanation, or ID embedded in prose; no candidate means no
     selection call. Metadata, license, relevance, retraction, DOI, and
     exact abstract hash gates are unchanged.
  2. Separately request a conditional proposal with five labeled fields
     (baseline, candidate, metric, validation, feasibility) in the same
     reply-string envelope. Accept exactly the five expected labels, with
     optional harmless Markdown emphasis, or the existing explicit typed
     fields. Reject missing, duplicate, extra, or prose-only fields. The
     proposal cannot modify the selected source. If incomplete or unavailable,
     preserve a valid source quotation and explicitly mark incompletion.
- Do not infer any published result from proposal content. Rendering remains
  bounded to exact permitted catalog text plus separately labeled next actions.
  Additional source-declaration and prior-study forms trip the existing
  publication-claim guard with no accepted evidence. Raw text is never
  promoted just because it parses as JSON.
- Source-only selection explicitly lists allowed IDs and asks for an ID rather
  than an answer numeral. The strict prior no-value-conversion behavior remains.

## Validation and limitations

This patch uses synthetic, independent contract/adversarial cases, not the
previous held-out source families, questions or keys. It has not been run
against the actual GPU checkpoint yet. Label parsing is a transport contract,
not semantic entailment, factual verification, or a guarantee of scientific
feasibility. The intent guard is deliberately bounded and English-oriented,
not a universal classifier. Retrieval still needs independent live-source
evaluation. More calls may increase latency; with insufficient remaining
budget, the system omits the plan rather than hiding a valid selected source.
The current model host supports JSON-object response format, not a JSON
schema or grammar decoder; no constrained-decoding claim is made.

The V0.1 adapter and all previous comparison artifacts stay unchanged. Do not
train on any of the 60 prior evaluation paper families or their prompts/keys.
Before any release, test using genuinely new licensed published sources and
fresh varied requests, then obtain human domain review and verify live
retrieval and frontend behavior.
