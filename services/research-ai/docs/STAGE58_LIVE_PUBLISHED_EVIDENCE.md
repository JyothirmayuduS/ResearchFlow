# Stage 5.8 live published-paper retrieval gate (draft)

This is a retrieval/response-layer improvement, not training, model promotion,
or deployment. Base: `796aa07d572168125b211ccc43bee525c4a32020`.

## Publication lifecycle

- The universal live path explicitly requires positive catalog-level publication
  evidence from Crossref, OpenAlex, Europe PMC or PubMed. A DOI-shaped string,
  arbitrary URL, venue alone, repository/preprint record, or inferred year is
  insufficient. Crossref journal/proceedings articles need a publication date;
  OpenAlex needs a published-version journal/conference/series location; medical
  indexes need recognized article types and stable journal/record metadata.
  Known retractions, withdrawals and editorial concern flags are excluded.
- Deduplication retains an entire source record rather than combining the
  title of one version with the abstract/license/metrics of another. Conflicting
  titles for the same positively attested DOI and known negative status fail closed.
- Use catalog metadata for discovery. Retain at most 1,500 characters of an
  abstract when the same catalog record explicitly declares a permissive
  published-version CC BY or CC0 license; otherwise keep metadata only. Never
  use cross-provider DOI-only backfill to move abstracts or licenses. Store the
  retained snippet digest, source identifier and catalog/rights status in the
  evidence package. This is a conservative use policy, **not training-rights
  certification** or a claim that the catalog is infallible.
- Interleave free authoritative catalogs under a request-local discovery budget,
  with one bounded attempt per provider call. A socket timeout is not a hard
  end-to-end deadline (DNS/TLS/read behavior can overrun). Return empty honestly
  if all providers fail. No paid services, preprint padding or new credentials.
- Distinguish direct, methodological and background relevance. In the strict
  live policy direct requires stronger lexical subject/task and title support;
  optional reranking can downgrade but not promote related material to direct.
  Synonyms and task variants can therefore be false negatives; these labels
  are retrieval hints, not semantic entailment or systematic-review inclusion.

## Claim safety

Only accepted catalog-reported identifiers are available for citations. Keep
DOI identity separate from independent DOI resolution: `doi_verified` remains
false on this live path, with catalog-reported DOI status explicit. Missing
license/abstract means methods, metrics, findings and gaps are unknown.

The model's draft is checked before the legacy fact renderer can scrub invalid
identifiers, and final verification checks source attribution again. Literal
and encoded DOI forms, recognizable author-year citations, title/DOI mismatch,
source-specific numeric metric/value/unit/method binding, metadata-only findings
and some unbound literature/table claims are rejected. If bounded repair still
fails, withhold the generated claims and return a transparent catalog inventory
without their numbers. Never silently convert a bad citation into an unsupported
assertion by deleting only the linked identifier. Abstract snippets are rendered
as untrusted data and all retained extracted metrics are marked excerpt-derived,
not externally verified. Related and metadata-only records are labeled in the
deterministic fact table.

Historical offline fixtures can still exercise the non-strict evidence package
path; it is not a source of live publication attestation or permission to train.
Both real retrieval paths apply publication filtering. The strict verifier is
wired into the universal chat pipeline; legacy generation is not a substitute
for the strict path.

## Verification (December 28, 2026)

- Final complete local Python unittest suite: **371 passed / 371**, including **28**
  new focused tests. Tests cover positive/negative provider metadata, DOI-shaped
  non-publications, title collision, late retraction, metadata-only licensing,
  same-record abstract provenance, malformed/encoded citations, cross-paper
  metric swap, units/method mismatch, table attribution, downgrade-only
  reranking and a mocked-live `run_chat` case proving an invalid DOI does not
  survive as an unreferenced generated assertion. One old synthetic integration
  test was amended to include explicit positive publication metadata; the
  original shortlist/citation assertions still pass.
- Public API adapters (no paid keys): initial HTTP 200 from Crossref, OpenAlex,
  Europe PMC. Standalone filtered Crossref returned 8 accepted journal or
  proceedings records for soil-moisture calibration; verified live API shape.
- Preliminary integrated live smoke at an 18-second discovery budget: agriculture
  8 accepted, whale bioacoustics 3, educational reading interventions 8. Later
  smoke with tighter relevance: agriculture attempted_failed (0; all four
  upstreams unavailable); bioacoustics 8; education 5. Provider/egress timeout
  and 429/URL failures occurred across runs, and elapsed time was about
  13–19 seconds. A final title-task anchor refinement was tested in the full
  suite, not separately re-run against a live catalog. These variable results
  are not a relevance/accuracy benchmark, an SLA, or proof of full-text fidelity.
- Model generation was mocked in the end-to-end verification test. There was
  no GPU/model training, hosted provider inference, production API deployment,
  or independent expert review.

## Remaining release gates

Independent blinded source-aligned review on unseen papers and all requested
disciplines; explicit DOI resolver/publisher and current retraction verification
where possible; rights-cleared full-text identity/claim support; semantic
entailment, conditions and qualifiers beyond the recognized structured metrics;
retrieval quality and p95 latency under hosted rate limits; multilingual and
adversarial citation-form evaluation. Catalog metadata cannot establish peer
review, researcher/authorship credibility, causal validity, or manuscript
acceptance. Do not promote a checkpoint solely because these checks pass.

Provider contracts:
- Crossref REST API: https://www.crossref.org/documentation/retrieve-metadata/rest-api/
- Crossref updates: https://www.crossref.org/documentation/register-maintain-records/maintaining-your-metadata/registering-updates/
- OpenAlex location object: https://github.com/ourresearch/openalex-docs/blob/main/api-entities/works/work-object/location-object.md
- OpenAlex work types: https://help.openalex.org/data/work-types/
- Europe PMC preprint FAQ: https://plus.europepmc.org/user-guide/preprintfaqs
