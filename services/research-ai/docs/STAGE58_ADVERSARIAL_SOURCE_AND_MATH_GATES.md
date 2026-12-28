# Stage 5.8 adversarial review and corrective gates (draft)

Exact reviewed integrated baseline: `f4eef6bb52e7ef256d21e70c4dedd7aa906eccc3` (PR #86).
The following defects were reproduced locally against that exact candidate with
synthetic sources and mocked model output, not actual model accuracy measurements.

| Confirmed candidate defect | Correction |
| --- | --- |
| A table with its metric in the column header accepted a different paper's number; a fabricated paper title paired to a real allowlisted DOI also passed. | Header-aware row binding, exact title/identity checks, numeric metric/value/unit/method checks, malformed/multi-source row rejection. |
| A metadata-only citation could assert unlicensed/unretrieved findings without the expected attribution keyword. An abstract-level source could be attached to an unreported quantity. | Metadata-only rows/prose are limited to bibliographic facts or neutral unknowns. Unrecognized cited prose must be a retained literal excerpt; recognized quantitative claims must match the source tuple and cannot carry unrelated extra numeric/semicolon-delimited claims. |
| An OpenAlex work DOI could identify a preprint while its primary location DOI identified a different published version. | Require consistency among the top-level DOI and available location DOI/DOI-native-ID/DOI landing link. If an explicitly supplied work DOI cannot be bound to that location, reject the candidate, rather than borrowing positive version or license metadata. |
| Parseable JSON containing a string where a nested object was required (Crossref license start; Europe PMC journal object) raised uncaught AttributeError and bypassed provider fallback. | Invalid optional license declarations cannot grant rights; malformed required publication metadata is rejected, valid sibling rows preserved where possible. Known shape exceptions are isolated to the affected provider and logged as a provider failure. |
| Four common current-turn calculation paraphrases missed the exact standalone parser and escaped the arithmetic verifier as not_applicable. Mocked wrong answers returned status=ok, confidence=.99; three carried no warning. | An explicit recognized calculation request outside the deterministic format now declines into a clarification without calling a model when standalone. Mixed tasks continue to the normal pipeline, carry a visible unverified-calculation notice and a confidence cap; numerical claims on those mixed tasks are still not independently verified. |

All source-derived catalog fields in the strict evidence prompt are serialized into
escaped JSON data records, including author, title, methods, excerpt and limitation
fields. This reduces structural confusion, not proof against semantic prompt
injection. Unsupported generated source claims are withheld; supported records
remain available as a catalog inventory.

## Validation

- Original integrated review reproductions: wrong table number/title, metadata-only
  finding, unsupported abstract-linked quantity, mismatched OpenAlex DOI,
  malformed Crossref/Europe PMC provider entries, and four wrong mocked natural
  calculation answers. Reproductions covered by **18 additional focused tests**,
  including control cases (correct rows, legitimate citations, valid
  catalog siblings, conceptual/mixed math, real chat entry point with mock model).
- The earlier 28 published evidence and 27 research math focused tests remain
  green; exact final full integrated Python unittest suite passed **441/441** locally.
- Live public catalog smoke after corrections, 18-second discovery budget:
  whale vocalization query, 10 Europe PMC records with positive publication
  metadata, three relevant accepted abstract-level records; two methodological
  and one background. Crossref timed out and OpenAlex/PubMed network failures
  occurred (no paid key). Elapsed 18.91s. OpenAlex DOI consistency was covered
  by synthetic exact positive/mismatch/unbound location fixtures; this live
  smoke did not reach OpenAlex successfully.
- No GPU run, training, deployment, paid compute, hosted model inference,
  production configuration changes, user files or external private records.

## Release remains blocked

These are conservative identifiable-attribution checks, not general semantic
entailment. Arbitrary paraphrases, implicit references, claims separated from
their citation, unfamiliar metrics and languages, or user/source text designed
to influence the model still need independent adversarial review. The strict
catalog title/DOI and table grammar may withhold valid but unsupported-form
answers. Catalog membership and stated license do not independently establish
publisher/DOI resolution, peer review, rights for training, or current
retraction status. The arithmetic recognizer is explicitly **not** a generalized
natural-language operand parser; mixed-task model calculations remain unverified
and are labeled, not falsely presented as deterministic results.

Keep version 0.4/other checkpoints unchanged and do not promote to production
until independent source-separated and expert-reviewed broader validation.
