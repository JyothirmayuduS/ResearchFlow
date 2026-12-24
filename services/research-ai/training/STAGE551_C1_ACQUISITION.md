# Stage 5.5.1 C.1 — External research acquisition (draft)

**Engineering pilot only. No training, merge, publication, or production use.**
The collector is a CPU-only command-line tool, not a service or automatic
training job. It emits quarantined source proposals, not SFT/DPO examples.
No new live external papers or dataset rows were downloaded during this
implementation: outbound provider calls were unavailable in the test environment.
The tests use fabricated API responses and tiny numeric CSV fixtures, not actual research.

## Supported intake

| Provider | Intake | Evidence/rights boundary |
| --- | --- | --- |
| OpenAlex | Bounded OA discovery; explicit DOI lookup | Discovery metadata, never an evidence claim; API key from environment |
| Crossref | Explicit DOI identity and update check | Metadata only; do not copy abstracts or infer reuse permission |
| Europe PMC | Explicit PMCID and DOI; JATS article XML | Exact body paragraphs, JATS article-level CC0/CC-BY license; article-specific exceptions still need review |
| Kaggle | Operator exports official CLI dataset metadata and stages a named CSV | Exact dataset ID, explicit single accepted license; manually verify upstream license, version and file |
| UCI | Numeric dataset ID via official repository API; operator stages named CSV | Item-specific license; if omitted, operator supplies an official item-page license excerpt for independent verification |
| Zenodo | Numeric dataset record, open dataset metadata, concept/version ID and DOI | Explicit accepted license and published filename, size and MD5 checksum match; SHA-256 retained for local identity |

The strict initial allowlist accepts CC0 1.0 and CC-BY 3.0/4.0 (exact license
URLs or recognized identifiers). Missing, ambiguous, NC, ND, SA, restricted
and other licenses are not automatically accepted. This is a conservative
engineering policy, not a determination of all applicable rights. Reviewer
must verify attribution, third-party exclusions, original source of mirrored
data, intended commercial usage, and applicable privacy/consent constraints.
Never upload private research logs, personal data, competition-restricted
data or credentials. A public dataset is not necessarily privacy-safe.

Reference interfaces (verify current API contracts on the live smoke test):
- https://docs.openalex.org/
- https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/
- https://europepmc.org/RestfulWebService
- https://github.com/Kaggle/kaggle-cli
- https://github.com/uci-ml-repo/ucimlrepo
- https://developers.zenodo.org/

## Local workflow

Run from services/research-ai in a CPU environment with requirements.txt
installed. Use a **private directory outside the repository** for all output,
raw data, exported metadata and reviews; do not commit these artifacts.
The CLI never uploads any of them. Set OPENALEX_API_KEY through a secret
manager or environment variable, not a notebook cell or shell history.
No payment or quota bypass is attempted. One discovery page (max 50 results),
max 20 HTTP calls per CLI invocation, 8 MiB per response, one-second pacing,
no redirects, network retries or automatic recursive crawling. Provider
usage limits still apply; stop on HTTP 429.

    python training/acquire_research.py discover "soil moisture sensor calibration" \
      --limit 10 --out /private/rf/discovery.json

Choose a real DOI and PMCID manually after reviewing the catalog entry.
The placeholders below are intentionally non-working.

    python training/acquire_research.py paper --doi REAL_DOI --pmcid REAL_PMCID \
      --family STUDY_FAMILY --split train --curator CURATOR_ID \
      --out /private/rf/registry-001.json

An approved paper license is not a finding. The tool captures up to eight
bounded paragraph excerpts and lexical numeric metric leads. It does not
assign the number to a model, cohort, dataset, protocol, unit or limitation
automatically. A domain reviewer must annotate those bindings using
reviewed_curriculum.py's PaperSnapshot/MetricSnapshot and exact source spans.
No unconfirmed citation or metric is generated.

For Kaggle, obtain the dataset and dataset-metadata.json with the official
Kaggle client or UI, subject to its terms. Do not execute downloaded notebooks,
unpack arbitrary archives here, or ingest arbitrary binary formats. Extract
only an explicitly reviewed, public non-sensitive UTF-8 CSV, and preserve
its published dataset version. Same staging process for UCI and Zenodo.
This pilot does not programmatically download dataset archives.

    python training/acquire_research.py dataset --provider kaggle --id OWNER/SLUG \
      --metadata /private/rf/dataset-metadata.json --csv /private/rf/data.csv \
      --columns NUMERIC_COLUMN --version VERIFIED_VERSION --public-non-sensitive \
      --family ORIGINAL_DATASET_FAMILY --split train --curator CURATOR_ID \
      --registry /private/rf/registry-001.json --out /private/rf/registry-002.json

For UCI use --provider uci --id NUMERIC_ID. If the API omits the license,
use --metadata with JSON containing exact uci_id (string), official
source_url (item page for that ID), license_url and excerpt containing that
URL. This is explicitly flagged as curator-supplied and unverified, not a
machine-verified right. For Zenodo use --provider zenodo --id RECORD_ID and
a CSV with filename and bytes matching the record's published checksum.
Use the same family for all versions, mirrors and subsets of an original
dataset or study, including alternate hosts. Supply the complete previous
registry for every subsequent acquisition; retain separate immutable files.
Maximum 250 proposals for this bounded pilot. Do not shard it to bypass
the global leakage audit.

CSV calculation uses Decimal, strict UTF-8, explicit numeric columns,
10–50,000 rows, no executable formulas, no automatic dtype coercion.
Outputs are observed counts, missing counts (empty cells only), sums,
exact rational means (numerator/denominator) and medians of the staged
file, not predictive performance, population estimates or causal effect.
No raw rows are written by the collector. A local registry contains
row hashes for duplicate/conflict checks; these can still be sensitive.
Common identifier column names are rejected, but this is not a privacy detector.
A reviewer must independently compare staged bytes against published
metadata and re-run the calculation. For Kaggle/UCI the file identity
is a local SHA-256 and operator declaration, not a publisher checksum.

## Leakage, provenance and review

Receipts record endpoint, date, bytes and response SHA-256; URL parameters
and tokens are omitted. Keep the source snapshot and originals privately
where permitted. Full-artifact digest, normalized content, provider
identifiers, DOI/concept aliases, exact row overlap and lexical near
duplicates are screened across the complete supplied registry. A conflict
blocks handoff. Renamed columns, modified rows, translated content,
semantic near duplicates, related studies and previous training require
additional independent inspection. Source family is a curator declaration.
No automatic split is assigned; evaluation curators must remain separate
from training authors, and the full registry is restricted to the
evaluation/data steward. Do not give train authors access to eval excerpts.

Save the registry's review_queue as a separate JSON array. An independent
human reviewer (not any curator in that registry) must check every source,
record a verdict, complete all six checks, use the exact source_sha256
and add meaningful notes. Do not mark placeholder reviews as approved.
Review declarations are not authenticated signatures or proof of correctness.

    python training/acquire_research.py handoff --registry /private/rf/registry-002.json \
      --reviews /private/rf/source-reviews.json --out /private/rf/reviewed-sources.json

Handoff returns reviewed source objects separated by split, bound to
acquisition and review digests, but does not generate cases, train, or turn
on eligibility. The steward supplies only the appropriate split to its
independent human case authors. Preserve acquisition and review artifacts
alongside the Phase C bundle, verify source claims, and run the existing
Phase C compiler and prior-training audit against the actual previous
5,500 SFT/DPO examples (not just regenerated approximations). Case-level
reviews and all existing candidate gates still apply. The Phase C compiler
does not independently authenticate the C.1 registry or review declarations;
independent review and a reproducible source manifest remain release blockers.
No automatically generated curriculum or model training is authorized.

## Validation gates still outstanding

1. Live provider smoke test (API contracts, quota, license extraction, exact
   versioned files and real DOI/PMCID mapping) on each provider.
2. Human rights/privacy and evidence audit of actual sources; sources with
   retractions, corrections, ambiguous licenses or unsafe data excluded.
3. Independent review of complete study and dataset family lineage, semantic
   duplicate checks and prior checkpoint contamination, including base model
   pretraining limitations. A lexical screen cannot prove independence.
4. Phase C category/discipline/language and evidence diversity thresholds,
   minimum 500 train and 300 independent eval cases, human-authored cases and
   case-level independent reviews. No target count is met by the collector.
5. Hosted CI and explicit release approval. No model training, merging,
   deployment, hosting changes or promotion are part of this phase.
