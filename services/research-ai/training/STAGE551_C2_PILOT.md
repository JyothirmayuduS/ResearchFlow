# Stage 5.5.1 C.2 — Provider smoke and real-data development pilot

**Draft; not a training corpus.** The goal is to separate live API readiness,
actual source bytes, and independent release review. No training, merge,
deployment, paid resource or external account change is required.

## Reproducible run (2026-12-24)

From services/research-ai, use an ordinary CPU environment with the backend
dependencies and, for the bundled pilot only, scikit-learn installed.
The collector does not import scikit-learn or use any training routine:
it reads two installed package resource files as bytes.

    python training/stage551c2_pilot.py smoke --out /tmp/rf-smoke-new.json
    python training/stage551c2_pilot.py bundled-pilot --out /tmp/rf-pilot-new.json

Use new, private output paths; the writer refuses overwrite. Do not commit
the private registry, raw data, row fingerprints, or reviews. The smoke
runner independently probes six providers with one bounded request each,
short timeout, no redirects, no retries, no payment. OPENALEX_API_KEY is
optional and read from the environment; failure output excludes raw URLs,
query parameters and exception details. Respect quotas. These probes test
individual endpoints, not complete paper/dataset acquisition or approval.

| Provider | Actual probe result |
| --- | --- |
| OpenAlex | ConnectError |
| Crossref | ConnectError |
| Europe PMC | ConnectError |
| UCI | ConnectError |
| Zenodo | ConnectError |
| Kaggle | ConnectError |

This workspace cannot connect to provider hosts. This does not establish
that the providers are down or their APIs broken. Public catalog pages
were inspected through web search, separately from API probes. Do not
replace failed live calls with mock responses in readiness reports.

## Actual data calculation results

Package: **scikit-learn 1.8.0**; already installed in this workspace.
Two local byte artifacts were read; no fresh upstream bytes were downloaded.
Their original UCI item pages identify CC BY 4.0 licensing:
[Iris, ID 53](https://archive.ics.uci.edu/dataset/53/iris),
[Wine, ID 109](https://archive.ics.uci.edu/dataset/109/wine).
Package documentation identifies Iris as a corrected copy with two
differences from UCI; Wine is a packaged copy with class encoding.
The exact current upstream bytes and rights of the package transformation
have not been independently checked. Neither dataset contains person-level
research records in the staged artifact; privacy review nevertheless remains
pending. These famous benchmarks may already be in prior training and
are explicitly prohibited as independent evaluation data.

| Package resource | Rows | Numeric feature summaries | Observed class distribution |
| --- | ---: | ---: | --- |
| iris.csv | 150 | 4 | 50, 50, 50 |
| wine_data.csv | 178 | 13 | 59, 71, 48 |
| Total | 328 | 17 | — |

One calculation for each numeric feature includes counts, missing cells,
sum, rational mean and median. Header replacement is deterministic and
preserves row values as decimal strings. Wine is computed in two column
batches on identical staged bytes. Class counts are computed from the
original class-code column. No classifiers, model inference or LoRA
updates were run. 328 is a count of dataset observations, not QA examples.

Original resource SHA-256 (scikit-learn 1.8.0):

- Iris: f13ffa8fdd56fd8e6c8d16d4081a3fbd3114bcd0aae4256c43205169cd9d1449
- Wine: 10e8a802908b34f86e5da8ce962f3c806694bc98450a18f61851af59f324bede

Deterministically staged CSV SHA-256:

- Iris: 4ff68aa44f4c2e00150f4081753e35a530e4f332b8b36755ba8bcbf07b6f3c62
- Wine: a71aa07951ea2a4402db8a26d3ff9300c42223d20b607ab9ecb36968578912de

Two development-only source proposals, zero registry conflicts, two pending
review entries. C.1 handoff explicitly rejects development-only bundled
records even if a review is marked approved. No generated SFT/DPO/eval
examples; no independent human approval; no release candidate.
No claim of absence of semantic or prior-training contamination.

## Real-source acquisition queue

See `curriculum_data/stage551c2_source_queue.json` for seven observed
catalog leads: three papers (soil moisture, marine acoustics, stormwater
turbidity), two original UCI datasets, one Kaggle mirror of Iris, and a
Zenodo weather dataset. Observed licenses are leads, not proof of current
permissions. The Kaggle mirror shares the UCI family; its advertised CC0
does not supersede verified upstream rights. Exclude it as an independent
source. For Zenodo check original weather-data provenance and publisher
checksum. For each paper check DOI, PMCID, OpenAlex retraction state,
Crossref updates, article JATS license and exact contextual metric spans.
Queue entries are not accepted sources and do not establish live API
contract success. No papers were added to the actual acquisition registry.

## Next run in network-enabled CPU environment

1. Run smoke; inspect each provider result. If OpenAlex needs authentication,
   use the user's own free key through notebook secrets, never print it.
2. Stage one exact licensed source per provider using C.1; preserve the full
   prior registry, receipts, original artifact hash and independent review.
   Use a distinct private registry for the development-only bundled pilot.
3. Compare against real prior training SFT/DPO, preserve original
   study/dataset-family identities, and use human-authored separate splits.
4. Only then scale source intake and case authoring. The existing C.1
   250-source cap is not to be bypassed by sharding. Design a global
   leakage index before increasing that cap.
5. Require Phase C review, diversity and evaluation gates before training.
   Hosted CI, live acquisition, independent human review and corpus
   quality remain unvalidated.

## Live Kaggle findings and JATS license parser correction

User-reported Kaggle CPU smoke run: OpenAlex, Crossref, Kaggle, UCI and
Zenodo passed their individual probes; Europe PMC initially timed out.
The user subsequently retrieved the article XML using a longer read timeout,
but the old parser rejected its article license. The exact returned
license element was not supplied, so the precise serialization remains
unconfirmed. The published article displays a CC BY 4.0 license
(https://pmc.ncbi.nlm.nih.gov/articles/PMC12656263/).

The parser now accepts an unambiguous allowlisted Creative Commons URL
inside the article-level JATS license element, including a nested
`ext-link` or an explicit visible URI, in addition to a direct XLink
attribute. It still rejects missing, unsupported, conflicting or restrictive
terms, and never substitutes a catalog OA flag for article-level evidence.
The dedicated tests use fixtures; re-run the real acquisition before
claiming end-to-end success. Review and training remain blocked.
