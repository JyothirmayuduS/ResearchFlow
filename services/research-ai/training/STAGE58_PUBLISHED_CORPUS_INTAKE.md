# Stage 5.8 — published-paper intake (draft only)

This acquisition path isolates published-paper discovery from training. It uses Crossref public metadata (publisher-deposited bibliographic fields and abstracts), screens explicit CC-BY version-of-record licenses, and checks Crossref update fields and a separately downloaded Crossref/Retraction Watch CSV. An article-type record and publication date are metadata evidence of publication, not independent proof of peer review, validity or the correctness of its claims.

## Run privately, CPU only

From `services/research-ai`, use an operator-controlled private output directory (do not commit generated source data):

```sh
umask 077
python training/published_corpus_intake.py \
  --rows 18 --train-per-domain 8 --eval-per-domain 4 \
  --salt rf20261228-new-published-candidate-v1 \
  --out /private/path/candidate-pool.json \
  --inventory-out /private/path/candidate-inventory.json
```

The 15 fixed search buckets use two subfield queries each; they are discovery labels, not reviewed discipline classification. Each query is bounded to at most 50 records, with a 31-request budget, sequential requests paced to at most one per second, fixed HTTPS endpoints and no redirects or arbitrary content retrieval. An HTTP/network failure stops discovery; a partial manifest is labeled incomplete. Raw responses are not committed or retained: SHA-256 receipts bind the bytes as received. The retraction snapshot must pass a minimum-size/schema check. Its digest and record count are recorded; absence of a known match does not guarantee that a source was never retracted.

Crossref records must have a published journal/proceedings article type, past publication date, title, venue, author attribution, non-conflicting current explicit VOR CC-BY/CC0 license, and usable abstract text. The live discovery query is narrower (journal articles with CC-BY 4.0 VOR). Preprints, explicit notices and nonresearch catalogue headings (editorial, preface, special-issue introduction, reviewer acknowledgment), updates, retraction matches, missing rights, unsupported terms, unresolved family aliases, and malformed metadata are rejected. These heading rules are conservative and not a reliable publication-subtype classifier. The same heading check is repeated when offline resplitting older manifests. Abstracts are normalized into text without executing embedded markup. The abstract hash is a provenance binding; it is not evidence of any particular claim. No full-text downloading or paywall circumvention occurs.

The complete eligible-to-screen candidate pool and the proposed selection remain private. The smaller inventory contains DOI/title/aliases and domain/role, no abstract. A history-less run reserves proposed evaluation slots first but assigns all actual roles `unassigned_history_unverified`: it is *not* a training dataset.

## Historical overlap and frozen splits

Supply a JSON file with `artifacts`, an array of entries each containing:
- `id`: artifact identifier, e.g. `v01_sft`, `v01_dpo`, `v01_heldout`, `v02_train`, `v02_narrow_eval`, `v02_paired_300`, `v03_train`, `v03_heldout_348`, `v04_train`, `v04_new_120` (all are required declarations; include any additional historical paper-containing exports).
- `artifact_sha256`: SHA-256 of the actual consumed archive or data file.
- `declared_complete`: true only when the operator has verified the list covers every paper family in that artifact. This is an attestation, not cryptographic proof of completeness.
- `records`: list of `doi`, `title` and optional `family_aliases` (list of normalized related DOIs). An unknown title may be null: exact DOI exclusion still applies, but incomplete-title inventory is blocked. A recovered title without a DOI may also be supplied (DOI null); near-title exclusion still applies and a missing-DOI blocker is recorded. Entries missing both are invalid.

The tool computes a separate inventory digest, excludes any candidate connected by exact DOI or explicit DOI family aliases or near-title similarity to historical training **or evaluation**, propagates candidate links transitively, retains one candidate per surviving connected component, and proposes evaluation reservations first and then training within each domain. It balances venues using a deterministic salted order. Title similarity is only a conservative heuristic; metadata may omit family links and different research articles can share ideas, so this does not prove semantic independence or complete source separation.

Offline digest-bound resplitting avoids another API run:

```sh
python training/published_corpus_intake.py \
  --from-pool /private/path/candidate-pool.json \
  --pool-sha256 <exact-sha256-from-first-run> \
  --history /private/path/verified-history.json \
  --salt rf20261228-new-published-candidate-v1 \
  --out /private/path/resplit-private.json \
  --inventory-out /private/path/resplit-inventory.json
```

This preserves the acquisition date and retraction snapshot receipt; it does not make them current. Inspect independent publisher metadata and the original article license/abstract before source approval and refresh retraction status before using older evidence. No script path approves training or release; every generated manifest carries `training_eligible: false` and requires independent review. A reviewer must validate actual domain fit, rights/attribution, source-family boundaries, historical completeness, absence of sensitive data, and passage/claim correctness; separate independently authored challenge cases remain required. Do not train on reserved evaluation cases or tune based on their answers.

## Verification

Synthetic fixtures exercise exact/near DOI-family separation (including transitive links), missing historical titles, license/metadata failures, retentions, abstract parsing, retraction flags, bounded failure/no retry, private output permissions, deterministic split allocation, and digest-bound offline resplitting. Tests validate mechanics, not research correctness.

Official documentation:
- [Crossref REST filters](https://www.crossref.org/documentation/retrieve-metadata/rest-api/rest-api-filters/)
- [Crossref metadata and licensing](https://www.crossref.org/documentation/retrieve-metadata/)
- [Crossref Retraction Watch](https://www.crossref.org/documentation/retrieve-metadata/retraction-watch/)
- [Crossref public rate limits](https://community.crossref.org/t/refining-rest-api-limits-for-improved-stability-and-reliability/16137)
