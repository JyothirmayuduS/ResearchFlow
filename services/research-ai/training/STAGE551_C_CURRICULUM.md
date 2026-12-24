# Stage 5.5.1 C — source-bound curriculum and review workflow (draft)

## Status

This is an offline compiler and small **assistant-authored development pilot**,
not a production training corpus, not independently human-reviewed, and not
an independent benchmark. Do not train the ResearchFlow V0.1 adapter on it.

The existing Stage 5.5 generated corpus remains available only for explicit
smoke experiments. No old training data, Hugging Face model, or hosting settings
were changed. The pilot is checked into the draft as source material; generated
SFT/DPO/eval JSONL outputs and review queues are not committed.

## Pilot composition

- 21 cases: 14 train-shaped SFT/DPO pairs and 7 development evaluation cases.
- All seven capability categories appear in both splits; 21 topic and discipline
  labels, English, Spanish and Telugu; 18 source snapshots.
- Five external factual snapshots (two PLOS ONE papers, NIST, USGS and NASA),
  13 explicitly fictional case-data snapshots, three evidence-insufficient tasks.
- PLOS examples preserve publisher DOI, attribution, snapshot and stated CC BY
  terms. Other external records store only short factual values/paraphrases, not
  copied prose, third-party figures or full articles. Source rights are declared
  and still require human review; a public webpage is not itself a reuse license.
- Published examples use a separate `supplied_snapshot` prompt lifecycle, not
  `VERIFIED RELEVANT LITERATURE` or simulated live retrieval. Supplied DOI
  allowlists and metrics are bound to local source snapshots; DOI verification
  is not marked completed. The dynamic method check treats a full method
  string from evidence as a match before looking at embedded shorter tokens.
  This avoids adding a hardcoded list of new architecture names.
- Zero fabricated paper fixtures; zero detected internal lexical conflicts in
  this tiny pilot; zero accepted independent-review declarations.
- Scanned the seven evaluation cases against 5,500 reconstructed Stage 5.5
  training scenarios, zero exact/near lexical matches detected. The exact prior
  V0.1 input files were not available; semantic overlap, base pretraining
  contamination and actual training consumption are unknown.
- Offline evaluator on seven pilot reference/negative pairs: every reference
  passed deterministic screens; only the explicit confusion-matrix negative was
  flagged by the overall verifier (1/7). This demonstrates major remaining
  semantic limitations, not seven-case accuracy. No model inference/training.

## Build and inspect (CPU only)

Run in services/research-ai using the backend dependencies:

```bash
python training/reviewed_curriculum.py \
  --bundle training/curriculum_data/stage551c_pilot.json \
  --out-dir /tmp/researchflow-pilot-c
python training/evaluate_checkpoint.py --mode deterministic-reference \
  --eval-data /tmp/researchflow-pilot-c/heldout_eval.jsonl \
  --output /tmp/researchflow-pilot-c-audit.json
python training/audit_prior_training.py \
  --bundle training/curriculum_data/stage551c_pilot.json --legacy-generated \
  --output /tmp/researchflow-pilot-c-prior-audit.json
```

To check actual previous training data, supply `--prior-sft /path/sft_train.jsonl`
and/or `--prior-dpo /path/dpo_train.jsonl` instead of or alongside
`--legacy-generated`. Compare against the exact hashes recorded at previous
training time. A scan of these files cannot prove that training consumed them.
Future adapter continuation must enforce this check against the actual prior
corpus; that continuation workflow is not implemented here.

## Author and review a real bundle

The pilot JSON is an example schema, not a template to mass-copy. Authors must
supply genuine human-authored cases, actual rights-cleared source snapshots
and exact claim-to-excerpt bindings. Each source declares attribution,
origin, locator, access date, rights basis and SHA-256 of the stored excerpt.
Each case declares source IDs, evidence sufficiency, topic, discipline,
language, category, lineage and split, both answer targets and authorship.

Do not include private production logs, names, confidential datasets or
unlicensed article text. Fictional input cases must be clearly marked as
fictional; never turn them into literature citations.

Export separate split-specific review queues (do not give training authors
access to the final evaluation queue):

```bash
python training/reviewed_curriculum.py --bundle /private/human-cases.json \
  --review-queue /private/train-review-queue.json --split train
python training/reviewed_curriculum.py --bundle /private/human-cases.json \
  --review-queue /private/eval-review-queue.json --split eval
```

Each queue holds the exact case and sources and an unapproved template.
A reviewer independently checks factual/mathematical correctness, claim
grounding and uncertainty, that the preference rejection is genuinely worse,
rights/privacy, semantic duplication/source lineage, language and constraints.
Only an actual human reviewer may fill their identity, date, notes, verdict
and affirm checklist items. A reviewer must not be an author in the bundle.
Training and evaluation author identities must not overlap; evaluation data
must be independently authored and held outside training author access.
Keep completed template records in separate JSON arrays, then compile:

```bash
python training/reviewed_curriculum.py --bundle /private/human-cases.json \
  --reviews /private/train-reviews.json --reviews /private/eval-reviews.json \
  --out-dir /private/researchflow-reviewed-v1
```

Output directory must be new/empty. A candidate package contains the canonical
bundle and SFT, DPO and eval exports, with file digests in its manifest. Do not
share the package or evaluation records with model-training authors. A separate
secure holdout store and custodian workflow is still needed for a true blind
benchmark. A review attestation is declarative: the software cannot authenticate
a person's independence, judge every claim, or establish legal rights.

## Fail-closed candidate training policy

- Same case ID cannot occur twice. Split lineage, topic, source ID, source
  group, normalized work locator or normalized snapshot identity cannot straddle
  train/eval. Exact cross-field and near lexical duplicates are flagged,
  including history turns and source excerpts. Near detection combines word
  and character shingles with number/URL masking (Jaccard >= 0.82).
  Duplicate findings block candidate eligibility. The near scan stops after
  250 findings and marks itself incomplete, avoiding unbounded reports.
  Paraphrases/cross-language equivalents may evade lexical checking; name changes
  do not prove new research tasks. Human semantic and lineage review is mandatory.
- Every claimed approval is bound to the canonical hash of the case (including
  split, history, both targets) and all its source metadata/content. Reject
  stale, missing, orphan, duplicate, incomplete, nonhuman or author-self review
  declarations. No reviewer identity verification service is provided.
- Provisional candidate minima: 500 train and 300 eval cases; all seven
  capabilities (each 5–40% of each split), >=5 disciplines, >=2 languages each
  represented by at least 5%, >=20 lineage groups with <=10% from any lineage,
  >=20% external-source cases, >=10 external source groups and >=5 distinct
  paper DOIs per split, and >=50% of literature cases with external sources.
  These thresholds are conservative engineering choices, not proof of dataset
  representativeness or adequate training scale.
- The trainer recompiles the entire canonical bundle and compares every output
  byte and the manifest before candidate tokenization/model loading. A hand-
  edited approval flag or coordinated output/hash edit is insufficient.
  SFT/DPO must be from the same package and cannot use an eval filename.
  Explicit smoke mode can use legacy experimental datasets; compiled smoke
  packages still undergo reproduction checks, but do not become candidate
  eligible. There is no automatic publication or production promotion.
- Source validity and claim bindings are structural checks; semantic entailment,
  metric attribution, quality of negatives and identity cannot be proven by a
  hash. The compiler deliberately does not create approvals. Review declarations
  are not cryptographic signatures. Package recompilation requires compatible
  code/dependencies and will fail after prompt-policy changes until recompiled
  and reviewed as needed. Large-scale near-duplicate performance has not been
  profiled beyond the 5,500-row legacy scan against seven eval cases.

## Remaining work

Independent human authoring and review, candidate-scale verified paper sourcing,
blind benchmark custody, prior adapter lineage review, semantic duplication
assessment, training resumability and DPO reference semantics, actual GPU model
evaluation, reviewer integration and load tests. Do not merge, deploy, train or
publish on the strength of this pilot.
