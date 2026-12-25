# Stage 5.7.6: official numeric projection integrity

The private CPU source intake retains only explicitly screened numeric projections,
not original raw rows. Every record is quarantined. Before independent review,
verify the entire registry, its exact pending queue, filenames, artifact and
projection provenance, retained row hashes and exact decimal calculations:

```bash
python training/acquire_research.py verify-pending \
  --registry rf_official_retry_registry.json \
  --reviews rf_official_retry_review_queue.json \
  --projection-dir numeric_projections \
  --out verification.json
```

Use a dedicated directory containing only the registered projection CSVs. The
report intentionally does not claim to have re-fetched or verified original raw
bytes, established rights, verified reviewer identity, screened all possible
privacy issues, or approved training. Source-specific unit definitions, time
coverage, source identity and reuse terms still require independent review.
The SHA of the registry is over canonical JSON; projection SHA is over exact
file bytes. A hash alone is not authenticity proof.

After **genuine** independent source reviews are collected, the existing
`handoff` command also requires `--projection-dir numeric_projections` if any
official projection is present. Human review declarations and the original
independent curriculum/benchmark gates remain mandatory. No data, human
attestations or benchmark answers are checked into this branch.
