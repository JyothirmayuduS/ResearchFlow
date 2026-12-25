"""Offline integrity fixtures, not real sources or human approvals."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from training import acquire_research as a
from training.reviewed_curriculum import Source

CSV = b"Year,Index\n" + b"".join(f"{2000+i},{i}.25\n".encode() for i in range(12))
FAMILY = "official-fixture"
RAW = b"fixture original bytes retained only in test"
VERSION = "fixture-v1"
LOCATOR = "https://example.org/data"
SCOPE = "Fixture index units, no population inference."


def fixture(projection=CSV):
    stats, hashes = a.compute_csv(projection, ["Index"])
    artifact, projected = a.sha(RAW), a.sha(projection)
    content = json.dumps({"statistics": stats, "units_and_scope": SCOPE,
                          "source_version": VERSION}, sort_keys=True)
    source = Source(id="official-" + a.sha((LOCATOR+VERSION+artifact).encode())[:24],
                    group=FAMILY, kind="external_fact", title="Fixture index",
                    attribution="Fixture publisher", locator=LOCATOR, accessed_on="2026-12-25",
                    rights="CC0", rights_basis="Fixture rights for tests only.",
                    content=content, content_sha256=a.sha(content.encode()))
    return a.proposal("train", FAMILY, "fixture-curator", "dataset",
                    ["artifact:"+artifact, "projection:"+projected], {
        "provider": "official numeric projection", "artifact_sha256": artifact,
        "raw_bytes": len(RAW), "projection_sha256": projected,
        "projection_file": FAMILY+".csv", "version": VERSION, "scope_note": SCOPE,
        "sources": [{"endpoint": LOCATOR, "sha256": artifact, "bytes": len(RAW),
                     "accessed_on": "2026-12-25"}],
        "statistics": stats, "row_hashes": hashes,
        "row_hash_scope": "numeric projection only; not original rows",
        "acquisition_mode": "official_projection_pending_review"}, source)


def pending(record):
    return {"records": [record], "review_queue": a.review_queue([record]), "conflicts": [],
            "candidate_training_eligible": False, "release_eligible": False}


def synthetic_approval(record):
    return {**a.review_queue([record])[0], "reviewer": "test-only-person",
            "reviewer_kind": "human", "verdict": "approved", "reviewed_on": "2026-12-25",
            "checklist": dict.fromkeys(a.CHECKS, True),
            "notes": "Artificial approval fixture, not real human review."}


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name)
        self.csv = self.directory/(FAMILY+".csv")
        self.csv.write_bytes(CSV)
        self.rec = fixture()

    def verify(self, record=None):
        reg = pending(record if record is not None else self.rec)
        return a.verify_pending_package(reg, reg["review_queue"], self.directory)

    def test_exact_package_never_approves_training(self):
        report = self.verify()
        self.assertEqual(report["projections"][0]["rows"], 12)
        self.assertEqual(report["projections"][0]["projection_sha256"], a.sha(CSV))
        self.assertFalse(report["candidate_training_eligible"])
        self.assertFalse(report["original_raw_bytes_reverified"])
        self.assertEqual(report["human_approved_reviews"], 0)

    def test_tampered_or_absent_projection(self):
        self.csv.write_bytes(CSV.replace(b"0.25", b"9.25"))
        with self.assertRaisesRegex(ValueError, "provenance mismatch"):
            self.verify()
        self.csv.unlink()
        with self.assertRaisesRegex(ValueError, "Missing or invalid"):
            self.verify()

    def test_recomputed_stats_and_row_hashes_are_checked(self):
        for field in ("statistics", "row_hashes"):
            r = deepcopy(self.rec)
            if field == "statistics":
                r["provenance"][field]["columns"]["Index"]["sum"] = "999"
            else:
                r["provenance"][field] = []
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "statistics"):
                self.verify(r)

    def test_source_content_scope_cannot_diverge(self):
        r = deepcopy(self.rec)
        content = json.loads(r["source"]["content"])
        content["units_and_scope"] = "Fabricated scope"
        r["source"]["content"] = json.dumps(content)
        r["source"]["content_sha256"] = a.sha(r["source"]["content"].encode())
        with self.assertRaisesRegex(ValueError, "source content mismatch"):
            self.verify(r)

    def test_raw_artifact_receipt_required(self):
        r = deepcopy(self.rec)
        r["provenance"]["sources"][0]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            self.verify(r)

    def test_undeclared_column_must_be_numeric(self):
        raw = CSV.replace(b"2000,", b"private_name,")
        self.csv.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "nonnumeric"):
            self.verify(fixture(raw))

    def test_path_traversal_extra_file_and_symlink_rejected(self):
        r = deepcopy(self.rec)
        r["provenance"]["projection_file"] = "../official-fixture.csv"
        with self.assertRaisesRegex(ValueError, "filename"):
            self.verify(r)
        other = self.directory/"extra.csv"
        other.write_bytes(CSV)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.verify()
        self.csv.unlink()
        self.csv.symlink_to(other)
        with self.assertRaisesRegex(ValueError, "invalid numeric projection"):
            self.verify()

    def test_stale_review_and_false_eligibility_rejected(self):
        reg = pending(self.rec)
        queue = deepcopy(reg["review_queue"])
        queue[0]["verdict"] = "approved"
        with self.assertRaisesRegex(ValueError, "review queue"):
            a.verify_pending_package(reg, queue, self.directory)
        reg["candidate_training_eligible"] = True
        with self.assertRaisesRegex(ValueError, "eligibility"):
            a.verify_pending_package(reg, reg["review_queue"], self.directory)

    def test_handoff_requires_verified_projection_and_independent_review(self):
        with self.assertRaisesRegex(ValueError, "directory required"):
            a.handoff([self.rec], [synthetic_approval(self.rec)])
        with self.assertRaisesRegex(ValueError, "Independent source review"):
            a.handoff([self.rec], a.review_queue([self.rec]), projection_dir=self.directory)
        # Unit fixture exercises the approval path, no real review is asserted.
        self.assertEqual(len(a.handoff([self.rec], [synthetic_approval(self.rec)],
                                       projection_dir=self.directory)["train"]), 1)
        r = deepcopy(self.rec)
        del r["provenance"]["acquisition_mode"]
        with self.assertRaisesRegex(ValueError, "Invalid official projection"):
            a.handoff([r], [synthetic_approval(r)], projection_dir=self.directory)
