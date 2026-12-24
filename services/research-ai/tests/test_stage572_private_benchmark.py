"""CPU fixtures only: no real human approvals or model inference."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training import private_benchmark as pb
from training import reviewed_curriculum as rc
from training.blind_benchmark import DIMENSIONS, digest

PILOT = Path(__file__).resolve().parents[1]/"training/curriculum_data/stage551c_pilot.json"


def eval_fixture(approve=True):
    data = rc.read_json(PILOT)
    data["cases"] = [c for c in data["cases"] if c["split"] == "eval"]
    used = {sid for c in data["cases"] for sid in c["source_ids"]}
    data["sources"] = [s for s in data["sources"] if s["id"] in used]
    data["reviews"] = []
    if approve:
        for c in data["cases"]:
            c["authorship"] = "human"
            c["author"] = "fixture eval author"
        b = rc.Bundle.model_validate(data)
        for c in b.cases:
            data["reviews"].append({"case_id":c.id,"case_sha256":rc.case_digest(c,{s.id:s for s in b.sources}),
                "reviewer":"fixture case reviewer","reviewer_kind":"human","reviewed_on":"2026-12-24",
                "checklist":dict.fromkeys(rc.CHECKS,True),"verdict":"approved","notes":"Test fixture only, not human review."})
    return rc.Bundle.model_validate(data)


class PrivateBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.prior = Path(self.temp.name)/"prior.jsonl"
        self.prior.write_text(json.dumps({"id":"prior","messages":[{"role":"user","content":"Explain the history of ancient pottery."},
                  {"role":"assistant","content":"This question concerns pottery, not any of the later test cases."}]})+"\n")
        self.protocol = {"custodian":"fixture custodian","attestations":dict.fromkeys(pb.ATTESTATIONS,True),
            **{k:[] for k in pb.INVENTORY},"training_authors":["fixture trainer"],
            "training_lineages":["unrelated-lineage"],"training_topics":["ancient pottery"],
            "prior_exports":[{"kind":"sft","sha256":rc.sha(self.prior.read_bytes())}],
            "model":"Qwen/base","adapter":"owner/adapter","base_revision":"a"*40,
            "adapter_revision":"b"*40,"max_new_tokens":512}
        self.bundle = eval_fixture()

    def freeze(self):
        # Only relax breadth in unit fixtures; production policy unchanged.
        with patch.object(pb,"coverage_blockers",return_value=[]):
            return pb.freeze(self.bundle,self.protocol,[self.prior])

    def packet(self):
        raw,frozen = self.freeze()
        report = {"mode":"hf","raw_only":True,"dataset_sha256":rc.sha(raw),
            **frozen["expected_run"],"cases":len(self.bundle.cases),
            "results":[{"id":c.id,"base":{"raw":"Test base "+c.id},"adapter":{"raw":"Test adapter "+c.id}} for c in self.bundle.cases]}
        queue,key = pb.bound_packet(self.bundle,frozen,raw,report)
        return raw,frozen,report,queue,key

    def test_real_gate_blocks_small_and_unreviewed(self):
        with self.assertRaisesRegex(ValueError,"breadth"):
            pb.freeze(self.bundle,self.protocol,[self.prior])
        with self.assertRaisesRegex(ValueError,"human-authored"):
            pb.freeze(eval_fixture(False),self.protocol,[self.prior])

    def test_freeze_excludes_targets_and_author(self):
        raw,frozen = self.freeze()
        rows = [json.loads(l) for l in raw.splitlines()]
        self.assertEqual(len(rows),7)
        self.assertTrue(all("author" not in r and "reference" not in r and "negative_example" not in r for r in rows))
        self.assertNotIn(b"fixture eval author",raw)
        self.assertTrue(all(r["messages"][0]["content"] == pb.BENCHMARK_SYSTEM for r in rows))
        self.assertNotIn('\"status\":\"ok or needs_input\"',pb.BENCHMARK_SYSTEM)
        self.assertFalse(frozen["semantic_independence_proven"])
        self.assertFalse(frozen["release_gate_passed"])

    def test_hash_lineage_identity_and_prior_overlap_block(self):
        original = copy.deepcopy(self.protocol)
        self.protocol["training_authors"] = ["fixture eval author"]
        with self.assertRaisesRegex(ValueError,"identities"): self.freeze()
        self.protocol = copy.deepcopy(original)
        self.protocol["training_lineages"] = [self.bundle.cases[0].lineage]
        with self.assertRaisesRegex(ValueError,"lineage"): self.freeze()
        self.protocol = copy.deepcopy(original)
        self.prior.write_text(json.dumps({"messages":[{"role":"user","content":self.bundle.cases[0].question}]})+"\n")
        with self.assertRaisesRegex(ValueError,"hashes"): self.freeze()
        self.protocol["prior_exports"][0]["sha256"] = rc.sha(self.prior.read_bytes())
        with self.assertRaisesRegex(ValueError,"lexical overlap"): self.freeze()

    def test_raw_report_must_match_frozen_conditions(self):
        raw,frozen,report,_,_ = self.packet()
        for field,val in (("raw_only",False),("adapter_revision","c"*40),("max_new_tokens",1024)):
            with self.assertRaisesRegex(ValueError,"predeclared"):
                pb.bound_packet(self.bundle,frozen,raw,dict(report,**{field:val}))

    def test_two_reviewers_and_disagreement(self):
        raw,frozen,report,queue,key = self.packet()
        ratings = [{"id":i["id"],"answers":{label:{**dict.fromkeys(DIMENSIONS,2),
                    "major_error":False,"notes":"Fixture judgment."} for label in ("A","B")}} for i in queue["items"]]
        a = {"reviewer":"fixture scoring one","independent_human_attestation":True,
            "queue_sha256":digest(queue),"ratings":ratings}
        b = copy.deepcopy(a)
        b["reviewer"] = "fixture scoring two"
        b["ratings"][0]["answers"]["A"]["major_error"] = True
        b["ratings"][0]["answers"]["A"]["correctness"] = 0
        result = pb.review_summary(frozen,queue,key,[a,b],report)
        self.assertTrue(result["adjudication_required"])
        self.assertEqual(len(result["disputed_answers"]),1)
        self.assertEqual(len(result["by_category"]),7)
        self.assertFalse(result["release_gate_passed"])
        with self.assertRaisesRegex(ValueError,"distinct"):
            pb.review_summary(frozen,queue,key,[a,a],report)
        with self.assertRaisesRegex(ValueError,"distinct"):
            pb.review_summary(frozen,queue,key,[a,dict(b,reviewer="fixture trainer")],report)
        badkey=copy.deepcopy(key)
        cid=queue["items"][0]["id"]; m=badkey["mapping"][cid]; m["A"],m["B"]=m["B"],m["A"]
        with self.assertRaisesRegex(ValueError,"mapping"):
            pb.review_summary(frozen,queue,badkey,[a,b],report)


if __name__ == "__main__":
    unittest.main()
