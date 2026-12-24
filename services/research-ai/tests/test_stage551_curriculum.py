"""Regression tests for the provenance-bound candidate compiler.

Human-role declarations below are test fixtures, not real independent reviews.
Only the unit test relaxes the minimum-count policy to exercise the happy path.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training import reviewed_curriculum as rc
from training.audit_prior_training import compare_prior, prior_rows
from training.train_hf_lora import require_reviewed_dataset

PILOT = Path(__file__).resolve().parents[1]/"training/curriculum_data/stage551c_pilot.json"


def pilot():
    return rc.Bundle.model_validate(rc.read_json(PILOT))


def human_test_fixture():
    payload = pilot().model_dump()
    for c in payload["cases"]:
        c["authorship"] = "human"
        c["author"] = "fixture-author-"+c["split"]
    b = rc.Bundle.model_validate(payload)
    sources = {s.id:s for s in b.sources}
    payload["reviews"] = [
        {"case_id":c.id,"case_sha256":rc.case_digest(c,sources),"reviewer":"fixture-reviewer",
         "reviewer_kind":"human","reviewed_on":"2026-12-24","verdict":"approved",
         "checklist":dict.fromkeys(rc.CHECKS,True),"notes":"UNIT TEST fixture only, not an actual review."}
        for c in b.cases]
    return rc.Bundle.model_validate(payload)


class CurriculumTests(unittest.TestCase):
    def test_pilot_compiles_but_is_not_release_or_training_eligible(self):
        b=pilot()
        manifest,files=rc.compile_bundle(b)
        self.assertEqual((manifest["sft_count"],manifest["dpo_count"],manifest["heldout_count"]),(14,14,7))
        self.assertEqual(manifest["duplicate_audit"]["count"],0)
        self.assertEqual(manifest["approved_review_declarations"],0)
        self.assertFalse(manifest["candidate_training_eligible"])
        self.assertFalse(manifest["release_eligible"])
        self.assertEqual(sum(s.kind=="external_fact" for s in b.sources),5)
        self.assertEqual(manifest["fictional_scenario_source_count"],13)
        self.assertEqual({c.language for c in b.cases},{"en","es","te"})
        self.assertEqual(manifest["files_sha256"],{k:rc.sha(v) for k,v in files.items()})
        self.assertEqual(rc.compile_bundle(b),(manifest,files))

    def test_split_and_role_boundaries(self):
        b=pilot()
        _,files=rc.compile_bundle(b)
        split = lambda n: [json.loads(line) for line in files[n].splitlines()]
        sft,dpo,ev=map(split,rc.EXPORTS)
        self.assertEqual({r["id"] for r in sft},{r["id"] for r in dpo})
        self.assertFalse({r["id"] for r in sft}&{r["id"] for r in ev})
        self.assertTrue(all(r["messages"][-1]["role"]=="assistant" for r in sft))
        self.assertTrue(all(r["messages"][-1]["role"]=="user" for r in ev))
        self.assertNotIn(b"fixture-reviewer",files[rc.EXPORTS[0]])
        self.assertIn(b"external fact excerpt/paraphrase",files[rc.EXPORTS[0]])
        self.assertIn(b"fictional scenario, not published evidence",files[rc.EXPORTS[0]])

    def test_provenance_digest_and_claim_binding(self):
        d=pilot().model_dump()
        d["sources"][0]["content"]+=" changed"
        with self.assertRaises(ValueError):
            rc.Bundle.model_validate(d)
        d=pilot().model_dump()
        c=next(c for c in d["cases"] if c["claims"])
        c["claims"][0]["excerpt"]="This excerpt was never present in the source."
        with self.assertRaisesRegex(ValueError,"exact span"):
            rc.audit_bundle(rc.Bundle.model_validate(d))
        d=pilot().model_dump()
        c=next(c for c in d["cases"] if c["claims"])
        c["claims"][0]["claim"]="A sentence not in the chosen response."
        with self.assertRaisesRegex(ValueError,"exact span"):
            rc.audit_bundle(rc.Bundle.model_validate(d))

    def test_supplied_paper_lifecycle_is_not_live_retrieval(self):
        b=pilot()
        _,files=rc.compile_bundle(b)
        train=[json.loads(line) for line in files["sft_train.jsonl"].splitlines()]
        crop=next(r for r in train if r["id"]=="crop-transfer")
        self.assertIn("SUPPLIED LITERATURE SNAPSHOTS",crop["messages"][1]["content"])
        self.assertIn("10.1371/journal.pone.0299350",crop["messages"][2]["content"])
        self.assertNotIn("VERIFIED RELEVANT LITERATURE",crop["messages"][1]["content"])
        d=b.model_dump()
        source=next(s for s in d["sources"] if s["id"]=="plos-khan-2024")
        source["paper"]["metrics"][0]["value"]="99"
        with self.assertRaises(ValueError):
            rc.Bundle.model_validate(d)
        d=b.model_dump()
        source=next(s for s in d["sources"] if s["id"]=="plos-khan-2024")
        source["paper"]["doi"]="10.9999/fake"
        with self.assertRaises(ValueError):
            rc.Bundle.model_validate(d)

    def test_dynamic_compound_method_attribution_not_alias_list(self):
        from app.retrieval_intelligence import EvaluatedPaper, EvidencePackage
        from app.scientific_verifier import run_scientific_reasoning_checks
        for method, fragment in (("multi-view cnn","CNN"), ("graph transformer","transformer")):
            evidence=EvidencePackage(papers=[EvaluatedPaper(extracted_results=[{"value":"91","method":method}])])
            _,good=run_scientific_reasoning_checks(f"The {method} reports accuracy of 91%.",evidence)
            _,bad=run_scientific_reasoning_checks(f"The {fragment} reports accuracy of 91%.",evidence)
            self.assertTrue(good["method_metric_attribution_integrity"])
            self.assertFalse(bad["method_metric_attribution_integrity"])

    def test_external_source_requires_rights_and_https(self):
        d=pilot().model_dump()
        d["sources"][0]["rights"]="original"
        with self.assertRaises(ValueError):
            rc.Bundle.model_validate(d)
        d=pilot().model_dump()
        d["sources"][0]["locator"]="http://example.com/paper"
        with self.assertRaises(ValueError):
            rc.Bundle.model_validate(d)

    def test_cross_split_source_alias_lineage_and_topic(self):
        b=pilot()
        train=next(c for c in b.cases if c.split=="train" and c.source_ids)
        other=next(c for c in b.cases if c.split=="eval" and c.source_ids)
        other.topic=train.topic
        other.lineage=train.lineage
        s={s.id:s for s in b.sources}[train.source_ids[0]]
        alias=s.model_copy(update={"id":"copied-source","locator":s.locator+"?utm_source=copy"})
        # Audit directly: the alias's source rights need not be revalidated for this unit.
        sources={s.id:s for s in b.sources}; sources[alias.id]=alias
        other.source_ids=[alias.id]
        other.claims=[]
        report=rc.duplicate_audit(b.cases,sources)
        kinds={i["kind"] for i in report["issues"]}
        self.assertTrue({"topic_cross_split","lineage_cross_split","source_group_cross_split",
                         "source_locator_cross_split","source_content_cross_split"} <= kinds)

    def test_duplicate_across_answer_and_question_or_history(self):
        b=pilot()
        train=next(c for c in b.cases if c.split=="train")
        ev=next(c for c in b.cases if c.split=="eval")
        ev.history=[rc.Message(role="assistant",content=train.chosen)]
        report=rc.duplicate_audit(b.cases,{s.id:s for s in b.sources})
        self.assertTrue(any(i["kind"]=="exact_duplicate" and i["cross_split"] and "history_0" in i["fields"] for i in report["issues"]))

    def test_number_substitution_near_duplicate(self):
        b=pilot()
        a=next(c for c in b.cases if c.split=="train")
        z=next(c for c in b.cases if c.split=="eval")
        a.question="For an experimental ceramic library with 142 specimens, describe the sampling protocol and report all uncertainty sources."
        z.question=a.question.replace("142","231")
        report=rc.duplicate_audit(b.cases,{s.id:s for s in b.sources})
        self.assertTrue(any(i["kind"]=="near_duplicate" and i["cross_split"] for i in report["issues"]))

    def test_cross_script_normalizer_preserves_combining_marks(self):
        self.assertNotEqual(rc.words("కా"),rc.words("కి"))
        self.assertEqual(rc.norm("  Ａ  TEST "), "a test")

    def test_review_bound_to_actual_case_and_source(self):
        b=human_test_fixture()
        audit,_=rc.audit_bundle(b)
        self.assertEqual(audit["approved_review_declarations"],21)
        target=b.cases[0]
        target.chosen+=" Another assertion."
        audit,_=rc.audit_bundle(b)
        self.assertIn(target.id,audit["blocked_case_ids"])
        b=human_test_fixture()
        target=b.cases[0]
        src=next(s for s in b.sources if s.id==target.source_ids[0])
        src.rights_basis+=" Edited rights declaration."
        audit,_=rc.audit_bundle(b)
        self.assertIn(target.id,audit["blocked_case_ids"])

    def test_self_review_ai_review_and_incomplete_checklist_block(self):
        for mode in ("self","ai","incomplete","rejected"):
            b=human_test_fixture()
            c=b.cases[0]
            review=next(r for r in b.reviews if r.case_id==c.id)
            if mode=="self": review.reviewer=c.author.upper()
            if mode=="ai": review.reviewer_kind="assistant"
            if mode=="incomplete": review.checklist.pop(rc.CHECKS[0])
            if mode=="rejected": review.verdict="changes_requested"
            audit,_=rc.audit_bundle(b)
            self.assertIn(c.id,audit["blocked_case_ids"],mode)

    def test_candidate_recompiles_and_refuses_tampering(self):
        # Only these isolated test fixtures relax provisional minimums.
        with (patch.object(rc,"MIN_ROWS",{"train":14,"eval":7}), patch.object(rc,"MIN_LINEAGES",7),
              patch.object(rc,"MAX_LINEAGE_SHARE",.2), patch.object(rc,"MIN_EXTERNAL_GROUPS",1),
              patch.object(rc,"MIN_PAPER_GROUPS",1), patch.object(rc,"MIN_LITERATURE_EXTERNAL_SHARE",0.0)):
            b=human_test_fixture()
            with tempfile.TemporaryDirectory() as temp:
                out=Path(temp)/"bundle"
                manifest=rc.write_bundle(b,out)
                self.assertTrue(manifest["candidate_training_eligible"])
                self.assertFalse(manifest["release_eligible"])
                self.assertEqual(require_reviewed_dataset(str(out/"sft_train.jsonl")),manifest)
                self.assertEqual(require_reviewed_dataset(str(out/"dpo_train.jsonl")),manifest)
                with self.assertRaises(ValueError):
                    require_reviewed_dataset(str(out/"heldout_eval.jsonl"))
                with self.assertRaises(ValueError):
                    require_reviewed_dataset(str(out/"sft_train.jsonl"),expected_file="dpo_train.jsonl")
                # Even a coordinated file+manifest hash edit fails reproduction.
                file=out/"dpo_train.jsonl"
                file.write_bytes(file.read_bytes()+b"\n")
                manifest["files_sha256"][file.name]=rc.sha(file.read_bytes())
                (out/"dataset_manifest.json").write_bytes(rc.canonical(manifest))
                with self.assertRaises(ValueError):
                    require_reviewed_dataset(str(out/"sft_train.jsonl"))

    def test_separate_review_queues_no_approval_and_no_replacement(self):
        b=pilot()
        train=rc.review_queue(b,"train")
        ev=rc.review_queue(b,"eval")
        self.assertEqual(len(train["items"]),14)
        self.assertEqual(len(ev["items"]),7)
        self.assertTrue(all(item["case"]["split"]=="train" for item in train["items"]))
        self.assertTrue(all(not any(i["review_template"]["checklist"].values()) for i in train["items"]))
        self.assertTrue(all(not i["review_template"]["reviewer"] for i in ev["items"]))
        h=human_test_fixture()
        record=h.reviews[0].model_dump()
        with self.assertRaises(ValueError):
            rc.attach_reviews(h,[record])

    def test_no_overwrite_or_forged_pilot_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/"pilot"
            manifest=rc.write_bundle(pilot(),out)
            self.assertFalse(rc.verify_candidate(str(out/"sft_train.jsonl"),require_eligible=False)["candidate_training_eligible"])
            with self.assertRaises(ValueError):
                rc.verify_candidate(str(out/"heldout_eval.jsonl"),require_eligible=False)
            with self.assertRaises(ValueError):
                rc.write_bundle(pilot(),out)
            manifest["candidate_training_eligible"]=True
            manifest["independent_human_review_completed"]=True
            (out/"dataset_manifest.json").write_bytes(rc.canonical(manifest))
            with self.assertRaises(ValueError):
                require_reviewed_dataset(str(out/"sft_train.jsonl"))

    def test_previous_training_audit_not_confused_by_shared_prompt(self):
        b=pilot()
        ev=next(c for c in b.cases if c.split=="eval")
        result=compare_prior(b,[("old-row",[ev.chosen]),("unrelated",["A completely different example."])])
        self.assertEqual(result["eval_cases_with_matches"],1)
        self.assertFalse(result["semantic_independence_proven"])
        self.assertIn(ev.id,result["matches"])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"old.jsonl"
            path.write_text(json.dumps({"id":"old","messages":[{"role":"system","content":"shared instructions"},
                        {"role":"user","content":"CONTEXT:\nseed\n\nUSER MESSAGE:\n"+ev.question+"\n\nEXTERNAL LITERATURE [status=not_required]"},
                        {"role":"assistant","content":json.dumps({"output":{"reply":ev.chosen}})}]})+"\n")
            fields=list(prior_rows(path))[0][1]
            self.assertIn(ev.question,fields)
            self.assertNotIn("shared instructions",fields)
            self.assertIn(ev.chosen,fields)


if __name__=="__main__":
    unittest.main()
