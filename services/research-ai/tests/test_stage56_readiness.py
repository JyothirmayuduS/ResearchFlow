import hashlib
import json
import unittest
import httpx
from app.topic_scope import active_topic_history
from app.semantic_planner import plan_request,build_deterministic_plan
from app.dataset_intelligence import DatasetPackage, DatasetRecord, scrub_unconfirmed_dataset_links, render_catalog_records
from app.retrieval_intelligence import filter_and_package_evidence
from training.blind_benchmark import make_queue,score,digest,DIMENSIONS
from training.staging_preflight import probe,endpoint

class Stage56(unittest.TestCase):
    def test_epoch_persists_and_planner_does_not_see_old_topic(self):
        history=[{"role":"user","content":"Soil sensor"},
                 {"role":"user","content":"Switch topic to municipal translation audit"}]
        history += [{"role":"assistant","content":"Translation audit"}]*12
        scoped,seed,changed=active_topic_history(history,"What is the baseline?")
        self.assertNotIn("Soil",str(scoped))
        self.assertFalse(changed)
        captured=[]
        plan_request(user_message="What is the baseline?",raw_idea="Soil sensor",history=history,
                     project_title="Soil project",llm_call=lambda s,u,h: captured.append(u) or {})
        self.assertTrue(captured)
        self.assertNotIn("Soil",captured[0])

    def test_dataset_links_fail_closed(self):
        pkg=DatasetPackage(retrieval_executed=True,records=[DatasetRecord(name="Weather",source="zenodo",url="https://zenodo.org/records/123")])
        reply,count=scrub_unconfirmed_dataset_links("https://zenodo.org/records/123 https://zenodo.org/records/999",pkg)
        self.assertEqual(count,1)
        self.assertNotIn("/999",reply)
        self.assertIn("not downloaded or license-verified",render_catalog_records(pkg))

    def test_retracted_duplicate_rejected(self):
        plan=build_deterministic_plan("Compare published papers about glacier mass balance using SAR imagery")
        paper={"title":"Glacier mass balance using SAR imagery","doi":"10.1234/glacier","abstract":"Glacier mass balance using SAR imagery.","source":"openalex"}
        pkg=filter_and_package_evidence([paper,dict(paper,is_retracted=True)],plan)
        self.assertFalse(pkg.papers)
        self.assertIn("10.1234/glacier",pkg.rejected_dois)

    def test_blind_report_binding(self):
        data=json.dumps({"id":"a","messages":[{"role":"user","content":"question"}]}).encode()
        report={"mode":"hf","dataset_sha256":hashlib.sha256(data).hexdigest(),"base_revision":"a"*40,"adapter_revision":"b"*40,
                "results":[{"id":"a","base":{"raw":"base answer"},"adapter":{"raw":"adapter answer"}}]}
        queue,key=make_queue(report,data)
        self.assertNotIn("mapping",queue)
        rating={**dict.fromkeys(DIMENSIONS,2),"major_error":False,"notes":"Fixture check"}
        review={"queue_sha256":digest(queue),"reviewer":"fixture","independent_human_attestation":True,
                "ratings":[{"id":"a","answers":{"A":rating,"B":rating}}]}
        self.assertEqual(score(queue,key,review)["pairwise_wins"]["tie"],1)
        self.assertFalse(score(queue,key,review)["release_gate_passed"])
        with self.assertRaises(ValueError): make_queue(report,data+b" ")
        with self.assertRaises(ValueError): score(queue,key,dict(review,ratings=[]))

    def test_staging_contract_and_mismatch(self):
        identity={"model":"researchflow-test","base_revision":"a"*40,"adapter_revision":"b"*40,"adapter_sha256":"c"*64}
        def handle(request):
            path=request.url.path
            if path=="/health": return httpx.Response(200,json={"model_mode":"custom","custom_model_id":"researchflow-test","ai_mode":"live","service_auth":"configured"})
            if not request.headers.get("authorization"): return httpx.Response(401)
            if path=="/v1/identity": return httpx.Response(200,json=identity)
            if path=="/v1/models": return httpx.Response(200,json={"data":[{"id":"researchflow-test"}]})
            if path=="/v1/status": return httpx.Response(200,json={"model":"researchflow-test","busy":False})
            return httpx.Response(200,json={"status":"ok","output":{"reply":"Synthetic"},"_meta":{"provider":"researchflow","model":"researchflow-test"}})
        with httpx.Client(transport=httpx.MockTransport(handle)) as client:
            kwargs=dict(model_url="http://127.0.0.1:8001",service_url="http://127.0.0.1:8002",model_key="a"*24,service_key="b"*24)
            self.assertFalse(probe(client,expected=identity,**kwargs)["production_validated"])
            with self.assertRaises(ValueError): probe(client,expected=dict(identity,adapter_revision="d"*40),**kwargs)
        with self.assertRaises(ValueError): endpoint("https://researchflow-nine.vercel.app")

    def test_candidate_gate_requires_actual_corpus_or_fresh_declaration(self):
        from unittest.mock import patch
        from training.candidate_readiness import verify_readiness
        with patch("training.candidate_readiness.verify_candidate",return_value={"candidate_training_eligible":True}):
            with self.assertRaisesRegex(ValueError,"prior SFT"):
                verify_readiness("sft_train.jsonl")
            with self.assertRaisesRegex(ValueError,"Choose fresh"):
                verify_readiness("sft_train.jsonl",prior_sft="prior.jsonl",fresh_base=True)
