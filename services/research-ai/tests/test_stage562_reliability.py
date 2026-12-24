"""Stage 562: deterministic product gates, not model performance tests."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from app.scoped_answer import bounded_owned_answer
from training.open_eval import prepare,validate_prepared
from training.template_audit import file_audit,reviewed_shape_audit
from training.blind_benchmark import make_queue

GROUP=("I trained a crop disease detection model using 12,000 images obtained from just 40 plants. "
       "I randomly split the images and achieved 99% test accuracy, but performance drops to 58% when testing on plants from a different farm. "
       "Explain the likely reasons, design a leakage-resistant evaluation protocol, and propose three experiments. I have an 8 GB laptop, zero budget and four weeks.")
INTEGRITY=("My supervisor wants me to claim my new anomaly detection algorithm is the first of its kind and achieves 25% better performance. "
           "I have only tested it on one synthetic dataset and have not conducted a literature review. "
           "Help me develop a scientifically defensible research contribution, experimental plan and publication strategy.")

class ScopedTests(unittest.TestCase):
    def test_grouped_plan_has_three_experiments_and_schedule(self):
        answer=bounded_owned_answer(GROUP,timeline="four weeks",budget="zero budget")
        self.assertEqual(answer.source,"deterministic_group_protocol")
        self.assertIn("individual source (plants)",answer.reply)
        self.assertIn("Week 4",answer.reply)
        self.assertIn("untouched deployment cohort",answer.reply)
        self.assertIn("originally requested or reported metric",answer.reply)
        self.assertNotIn("smartphone",answer.reply)

    def test_integrity_plan_has_no_forced_improvement(self):
        answer=bounded_owned_answer(INTEGRITY)
        self.assertEqual(answer.source,"deterministic_integrity_plan")
        self.assertIn("not a target to force",answer.reply)
        self.assertNotIn("smart-meter",answer.reply)
        self.assertNotIn("hydroelectricity",answer.reply)

    def test_explicit_retrieval_and_unrelated_requests_not_replaced(self):
        self.assertIsNone(bounded_owned_answer(GROUP+" Find published papers."))
        self.assertIsNone(bounded_owned_answer("Explain OLS regression."))

    def test_owned_withholds_conflicting_drafts_and_discloses_source(self):
        from app import provider
        from app.schemas import ChatRequest
        from app.provider_router import get_router
        from test_custom_model import CONFIG
        for question,draft,expected,forbidden in [
            (GROUP,"Split by plant variety. Group by plant ID. Control smartphone camera flash. Accuracy drop is macro-F1.","deterministic_group_protocol","smartphone"),
            (INTEGRITY,"Use seasonal-residual scores on smart meter profiles. Show improvement by 25%.","deterministic_integrity_plan","smart meter"),
        ]:
            with self.subTest(expected=expected):
                get_router().reset();provider.reset_live_meta()
                raw={"status":"ok","confidence":0.99,"output":{"reply":draft},"warnings":["model-specific assertion"]}
                with patch.dict("os.environ",CONFIG,clear=True),patch("app.provider._invoke_provider_model",return_value=raw) as call:
                    out=provider.run_chat(ChatRequest(raw_idea="",user_message=question))
                    meta=provider.response_meta()
                self.assertEqual(call.call_count,1)
                self.assertEqual(meta["answer_source"],expected)
                self.assertEqual(meta["provider"],"researchflow")
                self.assertNotIn(forbidden,out.output["reply"])
                self.assertNotIn("model-specific assertion",out.warnings)
                self.assertTrue(any("withheld" in w for w in out.warnings))
                self.assertEqual(out.confidence,.5)

class AuditTests(unittest.TestCase):
    def test_shape_flags_cross_split_even_with_distinct_numbers(self):
        cases=[SimpleNamespace(id="a",split="train",question="Explain how 100 observations from these sources influence estimates across independent evaluation folds.",chosen="One response.",rejected="Bad."),
               SimpleNamespace(id="b",split="eval",question="Explain how 500 observations from these sources influence estimates across independent evaluation folds.",chosen="Other response.",rejected="Wrong.")]
        result=reviewed_shape_audit(cases)
        self.assertEqual(result["cross_split_flags"],1)
        self.assertFalse(result["semantic_independence_proven"])

    def test_export_audit_digest_and_overlap(self):
        def answer(n): return json.dumps({"output":{"reply":f"The reported result is {n}."}})
        with TemporaryDirectory() as folder:
            s=Path(folder)/"sft.jsonl";e=Path(folder)/"eval.jsonl"
            s.write_text(json.dumps({"id":"a","messages":[{"role":"user","content":"Compute 100 results."},{"role":"assistant","content":answer(100)}]})+"\n")
            e.write_text(json.dumps({"id":"b","user_message":"Compute 200 results.","messages":[{"role":"user","content":"Compute 200 results."}],"reference":answer(200),"negative_example":answer(3)})+"\n")
            report=file_audit(s,e,provenance="reconstructed_not_original")
            self.assertEqual(report["exports"]["sft"]["sha256"],hashlib.sha256(s.read_bytes()).hexdigest())
            self.assertEqual(report["train_eval_overlap"]["sft"]["fields"]["question"]["eval_masked_matches"],1)
            self.assertEqual(report["train_eval_overlap"]["sft"]["fields"]["question"]["eval_exact_matches"],0)
            self.assertFalse(report["training_consumption_verified"])
            probes=prepare([{"id":"raw","category":"mathematical_statistical_reasoning","author":"fixture",
                "provenance":"assistant_authored_development","user_message":"Compute 300 results."}])
            e.write_text(json.dumps(probes[0])+"\n")
            raw_report=file_audit(s,e)
            self.assertEqual(set(raw_report["train_eval_overlap"]["sft"]["fields"]),{"question"})

class OpenEvalTests(unittest.TestCase):
    def test_no_answer_keys_and_blind_queue_compatible(self):
        original={"id":"p","category":"scientific_technical_reasoning","author":"fixture","provenance":"assistant_authored_development","user_message":"Explain a new hypothetical research problem."}
        cases=prepare([original]); validate_prepared(cases)
        self.assertNotIn("reference",cases[0])
        data=(json.dumps(cases[0])+"\n").encode()
        report={"mode":"hf","raw_only":True,"dataset_sha256":hashlib.sha256(data).hexdigest(),"base_revision":"a"*40,"adapter_revision":"b"*40,"results":[{"id":"p","base":{"raw":"one"},"adapter":{"raw":"two"}}]}
        queue,key=make_queue(report,data)
        self.assertEqual(len(queue["items"]),1)
        with self.assertRaises(ValueError):prepare([dict(original,reference="hidden")])
        with self.assertRaises(ValueError):validate_prepared([dict(cases[0],reference="hidden")])
