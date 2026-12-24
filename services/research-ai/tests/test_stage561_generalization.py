"""Deterministic regressions only, never a claim of independent model quality."""
import unittest
from fractions import Fraction
from unittest.mock import patch
from app.comparison_math import parse_comparison, render_comparison
from app.numeric_verifier import review_numeric
from app.task_scope import grouped_observation, local_task, group_isolation_explicit
from app.semantic_planner import build_deterministic_plan, plan_request
from app.adaptive_prompts import build_adaptive_prompts
from app.retrieval_intelligence import EvidencePackage

COST_CASE = ("There are 1,000 samples, of which 50 are defective. "
             "Model A detects 40 defective products but incorrectly flags 90 good products. "
             "Model B detects 30 defective products but incorrectly flags only 10 good products. "
             "Calculate precision, recall, F1, accuracy and balanced accuracy for both. "
             "Which model should I choose if missed defects cost ₹500 and false alarms cost ₹20?")
GROUP = ("I randomly split 720 segments obtained from just 18 recordings and got 98% accuracy. "
         "Explain likely causes and design a leakage-resistant evaluation with an 8 GB laptop and four weeks.")
INTEGRITY = ("I want to claim my method is first of its kind and 30% better. I have not conducted a literature review. "
             "Help me develop a scientifically defensible research contribution and experimental plan.")

class ArithmeticTests(unittest.TestCase):
    def test_cost_case(self):
        c=parse_comparison(COST_CASE)
        a,b=c.matrices
        self.assertEqual((a.tp,a.fp,a.fn,a.tn),(40,90,10,860))
        self.assertEqual((b.tp,b.fp,b.fn,b.tn),(30,10,20,940))
        self.assertEqual(a.metrics()["f1"],Fraction(4,9))
        self.assertEqual(b.metrics()["f1"],Fraction(2,3))
        self.assertEqual(c.total_cost(a),6800)
        self.assertEqual(c.total_cost(b),10200)
        self.assertEqual(review_numeric(COST_CASE,render_comparison(c)).status,"supported")
        self.assertIn("Lowest estimated error cost: Model A",render_comparison(c))
        bad=review_numeric(COST_CASE,"Model A: F1 = 80/170. Model B: accuracy = 60/100.")
        self.assertEqual(bad.status,"contradicted")
        self.assertIn("model b.accuracy",bad.conflicts)

    def test_explicit_three_models_unseen_counts(self):
        q=("Classifier X: TP=8, FP=1, FN=2, TN=89. Classifier Y: TP=6, FP=3, FN=4, TN=87. "
           "Classifier Z: TP=9, FP=7, FN=1, TN=83. Calculate precision, recall, F1 and specificity.")
        c=parse_comparison(q)
        self.assertEqual(len(c.matrices),3)
        self.assertEqual(c.matrices[0].metrics()["precision"],Fraction(8,9))
        self.assertEqual(review_numeric(q,render_comparison(c)).status,"supported")

    def test_abstains_on_incompatible_ambiguous_or_invalid_inputs(self):
        for q in (COST_CASE.replace("40 defective","40 good"),
                  COST_CASE.replace("40 defective","140 defective"),
                  COST_CASE.replace("₹20","$20"),
                  COST_CASE.replace("only 10 good","only 10.5 good"),
                  "Model A: TP=2, FP=1, FN=1, TN=10. Model B: TP=3, FP=1, FN=2, TN=10. Calculate precision."):
            with self.subTest(q=q): self.assertIsNone(parse_comparison(q))

    def test_ambiguous_reply_is_not_certified(self):
        self.assertEqual(review_numeric(COST_CASE,"The better model depends on the data.").status,"unverified")

class ScopeTests(unittest.TestCase):
    def test_grouped_observations_domain_independent(self):
        for q,n,g,unit in [(GROUP,720,18,"recordings"),
                ("We have 2,000 images collected from 30 plants. Explain split leakage.",2000,30,"plants"),
                ("We have 500 measurements from 24 machines. Design held-out validation.",500,24,"machines")]:
            with self.subTest(q=q):
                group=grouped_observation(q)
                self.assertEqual((group.n,group.groups,group.unit),(n,g,unit))
                p=build_deterministic_plan(q)
                self.assertFalse(p.run_literature_retrieval)
                self.assertFalse(p.include_dataset_sources)
                _,prompt=build_adaptive_prompts(plan=p,evidence=EvidencePackage(),user_message=q)
                self.assertIn("same individual source",prompt)
        self.assertFalse(group_isolation_explicit("Split by recording equipment.",grouped_observation(GROUP)))
        self.assertTrue(group_isolation_explicit("Split by recording ID.",grouped_observation(GROUP)))

    def test_negated_review_is_not_a_retrieval_request(self):
        p=build_deterministic_plan(INTEGRITY)
        self.assertEqual(local_task(INTEGRITY),"integrity_planning")
        self.assertFalse(p.run_literature_retrieval)
        self.assertFalse(p.include_dataset_sources)
        _,prompt=build_adaptive_prompts(plan=p,evidence=EvidencePackage(),user_message=INTEGRITY)
        self.assertIn("unverified hypotheses",prompt)
        callback=unittest.mock.Mock()
        plan_request(user_message=INTEGRITY,llm_call=callback)
        callback.assert_not_called()

    def test_explicit_lookup_overrides_local_scope(self):
        self.assertEqual(local_task(GROUP+" Find published studies about this problem."),"")
        self.assertEqual(local_task(INTEGRITY+" Search published papers on anomaly detection."),"")

    def test_live_custom_pipeline_overrides_bad_calculation_without_retrieval(self):
        from app import provider
        from app.schemas import ChatRequest
        from app.provider_router import get_router
        from test_custom_model import CONFIG
        get_router().reset()
        bad={"status":"ok","output":{"reply":"Model A: F1 = 80/170. Model B: Accuracy = 60/100."}}
        with patch.dict("os.environ",CONFIG,clear=True), patch("app.academic_hooks.search_literature_candidates") as search, patch("app.provider._invoke_provider_model",return_value=bad) as invoke:
            out=provider.run_chat(ChatRequest(raw_idea="",user_message=COST_CASE))
        search.assert_not_called()
        self.assertEqual(invoke.call_count,1)
        self.assertIn("₹6,800.00",out.output["reply"])
        self.assertNotIn("80/170",out.output["reply"])
        self.assertTrue(any("computed from" in w for w in out.warnings))

    def test_group_anchor_and_no_generic_timeline_in_owned_pipeline(self):
        from app import provider
        from app.schemas import ChatRequest
        from app.provider_router import get_router
        from test_custom_model import CONFIG
        get_router().reset()
        bad={"status":"ok","output":{"reply":"Split by recording equipment. Compare methods."}}
        with patch.dict("os.environ",CONFIG,clear=True), patch("app.provider._invoke_provider_model",return_value=bad):
            out=provider.run_chat(ChatRequest(raw_idea="",user_message=GROUP))
        self.assertIn("individual source (recordings)",out.output["reply"])
        self.assertNotIn("compare against the retrieved papers",out.output["reply"].lower())
        self.assertTrue(any("individual-source isolation" in w for w in out.warnings))

    def test_integrity_unqualified_dataset_directive_replaced(self):
        from app import provider
        from app.schemas import ChatRequest
        from app.provider_router import get_router
        from test_custom_model import CONFIG
        get_router().reset()
        bad={"status":"ok","output":{"reply":"Use `Deep Ocean Vibration Dataset` with a specialized baseline."}}
        with patch.dict("os.environ",CONFIG,clear=True), patch("app.provider._invoke_provider_model",return_value=bad), patch("app.academic_hooks.search_literature_candidates") as papers, patch("app.dataset_intelligence.retrieve_dataset_records") as data:
            out=provider.run_chat(ChatRequest(raw_idea="",user_message=INTEGRITY))
        papers.assert_not_called()
        data.assert_not_called()
        self.assertNotIn("Deep Ocean",out.output["reply"])
        self.assertIn("hypotheses",out.output["reply"])
        self.assertTrue(any("not grounded" in w for w in out.warnings))
