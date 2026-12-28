"""Synthetic contract cases created independently of reserved evaluations."""
import hashlib
import json
import os
import unittest
from unittest.mock import patch

from app.evidence_workflow import (candidate_spans, eligible_workflow, proposal_fields,
    selected_workflow_span, workflow_payload, workflow_plan_prompts, workflow_selection_prompts, render_workflow)
from app.provider import run_chat, LiveProviderError
from app.publication_request_scope import bounded_workflow_request, external_search_forbidden
from app.published_response import publication_attribution_issues
from app.retrieval_intelligence import EvidencePackage, EvaluatedPaper
from app.schemas import ChatRequest
from app.semantic_planner import build_deterministic_plan, plan_request
from app.source_span_grounding import selected_span, SourceSpan

CFG={"AI_MODE":"live","UNIVERSAL_INTELLIGENCE_MODE":"on","UNIVERSAL_LLM_PLANNER":"off",
     "GROQ_API_KEY":"gsk_test","GEMINI_API_KEY":"","OPENROUTER_API_KEY":"","HF_TOKEN":""}
def envelope(reply):
    return {"status":"ok","evidence_refs":["10.1234/never-accepted"],"warnings":[],
            "confidence":.9,"output":{"reply":reply}}

PROPOSAL = ("BASELINE: Compare a constant median prediction\n"
            "CANDIDATE: Test a regression using observed canopy density\n"
            "METRIC: Mean absolute error on held-out measurements\n"
            "VALIDATION: Hold out separate orchard plots\n"
            "FEASIBILITY: Use available measurements on a laptop if permissions permit")

class RouteTests(unittest.TestCase):
    def test_publication_dependency_across_phrasing(self):
        cases=[
            "Drawing on the scholarly literature on orchard shade, identify a method and design a low-cost pilot.",
            "Describe an observation from work already published on coral settlement. How could we test a follow-up hypothesis?",
            "What outcome have researchers reported for hay storage? Outline a replication with appropriate validation.",
            "Informed by existing studies of bilingual sign recognition, state a technique then develop a validation experiment.",
            "Grounded in published work on archive access patterns, describe the method and suggest an extension study."
        ]
        for text in cases:
            with self.subTest(text=text):
                plan=build_deterministic_plan(text)
                self.assertTrue(bounded_workflow_request(text))
                self.assertTrue(plan.run_literature_retrieval)
                self.assertTrue(eligible_workflow(plan,text))
                self.assertTrue(plan.retrieval_queries)
    def test_negative_intent_and_multi_evidence_not_compacted(self):
        cases=[
            "Do not use existing papers for this project. Design an experiment.",
            "Using prior studies on sand dunes, describe a result but do not design an experiment.",
            "Using published work on lichen cover, compare three findings and design an experiment.",
            "Find prior research about apple growth. Give a full literature review and propose a study."
        ]
        for text in cases:
            with self.subTest(text=text):
                self.assertFalse(bounded_workflow_request(text))
                self.assertFalse(eligible_workflow(build_deterministic_plan(text),text))
    def test_no_search_current_turn_respected_even_with_hybrid(self):
        text="Using published research on orchard shade, identify one finding and design an experiment. Do not search the web."
        self.assertTrue(external_search_forbidden(text))
        def wrong(*args):
            raise AssertionError("Hybrid cannot override an explicit no-search constraint")
        plan=plan_request(user_message=text,llm_call=wrong)
        self.assertFalse(plan.run_literature_retrieval)
        self.assertTrue(eligible_workflow(plan,text))
        dataset_plan=build_deterministic_plan("Find a dataset for orchard yields, but do not search the internet.")
        self.assertFalse(dataset_plan.run_literature_retrieval)
        self.assertFalse(dataset_plan.include_dataset_sources)
    def test_hybrid_cannot_drop_bounded_publication_path(self):
        q="Based on existing studies of orchard shade, describe a finding and design a pilot."
        with patch("app.semantic_planner._apply_plan_guardrails") as llm:
            p=plan_request(user_message=q,llm_call=lambda *_:{"run_literature_retrieval":False})
        llm.assert_not_called()
        self.assertTrue(p.run_literature_retrieval)
    def test_absence_statement_is_not_search_prohibition(self):
        q="No prior papers have been located. Drawing on published work on seed viability, describe one result and suggest a pilot."
        self.assertFalse(external_search_forbidden(q))
        self.assertTrue(bounded_workflow_request(q))
        self.assertTrue(build_deterministic_plan(q).run_literature_retrieval)

    def test_pure_proposal_is_not_literature_required(self):
        self.assertFalse(bounded_workflow_request("Propose a low-cost validation experiment for orchard shade."))
    def test_source_dependent_but_no_explicit_search_topic_not_invented(self):
        q="Using prior research, state a finding and design an experiment."
        p=build_deterministic_plan(q)
        self.assertTrue(bounded_workflow_request(q))
        self.assertTrue(eligible_workflow(p,q))
        self.assertFalse(p.run_literature_retrieval)

    def test_retrospective_description_not_prospective(self):
        q="What method did the published study design and evaluate for orchard shade?"
        self.assertFalse(bounded_workflow_request(q))

class ContractTests(unittest.TestCase):
    def setUp(self):
        self.q="Drawing on published work on orchard shade, identify a technique and design a pilot with baseline and validation."
        self.plan=build_deterministic_plan(self.q)
        abstract="Orchard shade was assessed with repeated canopy surveys. Calibration varied between survey days."
        self.paper=EvaluatedPaper(title="Synthetic orchard example",doi="10.1234/example",abstract=abstract,
            relevance_type="direct",evidence_status="abstract_level",publication_status="catalog_confirmed_published",
            license_status="explicit_permissive_catalog_license",retraction_status="no_catalog_flag",
            abstract_sha256=hashlib.sha256(abstract.encode()).hexdigest())
        self.evidence=EvidencePackage(published_only=True,retrieval_executed=True,papers=[self.paper],allowed_dois=[self.paper.doi])
        self.spans=candidate_spans(self.evidence,self.plan)
        self.assertTrue(self.spans)

    def test_legacy_reply_contract_round_trip(self):
        source=selected_workflow_span(envelope(self.spans[0].id),self.spans)
        self.assertEqual(source,self.spans[0])
        fields=proposal_fields(envelope(PROPOSAL))
        self.assertEqual(set(fields),{"baseline","candidate","metric","validation","feasibility"})
        answer,refs,complete=render_workflow(workflow_payload(source,envelope(PROPOSAL)),self.q,self.spans)
        self.assertTrue(complete)
        self.assertEqual(refs,[self.paper.doi])
        self.assertIn(source.text,answer)
        self.assertIn("not a published result",answer)
        self.assertNotIn("10.1234/never-accepted",answer)
    def test_markdown_exact_labels_accepted(self):
        reply="\n".join("- **"+l.split(": ",1)[0]+":** "+l.split(": ",1)[1] for l in PROPOSAL.splitlines())
        self.assertEqual(proposal_fields(envelope(reply)),proposal_fields(envelope(PROPOSAL)))
    def test_no_heuristic_field_extraction_from_prose(self):
        for bad in (
            "A paper showed 90% accuracy.\n"+PROPOSAL,
            PROPOSAL+"\nBASELINE: use an alternative",
            PROPOSAL.replace("METRIC:","STUDY RESULT:"),
            "\n".join(PROPOSAL.splitlines()[:-1]),
            PROPOSAL+"\n<source_span>W999</source_span>",
        ):
            self.assertFalse(proposal_fields(envelope(bad)),bad)
    def test_does_not_accept_raw_number_or_claim_as_span(self):
        for invalid in ("22","W999","W001 because the study found X","NONE","W001\nW002"):
            self.assertIsNone(selected_workflow_span(envelope(invalid),self.spans))
        self.assertIsNone(selected_span(envelope("22"),(SourceSpan("S001","There were 22 samples."),)))
    def test_proposal_cannot_override_selected_id(self):
        source=selected_workflow_span(envelope(self.spans[0].id),self.spans)
        generated=envelope(PROPOSAL)
        generated["output"]["source_span"]="W999"
        result=workflow_payload(source,generated)
        self.assertEqual(result["output"]["source_span"],source.id)
    def test_selection_and_proposal_prompt_scope(self):
        sys,usr,schema=workflow_selection_prompts(self.q,self.plan,self.spans)
        self.assertIn("exactly one available",schema)
        self.assertIn("Do not answer the follow-up",sys)
        self.assertIn(self.spans[0].id,usr)
        sys,usr,schema=workflow_plan_prompts(self.q,self.plan,self.spans[0])
        self.assertIn("five labeled lines",schema)
        self.assertNotIn("source_span",schema)
        self.assertEqual(json.loads(usr)["source_context"]["text"],self.spans[0].text)
    def test_selection_retained_when_proposal_malformed(self):
        with patch.dict(os.environ,CFG,clear=True),patch("app.provider._retrieve_evidence_for_plan",return_value=self.evidence),patch("app.provider._call_routed_json",side_effect=[(envelope(self.spans[0].id),"groq","test"),(envelope("A previous study achieved 99.9% accuracy."),"groq","test")]) as call:
            out=run_chat(ChatRequest(raw_idea="",user_message=self.q))
        self.assertEqual(call.call_count,2)
        self.assertFalse(out.output["workflow_contract_complete"])
        self.assertEqual(out.evidence_refs,[self.paper.doi])
        self.assertIn(self.spans[0].text,out.output["reply"])
        self.assertNotIn("99.9%",out.output["reply"])
    def test_selection_survives_proposal_service_failure(self):
        with patch.dict(os.environ,CFG,clear=True),patch("app.provider._retrieve_evidence_for_plan",return_value=self.evidence),patch("app.provider._call_routed_json",side_effect=[(envelope(self.spans[0].id),"groq","test"),LiveProviderError("[unavailable] unavailable")]):
            out=run_chat(ChatRequest(raw_idea="",user_message=self.q))
        self.assertEqual(out.status,"needs_input")
        self.assertEqual(out.evidence_refs,[self.paper.doi])
        self.assertFalse(out.output["workflow_contract_complete"])
        self.assertTrue(any("could not be completed" in w for w in out.warnings))
    def test_no_candidate_no_source_call_no_false_completion(self):
        ev=EvidencePackage(published_only=True,retrieval_executed=True)
        with patch.dict(os.environ,CFG,clear=True),patch("app.provider._retrieve_evidence_for_plan",return_value=ev),patch("app.provider._call_routed_json",return_value=(envelope(PROPOSAL),"groq","test")) as call:
            out=run_chat(ChatRequest(raw_idea="",user_message=self.q))
        call.assert_called_once()
        self.assertFalse(out.output["workflow_contract_complete"])
        self.assertFalse(out.evidence_refs)
        self.assertIn("No published result is established",out.output["reply"])
        self.assertIn("Proposed follow-up",out.output["reply"])
    def test_proposal_cannot_smuggle_publication_claim(self):
        raw=envelope(PROPOSAL.replace("Compare a constant median prediction","A previous study achieved perfect accuracy"))
        result=workflow_payload(self.spans[0],raw)
        answer,refs,complete=render_workflow(result,self.q,self.spans)
        self.assertFalse(complete)
        self.assertNotIn("perfect accuracy",answer)
        self.assertEqual(refs,[self.paper.doi])
    def test_source_declaration_and_prior_study_rejected_without_sources(self):
        evidence=EvidencePackage(published_only=True)
        for text in (
            "Drawing on the scientific literature, here is the finding:",
            "- **Documented method or finding:** The approach uses a nonlinear estimator.",
            "- **Selected prior study:** A purported title.",
            "## Prior study\nA new estimator improved robustness.",
        ):
            with self.subTest(text=text):
                self.assertIn("attributed_claim_without_source",publication_attribution_issues(text,evidence))
        self.assertFalse(publication_attribution_issues("Proposed baseline: compare a linear estimator and a median.",evidence))
        self.assertFalse(publication_attribution_issues("Published finding: none verified.",evidence))
        self.assertFalse(publication_attribution_issues("Based on evidence you supplied, use a paired difference.",evidence))

if __name__=="__main__":
    unittest.main()
