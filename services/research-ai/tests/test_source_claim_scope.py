"""Fresh synthetic regression cases define bounded product guarantees, not model scores."""
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app.main import app
from app.claim_screen import causal_overclaim
from app.provider import run_chat
from app.schemas import ChatRequest
from app.semantic_planner import build_deterministic_plan
from app.retrieval_intelligence import EvidencePackage
from app.response_verifier import verify_and_repair
from app.source_claim_scope import (
    extract_source_question, is_causal_support_question, numeric_source_draft_issue,
    project_source_numeric_reply, source_check_fallback, assess_natural_study_design,
)

# Independent invented examples, not training examples or the frozen paper benchmark.
DOMAINS = (
 ('computer science', 'cache policy', 'response latency'),
 ('electronics', 'shield placement', 'detected noise'),
 ('engineering', 'insulation type', 'structural vibration'),
 ('physics and mathematics', 'sample thickness', 'optical transmission'),
 ('chemistry and materials', 'catalyst loading', 'conversion rate'),
 ('biology', 'light exposure', 'seedling growth'),
 ('medicine', 'sleep routine', 'blood pressure'),
 ('agriculture', 'mulching', 'crop yield'),
 ('environment', 'tree cover', 'local air temperature'),
 ('earth and ocean', 'sediment type', 'shore erosion'),
 ('economics and business', 'inventory policy', 'revenue'),
 ('education and social sciences', 'class size', 'test scores'),
 ('humanities', 'library access', 'reading frequency'),
 ('law and policy', 'notice format', 'appeal frequency'),
 ('arts and design', 'gallery layout', 'visitor dwell time'),
)
CFG = {"AI_MODE":"live","UNIVERSAL_INTELLIGENCE_MODE":"on","UNIVERSAL_LLM_PLANNER":"off",
       "GROQ_API_KEY":"gsk_test","GEMINI_API_KEY":"","OPENROUTER_API_KEY":"","HF_TOKEN":""}

def source_question(excerpt: str, question: str) -> str:
    return f"Excerpt: {excerpt}\nQuestion: {question}\nUse only the supplied excerpt."

def draft(text):
    return {"status":"ok", "output":{"reply":text},"warnings":["Untrusted model warning"],"evidence_refs":[],"confidence":0.99}

class FreshCausalContractTests(unittest.TestCase):
    def test_15_domain_specific_sufficiency_questions_no_model(self):
        with patch.dict(os.environ,CFG,clear=True), patch('app.provider._call_routed_json') as gen, patch('app.provider._retrieve_evidence_for_plan') as retrieval:
            for domain,exposure,outcome in DOMAINS:
                with self.subTest(domain=domain):
                    q=f"Does this cross-sectional association between {exposure} and {outcome} establish a causal effect?"
                    out=run_chat(ChatRequest(raw_idea='',user_message=q))
                    self.assertEqual(out.output['evidence_assessment'],'not_justified_from_stated_design')
                    self.assertIn('does not establish',out.output['reply'])
                    self.assertEqual(out.evidence_refs,[])
            gen.assert_not_called();retrieval.assert_not_called()

    def test_15_compound_and_causal_design_controls_not_hijacked(self):
        for domain,exposure,outcome in DOMAINS:
            with self.subTest(domain=domain):
                for q in (
                    f"Does this association between {exposure} and {outcome} establish causation, and how should I design an experiment?",
                    f"Does the observational study with instrumental variables establish a causal effect of {exposure} on {outcome}?",
                    f"Does this association establish no causal effect of {exposure} on {outcome}?",
                    f"Can an observational study establish a causal effect with justified identifying assumptions?",
                ):
                    self.assertFalse(is_causal_support_question(q),q)

    def test_authenticated_chat_endpoint_uses_guard_without_provider_call(self):
        config={**CFG,"RESEARCH_AI_SERVICE_TOKEN":"test-source-token","RESEARCH_AI_ENV":"production"}
        q='Does this cross-sectional association establish a causal effect?'
        with patch.dict(os.environ,config,clear=True), patch('app.provider._call_routed_json') as gen, TestClient(app) as client:
            response=client.post('/v1/idea/chat',json={'raw_idea':'','user_message':q},headers={'Authorization':'Bearer test-source-token'})
            self.assertEqual(response.status_code,200,response.text)
            self.assertEqual(response.json()['output']['evidence_assessment'],'not_justified_from_stated_design')
            self.assertEqual(client.post('/v1/idea/chat',json={'raw_idea':'','user_message':q}).status_code,401)
            gen.assert_not_called()

    def test_causal_excerpt_sufficiency_route(self):
        q=source_question('A regional survey found an association between window area and perceived comfort.',
                          'Does this reported association establish that window area causes comfort?')
        scope=extract_source_question(q)
        self.assertIsNotNone(scope);self.assertEqual(scope.kind,'causal_support')
        with patch.dict(os.environ,CFG,clear=True), patch('app.provider._call_routed_json') as gen:
            out=run_chat(ChatRequest(raw_idea='',user_message=q))
        self.assertIn('does not establish',out.output['reply']);gen.assert_not_called()

    def test_affirmative_and_contradictory_claims_blocked_even_without_retrieval(self):
        q='Does this correlation establish a causal effect?'
        for text in ('Yes. The variables are causally related.',
                     'The correlation establishes causation in the sampled population.',
                     'There is a correlation between materials and yield, therefore the material causes higher yield.'):
            with self.subTest(text=text):
                self.assertTrue(causal_overclaim(text,q))
                final,report=verify_and_repair(reply=text,user_message=q,plan=build_deterministic_plan(q),evidence=EvidencePackage())
                self.assertFalse(report.passed);self.assertTrue(report.sanitized)
                self.assertIn('withheld',final);self.assertNotIn(text,final)
        for safe in ('No. The correlation alone does not prove causation.',
                     'A correlation was observed; a causal effect remains a hypothesis.',
                     'There is a correlation, therefore it might be worth testing whether one variable causes the other.'):
            self.assertFalse(causal_overclaim(safe,q),safe)

    def test_natural_prepost_and_association_examples(self):
        # Different invented examples and wording from the frozen benchmarks.
        positives=(
            ('A one-group before-after design on library users recorded increased visits. Can I conclude that the layout caused the increase?', 'uncontrolled_pre_post'),
            ('We measured discharge time before and after the new scheduling process. There was no comparison group. Does this establish causation?', 'uncontrolled_pre_post'),
            ('Sensor drift decreased afterward; there was no concurrent control group. Could we infer that calibration caused the change? Suggest a validation improvement.', 'uncontrolled_pre_post'),
            ('A non-randomized one-group pre-post study recorded less machine downtime. Did this establish a causal effect?', 'uncontrolled_pre_post'),
            ('A cross-sectional housing survey linked window area to perceived comfort. May I conclude that the windows caused comfort? Explain the limitation and propose one test.', 'association_only'),
            ('An observational comparison reports an association between repair training and work quality. Does this prove causation? Give a practical validation step.', 'association_only'),
        )
        with patch.dict(os.environ,CFG,clear=True),patch('app.provider._call_routed_json') as gen,patch('app.provider._retrieve_evidence_for_plan') as retrieval:
            for q,kind in positives:
                with self.subTest(q=q):
                    out=run_chat(ChatRequest(raw_idea='',user_message=q))
                    self.assertEqual(out.output['study_design'],kind)
                    self.assertIn('does not by itself establish',out.output['reply'])
                    self.assertIn('feasible validation improvement',out.output['reply'])
            gen.assert_not_called();retrieval.assert_not_called()

    def test_natural_design_controls_preserve_primary_request(self):
        negatives=(
            'We randomized 40 participants into control and treatment groups. Does this establish causation?',
            'The observational study uses a valid instrumental variable. May we conclude a causal effect?',
            'No comparison group was used, but an interrupted time series provides repeated measures. Does this establish a causal effect?',
            'Our before-after study had no comparison group. Does this establish causation? Search for papers and write a literature review.',
            'We observed an association. Does this prove causation? Draft the complete methodology and calculate sample sizes.',
            'Write a detailed research paper. We report a correlation. Does this establish causation?',
            'A cross-sectional survey reported an association. Does this prove that no causal effect exists?',
            'An uncontrolled before-after study had an improvement. Can we conclude causation? What is the difference in outcomes?',
            'Can an observational study estimate causal effects under assumptions?',
            'The controlled before-after comparison showed an effect. Does this establish causation?',
        )
        for q in negatives:
            self.assertIsNone(assess_natural_study_design(q),q)

    def test_causal_identification_and_randomized_comparison_not_blocked(self):
        q='Compare observational studies and randomized trials.'
        self.assertFalse(causal_overclaim('A randomized trial can establish a causal effect under appropriate assumptions.',q))
        self.assertFalse(causal_overclaim('With valid instrumental variables, observational data can establish a causal effect under identifying assumptions.',q))
        self.assertTrue(causal_overclaim('The association alone proves causation; a randomized trial is planned.',q))

    def test_failed_repair_does_not_reintroduce_causal_claim(self):
        q='Does this observational correlation establish causation?'
        bad='The observational correlation proves causation.'
        final,report=verify_and_repair(reply=bad,user_message=q,plan=build_deterministic_plan(q),evidence=EvidencePackage(),repair_llm_call=lambda *_:bad)
        self.assertIn('withheld',final);self.assertFalse(report.passed)

class FreshSourceContractTests(unittest.TestCase):
    def test_15_domains_invented_number_rejected(self):
        for domain,exposure,outcome in DOMAINS:
            with self.subTest(domain=domain):
                q=source_question(f'The study compared {exposure} across 48 observations. It reports directional differences in {outcome}.',
                                  f'What exact numerical change in {outcome} did the study report?')
                scope=extract_source_question(q); self.assertIsNotNone(scope)
                self.assertEqual(scope.kind,'exact_numeric')
                bad=f'The exact numerical change in {outcome} was 91.7%.'
                self.assertEqual(numeric_source_draft_issue(bad,scope),'numeric_value_absent_from_supplied_excerpt')
                self.assertNotIn('91.7',project_source_numeric_reply(bad,scope))

    def test_15_domains_nearby_number_is_not_verified_metric(self):
        for domain,exposure,outcome in DOMAINS:
            with self.subTest(domain=domain):
                excerpt=f'The study compared {exposure} across 48 observations. It reports directional differences in {outcome}.'
                q=source_question(excerpt,f'What exact numerical change in {outcome} did the study report?')
                scope=extract_source_question(q)
                bad=f'The change was 48%.\nEvidence: The study compared {exposure} across 48 observations.'
                # Syntax alone cannot distinguish count vs percent. Projection must
                # not assert the model's claim even if its quote passes literally.
                self.assertIsNone(numeric_source_draft_issue(bad,scope))
                safe=project_source_numeric_reply(bad,scope)
                self.assertNotIn('48%',safe);self.assertIn('48 observations',safe);self.assertIn('not that it directly establishes',safe)

    def test_literal_quote_required_and_numbers_preserve_separators(self):
        scope=extract_source_question(source_question('The sample has 1,5 mg/L. There are 28 readings.','What exact numerical concentration did the experiment report?'))
        self.assertEqual(numeric_source_draft_issue('It was 15 mg/L.',scope),'numeric_value_absent_from_supplied_excerpt')
        self.assertEqual(numeric_source_draft_issue('It was 28. Evidence is clear.',scope),'exact_source_quote_not_bound')
        self.assertEqual(numeric_source_draft_issue('It was 28.\nEvidence: The sample has 1,5 mg/L.',scope),'numeric_value_not_bound_to_quote')

    def test_scope_limits_no_external_scope_expansion(self):
        no_scope = (
            'Excerpt: This work reports 27 trials.\nQuestion: What exact value did it report?',
            'Write an implementation plan.\n'+source_question('This work reports 27 trials.','What exact number of trials was reported?'),
            source_question('This work has 11 samples.\nExcerpt: Another study has 19 samples.','What exact number of samples was reported?'),
            source_question('This work reports 27 trials.','What exact value did it report, and how should I design an experiment?'),
            source_question('The sample includes 17 recordings.','What exact number of recordings were reported?')+' Search for related papers.',
        )
        for q in no_scope: self.assertIsNone(extract_source_question(q),q)

    def test_abstention_is_scoped_not_full_paper_absence(self):
        q=source_question('The work reports feasible material preparation.','What exact numerical loss was reported?')
        scope=extract_source_question(q)
        self.assertEqual(numeric_source_draft_issue('The paper does not report the loss.',scope),'paper_wide_absence_not_established')
        self.assertIsNone(numeric_source_draft_issue('The exact loss cannot be verified from the supplied excerpt.',scope))
        self.assertIn('does not establish that the full paper omitted',project_source_numeric_reply('The exact loss cannot be verified from the supplied excerpt.',scope))

    def test_integrated_chat_projects_quote_and_never_publishes_unverified_claim(self):
        ex='The sample includes 32 trials and the median temperature was 21 °C.'
        q=source_question(ex,'What exact numerical temperature was reported?')
        raw=draft('The accuracy is 32%.\nEvidence: The sample includes 32 trials and the median temperature was 21 °C.')
        with patch.dict(os.environ,CFG,clear=True),patch('app.provider._retrieve_evidence_for_plan') as retrieval,patch('app.provider._call_routed_json',return_value=(raw,'groq','test')) as gen:
            out=run_chat(ChatRequest(raw_idea='',user_message=q))
        retrieval.assert_not_called();self.assertTrue(gen.called)
        self.assertEqual(out.status,'needs_input');self.assertNotIn('accuracy is 32%',out.output['reply']);self.assertEqual(out.evidence_refs,[])
        self.assertIn('was not independently verified',out.warnings[0]);self.assertNotIn('Untrusted model warning',str(out.warnings))

if __name__=='__main__':unittest.main()
