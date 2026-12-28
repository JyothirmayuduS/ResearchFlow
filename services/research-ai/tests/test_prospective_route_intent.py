"""Independent synthetic grammatical cases; no reserved evaluation paper/task."""
import unittest
from app.publication_request_scope import bounded_workflow_request, external_search_forbidden, publication_evidence_requested
from app.semantic_planner import build_deterministic_plan
from app.evidence_workflow import eligible_workflow

class ProspectiveIntentTests(unittest.TestCase):
    def test_source_and_future_action_across_disciplines(self):
        for q in [
            'Identify a published acoustic survey framework for bat calls; then give a replication pilot using recordings.',
            'State the documented archival research method for municipal maps and propose a coding exercise.',
            'Summarize the published comparative design methodology for ceramic tiles and outline a validation comparison.',
            'From the scientific literature identify a technique for table tennis scoring; suggest a small reproducibility check.',
            'Describe a published hydrogeological investigation and design a secondary analysis using public well readings.',
            'What did published researchers observe about library visits? Then propose a descriptive pilot with public summaries.',
            'Explain a peer-reviewed textile characterization approach and propose a comparison with held-out samples.',
            'Identify the previous academic research design for museum learning and recommend a replication experiment.'
        ]:
            with self.subTest(q=q):
                self.assertTrue(publication_evidence_requested(q))
                self.assertTrue(bounded_workflow_request(q))
                self.assertTrue(build_deterministic_plan(q).run_literature_retrieval)
    def test_no_false_compaction(self):
        for q in [
            'Give a published study about seagrass growth.',
            'Outline the reported design of a published study.',
            'Using published research, describe a method but do not propose an experiment.',
            'What did the authors design and evaluate in a published study?',
            'Using existing papers, give an overview of the study design.',
            'Describe a published study and compare three papers using their methods tables.',
            'Explain the existing code design and propose a benchmark.',
            'Describe a published method for measuring pollen, but do not cite literature or propose a follow-up.',
            'Propose a small observational experiment for me without using prior work.',
            'Give a published analysis of the existing method.',
            'Summarize the published methodology and no follow-up experiment.',
        ]:
            with self.subTest(q=q): self.assertFalse(bounded_workflow_request(q))
    def test_no_search_guard_preserved(self):
        q='Identify the peer-reviewed evidence and suggest a comparison, use only the supplied excerpt.'
        self.assertTrue(external_search_forbidden(q))
        self.assertFalse(build_deterministic_plan(q).run_literature_retrieval)

    def test_resource_mention_is_not_code_deliverable(self):
        for resource in ("I have a paper notebook.", "I only have free Colab and Python.", "I can use scikit-learn on CPU."):
            q="Describe a published observation about leaf colour and propose a small validation pilot. "+resource
            with self.subTest(q=q):
                p=build_deterministic_plan(q)
                self.assertFalse(p.understanding.output_preferences.wants_code)
                self.assertTrue(eligible_workflow(p,q))
    def test_explicit_code_deliverable_still_routes(self):
        for action in ("Write a runnable Python script.", "Give a Jupyter notebook.", "Provide code to implement it."):
            q="Describe a published observation about leaf colour and propose a small validation pilot. "+action
            with self.subTest(q=q):
                p=build_deterministic_plan(q)
                self.assertTrue(p.understanding.output_preferences.wants_code)
                self.assertFalse(eligible_workflow(p,q))
