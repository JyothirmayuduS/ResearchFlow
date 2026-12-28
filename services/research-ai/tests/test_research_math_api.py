"""Dedicated research calculator service, no LLM dispatch or retrieval."""
import json
import os
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

from app.main import app

HEADERS={"Authorization":"Bearer test-token"}
CONTRACT={"operation":"both_changes","baseline":"12","after":"0","unit":"%"}

class ResearchMathApiTests(unittest.TestCase):
    def setUp(self):
        # A production math endpoint should work even with no model configured.
        self.env=patch.dict(os.environ, {"RESEARCH_AI_SERVICE_TOKEN":"test-token",
                                        "RESEARCH_AI_ENV":"production","AI_MODE":"fixture"}, clear=True)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client=TestClient(app)
        self.addCleanup(self.client.close)

    def post(self, contract):
        return self.client.post("/v1/research-math",json=contract,headers=HEADERS)

    def test_authenticated_dedicated_path_no_model_or_evidence(self):
        with patch("app.provider._call_routed_json") as gen, patch("app.provider._retrieve_evidence_for_plan") as retrieval:
            res=self.post(CONTRACT)
            self.assertEqual(res.status_code,200,res.text)
            body=res.json()
            self.assertEqual(body["source"],"deterministic_research_math_v1")
            self.assertIs(body["model_used"],False)
            self.assertEqual(body["status"],"computed")
            self.assertIn("-12.00 percentage points",body["reply"])
            self.assertIn("-100.00%",body["reply"])
            gen.assert_not_called()
            retrieval.assert_not_called()
        # Preserve the unrelated model endpoint's production fixture gate.
        res=self.client.post("/v1/idea/chat",json={"raw_idea":"","user_message":"hello"},headers=HEADERS)
        self.assertEqual(res.status_code,503)

    def test_math_authentication_required_and_invalid_token_rejected(self):
        for headers in [{},{"Authorization":"Bearer wrong"}]:
            res=self.client.post("/v1/research-math",json=CONTRACT,headers=headers)
            self.assertEqual(res.status_code,401)
        with patch.dict(os.environ,{"RESEARCH_AI_SERVICE_TOKEN":""}):
            self.assertEqual(self.post(CONTRACT).status_code,503)

    def test_zero_and_missing_weights_return_explicit_guard(self):
        r=self.post({"operation":"relative_change","baseline":"0","after":"4","unit":"%"})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["status"],"undefined")
        r=self.post({"operation":"pooled_mean","groups":[{"n":"10","mean":"12","unit":"kg"},{"n":None,"mean":"18","unit":"kg"}]})
        self.assertEqual(r.status_code,200)
        self.assertEqual(r.json()["status"],"insufficient")
        self.assertIn("missing n",r.json()["reply"])

    def test_input_matches_calculator_exactly(self):
        r=self.post({"operation":"pooled_mean","groups":[{"n":"10","mean":"12","unit":"kg"},{"n":"30","mean":"18","unit":"kg"}]})
        self.assertIn("**16.50 kg**",r.json()["reply"])
        r=self.post({"operation":"ci_halfwidth","method":"normal","confidence_pct":"95","sd":"6","n":"36","unit":"mg/L"})
        self.assertIn("**1.96 mg/L**",r.json()["reply"])

    def test_duplicate_or_nonfinite_json_never_runs_model(self):
        for raw in ['{"operation":"relative_change","baseline":2,"baseline":3,"after":4,"unit":"%"}',
                    '{"operation":"relative_change","baseline":NaN,"after":4,"unit":"%"}',
                    '{"operation":"relative_change","baseline":"1+3","after":4,"unit":"%"}',
                    '[1,2,3]']:
            res=self.client.post("/v1/research-math",content=raw,headers={**HEADERS,"Content-Type":"application/json"})
            self.assertEqual(res.status_code,200,res.text)
            self.assertEqual(res.json()["status"],"invalid")
            self.assertIs(res.json()["model_used"],False)

    def test_stream_bound_content_type_and_utf8(self):
        h={**HEADERS,"Content-Type":"application/json"}
        self.assertEqual(self.client.post("/v1/research-math",content="9"*4097,headers=h).status_code,413)
        self.assertEqual(self.client.post("/v1/research-math",content=b"\xff",headers=h).status_code,400)
        self.assertEqual(self.client.post("/v1/research-math",content=json.dumps(CONTRACT),headers=HEADERS).status_code,415)

if __name__ == "__main__":
    unittest.main()
