"""Offline adapter-serving HTTP contract: no GPU, no model download, no training."""
import unittest
from fastapi.testclient import TestClient
from training.serve_sft_adapter import ALIAS, create_app

TOKEN="test-token-"+"x"*32
AUTH={"Authorization":"Bearer "+TOKEN}
PAYLOAD={"model":ALIAS,"messages":[{"role":"user","content":"Research question"}],
         "response_format":{"type":"json_object"}}


class HostTests(unittest.TestCase):
    def setUp(self):
        self.calls=[]
        def generate(*args):
            self.calls.append(args)
            return '{"output":{"reply":"Test fixture"}}',12,8,"stop"
        self.client=TestClient(create_app(generate,token=TOKEN,identity={"adapter_revision":"fixture"}))

    def test_auth_and_model_alias(self):
        self.assertEqual(self.client.get("/v1/models").status_code,401)
        self.assertEqual(self.client.post("/v1/chat/completions",json=PAYLOAD).status_code,401)
        self.assertEqual(self.client.post("/v1/chat/completions",headers=AUTH,
                         json={**PAYLOAD,"model":"base"}).status_code,404)
        self.assertFalse(self.calls)
        self.assertEqual(self.client.get("/v1/models",headers=AUTH).json()["data"][0]["id"],ALIAS)

    def test_generation_shape_and_identity(self):
        response=self.client.post("/v1/chat/completions",json=PAYLOAD,headers=AUTH)
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()["model"],ALIAS)
        self.assertEqual(response.json()["usage"]["total_tokens"],20)
        self.assertEqual(len(self.calls),1)
        self.assertFalse(self.client.get("/v1/identity",headers=AUTH).json()["production_validated"])

    def test_invalid_json_is_failure(self):
        client=TestClient(create_app(lambda *args:("not JSON",1,1,"stop"),
                                    token=TOKEN,identity={}))
        self.assertEqual(client.post("/v1/chat/completions",json=PAYLOAD,headers=AUTH).status_code,502)

    def test_request_bounds(self):
        for overrides in [{"max_tokens":2048},{"stream":True},{"messages":[]}]:
            self.assertEqual(self.client.post("/v1/chat/completions",headers=AUTH,
                             json={**PAYLOAD,**overrides}).status_code,422)
        self.assertFalse(self.calls)

    def test_strong_token_required(self):
        with self.assertRaises(ValueError):
            create_app(lambda *args:None,token="weak",identity={})


if __name__=="__main__":
    unittest.main()

class WebsiteContractTests(unittest.TestCase):
    def test_real_idea_chat_route_to_adapter_http_contract(self):
        import os
        from unittest.mock import patch
        from app.main import app
        from app.provider_router import get_router
        get_router().reset()
        calls=[]
        def generate(messages,*args):
            calls.append(messages)
            return '{"status":"ok","evidence_refs":[],"warnings":[],"confidence":0.7,"output":{"reply":"Hello! What research problem would you like to investigate?"}}',12,8,"stop"
        host=TestClient(create_app(generate,token=TOKEN,identity={"adapter_revision":"fixture"}))
        front=TestClient(app)
        config={"RESEARCHFLOW_MODEL_MODE":"custom","RESEARCHFLOW_MODEL_ID":ALIAS,
                "RESEARCHFLOW_MODEL_BASE_URL":"http://127.0.0.1:8001/v1",
                "RESEARCHFLOW_MODEL_API_KEY":TOKEN,"RESEARCH_AI_SERVICE_TOKEN":"test-service-token",
                "AI_MODE":"fixture","AI_PROVIDER":"groq","GROQ_API_KEY":"legacy-secret",
                "UNIVERSAL_INTELLIGENCE_MODE":"off"}
        with patch.dict(os.environ,config,clear=True), patch("app.llm._open_client",return_value=host), patch("app.llm._close_client"):
            r=front.post("/v1/idea/chat",headers={"Authorization":"Bearer test-service-token"},
                         json={"raw_idea":"","messages":[],"user_message":"Hello"})
            self.assertEqual(r.status_code,200,r.text)
            self.assertEqual(r.json()["_meta"]["provider"],"researchflow")
            self.assertEqual(r.json()["_meta"]["model"],ALIAS)
            self.assertIn("Hello",r.json()["output"]["reply"])
            self.assertTrue(calls)
