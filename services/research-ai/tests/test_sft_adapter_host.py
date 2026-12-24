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

class InferenceLifecycleTests(unittest.TestCase):
    def test_authenticated_status_busy_then_recovers(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        entered, release = threading.Event(), threading.Event()
        calls = []
        def generate(*args):
            calls.append(args)
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test synchronization failed")
            return '{"output":{"reply":"complete"}}', 1, 1, "stop"
        host = TestClient(create_app(generate, token=TOKEN, identity={}))
        self.assertEqual(host.get("/v1/status").status_code, 401)
        self.assertFalse(host.get("/v1/status", headers=AUTH).json()["busy"])
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(host.post, "/v1/chat/completions", json=PAYLOAD, headers=AUTH)
            try:
                self.assertTrue(entered.wait(3))
                self.assertTrue(host.get("/v1/status", headers=AUTH).json()["busy"])
                rejected = host.post("/v1/chat/completions", json=PAYLOAD, headers=AUTH)
                self.assertEqual(rejected.status_code, 429)
                self.assertEqual(rejected.headers["Retry-After"], "10")
                self.assertEqual(len(calls), 1)
            finally:
                release.set()
            self.assertEqual(future.result(timeout=5).status_code, 200)
        self.assertFalse(host.get("/v1/status", headers=AUTH).json()["busy"])
        self.assertEqual(host.post("/v1/chat/completions", json=PAYLOAD, headers=AUTH).status_code, 200)

    def test_duplicate_notebook_launch_never_allocates_twice(self):
        from unittest.mock import patch
        from training import model_lab
        with patch.object(model_lab, "_launch_attempted", False), patch.object(model_lab, "_launch_lab") as launch:
            model_lab.launch_lab()
            with self.assertRaisesRegex(RuntimeError, "already launched"):
                model_lab.launch_lab()
            self.assertEqual(launch.call_count, 1)

    def test_local_server_reserves_unique_loopback_socket(self):
        import httpx
        from training.model_lab import _reserve_loopback_socket, _start_local_server
        # Keep another loopback port occupied while launching the real Uvicorn
        # server. The reserved socket is handed over without closing/rebinding.
        occupied = _reserve_loopback_socket()
        listener = _reserve_loopback_socket()
        server = thread = None
        try:
            reserved_port = listener.getsockname()[1]
            self.assertNotEqual(occupied.getsockname()[1], reserved_port)
            self.assertEqual(listener.getsockname()[0], "127.0.0.1")
            app = create_app(lambda *args: ('{"output":{}}',1,1,"stop"),
                             token=TOKEN, identity={})
            server, thread, port = _start_local_server(app, listener)
            self.assertEqual(port, reserved_port)
            with httpx.Client(trust_env=False, timeout=5) as client:
                response = client.get(f"http://127.0.0.1:{port}/v1/status", headers=AUTH)
                self.assertEqual(response.status_code, 200)
                self.assertFalse(response.json()["busy"])
        finally:
            if server is not None:
                server.should_exit = True
            if thread is not None:
                thread.join(timeout=5)
                self.assertFalse(thread.is_alive())
            listener.close()
            occupied.close()
