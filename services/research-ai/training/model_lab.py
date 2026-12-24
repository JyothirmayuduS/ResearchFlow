"""Notebook-only private frontend for the real ResearchFlow Idea Analyst route.

GPU inference only; no training, public sharing, production database or deployment.
The browser widget calls the actual FastAPI route in this notebook process.
"""
from __future__ import annotations

import os
import secrets
import socket
import threading
import time


_launch_lock = threading.Lock()
_launch_attempted = False


def launch_lab():
    """Protect the GPU from duplicate model allocation in one notebook kernel."""
    global _launch_attempted
    with _launch_lock:
        if _launch_attempted:
            raise RuntimeError("Model lab already launched or attempted in this kernel. Use the existing widget, or restart the kernel to load again.")
        _launch_attempted = True
    return _launch_lab()


def _reserve_loopback_socket():
    """Reserve an OS-selected port, keeping ownership through server startup."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind(("127.0.0.1", 0))
        return listener
    except BaseException:
        listener.close()
        raise


def _start_local_server(app, listener):
    import uvicorn

    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=port, access_log=False, log_level="warning"
    ))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    try:
        thread.start()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if server.started:
                return server, thread, port
            if not thread.is_alive():
                raise RuntimeError("Local inference server failed to start")
            time.sleep(.1)
        raise RuntimeError("Local inference server did not become ready")
    except BaseException:
        server.should_exit = True
        if thread.is_alive():
            thread.join(timeout=5)
        listener.close()
        raise


def _launch_lab():
    import httpx
    import ipywidgets as widgets
    from IPython.display import display
    from fastapi.testclient import TestClient
    from training.serve_sft_adapter import ALIAS, create_app, load_adapter

    # Reserve the address before allocating model weights. Pass this exact
    # socket to Uvicorn, without a free-port probe/rebind race.
    listener = _reserve_loopback_socket()
    server = thread = None
    try:
        generate, identity = load_adapter()
        model_key=secrets.token_urlsafe(32)
        service_key=secrets.token_urlsafe(32)
        server, thread, port = _start_local_server(
            create_app(generate, token=model_key, identity=identity), listener
        )
        root=f"http://127.0.0.1:{port}/v1"
        with httpx.Client(timeout=5,trust_env=False) as c:
            check=c.get(root+"/identity",headers={"Authorization":"Bearer "+model_key})
            check.raise_for_status()
            if check.json().get("adapter_sha256")!=identity["adapter_sha256"]:
                raise RuntimeError("Local endpoint identity mismatch")

        env={"RESEARCHFLOW_MODEL_MODE":"custom","RESEARCHFLOW_MODEL_ID":ALIAS,
             "RESEARCHFLOW_MODEL_BASE_URL":root,"RESEARCHFLOW_MODEL_API_KEY":model_key,
             "RESEARCH_AI_SERVICE_TOKEN":service_key,"AI_MODE":"live",
             "RESEARCH_AI_ENV":"local",
             "RESEARCH_AI_PROVIDER_TIMEOUT_SEC":os.getenv("RESEARCH_AI_PROVIDER_TIMEOUT_SEC","180"),
             "RESEARCH_AI_REQUEST_DEADLINE_SEC":os.getenv("RESEARCH_AI_REQUEST_DEADLINE_SEC","360")}
        previous={k:os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            from app.main import app
            api=TestClient(app)
        except Exception:
            for k,v in previous.items():
                if v is None: os.environ.pop(k,None)
                else: os.environ[k]=v
            raise
    except BaseException:
        if server is not None:
            server.should_exit=True
        if thread is not None:
            thread.join(timeout=5)
        listener.close()
        raise

    question=widgets.Textarea(placeholder="Ask your own research question",layout=widgets.Layout(width="100%",height="130px"))
    ask=widgets.Button(description="Ask ResearchFlow",button_style="primary")
    clear=widgets.Button(description="New conversation")
    status=widgets.Label(value="Ready · SFT checkpoint · private notebook")
    result=widgets.Textarea(description="Response",layout=widgets.Layout(width="100%",height="330px"))
    history=[]
    busy=threading.Lock()

    def model_busy():
        with httpx.Client(timeout=5,trust_env=False) as client:
            check=client.get(root+"/status",headers={"Authorization":"Bearer "+model_key})
            check.raise_for_status()
            return bool(check.json()["busy"])

    def on_ask(_):
        q=question.value.strip()
        if not q or not busy.acquire(blocking=False):
            return
        ask.disabled=True
        clear.disabled=True
        status.value="Generating with the real ResearchFlow checkpoint…"
        try:
            if model_busy():
                status.value="GPU is still finishing a previous generation. Wait, then click Ask once."
                result.value="No new model request was sent."
                return
            response=api.post("/v1/idea/chat",headers={"Authorization":"Bearer "+service_key},
                    json={"raw_idea":"","user_message":q,"messages":history[-12:]})
            if response.status_code!=200:
                status.value=f"ResearchFlow request failed (HTTP {response.status_code}); no fallback"
                error=response.json()
                result.value=(str(error.get("detail","Request failed"))
                              +"\nFailure category: "+str(error.get("failure_category","unknown"))
                              +"\nRequest ID: "+str(error.get("request_id","unknown")))
                if model_busy():
                    status.value="Previous GPU generation is still running; wait before retrying."
                return
            payload=response.json()
            meta=payload.get("_meta",{})
            if meta.get("provider")!="researchflow" or meta.get("model")!=ALIAS:
                raise RuntimeError("Unexpected model in response metadata")
            answer=payload["output"]["reply"]
            warnings=payload.get("warnings",[])
            result.value=answer+("\n\nWarnings: "+"; ".join(warnings) if warnings else "")
            history.extend([{"role":"user","content":q},{"role":"assistant","content":answer}])
            status.value="Completed · "+ALIAS+" · "+str(meta.get("answer_source","source not reported"))+" · "+str(response.elapsed.total_seconds().__round__(1))+"s"
            question.value=""
        except Exception:
            status.value="Request failed; no other model was used"
            result.value="Check local endpoint, GPU and ResearchFlow logs."
        finally:
            ask.disabled=False
            clear.disabled=False
            busy.release()

    def on_clear(_):
        history.clear()
        result.value=""
        status.value="New conversation · "+ALIAS

    ask.on_click(on_ask)
    clear.on_click(on_clear)
    display(widgets.VBox([status, question, widgets.HBox([ask,clear]),result]))
    print("Private loopback inference port:",port)
    print("Loaded adapter revision:",identity["adapter_revision"])
    print("Adapter SHA-256:",identity["adapter_sha256"])
    print("This is the real backend pipeline in a private notebook, not the deployed website.")

    def close():
        ask.disabled=True
        clear.disabled=True
        api.close()
        server.should_exit=True
        thread.join(timeout=5)
        if not thread.is_alive():
            listener.close()
        for k,v in previous.items():
            if v is None: os.environ.pop(k,None)
            else: os.environ[k]=v
    return close
