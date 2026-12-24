"""Read-only configuration and synthetic staging chat probe. Never changes deployment."""
from __future__ import annotations
import argparse
import json
import os
import re
from urllib.parse import urlsplit
import httpx

def endpoint(value):
    u=urlsplit(value)
    if (not u.hostname or u.username or u.password or u.query or u.fragment or u.path not in ("","/")
            or (u.scheme!="https" and not (u.scheme=="http" and u.hostname in ("localhost","127.0.0.1","::1")))):
        raise ValueError("Use a staging origin over HTTPS or local loopback")
    if u.hostname in ("researchflow-1-kgyn.onrender.com","researchflow-nine.vercel.app","huggingface.co"):
        raise ValueError("Production and Hub origins are not staging inference endpoints")
    return value.rstrip("/")

def probe(client, *, model_url, service_url, model_key, service_key, expected):
    model_url, service_url=endpoint(model_url),endpoint(service_url)
    if model_url==service_url or min(len(model_key),len(service_key))<24 or model_key==service_key:
        raise ValueError("Separate staging endpoints and credentials required")
    alias=expected["model"]
    if not alias.startswith("researchflow-") or not all(re.fullmatch(r"[0-9a-f]{40}",expected.get(k,"")) for k in ("base_revision","adapter_revision")) or not re.fullmatch(r"[0-9a-f]{64}",expected.get("adapter_sha256","")):
        raise ValueError("Expected alias and pinned artifact identity required")
    def auth(key): return {"Authorization":"Bearer "+key}
    def get(url,key=None):
        response=client.get(url,headers=auth(key) if key else {},follow_redirects=False)
        response.raise_for_status()
        return response.json()
    def require(ok,msg):
        if not ok: raise ValueError(msg)
    require(client.get(model_url+"/v1/identity",follow_redirects=False).status_code==401,"Model identity must require authentication")
    identity=get(model_url+"/v1/identity",model_key)
    require(all(identity.get(k)==v for k,v in expected.items()),"Model artifact identity mismatch")
    require({r["id"] for r in get(model_url+"/v1/models",model_key)["data"]}=={alias},"Unexpected served model")
    status=get(model_url+"/v1/status",model_key)
    require(status.get("model")==alias and status.get("busy") is False,"Model busy or unexpected status")
    health=get(service_url+"/health")
    require(health.get("model_mode")=="custom" and health.get("custom_model_id")==alias and health.get("ai_mode")=="live" and health.get("service_auth")=="configured","Staging backend is not custom-only live mode")
    payload={"raw_idea":"","messages":[],"user_message":"My training accuracy is 98% and my held-out test accuracy is 65%. What does this suggest? Do not assume a dataset."}
    url=service_url+"/v1/idea/chat"
    require(client.post(url,json=payload,follow_redirects=False).status_code in (401,403),"Backend must reject unauthenticated requests")
    response=client.post(url,json=payload,headers=auth(service_key),follow_redirects=False)
    response.raise_for_status()
    body=response.json()
    meta=body.get("_meta",{})
    require(body.get("status")=="ok" and isinstance(body.get("output",{}).get("reply"),str) and bool(body["output"]["reply"].strip()),"Synthetic chat did not complete")
    require(meta.get("provider")=="researchflow" and meta.get("model")==alias,"Backend response did not use expected custom route")
    return {"staging_contract_passed":True,"identity":identity,"synthetic_reply":body["output"]["reply"],
            "warnings":body.get("warnings",[]),"production_validated":False,"release_gate_passed":False,
            "limitations":"Self-reported model identity and one synthetic turn; human quality, frontend, load and weight provisioning audits remain required."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--confirm-staging",action="store_true")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    if not a.confirm_staging: p.error("Explicit staging-only confirmation required")
    env=os.environ
    expected={k:env["RF_STAGING_"+k.upper()] for k in ("model","base_revision","adapter_revision","adapter_sha256")}
    with httpx.Client(timeout=240,follow_redirects=False) as client:
        result=probe(client,model_url=env["RF_STAGING_MODEL_URL"],service_url=env["RF_STAGING_SERVICE_URL"],
                     model_key=env["RF_STAGING_MODEL_KEY"],service_key=env["RF_STAGING_SERVICE_KEY"],expected=expected)
    with open(a.output,"x",encoding="utf-8") as f: json.dump(result,f,indent=2)
    print("Staging contract passed; production release remains blocked.")

if __name__=="__main__": main()
