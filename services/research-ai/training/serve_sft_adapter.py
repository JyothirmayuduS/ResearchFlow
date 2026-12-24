"""Experimental inference-only OpenAI-compatible host for ResearchFlow SFT v0.1.

Run on an allocated GPU, not on the production CPU web service. No training,
checkpoint upload, public tunnel or automatic deployment. Default loopback.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

BASE = "Qwen/Qwen2.5-7B-Instruct"
ADAPTER = "Jyothirmayudu/researchflow-qwen25-7b-sft-v0-1"
ALIAS = "researchflow-qwen25-7b-sft-v0-1"
MAX_CONTEXT = 8192
MAX_NEW = 1024


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=48000)


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[Message] = Field(min_length=1, max_length=24)
    temperature: float = Field(default=0.0, ge=0, le=1)
    max_tokens: int = Field(default=768, ge=1, le=MAX_NEW)
    response_format: dict[str, str] | None = None
    stream: Literal[False] = False


def create_app(generate, *, token: str, identity: dict):
    """Inject a generator for offline protocol tests; real server loads PEFT."""
    if len(token) < 24:
        raise ValueError("Set a strong separate RESEARCHFLOW_MODEL_API_KEY")
    app = FastAPI(title="ResearchFlow experimental SFT inference", docs_url=None,
                  redoc_url=None, openapi_url=None)
    lock = threading.Lock()

    def authorize(authorization):
        value = authorization or ""
        if not hmac.compare_digest(value, "Bearer " + token):
            raise HTTPException(401, "Unauthorized")

    @app.get("/v1/models")
    def models(authorization: str | None = Header(default=None)):
        authorize(authorization)
        return {"object":"list","data":[{"id":ALIAS,"object":"model","owned_by":"ResearchFlow"}]}

    @app.get("/v1/identity")
    def model_identity(authorization: str | None = Header(default=None)):
        authorize(authorization)
        return {"model":ALIAS,**identity,"production_validated":False}

    @app.get("/v1/status")
    def model_status(authorization: str | None = Header(default=None)):
        authorize(authorization)
        return {"model": ALIAS, "busy": lock.locked()}

    @app.post("/v1/chat/completions")
    def completion(req: Completion, authorization: str | None = Header(default=None)):
        authorize(authorization)
        if req.model != ALIAS:
            raise HTTPException(404,"Requested model is not the loaded ResearchFlow adapter")
        if req.response_format is not None and req.response_format != {"type":"json_object"}:
            raise HTTPException(400,"Unsupported response format")
        if not lock.acquire(blocking=False):
            raise HTTPException(429,"GPU busy; previous generation is still running",headers={"Retry-After":"10"})
        try:
            answer, input_count, output_count, finish = generate(
                [m.model_dump() for m in req.messages],req.max_tokens,req.temperature)
            if req.response_format is not None:
                try:
                    parsed=json.loads(answer)
                except (TypeError, ValueError):
                    raise HTTPException(502,"Adapter did not generate valid JSON") from None
                if not isinstance(parsed,dict):
                    raise HTTPException(502,"Adapter did not generate a JSON object")
            return {"id":"chatcmpl-"+secrets.token_hex(12),"object":"chat.completion",
                    "created":int(time.time()),"model":ALIAS,
                    "choices":[{"index":0,"message":{"role":"assistant","content":answer},
                                "finish_reason":finish}],
                    "usage":{"prompt_tokens":input_count,"completion_tokens":output_count,
                             "total_tokens":input_count+output_count}}
        except HTTPException:
            raise
        except Exception:
            # Never surface prompts, stack traces or HF credentials.
            raise HTTPException(503,"Adapter generation failed") from None
        finally:
            lock.release()
    return app


def file_sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_adapter():
    """Resolve immutable revisions for this run; original training base revision unknown."""
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    if not torch.cuda.is_available():
        raise RuntimeError("Allocate a CUDA GPU for inference")
    token=os.getenv("HF_TOKEN") or None
    api=HfApi(token=token)
    adapter_rev=os.getenv("RESEARCHFLOW_ADAPTER_REVISION","main")
    base_rev=os.getenv("RESEARCHFLOW_BASE_REVISION","main")
    adapter_info=api.model_info(ADAPTER,revision=adapter_rev,files_metadata=True)
    base_info=api.model_info(BASE,revision=base_rev)
    for rev in (adapter_info.sha,base_info.sha):
        if not rev or not re.fullmatch(r"[a-f0-9]{40}",rev):
            raise RuntimeError("Could not resolve immutable model revision")
    path=Path(snapshot_download(ADAPTER,revision=adapter_info.sha,token=token,
              allow_patterns=["adapter_config.json","adapter_model.safetensors","tokenizer.json",
                              "tokenizer_config.json","chat_template.jinja","special_tokens_map.json",
                              "added_tokens.json","vocab.json","merges.txt"]))
    config=json.loads((path/"adapter_config.json").read_text())
    if config.get("base_model_name_or_path")!=BASE or config.get("peft_type")!="LORA":
        raise RuntimeError("Adapter type or base model mismatch")
    weight_sha=file_sha(path/"adapter_model.safetensors")
    siblings=[f for f in adapter_info.siblings if f.rfilename=="adapter_model.safetensors"]
    lfs=getattr(siblings[0],"lfs",None) if len(siblings)==1 else None
    published=getattr(lfs,"sha256",None) if lfs else None
    expected=os.getenv("RESEARCHFLOW_ADAPTER_SHA256") or published
    if not expected or not hmac.compare_digest(weight_sha,expected):
        raise RuntimeError("Adapter SHA-256 missing or mismatched; verify the uploaded weights")
    tokenizer=AutoTokenizer.from_pretrained(str(path),trust_remote_code=False,local_files_only=True)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    base=AutoModelForCausalLM.from_pretrained(BASE,revision=base_info.sha,token=token,
                quantization_config=quant,device_map={"":0},trust_remote_code=False)
    model=PeftModel.from_pretrained(base,str(path),is_trainable=False)
    model.eval()
    if not model.peft_config:
        raise RuntimeError("Adapter was not loaded")

    def generate(messages,max_new,temperature):
        # Never silently truncate a scientific question or its retrieved evidence.
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        encoded=tokenizer(prompt,return_tensors="pt",add_special_tokens=False)
        n=encoded["input_ids"].shape[-1]
        if n+max_new>MAX_CONTEXT:
            raise HTTPException(413,"Prompt exceeds experimental model context budget")
        encoded={k:v.to("cuda:0") for k,v in encoded.items()}
        kwargs={"max_new_tokens":max_new,"do_sample":temperature>0,
                "pad_token_id":tokenizer.pad_token_id or tokenizer.eos_token_id}
        if temperature>0:
            kwargs["temperature"]=temperature
        with torch.inference_mode():
            output=model.generate(**encoded,**kwargs)
        tokens=output[0,n:]
        text=tokenizer.decode(tokens,skip_special_tokens=True).strip()
        return text,n,len(tokens),"length" if len(tokens)>=max_new else "stop"

    identity={"adapter_repo":ADAPTER,"adapter_revision":adapter_info.sha,
              "adapter_sha256":weight_sha,"base_model":BASE,"base_revision":base_info.sha,
              "training_base_revision_verified":False,"checkpoint_stage":"SFT-only",
              "quantization":"4-bit NF4"}
    return generate,identity


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8001)
    args=parser.parse_args()
    token=os.getenv("RESEARCHFLOW_MODEL_API_KEY","")
    if len(token)<24:
        raise SystemExit("Set RESEARCHFLOW_MODEL_API_KEY securely before loading weights")
    generate,identity=load_adapter()
    print(json.dumps(identity),flush=True)
    import uvicorn
    uvicorn.run(create_app(generate,token=token,identity=identity),
                host="127.0.0.1",port=args.port,access_log=False)

if __name__=="__main__":
    main()
