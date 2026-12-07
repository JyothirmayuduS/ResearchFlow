from __future__ import annotations

import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .provider import PROMPT_VERSION, active_model, active_provider, run_brief, run_clarify, run_questions
from .schemas import BriefRequest, ClarifyRequest, QuestionsRequest

app = FastAPI(
    title="ResearchFlow research-ai",
    version="0.2.0",
    description="Stage 2 Idea Analyst module — structured clarify/brief/questions endpoints.",
)

_origins = [
    o.strip()
    for o in os.getenv(
        "RESEARCH_AI_CORS_ORIGINS",
        "http://localhost:3000,https://researchflow-nine.vercel.app",
    ).split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


def verify_token(authorization: Annotated[str | None, Header()] = None) -> None:
    expected = os.getenv("RESEARCH_AI_SERVICE_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "module": "idea_analyst",
        "provider": active_provider(),
        "model": active_model(),
        "prompt_version": PROMPT_VERSION,
    }


@app.post("/v1/idea/clarify")
def idea_clarify(
    req: ClarifyRequest,
    _: None = Depends(verify_token),
):
    payload = run_clarify(req).model_dump()
    payload["_meta"] = {
        "provider": active_provider(),
        "model": active_model(),
        "prompt_version": PROMPT_VERSION,
    }
    return payload


@app.post("/v1/idea/brief")
def idea_brief(
    req: BriefRequest,
    _: None = Depends(verify_token),
):
    payload = run_brief(req).model_dump()
    payload["_meta"] = {
        "provider": active_provider(),
        "model": active_model(),
        "prompt_version": PROMPT_VERSION,
    }
    return payload


@app.post("/v1/idea/questions")
def idea_questions(
    req: QuestionsRequest,
    _: None = Depends(verify_token),
):
    payload = run_questions(req).model_dump()
    payload["_meta"] = {
        "provider": active_provider(),
        "model": active_model(),
        "prompt_version": PROMPT_VERSION,
    }
    return payload
