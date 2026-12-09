from __future__ import annotations

import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .provider import (
    PROMPT_VERSION,
    active_model,
    active_provider,
    ai_mode,
    live_cascade_order,
    orchestration_strategy,
    response_meta,
    run_brief,
    run_chat,
    run_chat_compare,
    run_clarify,
    run_questions,
)
from .schemas import BriefRequest, ChatRequest, ClarifyRequest, QuestionsRequest

app = FastAPI(
    title="ResearchFlow research-ai",
    version="0.5.0",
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


def _meta() -> dict[str, str]:
    return response_meta()


@app.get("/health")
def health() -> dict[str, str]:
    cascade = live_cascade_order()
    return {
        "status": "ok",
        "module": "idea_analyst",
        "ai_mode": ai_mode(),
        "provider": active_provider(),
        "model": active_model(),
        "cascade": ",".join(cascade) if cascade else "",
        "orchestration": orchestration_strategy()
        if ai_mode() == "live"
        else "fixture",
        "prompt_version": PROMPT_VERSION,
    }


@app.post("/v1/idea/clarify")
def idea_clarify(
    req: ClarifyRequest,
    _: None = Depends(verify_token),
):
    payload = run_clarify(req).model_dump()
    payload["_meta"] = _meta()
    return payload


@app.post("/v1/idea/chat")
def idea_chat(
    req: ChatRequest,
    _: None = Depends(verify_token),
):
    payload = run_chat(req).model_dump()
    payload["_meta"] = _meta()
    return payload


@app.post("/v1/idea/chat/compare")
def idea_chat_compare(
    req: ChatRequest,
    _: None = Depends(verify_token),
):
    """Same prompt on every configured model — for side-by-side quality checks."""
    payload = run_chat_compare(req)
    payload["_meta"] = _meta()
    return payload


@app.post("/v1/idea/brief")
def idea_brief(
    req: BriefRequest,
    _: None = Depends(verify_token),
):
    payload = run_brief(req).model_dump()
    payload["_meta"] = _meta()
    return payload


@app.post("/v1/idea/questions")
def idea_questions(
    req: QuestionsRequest,
    _: None = Depends(verify_token),
):
    payload = run_questions(req).model_dump()
    payload["_meta"] = _meta()
    return payload
