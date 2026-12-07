from __future__ import annotations

import os
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

from .idea_analyst import brief, clarify, questions
from .schemas import BriefRequest, ClarifyRequest, QuestionsRequest

app = FastAPI(
    title="ResearchFlow research-ai",
    version="0.1.0",
    description="Stage 2 Idea Analyst module (single module, structured outputs).",
)


def verify_token(authorization: Annotated[str | None, Header()] = None) -> None:
    expected = os.getenv("RESEARCH_AI_SERVICE_TOKEN", "").strip()
    if not expected:
        return
    if not authorization or authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="Unauthorized")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "module": "idea_analyst"}


@app.post("/v1/idea/clarify")
def idea_clarify(
    req: ClarifyRequest,
    _: None = Depends(verify_token),
):
    return clarify(req).model_dump()


@app.post("/v1/idea/brief")
def idea_brief(
    req: BriefRequest,
    _: None = Depends(verify_token),
):
    return brief(req).model_dump()


@app.post("/v1/idea/questions")
def idea_questions(
    req: QuestionsRequest,
    _: None = Depends(verify_token),
):
    return questions(req).model_dump()
