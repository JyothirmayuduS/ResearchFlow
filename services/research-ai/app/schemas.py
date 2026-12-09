from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ModuleMeta(BaseModel):
    status: Literal["ok", "needs_input", "failed"] = "ok"
    evidence_refs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0, le=1)


class ClarifyQuestion(BaseModel):
    sort_order: int
    question: str
    required: bool = True


class ClarifyOutput(ModuleMeta):
    output: dict


class ClarifyRequest(BaseModel):
    raw_idea: str
    domain: str | None = None
    project_title: str | None = None


class AnswerItem(BaseModel):
    question: str
    answer: str


class BriefRequest(BaseModel):
    raw_idea: str
    domain: str | None = None
    answers: list[AnswerItem] = Field(default_factory=list)


class BriefBody(BaseModel):
    problem: str
    motivation: str
    scope: str
    assumptions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    candidate_directions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    open_questions: list[str] = Field(default_factory=list)


class BriefOutput(ModuleMeta):
    output: dict


class QuestionsRequest(BaseModel):
    brief_title: str
    brief_body: BriefBody


class QuestionsOutput(ModuleMeta):
    output: dict


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    raw_idea: str
    domain: str | None = None
    project_title: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)
    user_message: str


class ChatOutput(ModuleMeta):
    output: dict
