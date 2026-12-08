"""Multi-model role registry and env-driven OpenRouter model IDs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

RoleId = Literal[
    "main_reasoning",
    "alternative_reasoning",
    "creative_exploration",
    "critical_reviewer",
    "research_exploration",
    "alternative_ideas",
    "technical_critique",
]

PhaseId = Literal["clarify", "brief", "questions"]


@dataclass(frozen=True)
class RoleSpec:
    id: RoleId
    label: str
    description: str
    model_env: str
    default_model: str


ROLE_SPECS: dict[RoleId, RoleSpec] = {
    "main_reasoning": RoleSpec(
        "main_reasoning",
        "Main reasoning (Qwen)",
        "Understand complex problems and structure solutions.",
        "ROLE_MAIN_REASONING_MODEL",
        "qwen/qwen-2.5-7b-instruct:free",
    ),
    "alternative_reasoning": RoleSpec(
        "alternative_reasoning",
        "Alternative reasoning (DeepSeek distill)",
        "Multi-step alternative solution paths.",
        "ROLE_ALTERNATIVE_REASONING_MODEL",
        "deepseek/deepseek-r1-distill-qwen-14b:free",
    ),
    "creative_exploration": RoleSpec(
        "creative_exploration",
        "Creative exploration (Gemma)",
        "Alternative approaches and framing.",
        "ROLE_CREATIVE_EXPLORATION_MODEL",
        "google/gemma-2-9b-it:free",
    ),
    "critical_reviewer": RoleSpec(
        "critical_reviewer",
        "Critical reviewer (Llama)",
        "Weaknesses, assumptions, contradictions.",
        "ROLE_CRITICAL_REVIEWER_MODEL",
        "meta-llama/llama-3.3-70b-instruct:free",
    ),
    "research_exploration": RoleSpec(
        "research_exploration",
        "Research exploration (Nemotron)",
        "Broader research angles and exploration.",
        "ROLE_RESEARCH_EXPLORATION_MODEL",
        "nvidia/nvidia-nemotron-nano-9b-v2:free",
    ),
    "alternative_ideas": RoleSpec(
        "alternative_ideas",
        "Alternative ideas (Gemma family)",
        "Distinct candidate directions.",
        "ROLE_ALTERNATIVE_IDEAS_MODEL",
        "google/gemma-3-12b-it:free",
    ),
    "technical_critique": RoleSpec(
        "technical_critique",
        "Technical critique (Qwen 3.x)",
        "Technical feasibility and method critique.",
        "ROLE_TECHNICAL_CRITIQUE_MODEL",
        "qwen/qwen3-8b:free",
    ),
}

# Roles consulted per Idea Analyst phase (parallel panel).
PHASE_ROLES: dict[PhaseId, tuple[RoleId, ...]] = {
    "clarify": (
        "main_reasoning",
        "creative_exploration",
        "critical_reviewer",
        "alternative_ideas",
    ),
    "brief": (
        "main_reasoning",
        "alternative_reasoning",
        "creative_exploration",
        "critical_reviewer",
        "research_exploration",
        "alternative_ideas",
        "technical_critique",
    ),
    "questions": (
        "main_reasoning",
        "research_exploration",
        "technical_critique",
        "critical_reviewer",
        "alternative_reasoning",
    ),
}

SYNTHESIS_ROLE: RoleId = "main_reasoning"
SYNTHESIS_MODEL_ENV = "ORCHESTRATOR_SYNTHESIS_MODEL"
SYNTHESIS_MODEL_DEFAULT = "qwen/qwen-2.5-7b-instruct:free"

GEMINI_SYNTHESIS_MODEL_ENV = "ORCHESTRATOR_GEMINI_SYNTHESIS_MODEL"
GEMINI_SYNTHESIS_MODEL_DEFAULT = "gemini-2.0-flash"


def model_for_role(role: RoleId) -> str:
    spec = ROLE_SPECS[role]
    return os.getenv(spec.model_env, spec.default_model).strip() or spec.default_model


def synthesis_model() -> str:
    return (
        os.getenv(SYNTHESIS_MODEL_ENV, SYNTHESIS_MODEL_DEFAULT).strip()
        or SYNTHESIS_MODEL_DEFAULT
    )


def gemini_synthesis_model() -> str:
    return (
        os.getenv(GEMINI_SYNTHESIS_MODEL_ENV, GEMINI_SYNTHESIS_MODEL_DEFAULT).strip()
        or GEMINI_SYNTHESIS_MODEL_DEFAULT
    )