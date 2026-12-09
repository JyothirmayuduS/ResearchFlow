"""Multi-model role registry and env-driven model IDs (OpenRouter + Hugging Face)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal

PanelGateway = Literal["openrouter", "huggingface"]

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
    hf_model_env: str
    default_hf_model: str


ROLE_SPECS: dict[RoleId, RoleSpec] = {
    "main_reasoning": RoleSpec(
        "main_reasoning",
        "Main reasoning (Qwen)",
        "Understand complex problems and structure solutions.",
        "ROLE_MAIN_REASONING_MODEL",
        "qwen/qwen-2.5-7b-instruct:free",
        "ROLE_MAIN_REASONING_HF_MODEL",
        "Qwen/Qwen3.5-9B",
    ),
    "alternative_reasoning": RoleSpec(
        "alternative_reasoning",
        "Alternative reasoning (DeepSeek distill)",
        "Multi-step alternative solution paths.",
        "ROLE_ALTERNATIVE_REASONING_MODEL",
        "deepseek/deepseek-r1-distill-qwen-14b:free",
        "ROLE_ALTERNATIVE_REASONING_HF_MODEL",
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    ),
    "creative_exploration": RoleSpec(
        "creative_exploration",
        "Creative exploration (Gemma)",
        "Alternative approaches and framing.",
        "ROLE_CREATIVE_EXPLORATION_MODEL",
        "google/gemma-2-9b-it:free",
        "ROLE_CREATIVE_EXPLORATION_HF_MODEL",
        "google/gemma-3-4b-it",
    ),
    "critical_reviewer": RoleSpec(
        "critical_reviewer",
        "Critical reviewer (Llama)",
        "Weaknesses, assumptions, contradictions.",
        "ROLE_CRITICAL_REVIEWER_MODEL",
        "meta-llama/llama-3.3-70b-instruct:free",
        "ROLE_CRITICAL_REVIEWER_HF_MODEL",
        "meta-llama/Llama-3.3-70B-Instruct",
    ),
    "research_exploration": RoleSpec(
        "research_exploration",
        "Research exploration (Nemotron)",
        "Broader research angles and exploration.",
        "ROLE_RESEARCH_EXPLORATION_MODEL",
        "nvidia/nvidia-nemotron-nano-9b-v2:free",
        "ROLE_RESEARCH_EXPLORATION_HF_MODEL",
        "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    ),
    "alternative_ideas": RoleSpec(
        "alternative_ideas",
        "Alternative ideas (Gemma family)",
        "Distinct candidate directions.",
        "ROLE_ALTERNATIVE_IDEAS_MODEL",
        "google/gemma-3-12b-it:free",
        "ROLE_ALTERNATIVE_IDEAS_HF_MODEL",
        "google/gemma-3-27b-it",
    ),
    "technical_critique": RoleSpec(
        "technical_critique",
        "Technical critique (Qwen 3.x)",
        "Technical feasibility and method critique.",
        "ROLE_TECHNICAL_CRITIQUE_MODEL",
        "qwen/qwen3-8b:free",
        "ROLE_TECHNICAL_CRITIQUE_HF_MODEL",
        "Qwen/Qwen3.8-27B",
    ),
}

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
SYNTHESIS_HF_MODEL_ENV = "ORCHESTRATOR_SYNTHESIS_HF_MODEL"
SYNTHESIS_HF_MODEL_DEFAULT = "Qwen/Qwen3.5-9B"

GEMINI_SYNTHESIS_MODEL_ENV = "ORCHESTRATOR_GEMINI_SYNTHESIS_MODEL"
GEMINI_SYNTHESIS_MODEL_DEFAULT = "gemini-2.0-flash"


def model_for_role(role: RoleId, gateway: PanelGateway) -> str:
    spec = ROLE_SPECS[role]
    if gateway == "huggingface":
        return (
            os.getenv(spec.hf_model_env, spec.default_hf_model).strip()
            or spec.default_hf_model
        )
    return os.getenv(spec.model_env, spec.default_model).strip() or spec.default_model


def synthesis_model(gateway: PanelGateway = "openrouter") -> str:
    if gateway == "huggingface":
        return (
            os.getenv(SYNTHESIS_HF_MODEL_ENV, SYNTHESIS_HF_MODEL_DEFAULT).strip()
            or SYNTHESIS_HF_MODEL_DEFAULT
        )
    return (
        os.getenv(SYNTHESIS_MODEL_ENV, SYNTHESIS_MODEL_DEFAULT).strip()
        or SYNTHESIS_MODEL_DEFAULT
    )


def gemini_synthesis_model() -> str:
    return (
        os.getenv(GEMINI_SYNTHESIS_MODEL_ENV, GEMINI_SYNTHESIS_MODEL_DEFAULT).strip()
        or GEMINI_SYNTHESIS_MODEL_DEFAULT
    )


def resolve_panel_gateway() -> PanelGateway | None:
    """
    Which gateway runs the role panel.
    ORCHESTRATOR_PANEL_GATEWAY=auto|huggingface|openrouter
    auto: prefer huggingface when HF token set, else openrouter.
    """
    from .huggingface import huggingface_configured

    raw = os.getenv("ORCHESTRATOR_PANEL_GATEWAY", "auto").strip().lower()
    has_hf = huggingface_configured()
    has_or = bool(os.getenv("OPENROUTER_API_KEY", "").strip())
    if raw == "huggingface":
        return "huggingface" if has_hf else None
    if raw == "openrouter":
        return "openrouter" if has_or else None
    prefer = os.getenv("ORCHESTRATOR_PREFER_GATEWAY", "huggingface").strip().lower()
    if prefer == "openrouter" and has_or:
        return "openrouter"
    if has_hf:
        return "huggingface"
    if has_or:
        return "openrouter"
    return None