"""Multi-model role panel + synthesis for Idea Analyst phases."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from .academic_hooks import prefetch_literature_context
from .llm import gemini_json, openai_compatible_json
from .model_roles import (
    PHASE_ROLES,
    ROLE_SPECS,
    RoleId,
    PhaseId,
    gemini_synthesis_model,
    model_for_role,
    synthesis_model,
)

ROLE_PANEL_SCHEMA = (
    'Shape: {"role_id":string,"insights":[string],"concerns":[string],'
    '"suggested_elements":object,"confidence":0-1}'
)


@dataclass
class RoleContribution:
    role_id: RoleId
    model: str
    ok: bool
    payload: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class PanelResult:
    raw: dict[str, Any]
    contributions: list[RoleContribution] = field(default_factory=list)
    synthesis_model: str = ""
    gateway: str = "openrouter"

    def meta_roles(self) -> str:
        parts: list[str] = []
        for c in self.contributions:
            if c.ok:
                parts.append(f"{c.role_id}:{c.model}")
        if self.synthesis_model:
            parts.append(f"synthesis:{self.synthesis_model}")
        return ";".join(parts)


def _openrouter_key() -> str:
    return os.getenv("OPENROUTER_API_KEY", "").strip()


def _gemini_key() -> str:
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        v = os.getenv(name, "").strip()
        if v:
            return v
    return ""


def _call_openrouter(model: str, system: str, user: str, schema_hint: str) -> dict[str, Any]:
    key = _openrouter_key()
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not configured")
    return openai_compatible_json(
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=key,
        model=model,
        system=system,
        user=user,
        schema_hint=schema_hint,
        extra_headers={
            "HTTP-Referer": os.getenv(
                "OPENROUTER_REFERER", "https://researchflow-nine.vercel.app"
            ),
            "X-Title": "ResearchFlow research-ai orchestrator",
        },
    )


def _role_system(spec_label: str, spec_desc: str) -> str:
    return (
        f"You are the {spec_label} voice on a student research coaching panel. "
        f"{spec_desc} "
        "Output concise JSON for downstream synthesis — not the final student artifact."
    )


def _run_single_role(role: RoleId, phase: PhaseId, user_context: str) -> RoleContribution:
    spec = ROLE_SPECS[role]
    model = model_for_role(role)
    system = _role_system(spec.label, spec.description)
    user = (
        f"Phase: {phase}\n\nStudent / project context:\n{user_context}\n\n"
        "Respond as your role only."
    )
    try:
        payload = _call_openrouter(
            model,
            system,
            user,
            ROLE_PANEL_SCHEMA,
        )
        if "role_id" not in payload:
            payload["role_id"] = role
        return RoleContribution(role_id=role, model=model, ok=True, payload=payload)
    except Exception as exc:  # noqa: BLE001
        return RoleContribution(
            role_id=role,
            model=model,
            ok=False,
            error=str(exc),
        )


def run_role_panel(phase: PhaseId, user_context: str) -> list[RoleContribution]:
    roles = PHASE_ROLES[phase]
    max_workers = min(len(roles), int(os.getenv("ORCHESTRATOR_MAX_PARALLEL", "7")))
    contributions: list[RoleContribution] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_run_single_role, role, phase, user_context): role
            for role in roles
        }
        for fut in as_completed(futures):
            contributions.append(fut.result())

    contributions.sort(key=lambda c: roles.index(c.role_id))
    return contributions


def _panel_bundle(contributions: list[RoleContribution]) -> str:
    bundle: list[dict[str, Any]] = []
    for c in contributions:
        if c.ok and c.payload:
            bundle.append({"role": c.role_id, "model": c.model, "output": c.payload})
        elif c.error:
            bundle.append({"role": c.role_id, "model": c.model, "error": c.error})
    return json.dumps(bundle, ensure_ascii=False)


def synthesize_structured(
    *,
    phase: PhaseId,
    user_context: str,
    contributions: list[RoleContribution],
    schema_hint: str,
    synthesis_system: str,
) -> PanelResult:
    lit = prefetch_literature_context(
        query=user_context[:500],
        domain=None,
    )
    panel_text = _panel_bundle(contributions)
    user = (
        f"Phase: {phase}\n\nOriginal context:\n{user_context}\n\n"
        f"Literature hook (stub): {json.dumps(lit)}\n\n"
        f"Role panel JSON bundle:\n{panel_text}\n\n"
        "Synthesize ONE final student-facing JSON object matching the required schema. "
        "Merge the best ideas; fold critical concerns into warnings where appropriate. "
        "Do not invent citations."
    )

    errors: list[str] = []
    syn_model = synthesis_model()

    if _openrouter_key():
        try:
            raw = _call_openrouter(
                syn_model,
                synthesis_system,
                user,
                schema_hint,
            )
            return PanelResult(
                raw=raw,
                contributions=contributions,
                synthesis_model=syn_model,
                gateway="openrouter",
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"openrouter synthesis: {exc}")

    gemini_key = _gemini_key()
    if gemini_key:
        try:
            g_model = gemini_synthesis_model()
            raw = gemini_json(
                api_key=gemini_key,
                model=g_model,
                system=synthesis_system,
                user=user,
                schema_hint=schema_hint,
            )
            return PanelResult(
                raw=raw,
                contributions=contributions,
                synthesis_model=g_model,
                gateway="gemini",
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"gemini synthesis: {exc}")

    raise RuntimeError(
        "Panel synthesis failed. "
        + (" | ".join(errors) if errors else "No synthesis gateway available.")
    )


def orchestrate_phase(
    *,
    phase: PhaseId,
    user_context: str,
    schema_hint: str,
    synthesis_system: str,
) -> PanelResult:
    contributions = run_role_panel(phase, user_context)
    if not any(c.ok for c in contributions):
        failed = "; ".join(
            f"{c.role_id}: {c.error}" for c in contributions if c.error
        )
        raise RuntimeError(f"All role panel calls failed. {failed}")

    return synthesize_structured(
        phase=phase,
        user_context=user_context,
        contributions=contributions,
        schema_hint=schema_hint,
        synthesis_system=synthesis_system,
    )


def panel_available() -> bool:
    return bool(_openrouter_key() or _gemini_key())