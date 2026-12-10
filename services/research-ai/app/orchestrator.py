"""Multi-model role panel + synthesis for Idea Analyst phases."""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Literal

from .academic_hooks import format_literature_for_prompt, prefetch_literature_context
from .huggingface import call_huggingface_json, huggingface_configured
from .llm import gemini_json, openai_compatible_json
from .model_roles import (
    PHASE_ROLES,
    ROLE_SPECS,
    PanelGateway,
    RoleId,
    PhaseId,
    gemini_synthesis_model,
    model_for_role,
    resolve_panel_gateway,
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
    gateway: PanelGateway
    ok: bool
    payload: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class PanelResult:
    raw: dict[str, Any]
    contributions: list[RoleContribution] = field(default_factory=list)
    synthesis_model: str = ""
    gateway: PanelGateway | str = "openrouter"

    def meta_roles(self) -> str:
        parts: list[str] = []
        for c in self.contributions:
            if c.ok:
                parts.append(f"{c.role_id}@{c.gateway}:{c.model}")
        if self.synthesis_model:
            parts.append(f"synthesis@{self.gateway}:{self.synthesis_model}")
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


def _call_gateway_json(
    gateway: PanelGateway,
    model: str,
    system: str,
    user: str,
    schema_hint: str,
) -> dict[str, Any]:
    if gateway == "huggingface":
        return call_huggingface_json(
            model=model, system=system, user=user, schema_hint=schema_hint
        )
    return _call_openrouter(model, system, user, schema_hint)


def _role_system(spec_label: str, spec_desc: str) -> str:
    return (
        f"You are the {spec_label} voice on a student research coaching panel. "
        f"{spec_desc} "
        "Output concise JSON for downstream synthesis — not the final student artifact."
    )


def _run_single_role(
    role: RoleId,
    phase: PhaseId,
    user_context: str,
    gateway: PanelGateway,
) -> RoleContribution:
    spec = ROLE_SPECS[role]
    model = model_for_role(role, gateway)
    system = _role_system(spec.label, spec.description)
    user = (
        f"Phase: {phase}\n\nStudent / project context:\n{user_context}\n\n"
        "Respond as your role only."
    )
    try:
        payload = _call_gateway_json(gateway, model, system, user, ROLE_PANEL_SCHEMA)
        if "role_id" not in payload:
            payload["role_id"] = role
        return RoleContribution(
            role_id=role, model=model, gateway=gateway, ok=True, payload=payload
        )
    except Exception as exc:  # noqa: BLE001
        return RoleContribution(
            role_id=role,
            model=model,
            gateway=gateway,
            ok=False,
            error=str(exc),
        )


def run_role_panel(
    phase: PhaseId, user_context: str, gateway: PanelGateway
) -> list[RoleContribution]:
    roles = PHASE_ROLES[phase]
    max_workers = min(len(roles), int(os.getenv("ORCHESTRATOR_MAX_PARALLEL", "7")))
    contributions: list[RoleContribution] = []

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_run_single_role, role, phase, user_context, gateway): role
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
            bundle.append(
                {
                    "role": c.role_id,
                    "gateway": c.gateway,
                    "model": c.model,
                    "output": c.payload,
                }
            )
        elif c.error:
            bundle.append(
                {
                    "role": c.role_id,
                    "gateway": c.gateway,
                    "model": c.model,
                    "error": c.error,
                }
            )
    return json.dumps(bundle, ensure_ascii=False)


def _synthesis_gateways(primary: PanelGateway) -> list[PanelGateway | Literal["gemini"]]:
    order: list[PanelGateway | Literal["gemini"]] = [primary]
    alt: PanelGateway = "openrouter" if primary == "huggingface" else "huggingface"
    if alt == "huggingface" and huggingface_configured():
        order.append(alt)
    elif alt == "openrouter" and _openrouter_key():
        order.append(alt)
    if _gemini_key():
        order.append("gemini")
    return order


def synthesize_structured(
    *,
    phase: PhaseId,
    user_context: str,
    contributions: list[RoleContribution],
    schema_hint: str,
    synthesis_system: str,
    gateway: PanelGateway,
) -> PanelResult:
    # Prefer the raw student ask (idea seed), not a truncated debate bundle —
    # truncating to 500 chars previously dropped the idea line and emptied OpenAlex.
    lit = prefetch_literature_context(
        query=user_context[:2500],
        domain=None,
    )
    lit_block = format_literature_for_prompt(lit)
    panel_text = _panel_bundle(contributions)
    user = (
        f"Phase: {phase}\n\nOriginal context:\n{user_context}\n\n"
        f"{lit_block}\n\n"
        f"Role panel JSON bundle:\n{panel_text}\n\n"
        "Synthesize ONE final student-facing JSON object matching the required schema. "
        "Merge the best ideas; fold critical concerns into warnings where appropriate. "
        "Cite ONLY retrieved literature titles/DOIs — never invent citations. "
        "Answer the student's actual ask; do not force a fixed uniqueness/paper template."
    )

    errors: list[str] = []
    syn_model = synthesis_model(gateway)

    for route in _synthesis_gateways(gateway):
        try:
            if route == "gemini":
                g_model = gemini_synthesis_model()
                raw = gemini_json(
                    api_key=_gemini_key(),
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
            raw = _call_gateway_json(
                route,
                syn_model if route == gateway else synthesis_model(route),
                synthesis_system,
                user,
                schema_hint,
            )
            used_model = synthesis_model(route)
            return PanelResult(
                raw=raw,
                contributions=contributions,
                synthesis_model=used_model,
                gateway=route,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{route} synthesis: {exc}")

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
    gateway = resolve_panel_gateway()
    if gateway is None:
        raise RuntimeError(
            "No panel gateway configured (HF_TOKEN/HUGGINGFACE_API_KEY or OPENROUTER_API_KEY)."
        )

    contributions = run_role_panel(phase, user_context, gateway)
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
        gateway=gateway,
    )


def panel_available() -> bool:
    return bool(resolve_panel_gateway() or _gemini_key())