"""Open research-context extraction.

The schema is a set of optional slots, not a discipline catalog. A slot is
filled only from the student's wording. Missing information stays unknown.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from .research_intent import ResearchIntent, parse_research_intent

FieldStatus = Literal["known", "unknown"]


class ContextSlot(BaseModel):
    status: FieldStatus = "unknown"
    values: list[str] = Field(default_factory=list)


class ResearchContext(BaseModel):
    problem: ContextSlot = Field(default_factory=ContextSlot)
    objective: ContextSlot = Field(default_factory=ContextSlot)
    questions: ContextSlot = Field(default_factory=ContextSlot)
    hypotheses: ContextSlot = Field(default_factory=ContextSlot)
    independent_variables: ContextSlot = Field(default_factory=ContextSlot)
    dependent_variables: ContextSlot = Field(default_factory=ContextSlot)
    targets: ContextSlot = Field(default_factory=ContextSlot)
    sample_or_population: ContextSlot = Field(default_factory=ContextSlot)
    sources_or_corpus: ContextSlot = Field(default_factory=ContextSlot)
    methods: ContextSlot = Field(default_factory=ContextSlot)
    instruments: ContextSlot = Field(default_factory=ContextSlot)
    datasets: ContextSlot = Field(default_factory=ContextSlot)
    protocols: ContextSlot = Field(default_factory=ContextSlot)
    metrics: ContextSlot = Field(default_factory=ContextSlot)
    constraints: ContextSlot = Field(default_factory=ContextSlot)
    ethics: ContextSlot = Field(default_factory=ContextSlot)
    discovered_concepts: list[str] = Field(default_factory=list)
    unknown_fields: list[str] = Field(default_factory=list)


_SLOT_NAMES = (
    "problem",
    "objective",
    "questions",
    "hypotheses",
    "independent_variables",
    "dependent_variables",
    "targets",
    "sample_or_population",
    "sources_or_corpus",
    "methods",
    "instruments",
    "datasets",
    "protocols",
    "metrics",
    "constraints",
    "ethics",
)

_STOP_CONCEPTS = frozenset(
    """
    the a an and or of to in on for with from that this these those using used
    include literature datasets dataset methods method evaluation novelty
    please student project research study paper papers
    """.split()
)


def _slot(values: list[str] | tuple[str, ...] | str | None) -> ContextSlot:
    cleaned: list[str] = []
    seen: set[str] = set()
    raw_items: list[str]
    if values is None:
        raw_items = []
    elif isinstance(values, str):
        raw_items = [values]
    else:
        raw_items = [str(item) for item in values]
    for item in raw_items:
        text = re.sub(r"\s+", " ", item).strip()
        text = text.strip(" ,;:")
        key = text.lower()
        if len(text) < 2 or key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    if not cleaned:
        return ContextSlot(status="unknown", values=[])
    return ContextSlot(status="known", values=cleaned[:8])


def _full_text(message: str, idea: str, history: list[str] | None) -> str:
    parts = [idea or "", message or ""]
    if history:
        parts.extend(str(item) for item in history if item)
    return "\n".join(part for part in parts if part and part.strip())


def _find_phrases(text: str, patterns: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            phrase = match.group(1) if match.lastindex else match.group(0)
            found.append(phrase)
    return found


def _discovered_concepts(text: str, intent: ResearchIntent) -> list[str]:
    concepts: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        key = re.sub(r"\s+", " ", item).strip().lower()
        if len(key) < 3 or key in seen or key in _STOP_CONCEPTS:
            return
        seen.add(key)
        concepts.append(key)

    for term in intent.search_terms:
        _add(term)
    for method in intent.methods_named:
        _add(method)
    for sensor in intent.sensors_or_technologies:
        _add(sensor)
    for match in re.finditer(r"\b[A-Za-z][A-Za-z0-9\-]{2,}(?:\s+[A-Za-z][A-Za-z0-9\-]{2,}){0,3}\b", text):
        phrase = match.group(0)
        if phrase.lower() in _STOP_CONCEPTS:
            continue
        if any(token.lower() in _STOP_CONCEPTS for token in phrase.split() if len(token) < 4):
            continue
        # Keep multi-word scientific phrases and distinctive tokens from the ask.
        if " " in phrase or phrase[:1].isupper() or len(phrase) >= 8:
            _add(phrase)
        if len(concepts) >= 16:
            break
    return concepts[:16]


def parse_research_context(
    message: str,
    *,
    idea: str = "",
    history: list[str] | None = None,
    domain_hint: str | None = None,
    intent: ResearchIntent | None = None,
) -> ResearchContext:
    """Extract an open research context. Unstated slots remain unknown."""
    parsed = intent or parse_research_intent(
        message, idea=idea, history=history, domain_hint=domain_hint
    )
    text = _full_text(message, idea, history)
    low = text.lower()

    questions = list(parsed.research_questions)
    objectives = _find_phrases(
        text,
        (
            r"\b(?:objective|aim|goal)\s+(?:is\s+)?(?:to\s+)?([^.]{8,120})",
            r"\bI want to\s+([^.]{8,120})",
        ),
    )
    hypotheses = _find_phrases(
        text,
        (r"\bhypothes[ie]s(?:is)?\s*(?:is|:)?\s*([^.]{8,140})",),
    )
    independent = _find_phrases(
        text,
        (
            r"\beffect of\s+([^.]{3,80}?)\s+on\s+",
            r"\bindependent variable[s]?\s*(?:is|:)?\s*([^.]{3,80})",
        ),
    )
    dependent = _find_phrases(
        text,
        (
            r"\beffect of\s+[^.]{3,80}?\s+on\s+([^.]{3,80})",
            r"\bdependent variable[s]?\s*(?:is|:)?\s*([^.]{3,80})",
            r"\b(?:reduce|increase|affect|predict)\s+([^.]{3,60})",
        ),
    )
    populations = _find_phrases(
        text,
        (
            r"\bin\s+(adults with [^.]{3,60})",
            r"\b(adults with [^.]{3,60})",
            r"\b((?:rural|urban) (?:clinics|india|households))",
            r"\b(households?)",
            r"\b(listed [^.]{3,40} firms)",
            r"\b(job interview callbacks)",
        ),
    )
    sources = _find_phrases(
        text,
        (
            r"\b(archival newspapers?)",
            r"\b(primary sources?)",
            r"\b(interviews?)",
            r"\b(legal judgments?)",
            r"\busing\s+(archival [^.]{3,40})",
        ),
    )
    from .doi_verify import intent_targets
    from .research_intent import _sample_terms

    targets = sorted(intent_targets(parsed))
    samples = _sample_terms(f"{parsed.problem_statement} {' '.join(parsed.search_terms)}")
    methods = list(parsed.methods_named)
    methods.extend(
        _find_phrases(
            text,
            (
                r"\b(difference-in-differences)\b",
                r"\b(transformer(?:s)?)\b",
                r"\b(extractive summarization)\b",
                r"\b(computer vision)\b",
                r"\b(fft)\b",
                r"\b(ridge regression)\b",
            ),
        )
    )
    instruments = list(parsed.sensors_or_technologies)
    instruments.extend(
        _find_phrases(
            text,
            (
                r"\b(smartphone(?: microphone)?)\b",
                r"\b(drone)\b",
                r"\b(uav)\b",
            ),
        )
    )
    datasets = _find_phrases(
        text,
        (
            r"\bdatasets?\b[:\s]+([^.]{3,60})",
            r"\b(public data)\b",
        ),
    )
    if "datasets" in parsed.requested_sections and not datasets:
        datasets = list(parsed.dataset_requirements)
    protocols = _find_phrases(
        text,
        (
            r"\b(\d+-week [^.]{3,40})",
            r"\b(held-out [^.]{3,40})",
            r"\b(difference-in-differences)\b",
        ),
    )
    metrics = _find_phrases(
        text,
        (
            r"\b(rmse|mae|f1|rouge|accuracy|hba1c|uncertainty)\b",
        ),
    )
    ethics = _find_phrases(text, (r"\b(ethics|consent|irb|privacy)\b",))
    constraints = list(parsed.technical_constraints)
    if parsed.budget:
        constraints.append(parsed.budget)
    if parsed.timeline:
        constraints.append(parsed.timeline)

    context = ResearchContext(
        problem=_slot(parsed.problem_statement),
        objective=_slot(objectives),
        questions=_slot(questions),
        hypotheses=_slot(hypotheses),
        independent_variables=_slot(independent),
        dependent_variables=_slot(dependent),
        targets=_slot(targets),
        sample_or_population=_slot([*samples, *populations]),
        sources_or_corpus=_slot(sources),
        methods=_slot(methods),
        instruments=_slot(instruments),
        datasets=_slot(datasets),
        protocols=_slot(protocols),
        metrics=_slot(metrics),
        constraints=_slot(constraints),
        ethics=_slot(ethics),
        discovered_concepts=_discovered_concepts(text, parsed),
    )
    context.unknown_fields = [
        name for name in _SLOT_NAMES if getattr(context, name).status == "unknown"
    ]
    return context


def format_research_context_for_prompt(context: ResearchContext) -> str:
    """Student-prompt block. Unknown slots stay labeled unknown."""
    lines = [
        "RESEARCH CONTEXT (extracted from the student's wording only):",
        "Do not invent values for unknown fields. Do not force a laboratory, "
        "clinical, or engineering template onto a field that did not name those concepts.",
    ]
    for name in _SLOT_NAMES:
        slot: ContextSlot = getattr(context, name)
        if slot.status == "unknown":
            lines.append(f"- {name}: unknown")
        else:
            lines.append(f"- {name}: {'; '.join(slot.values)}")
    if context.discovered_concepts:
        lines.append("- discovered_concepts: " + "; ".join(context.discovered_concepts))
    else:
        lines.append("- discovered_concepts: unknown")
    return "\n".join(lines)


def context_as_dict(context: ResearchContext) -> dict[str, Any]:
    return context.model_dump()
