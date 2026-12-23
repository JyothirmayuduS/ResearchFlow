"""Open research-context extraction with provenance and conflict handling.

The schema is a set of optional slots, not a discipline catalog. A slot is
filled only from explicit student wording or an approved project artifact.
Missing information stays unknown. Inferences are never promoted to known facts.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from .research_intent import ResearchIntent, parse_research_intent

FieldStatus = Literal["known", "inferred", "unknown", "conflicting"]
Provenance = Literal[
    "explicit",
    "extracted_artifact",
    "inferred",
    "unknown",
    "conflicting",
]


class ContextValue(BaseModel):
    value: str
    provenance: Provenance = "explicit"
    source_text: str | None = None


class ContextSlot(BaseModel):
    status: FieldStatus = "unknown"
    values: list[str] = Field(default_factory=list)
    items: list[ContextValue] = Field(default_factory=list)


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
    conflict_fields: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_prompts: list[str] = Field(default_factory=list)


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

_MULTI_VALUE_SLOTS = frozenset(
    {
        "questions",
        "methods",
        "instruments",
        "metrics",
        "constraints",
        "sources_or_corpus",
        "protocols",
        "ethics",
        "targets",
        "hypotheses",
    }
)

_STOP_CONCEPTS = frozenset(
    """
    the a an and or of to in on for with from that this these those using used
    include literature datasets dataset methods method evaluation novelty
    please student project research study paper papers
    """.split()
)

_GENERIC_DATASET_WORDS = frozenset(
    """
    include including literature dataset datasets data public free matching
    this problem and or the a an for of to study research
    """.split()
)

_CLAUSE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_DURATION = re.compile(
    r"\b(\d+\s*-?\s*(?:weeks?|days?|months?|years?)|"
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|twelve|"
    r"a|an)\s*-?\s*(?:weeks?|days?|months?|years?))\b",
    re.I,
)
_SAMPLE_SIZE = re.compile(
    r"\b(\d+)\s+(participants|students|samples|households|patients|subjects)\b",
    re.I,
)
_MATRIX_TERMS = (
    "drinking water",
    "stormwater",
    "seawater",
    "wastewater",
    "groundwater",
    "freshwater",
    "water",
    "soil",
    "air",
    "blood",
    "saliva",
    "canopy",
    "leaf",
)
_CAPTURE_STOP = r"(?:using|with|via|through|by)\b"
_BUDGET = re.compile(
    r"(?:budget|under|below|less than)\s*(?:of\s*)?(?:rs\.?|inr|usd|\$|₹)?\s*\d[\d,]*"
    r"(?:\s*(?:usd|inr|rupees))?",
    re.I,
)
_CORRECTION = re.compile(
    r"\b(?:instead of|rather than|correction|no longer|"
    r"change(?:d)? to|switch(?:ed)? to|use .+ instead|"
    r"replace .+ with|actually[,:]?\s+(?:use|the samples?|switch|change))\b",
    re.I,
)
_GENERIC_WATER_SAMPLE = re.compile(
    r"^(?:(?:agricultural|environmental|clinical)\s+)?water(?:\s+samples?)?$",
    re.I,
)
_SPECIFIC_WATER_MATRIX = re.compile(
    r"\b(?:drinking water|potable water|stormwater|seawater|wastewater|"
    r"groundwater|freshwater|sewage|effluent)\b",
    re.I,
)
_ADDITIVE = re.compile(r"\b(?:also|additionally|as well|plus)\b", re.I)
_NEGATED_PHRASE = re.compile(
    r"\b(?:do not|don't|does not|did not|not|no|without|never|excluding|except)\s+"
    r"(?:use\s+|using\s+)?"
    r"(?:a\s+|an\s+|the\s+)?([A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){0,3})",
    re.I,
)
_NAMED_DATASET = (
    re.compile(
        r"\b(?:named|called)\s+([A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){0,3})\s+datasets?\b",
        re.I,
    ),
    re.compile(
        r"\b(?:the\s+)?([A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){0,3})\s+datasets?\b",
        re.I,
    ),
    re.compile(
        r"\bdatasets?\s+(?:named|called|:)\s+([A-Za-z0-9][\w\-]*(?:\s+[A-Za-z0-9][\w\-]*){0,3})",
        re.I,
    ),
    re.compile(
        r"\busing\s+(?:the\s+)?([A-Za-z][A-Za-z0-9\-]*(?:\s+[A-Za-z][A-Za-z0-9\-]*){0,3})\s+datasets?\b",
        re.I,
    ),
)
_METHOD_PATTERNS = (
    r"\b(difference-in-differences)\b",
    r"\b(transformers?)\b",
    r"\b(lstm)\b",
    r"\b(extractive summarization)\b",
    r"\b(computer vision)\b",
    r"\b(fft)\b",
    r"\b(ridge regression)\b",
    r"\b(voltammetry)\b",
    r"\b(fluorescence)\b",
    r"\b(colorimetr(?:y|ic)(?:\s+test\s+strips)?)\b",
    r"\b(smartphone photography)\b",
)
_INSTRUMENT_PATTERNS = (
    r"\b(smartphone(?:\s+microphone)?)\b",
    r"\b(drone)\b",
    r"\b(uav)\b",
    r"\b(microscope)\b",
    r"\b(spectrometer)\b",
)
_METRIC_PATTERN = re.compile(
    r"\b(rmse|mae|f1|rouge|accuracy|hba1c|uncertainty)\b",
    re.I,
)
_ETHICS_PATTERN = re.compile(
    r"\b(ethics(?:\s+approval)?|informed consent|irb|ethics committee|"
    r"privacy(?:\s+(?:concern|requirement|constraint)s?)?)\b",
    re.I,
)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip(" ,;:")


def _key(text: str) -> str:
    return _clean(text).lower()


def _unknown_slot() -> ContextSlot:
    return ContextSlot(status="unknown", values=[], items=[])


def _slot_from_items(items: list[ContextValue], *, conflicting: bool = False) -> ContextSlot:
    cleaned: list[ContextValue] = []
    seen: set[str] = set()
    for item in items:
        value = _clean(item.value)
        key = value.lower()
        if len(value) < 2 or key in seen:
            continue
        seen.add(key)
        cleaned.append(
            ContextValue(
                value=value,
                provenance=item.provenance,
                source_text=item.source_text,
            )
        )
        if len(cleaned) >= 8:
            break
    if not cleaned:
        return _unknown_slot()
    if conflicting or any(item.provenance == "conflicting" for item in cleaned):
        return ContextSlot(
            status="conflicting",
            values=[item.value for item in cleaned],
            items=[
                ContextValue(
                    value=item.value,
                    provenance="conflicting",
                    source_text=item.source_text,
                )
                for item in cleaned
            ],
        )
    if all(item.provenance == "inferred" for item in cleaned):
        status: FieldStatus = "inferred"
    else:
        status = "known"
    return ContextSlot(
        status=status,
        values=[item.value for item in cleaned],
        items=cleaned,
    )


def _explicit_items(
    values: list[str] | tuple[str, ...] | str | None,
    *,
    provenance: Provenance = "explicit",
    source_text: str | None = None,
) -> list[ContextValue]:
    raw_items: list[str]
    if values is None:
        raw_items = []
    elif isinstance(values, str):
        raw_items = [values]
    else:
        raw_items = [str(item) for item in values]
    items: list[ContextValue] = []
    for item in raw_items:
        text = _clean(item)
        if len(text) < 2:
            continue
        items.append(
            ContextValue(value=text, provenance=provenance, source_text=source_text)
        )
    return items


def _slot(
    values: list[str] | tuple[str, ...] | str | None,
    *,
    provenance: Provenance = "explicit",
    source_text: str | None = None,
) -> ContextSlot:
    return _slot_from_items(
        _explicit_items(values, provenance=provenance, source_text=source_text)
    )


def _full_text(message: str, idea: str, history: list[str] | None) -> str:
    parts = [idea or "", message or ""]
    if history:
        parts.extend(str(item) for item in history if item)
    return "\n".join(part for part in parts if part and part.strip())


def _clauses(text: str) -> list[str]:
    parts = _CLAUSE_SPLIT.split((text or "").strip())
    return [part.strip() for part in parts if part and part.strip()]


def _find_phrases(text: str, patterns: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.I):
            phrase = match.group(1) if match.lastindex else match.group(0)
            found.append(phrase)
    return found


def _negated_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for match in _NEGATED_PHRASE.finditer(text or ""):
        phrase = _key(match.group(1))
        if not phrase:
            continue
        terms.add(phrase)
        terms.add(phrase.split()[0])
    for match in re.finditer(
        r"\b(?:rather than|instead of)\s+([A-Za-z][A-Za-z0-9\-]*)",
        text or "",
        flags=re.I,
    ):
        terms.add(_key(match.group(1)))
    return terms


def _is_negated(value: str, negated: set[str]) -> bool:
    key = _key(value)
    if not key:
        return False
    if key in negated:
        return True
    tokens = key.replace("-", " ").split()
    return any(token in negated for token in tokens if len(token) >= 3)


def _filter_negated(values: list[str], negated: set[str]) -> list[str]:
    return [value for value in values if not _is_negated(value, negated)]


def _named_datasets(text: str) -> list[str]:
    found: list[str] = []
    for pattern in _NAMED_DATASET:
        for match in pattern.finditer(text or ""):
            name = _clean(match.group(1))
            name = re.sub(r"^(?:the|named|called)\s+", "", name, flags=re.I)
            key = name.lower()
            if key in _GENERIC_DATASET_WORDS or key in {"include", "public", "free", "named"}:
                continue
            if all(token in _GENERIC_DATASET_WORDS for token in key.split()):
                continue
            found.append(name)
    return found


def _duration_constraints(text: str) -> list[str]:
    found: list[str] = []
    for match in _DURATION.finditer(text or ""):
        found.append(_clean(match.group(1)))
    return found


def _other_constraints(text: str) -> list[str]:
    found = _duration_constraints(text)
    for match in _SAMPLE_SIZE.finditer(text or ""):
        found.append(_clean(match.group(0)))
    budget = _BUDGET.search(text or "")
    if budget:
        found.append(_clean(budget.group(0)))
    if re.search(r"\b(?:low-cost|low cost|cheap)\b", text or "", flags=re.I):
        found.append("low-cost")
    return found


def _clip_capture(value: str) -> str:
    clipped = re.split(rf"\s+{_CAPTURE_STOP}", value, maxsplit=1, flags=re.I)[0]
    return _clean(clipped)


def _extract_populations_and_samples(text: str) -> list[str]:
    found: list[str] = []
    low = (text or "").lower()
    for sample in _MATRIX_TERMS:
        if re.search(rf"\b{re.escape(sample)}\b", low):
            found.append(sample)
    found.extend(
        _find_phrases(
            text,
            (
                r"\b((?:agricultural|environmental|clinical)\s+water\s+samples?)\b",
                r"\b((?:water|soil|air|blood)\s+samples?)\b",
                r"\b(adults with [^?!.]{3,60})",
                r"\b((?:rural|urban) (?:clinics|households|schools|communities))",
                r"\b(households)\b",
            ),
        )
    )
    return found


def _looks_like_alternative_samples(values: list[str]) -> bool:
    keys = {_key(value) for value in values}
    matrices = {
        "stormwater",
        "seawater",
        "wastewater",
        "groundwater",
        "freshwater",
        "drinking water",
        "river",
        "lake",
        "soil",
        "blood",
    }
    hits = {key for key in keys if any(matrix in key for matrix in matrices)}
    return len(hits) >= 2


def _finalize(context: ResearchContext) -> ResearchContext:
    context.unknown_fields = [
        name for name in _SLOT_NAMES if getattr(context, name).status == "unknown"
    ]
    context.conflict_fields = [
        name for name in _SLOT_NAMES if getattr(context, name).status == "conflicting"
    ]
    prompts: list[str] = []
    for name in context.conflict_fields:
        slot: ContextSlot = getattr(context, name)
        joined = " or ".join(slot.values)
        prompts.append(
            f"The {name.replace('_', ' ')} field currently has conflicting values: "
            f"{joined}. Which one should this project use?"
        )
    context.clarification_prompts = prompts
    context.needs_clarification = bool(prompts)
    return context


def _discovered_concepts(text: str, intent: ResearchIntent, negated: set[str]) -> list[str]:
    concepts: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        key = _key(item)
        if len(key) < 3 or key in seen or key in _STOP_CONCEPTS or _is_negated(item, negated):
            return
        seen.add(key)
        concepts.append(key)

    for term in intent.search_terms:
        _add(term)
    for method in intent.methods_named:
        _add(method)
    for sensor in intent.sensors_or_technologies:
        _add(sensor)
    for match in re.finditer(
        r"\b[A-Za-z][A-Za-z0-9\-]{2,}(?:\s+[A-Za-z][A-Za-z0-9\-]{2,}){0,3}\b",
        text,
    ):
        phrase = match.group(0)
        if phrase.lower() in _STOP_CONCEPTS:
            continue
        if any(token.lower() in _STOP_CONCEPTS for token in phrase.split() if len(token) < 4):
            continue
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
    provenance: Provenance = "explicit",
) -> ResearchContext:
    """Extract an open research context. Unstated slots remain unknown."""
    parsed = intent or parse_research_intent(
        message, idea=idea, history=history, domain_hint=domain_hint
    )
    text = _full_text(message, idea, history)
    clauses = _clauses(text) or [text]
    negated = _negated_terms(text)

    questions = [clause for clause in clauses if clause.endswith("?")]
    if not questions:
        questions = [item for item in parsed.research_questions if item.endswith("?")]

    objectives: list[str] = []
    hypotheses: list[str] = []
    independent: list[str] = []
    dependent: list[str] = []
    populations: list[str] = []
    sources: list[str] = []
    methods: list[str] = []
    instruments: list[str] = []
    datasets: list[str] = []
    protocols: list[str] = []
    metrics: list[str] = []
    ethics: list[str] = []
    constraints: list[str] = []

    for clause in clauses:
        objectives.extend(
            _find_phrases(
                clause,
                (
                    r"\b(?:objective|aim|goal)\s+(?:is\s+)?(?:to\s+)?([^?!.]{8,120})",
                    r"\bI want to\s+([^?!.]{8,120})",
                ),
            )
        )
        hypotheses.extend(
            _find_phrases(
                clause,
                (r"\bhypothes[ie]s(?:is)?\s*(?:is|:)?\s*([^?!.]{8,140})",),
            )
        )
        independent.extend(
            _clip_capture(item)
            for item in _find_phrases(
                clause,
                (
                    r"\beffect of\s+([^?!.]{3,80}?)\s+on\s+",
                    r"\bindependent variable[s]?\s*(?:is|:)?\s*([^?!.]{3,80})",
                ),
            )
        )
        dependent.extend(
            _clip_capture(item)
            for item in _find_phrases(
                clause,
                (
                    r"\beffect of\s+[^?!.]{3,80}?\s+on\s+([^?!.]{3,80})",
                    r"\bdependent variable[s]?\s*(?:is|:)?\s*([^?!.]{3,80})",
                ),
            )
        )
        populations.extend(_extract_populations_and_samples(clause))
        sources.extend(
            _find_phrases(
                clause,
                (
                    r"\b(archival newspapers?)",
                    r"\b(primary sources?)",
                    r"\b(interviews?)",
                    r"\b(legal judgments?)",
                    r"\busing\s+(archival [^?!.]{3,40})",
                ),
            )
        )
        methods.extend(_find_phrases(clause, _METHOD_PATTERNS))
        instruments.extend(_find_phrases(clause, _INSTRUMENT_PATTERNS))
        datasets.extend(_named_datasets(clause))
        protocols.extend(
            _find_phrases(
                clause,
                (
                    r"\b(\d+\s*-?\s*week [^?!.]{3,40})",
                    r"\b(held-out [^?!.]{3,40})",
                    r"\b(difference-in-differences)\b",
                ),
            )
        )
        metrics.extend(_METRIC_PATTERN.findall(clause))
        ethics.extend(_ETHICS_PATTERN.findall(clause))
        constraints.extend(_other_constraints(clause))

    # Reuse the explicit feasibility constraints from the intent parser. A vague
    # request about a budget is not itself a known constraint; normalize the
    # affirmative low-cost aliases through the existing clause extraction.
    constraints.extend(
        item for item in parsed.technical_constraints
        if item not in {"budget", "cheap", "low cost", "low-cost"}
    )
    if parsed.budget == "zero budget":
        constraints.append(parsed.budget)
    methods.extend(parsed.methods_named)
    instruments.extend(parsed.sensors_or_technologies)
    methods = _filter_negated(methods, negated)
    instruments = _filter_negated(instruments, negated)
    populations = _filter_negated(populations, negated)

    from .doi_verify import intent_targets

    targets = [
        target
        for target in sorted(intent_targets(parsed))
        if target.lower() in text.lower() and not _is_negated(target, negated)
    ]

    sample_conflict = _looks_like_alternative_samples(populations) and not _CORRECTION.search(
        text
    )
    sample_slot = _slot_from_items(
        _explicit_items(populations, provenance=provenance, source_text=text[:180]),
        conflicting=sample_conflict,
    )

    context = ResearchContext(
        problem=_slot(parsed.problem_statement, provenance=provenance, source_text=text[:180]),
        objective=_slot(objectives, provenance=provenance),
        questions=_slot(questions, provenance=provenance),
        hypotheses=_slot(hypotheses, provenance=provenance),
        independent_variables=_slot(independent, provenance=provenance),
        dependent_variables=_slot(dependent, provenance=provenance),
        targets=_slot(targets, provenance=provenance),
        sample_or_population=sample_slot,
        sources_or_corpus=_slot(sources, provenance=provenance),
        methods=_slot(methods, provenance=provenance),
        instruments=_slot(instruments, provenance=provenance),
        datasets=_slot(datasets, provenance=provenance),
        protocols=_slot(protocols, provenance=provenance),
        metrics=_slot(metrics, provenance=provenance),
        constraints=_slot(constraints, provenance=provenance),
        ethics=_slot(ethics, provenance=provenance),
        discovered_concepts=_discovered_concepts(text, parsed, negated),
    )
    return _finalize(context)


def coerce_research_context(raw: Any) -> ResearchContext | None:
    if raw is None:
        return None
    if isinstance(raw, ResearchContext):
        return raw
    if not isinstance(raw, dict) or not raw:
        return None
    try:
        context = ResearchContext.model_validate(raw)
    except Exception:
        return None
    return _finalize(context)


def _tokens(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", _key(text)) if token}


def _keys_overlap(left_key: str, right_key: str) -> bool:
    if left_key == right_key:
        return True
    left_tokens = _tokens(left_key)
    right_tokens = _tokens(right_key)
    if not left_tokens or not right_tokens:
        return False
    # Whole-token containment only. Character substrings such as water/seawater
    # are different matrices, not the same stored value.
    return left_tokens <= right_tokens or right_tokens <= left_tokens


def _values_overlap(left: ContextSlot, right: ContextSlot) -> bool:
    left_keys = {_key(value) for value in left.values}
    right_keys = {_key(value) for value in right.values}
    if not left_keys or not right_keys:
        return False
    if left_keys == right_keys:
        return True
    return any(
        _keys_overlap(left_key, right_key)
        for left_key in left_keys
        for right_key in right_keys
    )


def _is_generic_water_sample(value: str) -> bool:
    return bool(_GENERIC_WATER_SAMPLE.match(_key(value)))


def _has_specific_water_matrix(slot: ContextSlot) -> bool:
    return any(_SPECIFIC_WATER_MATRIX.search(value or "") for value in slot.values)


def _is_generic_water_slot(slot: ContextSlot) -> bool:
    return bool(slot.values) and all(_is_generic_water_sample(value) for value in slot.values)


def _refined_sample_slot(previous: ContextSlot, incoming: ContextSlot) -> ContextSlot | None:
    """Keep or adopt a specific water matrix instead of a generic water value."""
    if _is_generic_water_slot(previous) and _has_specific_water_matrix(incoming):
        specific = [
            item
            for item in (incoming.items or [])
            if _SPECIFIC_WATER_MATRIX.search(item.value or "")
        ]
        if not specific:
            specific = [
                ContextValue(value=value, provenance="explicit")
                for value in incoming.values
                if _SPECIFIC_WATER_MATRIX.search(value or "")
            ]
        return _slot_from_items(specific) if specific else incoming
    if _has_specific_water_matrix(previous) and _is_generic_water_slot(incoming):
        return previous
    return None


def _is_correction_message(message: str) -> bool:
    text = (message or "").strip()
    if not text or "?" in text:
        return False
    return bool(_CORRECTION.search(text))


def _removed_by_negation(slot: ContextSlot, negated: set[str]) -> ContextSlot:
    kept = [item for item in slot.items if not _is_negated(item.value, negated)]
    if not kept and slot.values:
        kept = [
            ContextValue(value=value, provenance="explicit")
            for value in slot.values
            if not _is_negated(value, negated)
        ]
    return _slot_from_items(kept)


def merge_research_context(
    prior: ResearchContext | None,
    incoming: ResearchContext,
    message: str = "",
) -> ResearchContext:
    """Keep established values, apply explicit corrections, and surface conflicts."""
    if prior is None:
        return _finalize(incoming.model_copy(deep=True))

    correction = _is_correction_message(message or "")
    additive = bool(_ADDITIVE.search(message or ""))
    negated = _negated_terms(message or "")
    merged = prior.model_copy(deep=True)

    for name in _SLOT_NAMES:
        previous: ContextSlot = getattr(merged, name)
        nxt: ContextSlot = getattr(incoming, name)
        previous = _removed_by_negation(previous, negated)
        nxt = _removed_by_negation(nxt, negated)

        if nxt.status == "unknown":
            setattr(merged, name, previous if previous.status != "unknown" else nxt)
            continue
        if previous.status == "unknown":
            setattr(merged, name, nxt)
            continue
        if nxt.status == "conflicting" or previous.status == "conflicting":
            if correction and nxt.status != "unknown":
                setattr(merged, name, nxt)
            else:
                combined = _slot_from_items(
                    [*previous.items, *nxt.items]
                    or [
                        ContextValue(value=value, provenance="conflicting")
                        for value in [*previous.values, *nxt.values]
                    ],
                    conflicting=True,
                )
                setattr(merged, name, combined)
            continue
        if correction:
            setattr(merged, name, nxt)
            continue
        refined = (
            _refined_sample_slot(previous, nxt)
            if name == "sample_or_population"
            else None
        )
        if refined is not None:
            setattr(merged, name, refined)
            continue
        if _values_overlap(previous, nxt):
            preferred = previous if previous.status == "known" else nxt
            if nxt.status == "known" and previous.status == "inferred":
                preferred = nxt
            setattr(merged, name, preferred)
            continue
        if name in _MULTI_VALUE_SLOTS or additive:
            setattr(
                merged,
                name,
                _slot_from_items([*previous.items, *nxt.items]),
            )
            continue
        setattr(
            merged,
            name,
            _slot_from_items(
                [*previous.items, *nxt.items]
                or [
                    ContextValue(value=value, provenance="conflicting")
                    for value in [*previous.values, *nxt.values]
                ],
                conflicting=True,
            ),
        )

    if incoming.discovered_concepts:
        seen = {item.lower() for item in merged.discovered_concepts}
        for concept in incoming.discovered_concepts:
            if concept.lower() not in seen and not _is_negated(concept, negated):
                merged.discovered_concepts.append(concept)
                seen.add(concept.lower())
    merged.discovered_concepts = [
        concept
        for concept in merged.discovered_concepts
        if not _is_negated(concept, negated)
    ][:16]
    return _finalize(merged)


def fill_unknowns_from_artifact(
    current: ResearchContext,
    artifact: ResearchContext,
) -> ResearchContext:
    """Copy approved-artifact values into unknown slots only."""
    filled = current.model_copy(deep=True)
    for name in _SLOT_NAMES:
        slot: ContextSlot = getattr(filled, name)
        source: ContextSlot = getattr(artifact, name)
        if slot.status != "unknown" or source.status == "unknown":
            continue
        items = [
            ContextValue(
                value=item.value,
                provenance="extracted_artifact",
                source_text=item.source_text,
            )
            for item in (source.items or [])
        ]
        if not items:
            items = [
                ContextValue(value=value, provenance="extracted_artifact")
                for value in source.values
            ]
        setattr(filled, name, _slot_from_items(items))
    return _finalize(filled)


def resolve_research_context(
    message: str,
    *,
    idea: str = "",
    history: list[str] | None = None,
    domain_hint: str | None = None,
    intent: ResearchIntent | None = None,
    prior_context: Any = None,
    artifact_text: str | None = None,
) -> ResearchContext:
    """Extract, merge with stored project context, and preserve prior facts."""
    prior = coerce_research_context(prior_context)
    # Once project context exists, later turns must not re-extract superseded
    # values from the original idea or missing conversation history.
    use_history = None if prior is not None else history
    use_idea = "" if prior is not None else idea
    extracted = parse_research_context(
        message,
        idea=use_idea,
        history=use_history,
        domain_hint=domain_hint,
        intent=intent if prior is None else None,
    )
    artifact = None
    if artifact_text and artifact_text.strip():
        artifact = parse_research_context(
            artifact_text,
            provenance="extracted_artifact",
        )
    if prior is None:
        if artifact is not None:
            extracted = fill_unknowns_from_artifact(extracted, artifact)
        return extracted
    merged = merge_research_context(prior, extracted, message)
    # Approved artifacts may fill remaining unknown slots, but must not
    # reintroduce superseded values over an established project context.
    if artifact is not None:
        merged = fill_unknowns_from_artifact(merged, artifact)
    return merged


def format_research_context_for_prompt(context: ResearchContext) -> str:
    """Student-prompt block. Unknown slots stay labeled unknown."""
    lines = [
        "RESEARCH CONTEXT (project facts with provenance):",
        "Do not invent values for unknown fields. Do not force a laboratory, "
        "clinical, or engineering template onto a field that did not name those concepts.",
        "Treat inferred values as tentative. If a field is conflicting, ask the student "
        "to choose and do not treat both values as simultaneously valid.",
    ]
    for name in _SLOT_NAMES:
        slot: ContextSlot = getattr(context, name)
        if slot.status == "unknown":
            lines.append(f"- {name}: unknown")
            continue
        rendered = []
        items = slot.items or [
            ContextValue(value=value, provenance="explicit") for value in slot.values
        ]
        for item in items:
            rendered.append(f"{item.value} [{item.provenance}]")
        label = slot.status
        lines.append(f"- {name} ({label}): {'; '.join(rendered)}")
    if context.discovered_concepts:
        lines.append("- discovered_concepts: " + "; ".join(context.discovered_concepts))
    else:
        lines.append("- discovered_concepts: unknown")
    if context.needs_clarification:
        lines.append("- needs_clarification: yes")
        for prompt in context.clarification_prompts:
            lines.append(f"- clarification: {prompt}")
    return "\n".join(lines)


def context_as_dict(context: ResearchContext) -> dict[str, Any]:
    return context.model_dump()
