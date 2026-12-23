"""Structured student intent for Idea Analyst retrieval and coaching."""

from __future__ import annotations

import re
from typing import Iterable

from pydantic import BaseModel, Field


class ResearchIntent(BaseModel):
    domain: str
    problem_statement: str
    user_intent: str
    research_questions: list[str] = Field(default_factory=list)
    technical_constraints: list[str] = Field(default_factory=list)
    budget: str | None = None
    timeline: str | None = None
    dataset_requirements: list[str] = Field(default_factory=list)
    requested_sections: list[str] = Field(default_factory=list)
    search_terms: list[str] = Field(default_factory=list)
    sensors_or_technologies: list[str] = Field(default_factory=list)
    methods_named: list[str] = Field(default_factory=list)
    exploratory: bool = False


_GREETING = re.compile(
    r"^(?:hey|hi|hello|dear|good\s+(?:morning|afternoon|evening)|please)\b[\s,!.:-]*",
    re.I,
)
_PANIC = re.compile(
    r"\b(?:i panicked(?: a bit)?|my guide said|this idea is too thin)\b[^.?!]*[.?!]?",
    re.I,
)
# Negation / off-topic disclaimers must not become search terms (e.g. "soil"/"farm").
_NEGATE_TOPIC = re.compile(
    r"\b(?:don'?t|do not|never)\s+(?:turn\s+this\s+into|make\s+this(?:\s+into)?|"
    r"convert\s+this(?:\s+into)?)\s+[^.?!]*[.?!]?",
    re.I,
)
# Only remove clearly contrasted alternatives from retrieval context. Do not
# treat every "not" as a topic rejection (e.g. "not enough data", "not only").
_CONTRAST = re.compile(
    r"\b(?:rather than|instead of)\s+[^,.?!;]+"
    r"|(?<=,)\s*not\s+(?!(?:only|just|necessarily|sure|enough)\b)[^,.?!;]+"
    r"|(?P<choice>\b(?:want to|focus on|study)\b[^,.?!;]+?)\s+not\s+"
    r"(?!(?:only|just|necessarily|sure|enough)\b)[^,.?!;]+",
    re.I,
)
# A complete, explicitly contrasted topic choice should lead retrieval even
# when the original project idea and previous turns describe the old topic.
_TOPIC_CHOICE = re.compile(
    r"\b(?:want to (?:study|research|work on|do)|focus on|"
    r"switch(?: my topic)? to)\b",
    re.I,
)
_DATA_REQUEST = re.compile(
    r"\b(?:how|where)\b[^.!?]{0,70}\b(?:get|find|download|access|collect|obtain)\b"
    r"[^.!?]{0,40}\bdata\b",
    re.I,
)
_COUNT = r"(?P<duration>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_UNIT = r"(?P<unit>days?|weeks?|months?)"
_DURATION = re.compile(
    r"\b(?:only|just|within|in the next|over|across|in|next|have|got|finish in|complete in|"
    r"deadline(?: is)?(?: in)?|(?:do|finish|complete|build)\s+(?:it|this|the project)\s+in)\s+(?:only\s+)?"
    rf"{_COUNT}\s*[- ]?\s*{_UNIT}\b",
    re.I,
)
# Fallback for "8-week project" / "12 weeks" without a prefix. "for 3 weeks"
# is an experimental span, not a deadline, so it is stripped first.
_BARE_DURATION = re.compile(
    rf"(?<!\d){_COUNT}\s*[- ]?\s*{_UNIT}\b",
    re.I,
)
_FOR_DURATION = re.compile(
    rf"\bfor\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    rf"\s*[- ]?\s*(?:days?|weeks?|months?)\b",
    re.I,
)
_TWO_WEEK = re.compile(
    r"\b(?:next\s+)?two\s*-?\s*weeks?\b|(?<!\d)2\s*-?\s*weeks?\b",
    re.I,
)
_RESOURCE_DURATION = re.compile(
    r"\b(?:no (?:money|budget|funding)|zero[- ](?:budget|cost|funding))"
    r"\s*(?:,|and)\s*(?P<duration>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"\s*[- ]?\s*(?P<unit>days?|weeks?|months?)\b",
    re.I,
)
_RESOURCE_LIST = re.compile(
    r"\b(?:i (?:have|only have)|all i have is)\s+(?:only\s+)?(?:my\s+)?"
    r"[^.!?;]{1,80}?(?=,\s*(?:no (?:money|budget|funding)|zero[- ]budget))",
    re.I,
)
_ZERO_BUDGET = re.compile(
    r"\b(?:no (?:money|budget|funding)|zero[- ](?:budget|cost|funding)|"
    r"budget(?: of| is|:)?\s*(?:₹|rs\.?|usd|inr|\$)?\s*0(?![\d.,]))\b",
    re.I,
)
# Explicit topic resets are distinct from changing a method for the same topic.
_TOPIC_RESET = re.compile(
    r"\b(?:switch|change|move)\s+(?:my |the )?(?:research |project )?topic\s+to\b"
    r"|\bnew (?:research |project )?topic\s*:",
    re.I,
)
# Currency or explicit budget wording prevents numerical scientific targets
# (e.g. error under 5 mg/L) from being interpreted as spending constraints.
_MONEY = r"(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)"
_AMOUNT = r"\d[\d,]*(?:\.\d+)?"
_BUDGET_AMOUNT = re.compile(
    rf"\b(?:budget(?:\s+(?:of|is))?\s*:?|(?:i (?:can|could)|we can) spend|"
    rf"(?:can|could) afford)\s*(?:{_MONEY}\s*)?{_AMOUNT}(?:\s*(?:rupees|dollars|inr|usd))?"
    rf"|\b(?:under|below|less than|up to)\s*{_MONEY}\s*{_AMOUNT}"
    rf"|\b(?:under|below|less than|up to)\s*{_AMOUNT}\s*(?:rupees|dollars|inr|usd)\b",
    re.I,
)
_RESOURCE_ONLY = re.compile(
    r"\b(?:i (?:only have|have only|have access to)|all i have is|i have)\s+(?:my |a )?"
    r"(?:laptop|phone|smartphone|computer|pc|tablet|free colab|google colab)"
    r"(?:\s*(?:,|and|&)\s*(?:my |a )?(?:laptop|phone|smartphone|computer|pc|tablet|free colab|google colab))*\b",
    re.I,
)
_NO_RESOURCE = re.compile(r"\bno (?:gpu|internet|lab access|laboratory access|hardware|sensors?)\b", re.I)

# Detect an invitation to choose a research direction, not a defined task.
_EXPLORATION = re.compile(
    r"\b(?:something (?:with|in|using|related to|about)|"
    r"(?:give|suggest|recommend)(?: me)? (?:some |a few )?(?:research |project )?ideas|"
    r"what (?:can|should) i (?:research|study|work on|do)|"
    r"(?:don'?t|do not) know (?:what|which) (?:to|idea|topic|project))\b",
    re.I,
)
_SHORT_NOISE = frozenset(
    "am an as at be by do go he if im in is it me my no of oh ok on or so to up us we".split()
)


def _technology_mentioned(text: str, term: str) -> bool:
    """Require complete tokens, including short scientific symbols."""
    return bool(re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text, re.I))


def _short_technical_token(word: str, key: str) -> bool:
    # Keep new/unknown acronyms and symbols without a discipline-specific list.
    return len(key) == 2 and (key not in _SHORT_NOISE or word.isupper())


_STOP = frozenset(
    """
    about after again also been being both could does doing each from have having
    here into just more most only other over same some such than that their them
    then there these they this those through under until very were what when where
    which while will with would your you are was the and for not but want build
    using compare against reference student project please coach mentor help stay
    tell plain words should actually already something close numbers reported
    which can start next weeks week two timeline free data datasets dataset
    papers paper literature previous accuracy method methods keep each produced
    abstract number say verify full text write research implement question
    questions give also don't dont turn into stay on
    hey hi hello dear please our show guide panicked thin idea ping even sure
    watch when goes bad wardens warden
    study did don cite has project final-year b.tech btech projects make know how get read
    different existing suggest recommend ideas topics topic choose interested interest confused like actually
    """.split()
)

_SECTION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "literature",
        (
            "paper",
            "papers",
            "literature",
            "prior work",
            "related work",
            "citation",
            "citations",
            "references",
            "doi",
            "already did",
            "already done",
        ),
    ),
    (
        "datasets",
        (
            "dataset",
            "datasets",
            "data set",
            "data sets",
            "free data",
            "public data",
            "open data",
            "where can i get data",
            "data i can start",
            "data to start",
        ),
    ),
    (
        "timeline",
        (
            "timeline",
            "schedule",
            "how long",
            "week by week",
            "two-week",
            "two week",
            "next two weeks",
            "next 2 weeks",
            "in two weeks",
            "semester plan",
            "deadline",
            "next two week",
        ),
    ),
    (
        "evaluation",
        (
            "accuracy",
            "evaluate",
            "evaluation",
            "metric",
            "metrics",
            "rmse",
            "mae",
            "f1",
            "validation",
            "numbers they reported",
            "what numbers",
            "how good",
        ),
    ),
    (
        "methods",
        (
            "method",
            "methods",
            "algorithm",
            "which model",
            "compare models",
            "which methods",
            "architecture",
            "baseline",
            "produced it",
        ),
    ),
    (
        "implement",
        (
            "implement",
            "how do i start",
            "steps",
            "build this",
            "prototype",
            "what i should do",
            "what should i do",
            "action plan",
        ),
    ),
    ("novelty", ("novel", "novelty", "contribution", "unique")),
    ("ethics", ("ethic", "consent", "privacy", "permission")),
    ("hardware", ("hardware", "microcontroller", "esp32", "arduino", "sensor")),
    ("writing", ("write an abstract", "write a title", "thesis statement")),
    ("explain", ("what is", "explain", "difference between", "how does")),
    ("compare", ("compare", "versus", " vs ", "which is better")),
    ("results", ("my result", "i got", "my model", "overfit")),
    ("reviewer", ("reviewer", "review comment", "response to reviewer")),
)

_TECH = (
    "sensor",
    "sensors",
    "probe",
    "camera",
    "imu",
    "ppg",
    "ecg",
    "arduino",
    "esp32",
    "raspberry",
    "microcontroller",
    "lora",
    "turbidity",
    "ph",
    "capacitive",
    "pm2.5",
    "accelerometer",
    "wearable",
)

_METHODS = (
    "decision tree",
    "random forest",
    "xgboost",
    "neural network",
    "cnn",
    "lstm",
    "svm",
    "regression",
    "calibration",
    "machine learning",
)


def _norm(text: str) -> str:
    low = (text or "").lower()
    low = low.replace("’", "'").replace("–", "-").replace("—", "-")
    low = re.sub(r"\s+", " ", low).strip()
    return low


def _strip_openers(text: str) -> str:
    lines = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        line = _GREETING.sub("", line).strip()
        line = _PANIC.sub(" ", line).strip()
        line = _NEGATE_TOPIC.sub(" ", line).strip()
        if line:
            lines.append(line)
    cleaned = " ".join(lines)
    cleaned = _NEGATE_TOPIC.sub(" ", cleaned)
    cleaned = _CONTRAST.sub(lambda match: match.group("choice") or " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or (text or "").strip()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _problem_statement(text: str) -> str:
    cleaned = _strip_openers(text)
    kept: list[str] = []
    for sentence in _sentences(cleaned):
        low = sentence.lower()
        if low.startswith(("can you", "please", "also what", "what papers")):
            # Keep the research content even when the sentence is a request.
            if not any(
                token in low
                for token in ("sensor", "monitor", "detect", "predict", "classif", "calibrat", "measure")
            ) and len(sentence.split()) < 8:
                continue
        kept.append(sentence)
    statement = " ".join(kept).strip() or cleaned
    return statement[:800]


def _terms(text: str) -> list[str]:
    cleaned = _strip_openers(text or "")
    # Constraints describe feasibility, not the research target.
    cleaned = _TOPIC_RESET.sub(" ", cleaned)
    cleaned = _RESOURCE_LIST.sub(" ", cleaned)
    cleaned = _RESOURCE_ONLY.sub(" ", cleaned)
    cleaned = _NO_RESOURCE.sub(" ", cleaned)
    cleaned = _BUDGET_AMOUNT.sub(" ", cleaned)
    cleaned = _RESOURCE_DURATION.sub(" ", cleaned)
    cleaned = _ZERO_BUDGET.sub(" ", cleaned)
    cleaned = _DURATION.sub(" ", cleaned)
    words = re.findall(r"[A-Za-z][A-Za-z0-9.+/-]{1,}", cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for word in words:
        key = word.lower().strip(".-")
        if (len(key) < 3 and not _short_technical_token(word, key)) or key in _STOP or key in seen:
            continue
        seen.add(key)
        out.append(key)
        if len(out) >= 16:
            break
    return out


def intent_fingerprint(intent: ResearchIntent) -> str:
    """Stable key for the cleaned search context (same ask → same plan)."""
    parts = [
        " ".join(intent.search_terms[:12]),
        " ".join(intent.sensors_or_technologies[:6]),
        " ".join(intent.methods_named[:6]),
        " ".join(sorted(intent.requested_sections)),
    ]
    return re.sub(r"\s+", " ", " | ".join(parts)).strip().lower()[:240]


def _has_any(text: str, phrases: Iterable[str]) -> bool:
    return any(phrase in text for phrase in phrases)


def _duration_match(text: str) -> re.Match[str] | None:
    match = _DURATION.search(text or "") or _RESOURCE_DURATION.search(text or "")
    if match:
        return match
    stripped = _FOR_DURATION.sub(" ", text or "")
    return _BARE_DURATION.search(stripped)


def parse_research_intent(
    message: str,
    *,
    idea: str = "",
    history: Iterable[str] | None = None,
    domain_hint: str | None = None,
) -> ResearchIntent:
    """Build one intent from the full idea, message, and recent student text."""
    history = list(history or [])
    chunks = list(dict.fromkeys([idea or "", message or ""]))
    if history:
        chunks.extend(str(item) for item in history if item and str(item) not in chunks)
    full = "\n".join(part for part in chunks if part and part.strip())
    low = _norm(full)
    # Recent user turns supersede the original seed when they explicitly change
    # topics. Keep budget and timing in full context, independent of topic.
    ordered = list(dict.fromkeys([idea or "", *(history or []), message or ""]))
    ordered = [str(part) for part in ordered if part and str(part).strip()]
    # If the latest message repeats a prior turn, it is still the latest turn.
    ordered = [part for part in ordered if part != message] + [message or ""]
    topic_start = 0
    for index, part in enumerate(ordered):
        if _TOPIC_RESET.search(part) or (_TOPIC_CHOICE.search(part) and _CONTRAST.search(part)):
            topic_start = index
    retrieval_text = "\n".join(ordered[topic_start:])
    problem = _problem_statement(retrieval_text)
    terms = _terms(problem + " " + _strip_openers(retrieval_text))

    sections: list[str] = []
    latest = _norm(message or idea)
    for name, phrases in _SECTION_GROUPS:
        if _has_any(latest, phrases) and name not in sections:
            sections.append(name)
    if _DATA_REQUEST.search(message or "") and "datasets" not in sections:
        sections.append("datasets")
    duration = next(
        (match for part in reversed(ordered) if (match := _duration_match(part))),
        None,
    )
    if _duration_match(message or "") and "timeline" not in sections:
        sections.append("timeline")
    if _TWO_WEEK.search(latest) and "timeline" not in sections:
        sections.append("timeline")
    if not sections:
        sections.append("direct")

    questions = [
        sentence
        for sentence in _sentences(full)
        if sentence.endswith("?") or sentence.lower().startswith(("what ", "how ", "which ", "why "))
    ][:6]

    constraints: list[str] = []
    for needle in ("low-cost", "low cost", "cheap", "no gpu", "offline", "on-device", "budget"):
        if needle in low:
            constraints.append(needle)

    resources = next((match for part in reversed(ordered)
                      if (match := _RESOURCE_LIST.search(part) or _RESOURCE_ONLY.search(part))), None)
    if resources:
        constraints.append(resources.group(0))
    for match in _NO_RESOURCE.finditer(full):
        value = match.group(0).lower()
        if value not in constraints:
            constraints.append(value)

    budget = None
    for part in reversed(ordered):
        candidates = [(m.start(), "zero budget") for m in _ZERO_BUDGET.finditer(part)]
        candidates.extend((m.start(), _norm(m.group(0))) for m in _BUDGET_AMOUNT.finditer(part)
                          if not _ZERO_BUDGET.search(m.group(0)))
        if candidates:
            budget = max(candidates)[1]
            break
    if budget == "zero budget":
        constraints.append("zero budget")
    elif budget is None and any(word in low for word in ("cheap", "low-cost", "low cost")):
        budget = "low-cost"

    timeline = None
    if duration:
        count = duration.group("duration").lower()
        unit = duration.group("unit").lower().rstrip("s")
        if count == "2" and unit == "week":
            count = "two"  # preserve existing timeline contract
        timeline = f"{count} {unit if count in ('1', 'one') else unit + 's'}"
    elif _TWO_WEEK.search(low):
        timeline = "two weeks"
    elif "semester" in low:
        timeline = "semester"
    elif "timeline" in low or "schedule" in low:
        timeline = "requested"

    dataset_requirements: list[str] = []
    if "datasets" in sections:
        dataset_requirements.append("public or free data matching this problem")
        dataset_requirements.append("student-collected measurements where public data is not enough")

    asked = _norm(_strip_openers(retrieval_text))
    sensors = [term for term in terms if any(_technology_mentioned(term, tech) for tech in _TECH)]
    for tech in _TECH:
        if _technology_mentioned(asked, tech) and tech not in sensors:
            sensors.append(tech)

    methods = [name for name in _METHODS if _technology_mentioned(asked, name)]
    domain = (domain_hint or "").strip()
    if not domain:
        domain = " ".join(terms[:4]) or "general"

    exploratory = bool(
        _EXPLORATION.search(message or "")
        and len(terms) <= 4
        and not sensors
        and not methods
        and not set(sections).intersection({"literature", "datasets", "evaluation", "methods", "implement"})
    )
    if exploratory:
        user_intent = "explore candidate research directions"
    elif "datasets" in sections or "literature" in sections:
        user_intent = "research coaching with prior work"
    elif "timeline" in sections:
        user_intent = "planning"
    elif "explain" in sections:
        user_intent = "explanation"
    else:
        user_intent = "direct answer"

    return ResearchIntent(
        domain=domain[:120],
        problem_statement=problem,
        user_intent=user_intent,
        research_questions=questions,
        technical_constraints=constraints,
        budget=budget,
        timeline=timeline,
        dataset_requirements=dataset_requirements,
        requested_sections=sections,
        search_terms=terms,
        sensors_or_technologies=sensors[:8],
        methods_named=methods,
        exploratory=exploratory,
    )


def intent_kinds(intent: ResearchIntent) -> list[str]:
    """Map structured sections onto the existing coaching kind names."""
    mapping = {
        "literature": "literature",
        "datasets": "datasets",
        "timeline": "timeline",
        "evaluation": "evaluation",
        "methods": "methods",
        "implement": "implement",
        "novelty": "novelty",
        "ethics": "ethics",
        "hardware": "hardware",
        "writing": "writing",
        "explain": "explain",
        "compare": "compare",
        "results": "results",
        "reviewer": "reviewer",
        "direct": "direct",
    }
    kinds: list[str] = []
    if any(name in intent.requested_sections for name in ("literature", "implement", "methods")):
        if "literature" in intent.requested_sections or "implement" in intent.requested_sections:
            kinds.append("paper")
    for name in intent.requested_sections:
        kind = mapping.get(name)
        if kind and kind not in kinds:
            kinds.append(kind)
    return kinds or ["direct"]


def plan_search_queries(intent: ResearchIntent) -> list[str]:
    """Search variations from the full structured context, not the first line."""
    core_terms = list(dict.fromkeys(intent.search_terms[:10] + intent.sensors_or_technologies[:6]))
    terms = " ".join(core_terms).strip()
    if not terms:
        return []
    problem = " ".join(core_terms[:8]).strip() or _strip_openers(intent.problem_statement)[:160]
    sensors = " ".join(intent.sensors_or_technologies[:6]).strip()
    methods = " ".join(intent.methods_named[:4]).strip()
    # Problem and sensor queries first so the fetch budget is not spent on greetings.
    queries = [
        problem,
        f"{sensors} {problem}".strip() if sensors else "",
        f"{problem} {methods}".strip() if methods else f"{terms} methods".strip(),
        f"{terms} evaluation accuracy".strip(),
        f"{terms} dataset".strip(),
        f"{terms} limitations".strip(),
        f"{terms} research".strip(),
    ]
    out: list[str] = []
    seen: set[str] = set()
    for query in queries:
        key = re.sub(r"\s+", " ", query).strip().lower()
        if len(key) < 8 or key in seen:
            continue
        if any(noise in key.split() for noise in ("hey", "hi", "hello")):
            continue
        seen.add(key)
        out.append(re.sub(r"\s+", " ", query).strip()[:180])
    return out


def search_context_from_intent(intent: ResearchIntent) -> str:
    """Compact search blob for providers: problem + sensors, no greeting title noise."""
    bits = [
        intent.problem_statement,
        " ".join(intent.search_terms[:12]),
        " ".join(intent.sensors_or_technologies[:6]),
        " ".join(intent.methods_named[:4]),
    ]
    return re.sub(r"\s+", " ", " ".join(bit for bit in bits if bit)).strip()[:500]
