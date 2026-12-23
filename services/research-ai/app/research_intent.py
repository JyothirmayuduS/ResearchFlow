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
    r"convert\s+this(?:\s+into)?)\s+[^.?!]*[.?!]?"
    r"|\b(?:i\s+)?(?:don'?t|do not)\s+want(?:\s+to)?\s+[^,.?!;]*[,.?!;]?"
    r"|\bnot\s+another\s+[^.?!]*[.?!]?",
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
    r"[^.!?]{0,40}\bdata\b"
    r"|\b(?:what|which)\b[^.!?]{0,45}\bdata\b[^.!?]{0,35}"
    r"\b(?:should|can|could|do)\s+(?:i|we)\s+(?:use|get|find|download|collect|access|obtain)\b",
    re.I,
)
_DURATION = re.compile(
    r"\b(?:only|just|within|in the next|next|have|got|finish in|complete in|"
    r"deadline(?: is)?(?: in)?|(?:do|finish|complete|build)\s+(?:it|this|the project)\s+in)\s+(?:only\s+)?"
    r"(?P<duration>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"\s*[- ]?\s*(?P<unit>days?|weeks?|months?)\b",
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
    r"\b(?:i (?:still )?(?:only have|have only|have access to|have)|all i have is)\s+(?:just |only )?(?:my |a )?"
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
    here into just more most only other over same some such than that their them now still
    then there these they this those through under until very were what when where
    which while will with would your you are was the and for not but want build
    during
    using compare against reference student project please coach mentor help stay
    tell plain words should actually already something close numbers reported
    which can start next weeks week two timeline free data datasets dataset
    papers paper literature previous accuracy method methods keep each produced
    abstract number say verify full text write research implement question
    questions give also don't dont turn into stay on
    hey hi hello dear please our show guide panicked thin idea ping even sure
    watch when goes bad wardens warden
    study did don cite has project final-year b.tech btech projects make know how get read different existing suggest recommend ideas topics topic choose interested interest confused like actually
    develop objective analyse analyze thoroughly identify recommend provide
    improve compared conventional include system estimation actual problem
    find closely related compare existing reported possible gaps feasible
    experimental limitations risks undergraduate final-year evidence-based
    estimate estimation
    relevant academic sources without claiming unverified novelty
    working affordable investigate investigation suggest suggested targets
    whether relying expensive laboratory
    equipment constraints limited budget approximately weeks implementation
    evaluation publicly available existing collecting access advanced
    b.tech btech m.tech student educational preamble background
    critically determine scientifically defensible contribution initial
    however another basic call need help prefer develop python pipelines
    practical evaluated address following identify explain matters formulate
    precise measurable distinguish underlying proposed covering important
    exact authors publication year reliable actual sensing dataset sample
    experimental conditions performance units limitations acknowledged
    invent dois results details compare against directly overlapping
    partially papers similar different approaches already solve much
    potential supported evidence contradicts claims declare simply because
    combination uncommon every reported numerical preserve original
    protocol conditions one another equivalent clearly separate published
    suggested find publicly accessible resources provide official record
    download page measurements labels contains included images licensing
    genuinely support list generic portal suitable exists explicitly
    develop practical consider acquisition lighting control calibration
    reference standards preprocessing feature extraction selection
    concentration baseline error robustness camera differences variation
    parts adaptations design appropriate baselines splits requirements
    possible sources prevent leakage images same physical captured
    realistic justified constraints assess genuinely completed resources
    technical availability ground-truth safety environmental handling
    ethical institutional approvals features removed insufficient time
    recommended strongest competing unresolved concrete decision proceed
    narrow scope reject critical supervisor motivational assumptions
    distinguish verified facts source-reported findings reasoned
    interpretations experiments information cannot marked unknown
    manufacture improvements force contain recommend merely sounds
    advanced suitable these coherent assessment disconnected summaries
    generic generated advice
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
            "academic research",
            "related academic",
            "closely related",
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
            "2-week",
            "2 week",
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
    "anodic stripping voltammetry",
    "stripping voltammetry",
    "voltammetry",
    "fluorescence",
    "fluorimetry",
    "spectroscopy",
    "spectrometry",
    "chromatography",
    "potentiometry",
    "colorimetry",
    "colorimetric",
)

# Sensing or measurement modality named by the student. These are not analytes.
_MODALITY_TERMS = (
    "smartphone",
    "smartphone-based",
    "camera",
    "photographs",
    "photography",
    "colorimetric",
    "reflectance",
    "hyperspectral",
    "imagery",
    "imaging",
    "uav",
    "drone",
    "rgb",
    "ppg",
    "spectroscopic",
    "wearable",
    "voltammetry",
    "fluorescence",
    "spectroscopy",
    "spectrometry",
    "chromatography",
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


_GENERIC_DESCRIPTORS = frozenset(
    """
    environmental monitoring imaging samples concentration agricultural
    system based using data study analysis research project
    """.split()
)

_MEASUREMENT_CUE = re.compile(
    r"\b(?:estimate|estimation|predict|prediction|measure|measurement|"
    r"detect|detection|classify|classification|monitor|quantify|"
    r"concentration|calibration|imaging|sensor|camera|reflectance)\b",
    re.I,
)


def _scientific_phrases(text: str) -> list[str]:
    """Measurement targets and method phrases, independent of any one topic."""
    low = (text or "").lower()
    phrases: list[str] = []
    verb = (
        r"(?:estimate|estimation of|predict|prediction of|measure|measurement of|"
        r"detect|detection of|classify|classification of|monitor|quantify)"
    )
    for match in re.finditer(
        rf"\b{verb}\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,3}})",
        low,
    ):
        phrases.append(match.group(1))
    for match in re.finditer(
        r"\b([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){0,2})\s+"
        r"(?:estimation|prediction|measurement|detection|classification|concentration)\b",
        low,
    ):
        phrases.append(match.group(1))
    return phrases


def _terms(text: str) -> list[str]:
    """Keep scientific terms from the whole ask, not the first surviving words."""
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
    candidates: list[tuple[int, int, str]] = []
    seen: set[str] = set()
    phrase_tokens = {
        token
        for phrase in _scientific_phrases(cleaned)
        for token in re.findall(r"[a-z0-9\-]{3,}", phrase)
        if token not in _STOP
    }
    sentences = _sentences(cleaned) or [cleaned]
    cue_tokens: set[str] = set()
    for sentence in sentences:
        if _MEASUREMENT_CUE.search(sentence):
            cue_tokens.update(
                word.lower().strip(".-")
                for word in re.findall(r"[A-Za-z][A-Za-z0-9.+/-]{1,}", sentence)
            )
    catalog = set(_TECH) | {part for name in _METHODS for part in name.split()}
    for index, word in enumerate(words):
        key = word.lower().strip(".-")
        if (len(key) < 3 and not _short_technical_token(word, key)) or key in _STOP or key in seen:
            continue
        seen.add(key)
        score = 3 if _short_technical_token(word, key) else 0
        if key in phrase_tokens:
            score += 6
        if key in cue_tokens:
            score += 3
        if key in catalog or any(key in item or item in key for item in catalog if len(item) >= 3):
            score += 2
        if len(key) >= 7:
            score += 1
        if key in _GENERIC_DESCRIPTORS or key in {"cheap", "low-cost", "affordable"}:
            score -= 2
        candidates.append((score, -index, key))
    candidates.sort(reverse=True)
    # Keep a stable scientific core. Document order only breaks ties.
    chosen = [key for score, _order, key in candidates if score > 0][:16]
    if len(chosen) < 4:
        for _score, _order, key in candidates:
            if key not in chosen:
                chosen.append(key)
            if len(chosen) >= 16:
                break
    return chosen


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


_METHOD_PREFIX = re.compile(
    r"^(?:to|with|for|and|the|a|an|of|improve|compared|conventional|wrist|ppg|"
    r"heart-rate|heart rate)\s+"
)


def _clean_method_phrase(phrase: str) -> str:
    cleaned = re.sub(r"\s+", " ", (phrase or "").strip().lower())
    while True:
        nxt = _METHOD_PREFIX.sub("", cleaned).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    return cleaned


def _question_from_intent(problem: str, methods: list[str], low: str) -> str:
    """Turn a stated research objective into one question grounded in that text."""
    sentences = [
        sentence
        for sentence in _sentences(problem)
        if not re.match(r"^\d+\.", sentence.strip())
    ]
    focus = sentences[0] if sentences else (problem or "")
    objective = next((sentence for sentence in sentences if "objective" in sentence.lower()), "")
    parts = [focus.rstrip(".")]
    if objective and objective.lower() not in focus.lower():
        parts.append(objective.rstrip("."))
    statement = re.sub(r"\s+", " ", ". ".join(part for part in parts if part)).strip()
    statement = re.split(r"\bplease\s+analys[ea]\b", statement, flags=re.I)[0].strip(" .")
    statement = re.sub(
        r"^(?:i want to|i would like to|we want to|please)\s+(?:develop|build|create|design|make)\s+",
        "",
        statement,
        flags=re.I,
    )
    statement = re.sub(r"\bthe research objective is to\s+", "", statement, flags=re.I)
    statement = re.sub(r"\b(?:improve|develop|build|create|design)\b", " ", statement, flags=re.I)
    statement = re.sub(r"\s*[.;]\s*", " ", statement)
    statement = re.sub(r"\s+", " ", statement).strip(" ;.")
    comparator = next((name for name in methods if name and name in low), "")
    if statement and comparator and comparator not in statement.lower():
        statement = f"{statement}, compared with {comparator}"
    if statement:
        return f"What does the evidence show about {statement}?"
    return "What is the research question in this prompt?"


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
    asked = _norm(_strip_openers(retrieval_text))
    terms = _terms(problem + " " + _strip_openers(retrieval_text))

    sections: list[str] = []
    latest = _norm(message or idea)
    for name, phrases in _SECTION_GROUPS:
        if _has_any(latest, phrases) and name not in sections:
            sections.append(name)
    if _DATA_REQUEST.search(message or "") and "datasets" not in sections:
        sections.append("datasets")
    duration = next((match for part in reversed(ordered)
                     if (match := _DURATION.search(part) or _RESOURCE_DURATION.search(part))), None)
    if (_DURATION.search(message or "") or _RESOURCE_DURATION.search(message or "")) and "timeline" not in sections:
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
    elif _has_any(
        low,
        (
            "next two weeks",
            "next 2 weeks",
            "two-week",
            "two week",
            "2-week",
            "2 week",
        ),
    ):
        timeline = "two weeks"
    elif "semester" in low:
        timeline = "semester"
    elif "timeline" in low or "schedule" in low:
        timeline = "requested"

    dataset_requirements: list[str] = []
    if "datasets" in sections:
        dataset_requirements.append("public or free data matching this problem")
        if re.search(
            r"\b(?:collect(?:ing)? (?:my|our|new|primary) (?:data|measurements)|"
            r"student-collected|recruit(?:ing)? (?:subjects|participants)|"
            r"public data is not enough)\b",
            low,
        ):
            dataset_requirements.append(
                "student-collected measurements where public data is not enough"
            )

    def _tech_mentioned(text: str, tech: str) -> bool:
        return bool(re.search(rf"(?<![a-z0-9]){re.escape(tech)}(?![a-z0-9])", text))

    sensors = [
        term
        for term in terms
        if any(_tech_mentioned(term, tech) or term == tech for tech in _TECH)
    ]
    for tech in _TECH:
        if _tech_mentioned(asked, tech) and tech not in sensors:
            sensors.append(tech)

    methods = [name for name in _METHODS if _technology_mentioned(asked, name)]
    for match in re.finditer(
        r"\b(?:by|using|with)\s+([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){0,3})",
        asked,
    ):
        phrase = _clean_method_phrase(match.group(1))
        if phrase and phrase not in methods and any(
            token in phrase
            for token in (
                "voltammetry",
                "fluorescence",
                "spectroscopy",
                "spectrometry",
                "chromatography",
                "potentiometry",
                "colorimetry",
                "colorimetric",
            )
        ):
            methods.append(phrase)
    for match in re.finditer(
        r"\b([a-z][a-z0-9-]+(?:\s+[a-z][a-z0-9-]+){0,2}\s+"
        r"(?:detection|filtering|regression|calibration|subtraction|estimation))\b",
        asked,
    ):
        phrase = _clean_method_phrase(match.group(1))
        if (
            phrase
            and phrase not in methods
            and phrase not in {"estimation", "detection", "filtering"}
            and not phrase.startswith(("heart-rate ", "heart rate "))
        ):
            methods.append(phrase)
    if "peak detection" in asked and "peak detection" not in methods:
        methods.append("peak detection")
    if not questions and re.search(
        r"\b(?:research problem|research objective|research question|research idea)\b",
        low,
    ):
        questions = [_question_from_intent(problem, methods, low)]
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


_QUERY_NOISE = frozenset(
    """
    computer machine learning vision chemical chemical measurement measurements
    targets estimate estimation measure image-classification classification
    literature available relevant underlying project research
    """.split()
)


def _intent_targets(intent: ResearchIntent) -> set[str]:
    from .doi_verify import intent_targets

    return intent_targets(intent)


def _sample_terms(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    low = (text or "").lower()
    for sample in (
        "water",
        "soil",
        "air",
        "canopy",
        "leaf",
        "blood",
        "skin",
        "stormwater",
        "stream",
        "streams",
        "river",
        "rivers",
        "lake",
        "lakes",
        "wetland",
        "wetlands",
        "wastewater",
        "seawater",
        "groundwater",
        "freshwater",
        "saliva",
    ):
        if re.search(rf"\b{sample}\b", low) and sample not in seen:
            seen.add(sample)
            found.append(sample)
    if re.search(r"\bdrinking[- ]water\b", low) and "drinking" not in seen:
        seen.add("drinking")
        found.append("drinking")
    if re.search(r"\bfresh[- ]water\b", low) and "freshwater" not in seen:
        seen.add("freshwater")
        found.append("freshwater")
    if re.search(r"\bground[- ]water\b", low) and "groundwater" not in seen:
        seen.add("groundwater")
        found.append("groundwater")
    for match in re.finditer(
        r"\b(?:in|from)\s+([a-z][a-z\-]{2,})",
        low,
    ):
        token = match.group(1)
        if (
            token in _STOP
            or token in _GENERIC_DESCRIPTORS
            or token in _QUERY_NOISE
            or token in seen
        ):
            continue
        seen.add(token)
        found.append(token)
    return found


def _modality_terms(intent: ResearchIntent) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    blob = (
        f"{intent.problem_statement} {' '.join(intent.search_terms)} "
        f"{' '.join(intent.sensors_or_technologies)} {' '.join(intent.methods_named)}"
    ).lower()
    for term in list(intent.sensors_or_technologies) + list(intent.search_terms) + list(_MODALITY_TERMS):
        key = term.lower().strip()
        if key in seen or key not in _MODALITY_TERMS:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", blob) or key in {
            item.lower() for item in intent.sensors_or_technologies
        }:
            seen.add(key)
            found.append(key)
    compact: list[str] = []
    present = set(found)
    for term in found:
        if term == "smartphone" and "smartphone-based" in present:
            continue
        if term in {"imaging", "imagery"} and present & {
            "photographs",
            "photography",
            "camera",
            "hyperspectral",
        }:
            continue
        if term == "photographs" and "photography" in present:
            continue
        compact.append(term)
    return compact


def _query_modality_terms(intent: ResearchIntent) -> list[str]:
    """Keep one instrument, one imaging word, and one assay so queries stay searchable."""
    present = set(_modality_terms(intent))
    chosen: list[str] = []
    if "uav" in present or "drone" in present:
        chosen.append("uav" if "uav" in present else "drone")
    if "ppg" in present:
        chosen.append("ppg")
    if "smartphone" in present or "smartphone-based" in present:
        chosen.append("smartphone")
    elif "camera" in present:
        chosen.append("camera")
    if "hyperspectral" in present:
        chosen.append("hyperspectral")
    elif present & {"photography", "photographs", "imaging", "imagery"}:
        # Providers index "imaging" more reliably than the student's photograph wording.
        chosen.append("imaging")
    elif "reflectance" in present:
        chosen.append("reflectance")
    if "wearable" in present and "wearable" not in chosen:
        chosen.append("wearable")
    for assay in (
        "colorimetric",
        "voltammetry",
        "fluorescence",
        "spectroscopy",
        "spectrometry",
        "chromatography",
    ):
        if assay in present and assay not in chosen:
            chosen.append(assay)
    return chosen


def target_acronym(phrase: str) -> str:
    """Initialism for a multi-word target. Short or two-word phrases stay unused."""
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", (phrase or "").lower().replace("-", " "))
        if len(word) >= 3 and word not in _STOP and word not in _GENERIC_DESCRIPTORS
    ]
    if len(words) < 3:
        return ""
    acronym = "".join(word[0] for word in words)
    return acronym if len(acronym) >= 3 else ""


def _query_tokens_from_intent(
    intent: ResearchIntent,
    *,
    include_sample: bool,
    medium_only: bool = False,
) -> str:
    blob = f"{intent.problem_statement} {' '.join(intent.search_terms)}"
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        key = token.lower().strip()
        if len(key) < 2 or key in seen:
            return
        # "camera" is also ordinary coaching vocabulary, but a named camera is a
        # measurement setup and must stay in the search query.
        if key in _STOP and key not in _MODALITY_TERMS and key not in {"imaging", "photographs", "photography"}:
            return
        seen.add(key)
        tokens.append(key)

    for target in sorted(_intent_targets(intent), key=lambda item: (-len(item), item)):
        for token in re.findall(r"[a-z0-9\-]{2,}", target.replace("_", " ")):
            _add(token)
    if re.search(r"\bconcentrations?\b", blob):
        _add("concentration")
    if include_sample:
        for sample in _sample_terms(blob):
            if medium_only and sample not in _MEDIUM_SAMPLES:
                continue
            _add(sample)
    for term in _query_modality_terms(intent):
        _add(term)
    for method in intent.methods_named:
        if any(
            marker in method
            for marker in (
                "voltammetry",
                "fluorescence",
                "spectroscopy",
                "spectrometry",
                "chromatography",
                "colorimetr",
            )
        ):
            for token in method.split():
                _add(token)
    return " ".join(tokens[:10]).strip()


_MEDIUM_SAMPLES = frozenset(
    {
        "water",
        "soil",
        "air",
        "blood",
        "skin",
        "canopy",
        "leaf",
        "stormwater",
        "wastewater",
        "biofilm",
        "stream",
        "streams",
        "river",
        "rivers",
        "lake",
        "lakes",
        "wetland",
        "wetlands",
        "seawater",
    }
)


_WATER_BODY_SAMPLES = frozenset(
    {
        "stream",
        "streams",
        "river",
        "rivers",
        "lake",
        "lakes",
        "wetland",
        "wetlands",
    }
)


def recall_search_query(intent: ResearchIntent) -> str:
    """Target, sample medium, and named modality.

    Site words such as a field name can hide papers. The medium stays, because
    dropping it returns papers about the same instrument and a different matrix.
    A named water body stays in the focused query. Recall uses the water medium,
    because provider search treats the narrower body word as required and then
    misses papers that describe the same matrix as river water or inland water.
    """
    query = _query_tokens_from_intent(intent, include_sample=True, medium_only=True)
    tokens = query.split()
    if not any(token in _WATER_BODY_SAMPLES for token in tokens):
        return query
    rewritten: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        replacement = "water" if token in _WATER_BODY_SAMPLES else token
        if replacement in seen:
            continue
        seen.add(replacement)
        rewritten.append(replacement)
    return " ".join(rewritten)


def focused_search_query(intent: ResearchIntent) -> str:
    """Target, sample, and named modality. Extra analysis words must not crowd this query."""
    focused = _query_tokens_from_intent(intent, include_sample=True)
    return focused or recall_search_query(intent)


def scientific_query_core(intent: ResearchIntent) -> str:
    """Lead query: target, sample, measurement principle, and analysis method."""
    focused = focused_search_query(intent)
    blob = f"{intent.problem_statement} {' '.join(intent.search_terms)} {' '.join(intent.methods_named)}"
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        key = token.lower().strip()
        if (
            len(key) < 3
            or key in seen
            or key in _STOP
            or key in _GENERIC_DESCRIPTORS
            or key in _QUERY_NOISE
            or key in {"cheap", "low-cost", "affordable", "low", "cost"}
        ):
            return
        seen.add(key)
        tokens.append(key)

    for token in focused.split():
        _add(token)
    for sample in _sample_terms(blob):
        _add(sample)
    # Named instruments and measurement principles must stay in the lead query.
    # "hyperspectral" and "uav" are not measurement verbs, but dropping them
    # sends retrieval to the sample alone.
    for term in _query_modality_terms(intent):
        _add(term)
    for phrase in _scientific_phrases(blob):
        for token in re.findall(r"[a-z0-9\-]{3,}", phrase.lower()):
            _add(token)
    for term in intent.search_terms:
        if _MEASUREMENT_CUE.search(term) or term in intent.sensors_or_technologies:
            _add(term)
    for method in intent.methods_named[:3]:
        for token in method.split():
            if token not in _QUERY_NOISE:
                _add(token)
    if len(tokens) < 4:
        for term in intent.search_terms:
            _add(term)
            if len(tokens) >= 8:
                break
    core = " ".join(tokens[:10]).strip()
    return core or focused or " ".join(intent.search_terms[:8]).strip()


def plan_search_queries(intent: ResearchIntent) -> list[str]:
    """Search variations from the scientific ask, not the student preamble."""
    if not (intent.search_terms or intent.sensors_or_technologies or intent.methods_named):
        return []
    focused = focused_search_query(intent)
    recall = recall_search_query(intent)
    core = scientific_query_core(intent)
    sensors = " ".join(intent.sensors_or_technologies[:6]).strip()
    methods = " ".join(intent.methods_named[:4]).strip()
    terms = " ".join(intent.search_terms[:10]).strip()
    synonym = ""
    acronyms = [target_acronym(target) for target in _intent_targets(intent)]
    acronyms = [item for item in acronyms if item]
    if acronyms and recall:
        synonym = f"{' '.join(acronyms)} {' '.join(_query_modality_terms(intent))}".strip()
    # Precision first, then a target-plus-modality recall query. The acronym
    # query stays later so it cannot crowd the first provider calls.
    queries = [
        focused or core,
        recall,
        core,
        synonym,
        f"{sensors} {core}".strip() if sensors else "",
        f"{core} {methods}".strip() if methods else f"{core} methods".strip(),
        f"{core} evaluation accuracy".strip(),
        f"{terms} dataset".strip(),
        f"{core} limitations".strip(),
        f"{core} research".strip(),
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
    """Compact scientific ask for providers. Reparsing it must keep the same target."""
    targets = sorted(_intent_targets(intent))
    samples = _sample_terms(
        f"{intent.problem_statement} {' '.join(intent.search_terms)}"
    )
    principles = [
        term
        for term in intent.search_terms
        if term not in _QUERY_NOISE
        and term not in {"measurement", "measurements", "imaging"}
        and (_MEASUREMENT_CUE.search(term) or term in intent.sensors_or_technologies)
    ][:4]
    methods = [method for method in intent.methods_named[:3] if method]
    if targets:
        sentence = f"Estimate {' and '.join(targets)}"
        if samples:
            sentence += f" in {' '.join(samples[:3])}"
        using = principles + methods
        if using:
            sentence += f" using {' '.join(using)}"
        sentence += "."
    else:
        sentence = ""
    bits = [
        sentence,
        scientific_query_core(intent),
        " ".join(intent.sensors_or_technologies[:6]),
        " ".join(methods),
    ]
    return re.sub(r"\s+", " ", " ".join(bit for bit in bits if bit)).strip()[:500]
