"""Universal semantic understanding and dynamic execution planning.

This module replaces closed keyword-triggered workflows and fixed report
templates with a structured, context-aware execution plan.

Design principles:
- Zero closed intent categories or hardcoded research domains.
- Separates greetings, conversational framing, educational context, user
  constraints, and output preferences from actual scientific search concepts.
- Uses the minimum sufficient execution plan (never forces literature
  retrieval, report tables, or multi-draft debate when unneeded).
- Supports multilingual requests, informal language, spelling errors,
  multi-intent prompts, follow-ups, corrections, and topic shifts.
- Internal planning structures are never exposed directly as user-facing
  reasoning traces.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from functools import lru_cache
from typing import Any, Callable, Iterable, Literal

from pydantic import BaseModel, Field

from .research_intent import ResearchIntent, parse_research_intent
from .reasoning_scope import direct_diagnostic
from .publication_request_scope import (
    publication_evidence_requested, bounded_workflow_request, external_search_forbidden,
)
from .topic_scope import TOPIC_RESET, active_topic_history

UniversalMode = Literal["on", "shadow", "off"]
ResponseMode = Literal[
    "conversational",
    "exploratory_ideas",
    "focused_answer",
    "evidence_grounded",
    "collaborative_clarification",
]
EvidenceStrictness = Literal["none", "contextual", "strict_scientific"]
ModelTier = Literal["fast", "balanced", "strong"]


ConversationOperation = Literal[
    "new_request",
    "shortlist",
    "rank",
    "compare",
    "refine",
    "implement",
    "select",
    "continue",
    "correct",
    "topic_change",
]


class ConversationState(BaseModel):
    is_follow_up: bool = False
    is_topic_change: bool = False
    is_correction: bool = False
    references_prior_turn: bool = False
    conversation_operation: ConversationOperation = "new_request"
    referenced_entities: list[str] = Field(default_factory=list)
    selection_lock: bool = False
    prior_decisions_retained: list[str] = Field(default_factory=list)
    stale_context_discarded: bool = False


class OutputPreferences(BaseModel):
    desired_format: str = "adaptive"
    depth: Literal["brief", "moderate", "deep"] = "moderate"
    tone: str = "helpful_collaborative"
    idea_count: int | None = None
    wants_citations: bool = False
    wants_tables: bool = False
    wants_datasets: bool = False
    wants_experiment_plan: bool = False
    wants_timeline: bool = False
    wants_code: bool = False
    wants_writing: bool = False


class RequestUnderstanding(BaseModel):
    user_goal: str
    language: str = "en"
    conversation_state: ConversationState = Field(default_factory=ConversationState)
    domain_specified: bool = False
    research_domain: str | None = None
    scientific_topic: str | None = None
    scientific_concepts: list[str] = Field(default_factory=list)
    excluded_concepts: list[str] = Field(default_factory=list)
    known_information: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    justified_assumptions: list[str] = Field(default_factory=list)
    explicit_constraints: list[str] = Field(default_factory=list)
    budget: str | None = None
    timeline: str | None = None
    output_preferences: OutputPreferences = Field(default_factory=OutputPreferences)
    clarification_needed: bool = False
    clarification_reason: str | None = None
    clarification_questions: list[str] = Field(default_factory=list)
    ambiguity_level: Literal["low", "medium", "high"] = "low"
    complexity: Literal["simple", "moderate", "complex"] = "moderate"
    multi_intent_goals: list[str] = Field(default_factory=list)


class ExecutionPlan(BaseModel):
    understanding: RequestUnderstanding
    capabilities: list[str] = Field(default_factory=list)
    run_literature_retrieval: bool = False
    retrieval_queries: list[str] = Field(default_factory=list)
    retrieval_rationale: str = ""
    evidence_strictness: EvidenceStrictness = "none"
    include_literature_table: bool = False
    include_dataset_sources: bool = False
    include_experiment_protocol: bool = False
    include_novelty_assessment: bool = False
    include_timeline: bool = False
    generate_candidate_ideas: bool = False
    target_idea_count: int | None = None
    model_tier: ModelTier = "balanced"
    use_multi_draft: bool = False
    use_independent_verifier: bool = False
    response_mode: ResponseMode = "focused_answer"
    minimum_sufficient_reason: str = ""
    planner_source: Literal["llm", "deterministic_fallback", "hybrid"] = "deterministic_fallback"
    # A narrow supplied-observation route; never suppress explicit research requests.
    direct_diagnostic: bool = False


def universal_intelligence_mode() -> UniversalMode:
    """Feature flag for instant rollback: UNIVERSAL_INTELLIGENCE_MODE=on|shadow|off."""
    raw = os.getenv("UNIVERSAL_INTELLIGENCE_MODE", "on").strip().lower()
    if raw in ("off", "0", "false", "disabled", "legacy"):
        return "off"
    if raw in ("shadow", "dry_run", "log_only"):
        return "shadow"
    return "on"


# Domain-free conversational, academic-degree, and meta-research framing tokens.
# These NEVER represent scientific subject matter on their own.
# Notice: this is NOT a domain dictionary or closed topic list — it only strips
# universal conversational scaffolding and meta-research request wording so
# arbitrary unseen scientific subjects (from any field) pass straight through.
META_DISCOURSE_WORDS: frozenset[str] = frozenset(
    """
    hi hey hello dear greetings yo sup heyya heya good morning afternoon evening
    hola namaste bonjour salut hallo ciao olá ola konnichiwa salam مرحبا नमस्ते
    please pls plz kindly thanks thank thx sorry excuse pardon ok okay yeah yes
    nope no nah sure well hmm um ah oh wow hey
    bro sis sir madam friend guy guys coach mentor assistant bot ai_helper
    i me my mine myself we us our ours you your yours they them their theirs
    he him his she her hers it its this that these those there here
    am is are was were be been being do does did done doing have has had having
    will would shall should can could may might must let lets
    a an the and or but if then else when where while how why what which who whom
    of in on at to for with from by about into onto over under between through
    during before after without within toward towards regarding around against
    across along among because although though since until unless whether
    also just only really very much many more most less least some any all both
    each every either neither other another others such same different various
    several few little own quite rather too even still already yet now soon
    later today tomorrow yesterday currently currently next last first second third
    give suggest recommend show tell help explain clarify list share provide
    offer brainstorm pick choose decide find get make build create develop
    improve improving improved enhance better best good great nice top awesome
    strong stronger weaker simple easy hard quick fast slow cheap free
    want wants wanted needing need needs try trying look looking wish hope
    like love hate prefer know knew unsure confused stuck panicked worried
    exist existing previous prior past old new latest recent modern current
    ones one thing things stuff way ways kind type sort aspect aspects
    etc all overall general generic broad specific real actual actually maybe
    probably possibly basically literally honestly frankly
    btech b.tech mtech m.tech bsc b.sc msc m.sc be b.e me m.e bca mca bba mba
    phd undergrad undergraduate graduate postgraduate bachelor bachelors master
    masters degree diploma student students scholar college university school
    campus faculty guide advisor supervisor professor teacher lecturer class
    course final year years sem semester term capstone thesis dissertation
    assignment homework exam viva presentation engineering science
    paper papers article articles publication publications journal conference
    idea ideas topic topics project projects title titles proposal proposals
    research study studies work works researchwork field fields area areas domain
    domains direction directions option options suggestion suggestions example
    examples
    accuracy accurcy acuracy accracy accuarcy precision performance result results
    outcome outcomes score scores number numbers metric metrics evaluation
    evaluate improvement improvements
    write writing draft drafting summarize summary review feedback comment
    comments question questions answer answers reply chat talk ask asking
    start begin step steps plan plans timeline schedule week weeks day days
    month months budget cost funding money resources
    idk im ive dont cant wont beat high low compare comparing unique novel novelty
    yr yrs sem sems
    shortlist shortlisting rank ranking prioritize prioritizing narrow narrowing
    select selecting selection choose choosing based feasible feasibility
    published publish unpublished experimental experiment experiments
    investigating retrieved propose proposed reproducible follow-up
    limitation limitations finding findings evidence compatible compatibility
    previously earlier original originally following each every between among
    including verified happen happens happening achieve achieves achieved attaining
    one two three four five six seven eight nine ten
    realistic practical minimal simple basic laptop desktop pc ram vram gb mb tb
    """.split()
)

# Meta words eligible for edit-distance-1 typo normalization (length >= 6 only,
# so short technical acronyms/symbols like RNA, PPG, EEG, ECG, CNN, SVM, NMR,
# UV, pH, RF, Fe, CO2, TiO2, etc. are NEVER accidentally stripped).
_TYPO_META_TARGETS: tuple[str, ...] = tuple(
    sorted({w for w in META_DISCOURSE_WORDS if len(w) >= 6 and w.isalpha()})
)

# Words that represent research methodology / generic academic actions rather
# than subject matter (kept out of domain-determination checks, NOT necessarily
# stripped from specific concept phrases when a real subject exists).
GENERIC_RESEARCH_TERMS: frozenset[str] = frozenset(
    """
    algorithm algorithms method methods methodology approach approaches technique
    techniques model models modeling modelling system systems framework frameworks
    architecture architectures pipeline pipelines tool tools platform platforms
    dataset datasets data database benchmark benchmarks baseline baselines
    experiment experiments experimental protocol validation ablation comparison
    compare analysis analyse analyze evaluation evaluate assessment assess
    literature citation citations reference references survey gap gaps
    novel novelty unique uniqueness contribution contributions original originality
    implement implementation prototype deploy deployment build
    prediction predict predicting classification classify detection detect
    estimation estimate regression clustering optimization optimize
    training testing learning accuracy error loss metric metrics
    effect effects impact role relationship study review using based
    """.split()
)

# Multilingual generic request-for-ideas / greeting cues (for deterministic
# fallback only — the live LLM planner understands any language natively).
_MULTILINGUAL_EXPLORATION_PATTERNS = (
    re.compile(r"(?:मेरा|मेरे|बिटेक|बीटेक).*(?:आइडिया|टॉपिक|पेपर|प्रोजेक्ट)", re.I),
    re.compile(r"(?:నాకు|బీటెక్|ఫైనల్\s*ఇయర్).*(?:ఐడియా|పేపర్|ప్రాజెక్ట్)", re.I),
    re.compile(r"(?:id[eé]es?|ideas?|ideias?)\s+(?:de|para|pour|di)\s+", re.I),
    re.compile(r"(?:je veux|j'aimerais|donne[- ]moi)\s+.*(?:id[eé]es?|projet|recherche)", re.I),
)

_MULTILINGUAL_GENERIC_WORDS: frozenset[str] = frozenset(
    """
    para como sobre mejor mejorar mejores dame ayuda puedo algo pero donde
    quiero necesito ideas idea proyecto investigacion investigación final grado
    finales estudiante año años datos precision precisión existentes articulos artículos
    bonjour salut pour avec dans plus recherche projet ameliorer améliorer
    donne moi trouver faire donnees données travail fin etude étude etudes études
    etudiant étudiant annee année idees idées idee idée veux veux des mon ma mes
    une un le la les du de est sont que qui sur par
    hallo ich mochte möchte uber über fur für mit eine einen forschung projekt
    verbessern daten genauigkeit bestehende gib mir machen student jahr ideen idee
    """.split()
)

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}

_REQUESTED_COUNT_RE = re.compile(
    r"\b(?:give|suggest|share|list|show|propose|want|need)\s+(?:me\s+)?"
    r"(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
    r"(?:(?:best|good|top|novel|new|different|feasible|strong|paper|research|project)\s+){0,3}"
    r"(?:ideas?|topics?|directions?|options?|suggestions?|projects?)\b",
    re.I,
)

_PLURAL_IDEAS_RE = re.compile(
    r"\b(?:ideas?|topics?|directions?|options?|suggestions?)\b",
    re.I,
)

_BROAD_IDEA_REQUEST_RE = re.compile(
    r"\b(?:(?:give|suggest|recommend|show|share|propose|list|brainstorm)\s+(?:me\s+)?)?"
    r"(?:(?:the\s+|some\s+|a\s+few\s+|any\s+|best\s+|good\s+|top\s+|new\s+|novel\s+|unique\s+|strong\s+|simple\s+|easy\s+|final[- ]year\s+|b\.?tech\s+|m\.?tech\s+|phd\s+|undergrad(?:uate)?\s+|research\s+|project\s+|paper\s+)*)"
    r"(?:ideas?|topics?|directions?|projects?|titles?)\b",
    re.I,
)

_PURE_CONVERSATIONAL_RE = re.compile(
    r"^\s*(?:(?:hi+|hey+|hello+|hola|namaste|bonjour)(?:\s+there)?|"
    r"good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you|who\s+are\s+you|what\s+can\s+you\s+do|thanks?|thank\s+you|ok(?:ay)?|cool|got\s+it|great|nice)"
    r"[\s!?.]*$",
    re.I,
)

_CODE_ASSIST_RE = re.compile(
    r"\b(?:python|pytorch|tensorflow|scikit[- ]learn|sklearn|code|script|snippet|"
    r"debug|bug|error|traceback|function|class|refactor|sql|api|notebook|colab)\b",
    re.I,
)

# In a bounded evidence-plus-proposal request, tool/language mentions often
# describe available resources, not a request for an executable deliverable.
# Preserve the ordinary broad code routing outside this narrow intent.
_EXPLICIT_CODE_OUTPUT_RE = re.compile(
    r"\b(?:write|generate|provide|give|show|create|implement|build|run|fix|debug|refactor|review|explain)\s+"
    r"(?:(?:a|an|the|my|some|complete|working|runnable|executable|short|sample|python|r|sql|javascript|colab|jupyter)\s+){0,5}"
    r"(?:code|scripts?|snippets?|notebooks?|functions?|classes|api|implementation)\b"
    r"|\b(?:code|script|snippet|notebook|implementation)\s+(?:for|to|using|in)\b"
    r"|\b(?:debug|traceback|syntax error|runtime error|stack trace|refactor)\b"
    r"|\b(?:python|pytorch|tensorflow|scikit[- ]learn|sql|javascript|colab|jupyter)\s+(?:code|script|snippet|implementation|notebook)\b",
    re.I,
)

_WRITING_ASSIST_RE = re.compile(
    r"\b(?:write|draft|rewrite|polish|edit|paraphrase|proofread)\s+(?:(?:a|an|the|my)\s+)?"
    r"(?:[a-z-]+\s+){0,2}"
    r"(?:abstract|title|introduction|conclusion|thesis statement|email|proposal|section|paragraph|response)\b",
    re.I,
)

_MONEY_BUDGET_BEFORE_RE = re.compile(
    r"(?:₹|\$|€|£|rs\.?|inr|usd|eur|gbp)\s*\d[\d,]*(?:\.\d+)?(?:\s+[a-z-]{2,18}){0,2}\s+budget\b",
    re.I,
)
_ROADMAP_RE = re.compile(r"\b(?:roadmap|road[- ]map|implementation\s+plan|week[- ]by[- ]week|\d+[- ]week\s+(?:plan|roadmap|schedule))\b", re.I)

_CONSTRAINED_DURATION_RE = re.compile(
    r"(?:,\s*|\band\s+|\bonly\s+|\bwithin\s+|\bin\s+)"
    r"(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"\s*[- ]?\s*(?P<unit>days?|weeks?|months?)\b",
    re.I,
)

_FOLLOWUP_RE = re.compile(
    r"^\s*(?:and\b|also\b|what about\b|how about\b|why\b|can you\b|could you\b|"
    r"tell me more\b|explain that\b|elaborate\b|expand on\b|actually\b|wait\b|no,?\s|instead\b|"
    r"for (?:that|this|the (?:first|second|third|above|previous|last))\b)",
    re.I,
)

_CORRECTION_RE = re.compile(
    r"\b(?:actually|correction|i meant|sorry i meant|change that|update my|not that|"
    r"switch (?:my |the )?(?:research |project )?topic|instead of|forget (?:about )?(?:that|the previous))\b",
    re.I,
)

_TOPIC_CHANGE_RE = TOPIC_RESET

_NON_EN_SCRIPT_RE = (
    ("te", re.compile(r"[\u0C00-\u0C7F]")),
    ("hi", re.compile(r"[\u0900-\u097F]")),
    ("ta", re.compile(r"[\u0B80-\u0BFF]")),
    ("kn", re.compile(r"[\u0C80-\u0CFF]")),
    ("ml", re.compile(r"[\u0D00-\u0D7F]")),
    ("bn", re.compile(r"[\u0980-\u09FF]")),
    ("ar", re.compile(r"[\u0600-\u06FF]")),
    ("zh", re.compile(r"[\u4E00-\u9FFF]")),
    ("ja", re.compile(r"[\u3040-\u30FF]")),
    ("ko", re.compile(r"[\uAC00-\uD7AF]")),
    ("ru", re.compile(r"[\u0400-\u04FF]")),
)


def detect_language(text: str) -> str:
    sample = text or ""
    for code, pat in _NON_EN_SCRIPT_RE:
        if pat.search(sample):
            return code
    low = sample.lower()
    if re.search(r"\b(?:hola|quiero|necesito|investigación|proyecto|mejorar|datos|artículos)\b", low):
        return "es"
    if re.search(r"\b(?:bonjour|je veux|besoin|recherche|projet|améliorer|données|articles)\b", low):
        return "fr"
    if re.search(r"\b(?:hallo|ich möchte|forschung|projekt|verbessern|daten)\b", low):
        return "de"
    return "en"


@lru_cache(maxsize=2048)
def _is_meta_typo(token: str) -> bool:
    """Fuzzy-match obvious typos of meta-discourse words only (len >= 6)."""
    if len(token) < 6 or not token.isalpha():
        return False
    # Fast prefix/length filter before SequenceMatcher.
    first = token[0]
    for target in _TYPO_META_TARGETS:
        if abs(len(target) - len(token)) > 2:
            continue
        if target[0] != first:
            continue
        if difflib.SequenceMatcher(None, token, target).ratio() >= 0.84:
            return True
    return False


def is_meta_or_discourse_token(word: str) -> bool:
    """True if a token is conversational framing, academic context, or meta-request text."""
    raw = (word or "").strip().strip(".,!?;:\"'()[]{}")
    if not raw:
        return True
    key = raw.lower().strip(".-/")
    if not key:
        return True
    if key in META_DISCOURSE_WORDS:
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?", key):
        return True
    # Preserve uppercase 2-char scientific acronyms (AI, ML, VR, UV, RF, IR, pH, etc.).
    if len(key) <= 1:
        return True
    if len(key) == 2 and not raw.isupper() and key not in {
        "ai", "ml", "dl", "vr", "ar", "xr", "uv", "ir", "rf", "ph", "ec", "do",
        "hr", "bp", "dc", "ac", "co", "no", "pm", "qc", "rl", "gn", "cv", "nn",
        "ui", "ux", "fp", "fn", "tp", "tn", "r2", "f1",
    }:
        return True
    return _is_meta_typo(key)


def extract_substantive_concepts(
    text: str,
    *,
    excluded: Iterable[str] | None = None,
    max_concepts: int = 12,
) -> list[str]:
    """Extract genuine subject-matter concepts, excluding greetings, degrees, and meta words.

    Supports Unicode scripts as well as ASCII scientific symbols/acronyms.
    """
    excluded_low = {str(e).strip().lower() for e in (excluded or ()) if str(e).strip()}
    # Remove URLs and explicit filler clauses before tokenizing.
    cleaned = re.sub(r"https?://\S+", " ", text or "")
    # Remove standalone constraints (budget / timeline / hardware-only phrases)
    # via the existing structured parser's patterns.
    from .research_intent import (
        _BUDGET_AMOUNT,
        _CONTRAST,
        _DURATION,
        _NEGATE_TOPIC,
        _NO_RESOURCE,
        _RESOURCE_DURATION,
        _RESOURCE_LIST,
        _RESOURCE_ONLY,
        _TOPIC_RESET,
        _ZERO_BUDGET,
    )

    cleaned = _NEGATE_TOPIC.sub(" ", cleaned)
    cleaned = _CONTRAST.sub(lambda m: m.group("choice") or " ", cleaned)
    cleaned = _TOPIC_RESET.sub(" ", cleaned)
    cleaned = _RESOURCE_LIST.sub(" ", cleaned)
    cleaned = _RESOURCE_ONLY.sub(" ", cleaned)
    cleaned = _NO_RESOURCE.sub(" ", cleaned)
    cleaned = _BUDGET_AMOUNT.sub(" ", cleaned)
    cleaned = _RESOURCE_DURATION.sub(" ", cleaned)
    cleaned = _ZERO_BUDGET.sub(" ", cleaned)
    cleaned = _DURATION.sub(" ", cleaned)
    if bounded_workflow_request(text):
        cleaned = re.sub(
            r"\b(?:using|drawing\s+on|informed\s+by|grounded\s+in|based\s+on)\s+"
            r"(?:the\s+)?(?:(?:peer[- ]reviewed|published|prior|previous|existing|scholarly|scientific)\s+)+"
            r"(?:research|work|evidence|literature|stud(?:y|ies)|papers?|articles?)\b",
            " ", cleaned, flags=re.I)
        cleaned = re.sub(
            r"\b(?:identify|describe|summarize|explain|state|report|quote|extract|select|show|give|name|cite|present)"
            r"\s+(?:(?:a|an|one|the|single|documented|reported|published|actual|verified)\s+){0,4}"
            r"(?:finding|result|method|observation|technique|approach|measurement|conclusion|protocol|outcome)\b",
            " ", cleaned, flags=re.I)
        cleaned = re.sub(
            r"\b(?:design|propose|outline|suggest|plan)\s+(?:(?:a|an|one|the|low[- ]cost|small|feasible|follow[- ]up)\s+){0,4}"
            r"(?:experiment|pilot|study|validation|protocol|evaluation)\b", " ", cleaned, flags=re.I)

    # Match ASCII scientific tokens (including pH, PM2.5, CO2, Fe2O3, etc.) and Unicode words.
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9.+/-]{1,}|[\u00C0-\u024F\u0400-\u1FFF\u3040-\u9FFF\uAC00-\uD7AF]{2,}", cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        norm = tok.lower().strip(".,!?;:\"'()[]{}-/")
        if not norm or norm in seen or norm in excluded_low:
            continue
        if is_meta_or_discourse_token(tok):
            continue
        # Drop bare generic multilingual request/function words.
        if norm in _MULTILINGUAL_GENERIC_WORDS:
            continue
        seen.add(norm)
        out.append(tok.strip(".,!?;:\"'()[]{}-/") if re.search(r"[A-Z]", tok) and len(tok) <= 6 else norm)
        if len(out) >= max_concepts:
            break
    return out


def _substantive_subject_concepts(concepts: list[str]) -> list[str]:
    """Concepts that denote actual subject matter (not only generic ML/method nouns)."""
    return [
        c for c in concepts
        if c.lower() not in GENERIC_RESEARCH_TERMS and not is_meta_or_discourse_token(c)
    ]


def _extract_excluded_concepts(text: str) -> list[str]:
    """Extract concepts explicitly negated by 'not X' / 'instead of X' / 'don't turn into X'."""
    out: list[str] = []
    patterns = (
        re.compile(r"\b(?:don'?t|do not|never)\s+(?:turn\s+this\s+into|make\s+this(?:\s+into)?|convert\s+this(?:\s+into)?|include)\s+([^.?!]+)", re.I),
        re.compile(r"\b(?:rather than|instead of)\s+([^,.?!;]+)", re.I),
        re.compile(r"(?<=,)\s*not\s+(?!(?:only|just|necessarily|sure|enough)\b)([^,.?!;]+)", re.I),
    )
    for pat in patterns:
        for m in pat.finditer(text or ""):
            for tok in extract_substantive_concepts(m.group(1), max_concepts=6):
                if tok.lower() not in {x.lower() for x in out}:
                    out.append(tok.lower())
    return out


def _requested_idea_count(message: str) -> int | None:
    match = _REQUESTED_COUNT_RE.search(message or "")
    if match:
        raw = match.group("count").lower()
        if raw.isdigit():
            val = int(raw)
            return max(2, min(val, 10))
        if raw in _NUMBER_WORDS:
            return max(2, min(_NUMBER_WORDS[raw], 10))
    return None


def _is_broad_exploration(
    message: str,
    subject_concepts: list[str],
    intent: ResearchIntent,
) -> bool:
    """True when the user wants ideas/directions and hasn't specified a concrete research task."""
    msg = (message or "").strip()
    if not msg:
        return False
    # Concrete problem + literature/dataset/evaluation/implementation ask is NOT broad exploration.
    asks_for_specifics = bool(
        set(intent.requested_sections).intersection(
            {"datasets", "evaluation", "methods", "implement", "timeline", "ethics", "writing", "compare", "results", "reviewer"}
        )
        and len(subject_concepts) >= 2
    )
    # Explicit literature query with a real subject (e.g. "which papers study coral reef biodiversity")
    explicit_lit_with_subject = (
        bool(re.search(r"\b(?:which|what|find|show|list|compare)\s+(?:existing\s+)?(?:papers|studies|articles|prior work|related work|literature)\b", msg, re.I))
        and len(subject_concepts) >= 2
    )
    if explicit_lit_with_subject or asks_for_specifics:
        return False

    # Case 1: Zero substantive scientific subjects + asking for ideas/papers/projects.
    if not subject_concepts and (
        _BROAD_IDEA_REQUEST_RE.search(msg)
        or _PLURAL_IDEAS_RE.search(msg)
        or any(p.search(msg) for p in _MULTILINGUAL_EXPLORATION_PATTERNS)
        or bool(re.search(r"\b(?:what should i (?:do|study|research|build)|help me pick|don'?t know what)\b", msg, re.I))
    ):
        return True

    # Case 2: Only broad theme (<= 2 generic subject terms) and open-ended invitation.
    if intent.exploratory:
        return True
    if len(subject_concepts) <= 2 and (
        _BROAD_IDEA_REQUEST_RE.search(msg)
        or bool(re.search(r"\bsomething (?:with|in|using|about|related to)\b", msg, re.I))
        or bool(re.search(r"\b(?:suggest|recommend|give me)\b.*\b(?:ideas?|topics?|directions?|projects?)\b", msg, re.I))
        or any(p.search(msg) for p in _MULTILINGUAL_EXPLORATION_PATTERNS)
    ):
        return True

    return False


def _sanitize_retrieval_queries(
    queries: list[str],
    scientific_concepts: list[str],
    excluded: list[str],
) -> list[str]:
    """Ensure every retrieval query contains real scientific concepts and zero filler."""
    excluded_low = {e.lower() for e in excluded}
    concept_low = {c.lower() for c in scientific_concepts}
    out: list[str] = []
    seen: set[str] = set()
    for raw in queries:
        tokens = re.findall(
            r"[A-Za-z][A-Za-z0-9.+/-]{1,}|[\u00C0-\u024F\u0400-\u1FFF\u3040-\u9FFF\uAC00-\uD7AF]{2,}",
            raw or "",
        )
        kept: list[str] = []
        for tok in tokens:
            low = tok.lower().strip(".,!?;:\"'()[]{}-/")
            if not low or low in excluded_low:
                continue
            if is_meta_or_discourse_token(tok):
                continue
            if low in GENERIC_RESEARCH_TERMS and low not in concept_low and len(kept) == 0:
                continue
            kept.append(tok.strip(".,!?;:\"'()[]{}-/"))
        subject_hits = [k for k in kept if k.lower() not in GENERIC_RESEARCH_TERMS]
        if not subject_hits:
            continue
        cleaned = re.sub(r"\s+", " ", " ".join(kept)).strip()[:180]
        key = cleaned.lower()
        if len(key) < 3 or key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
    return out[:5]


def _compose_queries_from_concepts(
    scientific_concepts: list[str],
    scientific_topic: str | None,
    methods: list[str],
    wants_datasets: bool,
    wants_evaluation: bool,
) -> list[str]:
    """Build compact, focused scientific queries from pure concepts."""
    if not scientific_concepts:
        return []
    core = scientific_concepts[:8]
    queries: list[str] = [" ".join(core[:6])]
    if methods:
        queries.append(" ".join(dict.fromkeys(core[:5] + methods[:3])))
    if wants_evaluation:
        queries.append(" ".join(core[:5]) + " benchmark evaluation")
    if wants_datasets:
        queries.append(" ".join(core[:5]) + " dataset")
    if scientific_topic and scientific_topic.lower() not in queries[0].lower():
        queries.append(scientific_topic)
    return _sanitize_retrieval_queries(queries, scientific_concepts, [])


_SELECTION_OP_PATTERNS: tuple[tuple[ConversationOperation, re.Pattern[str]], ...] = (
    ("shortlist", re.compile(r"\b(?:shortlist|narrow\s+down|pick\s+(?:the\s+)?(?:best|top|one|two|three)|choose\s+(?:from|between)|which\s+(?:one|two|of\s+these|of\s+those)|select\s+(?:from|the\s+best))\b", re.I)),
    ("rank", re.compile(r"\b(?:rank|order|prioritize|score)\s+(?:them|these|those|the\s+options|the\s+ideas|all\s+of\s+them)\b", re.I)),
    ("compare", re.compile(r"\bcompare\s+(?:them|these|those|option|idea|direction|number|#|\d+\s+and\s+\d+|the\s+(?:first|second|third|fourth|above))\b", re.I)),
    ("refine", re.compile(r"\b(?:refine|deepen|expand|elaborate|go\s+deeper\s+on|more\s+details?\s+on|focus\s+on)\s+(?:option|idea|direction|number|#|\d+|the\s+(?:first|second|third|fourth|last|above|best|selected)|that\s+one|this\s+one)\b", re.I)),
    ("implement", re.compile(r"\b(?:how\s+(?:do|can|should)\s+i\s+(?:build|implement|deploy|train|run)|implementation\s+plan\s+for|feasibility\s+of|stack\s+for)\s+(?:it|that|this|option|idea|direction|the\s+(?:first|second|third|fourth|above|best|one))\b", re.I)),
    ("continue", re.compile(r"^\s*(?:now\b|next\b|also\b|and\s+(?:for|about)\b|what\s+about\b|continue\b|go\s+ahead\b)", re.I)),
)

_ORDINAL_TO_INDEX = {
    "first": 1, "1st": 1, "one": 1, "a": 1,
    "second": 2, "2nd": 2, "two": 2, "b": 2,
    "third": 3, "3rd": 3, "three": 3, "c": 3,
    "fourth": 4, "4th": 4, "four": 4, "d": 4,
    "fifth": 5, "5th": 5, "five": 5, "e": 5,
}


def _extract_prior_candidate_entities(history: list[dict[str, str]]) -> list[str]:
    """Extract numbered/named candidate options from the most recent assistant message."""
    last_assistant = ""
    for m in reversed(history or []):
        if (m.get("role") or "") == "assistant" and str(m.get("content") or "").strip():
            last_assistant = str(m["content"])
            break
    if not last_assistant:
        return []
    entities: list[str] = []
    # Match markdown headings like "### 1. Software Reliability — Flaky Test Triage"
    # or table rows like "| 1. Autonomous Systems | ..." or "Option A: ..."
    patterns = (
        re.compile(r"^#{2,4}\s*(?:\d+[.)]\s+|Option\s+[A-Z0-9][:.)]\s+|Direction\s+\d+[:.)]\s+)([^\n]{3,110})$", re.M | re.I),
        re.compile(r"^\|\s*(\d+[.)]\s*[^|\n]{3,80})\s*\|", re.M),
        re.compile(r"^(?:Option|Idea|Direction)\s+([A-Z0-9]+[:.)]\s*[^\n]{3,100})$", re.M | re.I),
    )
    for pat in patterns:
        for m in pat.finditer(last_assistant):
            label = re.sub(r"\*+", "", m.group(1)).strip(" -:|.")
            if label and label not in entities:
                entities.append(label[:100])
            if len(entities) >= 12:
                return entities
    return entities


def _detect_conversation_operation(
    msg: str,
    *,
    has_prior_turns: bool,
    is_topic_change: bool,
    is_correction: bool,
    prior_entities: list[str],
) -> tuple[ConversationOperation, list[str], bool]:
    """Determine how this turn relates to prior entities and whether selection is locked."""
    if is_topic_change:
        return "topic_change", [], False
    if is_correction and has_prior_turns:
        return "correct", prior_entities[:12], bool(prior_entities)
    if not has_prior_turns:
        return "new_request", [], False

    low = (msg or "").lower()
    for op, pat in _SELECTION_OP_PATTERNS:
        if pat.search(msg or ""):
            selected: list[str] = []
            # If user refers to a specific ordinal/number ("option 2", "the third one"),
            # isolate that exact entity when available.
            if prior_entities:
                idx_hits: list[int] = []
                for m in re.finditer(r"\b(?:option|idea|direction|number|#)\s*([a-e1-5])\b", low):
                    tok = m.group(1)
                    idx = int(tok) if tok.isdigit() else _ORDINAL_TO_INDEX.get(tok, 0)
                    if 1 <= idx <= len(prior_entities) and idx not in idx_hits:
                        idx_hits.append(idx)
                for m in re.finditer(r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th)\b", low):
                    idx = _ORDINAL_TO_INDEX.get(m.group(1), 0)
                    if 1 <= idx <= len(prior_entities) and idx not in idx_hits:
                        idx_hits.append(idx)
                if idx_hits:
                    selected = [prior_entities[i - 1] for i in idx_hits]
                else:
                    selected = list(prior_entities[:12])
            lock = op in ("shortlist", "rank", "compare", "refine", "implement") and bool(selected)
            return op, selected, lock
    return "continue" if len((msg or "").split()) <= 16 else "new_request", [], False


def build_deterministic_plan(
    user_message: str,
    *,
    raw_idea: str = "",
    history: list[dict[str, str]] | None = None,
    domain_hint: str | None = None,
    project_title: str | None = None,
    resolved_entities: list[str] | None = None,
    resolved_operation: str | None = None,
) -> ExecutionPlan:
    """Domain-free fallback & fixture planner. Never fabricates domains or searches filler."""
    msg = (user_message or "").strip()
    idea = (raw_idea or "").strip()
    all_history = list(history or [])
    hist_list, epoch_seed, changed_now = active_topic_history(all_history, msg)
    # Constraints retain their existing explicit full-conversation semantics;
    # topic entities, candidate lists and domain hints are scoped to the epoch.
    user_hist = [
        str(m.get("content") or "").strip()
        for m in all_history
        if m.get("role") == "user" and str(m.get("content") or "").strip()
    ]
    has_prior_turns = len(hist_list) > 0
    if epoch_seed:
        idea = epoch_seed
        domain_hint = None
    lang = detect_language(msg or idea)

    # Pure greeting / social acknowledgment — minimal conversational plan.
    if _PURE_CONVERSATIONAL_RE.match(msg):
        understanding = RequestUnderstanding(
            user_goal="Greet or acknowledge in conversation",
            language=lang,
            conversation_state=ConversationState(
                is_follow_up=has_prior_turns,
                references_prior_turn=has_prior_turns,
            ),
            domain_specified=bool((domain_hint or "").strip()),
            research_domain=(domain_hint or "").strip() or None,
            ambiguity_level="low",
            complexity="simple",
        )
        return ExecutionPlan(
            understanding=understanding,
            capabilities=["conversational_response"],
            run_literature_retrieval=False,
            retrieval_queries=[],
            retrieval_rationale="Pure conversational message; literature search is unnecessary.",
            evidence_strictness="none",
            model_tier="fast",
            use_multi_draft=False,
            use_independent_verifier=False,
            response_mode="conversational",
            minimum_sufficient_reason="Single fast conversational response satisfies the greeting.",
            planner_source="deterministic_fallback",
        )

    # Parse constraints / topic resets via existing well-tested parser.
    intent = parse_research_intent(
        msg,
        idea=idea,
        history=user_hist,
        domain_hint=domain_hint,
    )

    is_topic_change = changed_now
    is_correction = bool(_CORRECTION_RE.search(msg))
    is_follow_up = has_prior_turns and not is_topic_change and (
        bool(_FOLLOWUP_RE.search(msg)) or len(msg.split()) <= 18
    )
    prior_entities = _extract_prior_candidate_entities(hist_list) if has_prior_turns and not is_topic_change else []
    conv_op, referenced_entities, selection_lock = _detect_conversation_operation(
        msg,
        has_prior_turns=has_prior_turns,
        is_topic_change=is_topic_change,
        is_correction=is_correction,
        prior_entities=prior_entities,
    )
    if resolved_entities and not is_topic_change:
        referenced_entities = list(resolved_entities[:12])
        selection_lock = True
        if resolved_operation and resolved_operation not in ("none", "topic_change"):
            conv_op = resolved_operation  # type: ignore[assignment]
    if selection_lock:
        is_follow_up = True

    # If the user explicitly changed topic, isolate retrieval strictly from stale idea/history.
    # Also if raw_idea == msg (first turn), don't duplicate.
    if is_topic_change:
        active_topic_text = msg
        if not extract_substantive_concepts(msg):
            # Follow-up after a prior topic change.
            for h in reversed(user_hist):
                if _TOPIC_CHANGE_RE.search(h):
                    active_topic_text = f"{h} {msg}"
                    break
    elif epoch_seed:
        active_topic_text = f"{epoch_seed} {msg}"
    elif idea and idea != msg and not (has_prior_turns and is_correction):
        # Use cleaned problem statement from intent (which already respects topic resets).
        active_topic_text = f"{intent.problem_statement} {msg}"
    else:
        active_topic_text = msg or idea

    # Avoid polluting scientific concepts with an empty/generic project title or domain.
    excluded = _extract_excluded_concepts(active_topic_text)
    raw_concepts = extract_substantive_concepts(active_topic_text, excluded=excluded)
    # Keep explicitly passed project domain only if it's non-generic and topic didn't shift.
    clean_domain_hint = (domain_hint or "").strip()
    if clean_domain_hint and not is_topic_change:
        hint_concepts = _substantive_subject_concepts(
            extract_substantive_concepts(clean_domain_hint, excluded=excluded)
        )
        for hc in hint_concepts:
            if hc.lower() not in {c.lower() for c in raw_concepts}:
                raw_concepts.append(hc)

    subject_concepts = _substantive_subject_concepts(raw_concepts)
    # When selection_lock is active with resolved entities, those entities ARE
    # the active scientific domain/concepts — never let meta-only follow-up phrasing
    # hide the referenced candidates.
    if selection_lock and referenced_entities:
        ent_concepts = extract_substantive_concepts(" ".join(referenced_entities[:8]), excluded=excluded)
        for ec in ent_concepts:
            if ec.lower() not in {c.lower() for c in raw_concepts}:
                raw_concepts.append(ec)
        subject_concepts = _substantive_subject_concepts(raw_concepts)
    # Treat concepts as real ONLY when at least one non-generic subject word exists.
    msg_concepts = _substantive_subject_concepts(
        extract_substantive_concepts(msg, excluded=excluded)
    )
    domain_specified = bool(subject_concepts) or (selection_lock and bool(referenced_entities))
    broad_exploration = _is_broad_exploration(msg, subject_concepts, intent)

    # Wait: if the message asks for general "best paper ideas" with NO topic, even if
    # raw_idea is identical to msg, domain_specified is False.
    # What if raw_idea has a real topic and the user asks a follow-up like
    # "Where can I get data?" -> domain_specified is True (from raw_idea)!
    if not domain_specified and clean_domain_hint and not is_topic_change:
        if _substantive_subject_concepts(extract_substantive_concepts(clean_domain_hint)):
            domain_specified = True

    # Detect generic multilingual idea-request turns when using deterministic fallback
    # (in live mode the LLM planner understands every language natively).
    is_ml_generic_exploration = any(p.search(msg) for p in _MULTILINGUAL_EXPLORATION_PATTERNS)
    if is_ml_generic_exploration and not any(
        re.fullmatch(r"[A-Za-z][A-Za-z0-9.+/-]*", c) and c.lower() not in _MULTILINGUAL_GENERIC_WORDS
        for c in subject_concepts
    ):
        subject_concepts = []
        raw_concepts = []
        domain_specified = False

    wants_ideas = bool(
        _BROAD_IDEA_REQUEST_RE.search(msg)
        or _PLURAL_IDEAS_RE.search(msg)
        or is_ml_generic_exploration
    )
    idea_count = _requested_idea_count(msg) or (4 if (broad_exploration or wants_ideas) else None)

    sections = set(intent.requested_sections)
    # CRITICAL FIX: The word "paper" in "best paper ideas" is NOT a literature review request!
    if broad_exploration or (wants_ideas and not re.search(r"\b(?:prior work|related work|literature|citations?|doi|references?|which papers|existing papers)\b", msg, re.I)):
        sections.discard("literature")

    bounded_source_workflow = bounded_workflow_request(msg)
    wants_code = bool(_CODE_ASSIST_RE.search(msg)) and (
        not bounded_source_workflow or bool(_EXPLICIT_CODE_OUTPUT_RE.search(msg))
    )
    wants_writing = bool(_WRITING_ASSIST_RE.search(msg)) or ("writing" in sections)
    wants_datasets = "datasets" in sections
    resolved_budget = intent.budget
    if not resolved_budget or resolved_budget == "budget":
        b_match = _MONEY_BUDGET_BEFORE_RE.search(msg)
        if b_match:
            resolved_budget = b_match.group(0).strip()

    wants_timeline = ("timeline" in sections) or bool(_ROADMAP_RE.search(msg))
    # Source dependence is separate from generic "paper" mentions, and an
    # explicit request must not disappear only because the phrasing is novel.
    wants_literature = ("literature" in sections or publication_evidence_requested(msg)) and domain_specified and not broad_exploration
    if external_search_forbidden(msg):
        wants_literature = False
    wants_methods = "methods" in sections
    wants_evaluation = "evaluation" in sections
    wants_implement = "implement" in sections or bounded_source_workflow
    wants_novelty = "novelty" in sections
    wants_explain = "explain" in sections and not wants_literature
    wants_compare = "compare" in sections
    wants_ethics = "ethics" in sections
    wants_reviewer = "reviewer" in sections
    wants_results = "results" in sections

    from .task_scope import local_task
    scope = local_task(msg)
    if scope:
        wants_literature = wants_datasets = False
        # The user mentions missing literature as a limitation, not a retrieval command.
        if scope == "integrity_planning":
            wants_novelty = True
        if scope == "grouped_validation":
            wants_evaluation = wants_implement = True

    # Supplement timeline extraction for natural "with ... and 3 weeks" phrasing
    # without misreading scientific duration phrases like "growth for 3 weeks".
    resolved_timeline = intent.timeline
    if not resolved_timeline or resolved_timeline == "requested":
        dur_match = _CONSTRAINED_DURATION_RE.search(msg)
        if dur_match:
            c_raw = dur_match.group("count").lower()
            u_raw = dur_match.group("unit").lower().rstrip("s")
            resolved_timeline = f"{c_raw} {u_raw if c_raw in ('1', 'one') else u_raw + 's'}"

    # Retain prior decisions/constraints without contaminating new topics.
    retained_decisions: list[str] = []
    if resolved_budget:
        retained_decisions.append(f"budget: {resolved_budget}")
    if resolved_timeline:
        retained_decisions.append(f"timeline: {resolved_timeline}")
    for c in intent.technical_constraints:
        if c not in retained_decisions and not c.startswith("zero budget") and not (c == "budget" and resolved_budget):
            retained_decisions.append(c)

    missing_info: list[str] = []
    clarification_questions: list[str] = []
    if not domain_specified:
        missing_info.append("research domain or problem area")
        missing_info.append("available data, hardware, or skills")
        missing_info.append("time horizon and budget constraints")
        clarification_questions.append(
            "Which broad field or problem interests you most (for example: software/AI, hardware/IoT, sustainability, health, education, finance, or something else)?"
        )
        clarification_questions.append(
            "What constraints should we design around (available time, compute/hardware, data access, or solo vs team)?"
        )
    elif broad_exploration:
        missing_info.append("specific sub-problem or target user")
        if not intent.budget:
            missing_info.append("budget/compute constraints")
        if not intent.timeline:
            missing_info.append("timeline")
        clarification_questions.append(
            "What time window and resources (laptop only, cloud GPU, hardware, or existing dataset) do you have available?"
        )

    justified_assumptions: list[str] = []
    if re.search(r"\b(?:b\.?tech|undergrad|final[- ]year|capstone)\b", msg, re.I):
        justified_assumptions.append(
            "Assumes undergraduate capstone scope: feasible without expensive lab equipment or large human-subject trials unless specified."
        )
    if intent.budget:
        justified_assumptions.append(f"Must stay within stated budget: {intent.budget}.")
    if intent.timeline:
        justified_assumptions.append(f"Must fit within stated timeline: {intent.timeline}.")

    # Build capabilities list dynamically (open-ended, composable).
    capabilities: list[str] = []
    if broad_exploration or wants_ideas:
        capabilities.append("research_discovery")
        capabilities.append("feasibility_assessment")
    if wants_literature or (wants_datasets and domain_specified and len(subject_concepts) >= 2 and not broad_exploration):
        capabilities.append("literature_retrieval")
    if wants_datasets:
        capabilities.append("dataset_guidance")
    if wants_methods or wants_evaluation or wants_novelty or wants_results or wants_reviewer:
        capabilities.append("scientific_analysis")
    if wants_implement or (wants_evaluation and domain_specified and not broad_exploration):
        capabilities.append("experiment_design")
    if wants_timeline:
        capabilities.append("planning")
    if wants_code:
        capabilities.append("code_assistance")
    if wants_writing:
        capabilities.append("writing_assistance")
    if wants_explain or wants_compare or wants_ethics:
        capabilities.append("reasoning_explanation")
    if clarification_questions and (not domain_specified or broad_exploration):
        capabilities.append("clarification")
    if not capabilities:
        capabilities.append("conversational_response" if len(msg.split()) <= 10 else "scientific_analysis")

    # Determine whether external literature retrieval materially helps.
    run_retrieval = bool(
        domain_specified
        and not broad_exploration
        and len(subject_concepts) >= 1
        and (
            wants_literature
            or (
                domain_specified
                and (wants_novelty or wants_methods or wants_evaluation or wants_implement or wants_compare)
                and not (wants_explain or wants_writing or wants_code or wants_ethics)
                and len(subject_concepts) >= 2
            )
            or (
                # First concrete research turn with a clearly defined topic (>= 3 subject concepts)
                # where user isn't purely asking for explanation/code/writing/greeting.
                not has_prior_turns
                and len(subject_concepts) >= 3
                and not (wants_explain or wants_writing or wants_code or wants_ethics or wants_timeline)
            )
        )
    )

    if external_search_forbidden(msg):
        run_retrieval = False

    # A user-supplied result diagnostic does not become a literature task
    # simply because evaluation words or multiple scientific tokens appear.
    local_diagnostic = (direct_diagnostic(msg) and not (wants_literature or wants_novelty)) or bool(scope)
    if local_diagnostic:
        run_retrieval = False
        wants_results = True
        wants_datasets = False
        capabilities = [c for c in capabilities if c not in ("literature_retrieval", "dataset_guidance")]
        if "scientific_analysis" not in capabilities:
            capabilities.append("scientific_analysis")

    scientific_topic = (
        " ".join(raw_concepts[:8]).strip() if domain_specified else None
    )
    research_domain = (
        clean_domain_hint
        if (clean_domain_hint and not is_topic_change and domain_specified)
        else (" ".join(subject_concepts[:4]).strip() if domain_specified else None)
    )

    queries: list[str] = []
    if run_retrieval:
        if selection_lock and referenced_entities:
            # Ground retrieval directly on the referenced candidate entities rather
            # than conversational shortlisting meta-instructions.
            queries = _sanitize_retrieval_queries(
                list(referenced_entities[:5]),
                raw_concepts + [tok for e in referenced_entities[:5] for tok in extract_substantive_concepts(e, max_concepts=4)],
                excluded,
            )
        else:
            queries = _compose_queries_from_concepts(
                subject_concepts if subject_concepts else raw_concepts,
                scientific_topic,
                intent.methods_named,
                wants_datasets,
                wants_evaluation,
            )
        if not queries:
            run_retrieval = False

    # Pick minimum sufficient response mode.
    if local_diagnostic:
        response_mode: ResponseMode = "focused_answer"
    elif not domain_specified and (broad_exploration or wants_ideas):
        response_mode: ResponseMode = "exploratory_ideas"
    elif not domain_specified and not wants_code and not wants_writing and not wants_explain:
        response_mode = "collaborative_clarification"
    elif broad_exploration:
        response_mode = "exploratory_ideas"
    elif run_retrieval:
        response_mode = "evidence_grounded"
    else:
        response_mode = "focused_answer"

    # Multi-intent goals description (open-ended).
    multi_goals: list[str] = []
    if broad_exploration or wants_ideas:
        multi_goals.append("Propose diverse, feasible candidate research directions")
    if wants_literature:
        multi_goals.append("Identify and evaluate relevant prior literature")
    if wants_datasets:
        multi_goals.append("Identify suitable data sources or collection routes")
    if wants_methods:
        multi_goals.append("Recommend methods and baselines")
    if wants_evaluation:
        multi_goals.append("Define appropriate evaluation metrics and validation")
    if wants_novelty:
        multi_goals.append("Assess potential contribution and novelty boundaries")
    if wants_implement:
        multi_goals.append("Outline concrete implementation steps")
    if wants_timeline:
        multi_goals.append("Create a realistic constrained timeline")
    if wants_code:
        multi_goals.append("Provide technical/code assistance")
    if wants_writing:
        multi_goals.append("Draft or refine requested research writing")
    if wants_ethics:
        multi_goals.append("Address ethics, privacy, or permissions")
    if wants_reviewer:
        multi_goals.append("Address reviewer feedback rigorously")
    if wants_results:
        multi_goals.append("Interpret experimental results and diagnostics")
    if not multi_goals:
        multi_goals.append("Directly answer the user's request")

    ambiguity: Literal["low", "medium", "high"] = (
        "high" if not domain_specified else ("medium" if broad_exploration else "low")
    )
    complexity: Literal["simple", "moderate", "complex"] = (
        "complex"
        if (run_retrieval and len(multi_goals) >= 2) or (wants_novelty and wants_evaluation and domain_specified)
        else ("moderate" if (broad_exploration or len(multi_goals) >= 2 or wants_code or wants_writing) else "simple")
    )

    # Minimum sufficient orchestration!
    if response_mode in ("conversational", "collaborative_clarification"):
        model_tier: ModelTier = "fast"
        use_multi_draft = False
        use_verifier = False
    elif response_mode == "exploratory_ideas":
        model_tier = "balanced"
        use_multi_draft = False
        use_verifier = True
    elif response_mode == "evidence_grounded":
        model_tier = "strong" if complexity == "complex" else "balanced"
        use_multi_draft = complexity == "complex"
        use_verifier = True
    else:
        model_tier = "balanced" if complexity != "simple" else "fast"
        use_multi_draft = False
        use_verifier = wants_novelty or wants_evaluation or wants_results or wants_reviewer

    evidence_strictness: EvidenceStrictness = (
        "strict_scientific" if run_retrieval else ("contextual" if (wants_novelty or wants_evaluation or broad_exploration) else "none")
    )

    understanding = RequestUnderstanding(
        user_goal=msg[:300] or idea[:300],
        language=lang,
        conversation_state=ConversationState(
            is_follow_up=is_follow_up,
            is_topic_change=is_topic_change,
            is_correction=is_correction,
            references_prior_turn=has_prior_turns and not is_topic_change,
            conversation_operation=conv_op,
            referenced_entities=referenced_entities,
            selection_lock=selection_lock,
            prior_decisions_retained=retained_decisions,
            stale_context_discarded=is_topic_change,
        ),
        domain_specified=domain_specified,
        research_domain=research_domain,
        scientific_topic=scientific_topic,
        scientific_concepts=raw_concepts,
        excluded_concepts=excluded,
        known_information=[
            *[f"constraint: {c}" for c in retained_decisions],
            *(["topic provided"] if domain_specified else []),
        ],
        missing_information=missing_info,
        justified_assumptions=justified_assumptions,
        explicit_constraints=retained_decisions,
        budget=resolved_budget,
        timeline=resolved_timeline,
        output_preferences=OutputPreferences(
            desired_format=(
                "diverse_options_with_comparison"
                if response_mode == "exploratory_ideas"
                else "evidence_synthesis"
                if response_mode == "evidence_grounded"
                else "adaptive_prose"
            ),
            depth="deep" if complexity == "complex" else ("brief" if complexity == "simple" else "moderate"),
            idea_count=idea_count,
            wants_citations=wants_literature,
            wants_tables=wants_literature or wants_compare or response_mode == "exploratory_ideas",
            wants_datasets=wants_datasets,
            wants_experiment_plan=wants_implement or (wants_evaluation and domain_specified and not broad_exploration and not local_diagnostic),
            wants_timeline=wants_timeline,
            wants_code=wants_code,
            wants_writing=wants_writing,
        ),
        clarification_needed=bool(not local_diagnostic and clarification_questions and (not domain_specified or broad_exploration)),
        clarification_reason=(
            "No research domain or problem area was specified."
            if not domain_specified
            else ("Topic is broad; narrowing constraints will make recommendations sharper." if broad_exploration else None)
        ),
        clarification_questions=clarification_questions[:2],
        ambiguity_level=ambiguity,
        complexity=complexity,
        multi_intent_goals=multi_goals,
    )

    return ExecutionPlan(
        understanding=understanding,
        capabilities=capabilities,
        run_literature_retrieval=run_retrieval,
        direct_diagnostic=local_diagnostic,
        retrieval_queries=queries,
        retrieval_rationale=(
            f"Scientific concepts identified ({', '.join(subject_concepts[:6])}) and prior work materially improves the answer."
            if run_retrieval
            else (
                "No concrete scientific topic specified; skipping retrieval to avoid unrelated papers."
                if not domain_specified
                else "Exploratory discovery turn; generate diverse directions before searching literature."
                if broad_exploration
                else "Literature retrieval is unnecessary for this specific request."
            )
        ),
        evidence_strictness=evidence_strictness,
        include_literature_table=run_retrieval and wants_literature,
        include_dataset_sources=wants_datasets and domain_specified and not broad_exploration and not external_search_forbidden(msg),
        include_experiment_protocol=wants_implement and domain_specified and not broad_exploration,
        include_novelty_assessment=wants_novelty,
        include_timeline=wants_timeline,
        generate_candidate_ideas=broad_exploration or wants_ideas,
        target_idea_count=idea_count,
        model_tier=model_tier,
        use_multi_draft=use_multi_draft,
        use_independent_verifier=use_verifier,
        response_mode=response_mode,
        minimum_sufficient_reason=(
            f"mode={response_mode}, tier={model_tier}, retrieval={run_retrieval}, "
            f"multi_draft={use_multi_draft}, verifier={use_verifier}"
        ),
        planner_source="deterministic_fallback",
    )


PLANNER_SCHEMA_HINT = (
    'Shape: {"user_goal":string,"language":string,'
    '"is_follow_up":bool,"is_topic_change":bool,"is_correction":bool,'
    '"stale_context_discarded":bool,"prior_decisions_retained":[string],'
    '"domain_specified":bool,"research_domain":string|null,'
    '"scientific_topic":string|null,"scientific_concepts":[string],'
    '"excluded_concepts":[string],'
    '"known_information":[string],"missing_information":[string],'
    '"justified_assumptions":[string],"explicit_constraints":[string],'
    '"budget":string|null,"timeline":string|null,'
    '"multi_intent_goals":[string],'
    '"ambiguity_level":"low"|"medium"|"high",'
    '"complexity":"simple"|"moderate"|"complex",'
    '"clarification_needed":bool,"clarification_questions":[string],'
    '"capabilities":[string],'
    '"run_literature_retrieval":bool,"retrieval_queries":[string],'
    '"retrieval_rationale":string,'
    '"evidence_strictness":"none"|"contextual"|"strict_scientific",'
    '"include_literature_table":bool,"include_dataset_sources":bool,'
    '"include_experiment_protocol":bool,"include_novelty_assessment":bool,'
    '"include_timeline":bool,"generate_candidate_ideas":bool,'
    '"target_idea_count":int|null,'
    '"response_mode":"conversational"|"exploratory_ideas"|"focused_answer"|"evidence_grounded"|"collaborative_clarification",'
    '"wants_code":bool,"wants_writing":bool,"wants_tables":bool,"wants_citations":bool}'
)

PLANNER_SYSTEM_PROMPT = (
    "You are the internal semantic understanding and execution planner for ResearchFlow, "
    "a universal scientific research assistant. Analyze ANY user request across ANY "
    "discipline, language, formality level, spelling variation, or conversation history.\n"
    "CORE RULES:\n"
    "1. NEVER invent or silently select a research domain when the user did not specify one. "
    "If a student says 'give me best paper ideas for my btech final year to improve existing "
    "ones with better accuracy', domain_specified=false, research_domain=null, "
    "scientific_concepts=[], run_literature_retrieval=false, retrieval_queries=[], "
    "response_mode='exploratory_ideas', generate_candidate_ideas=true.\n"
    "2. SEPARATE conversational greetings, academic degree/year framing, constraints "
    "(budget, timeline, hardware, no-GPU), and output preferences from scientific search "
    "concepts. NEVER put filler words ('best', 'improve', 'better', 'accuracy', 'final', "
    "'year', 'paper', 'ideas', 'student', 'existing', 'ones', 'all', 'hi') into "
    "retrieval_queries.\n"
    "3. Respect conversation history: detect follow-ups, corrections, approved decisions, "
    "and topic shifts. If the user explicitly switches topics, set is_topic_change=true "
    "and stale_context_discarded=true, and EXCLUDE the old topic from scientific_concepts "
    "and retrieval_queries while retaining still-valid budget/timeline/resource constraints.\n"
    "4. Detect excluded/negated concepts ('not X', 'instead of Y') and put them in "
    "excluded_concepts.\n"
    "5. Use the MINIMUM SUFFICIENT plan: do NOT set run_literature_retrieval=true for "
    "greetings, pure clarifications, broad idea brainstorming with no concrete task, pure "
    "code debugging, pure text rewriting, or simple conceptual explanations. Set "
    "run_literature_retrieval=true ONLY when real published papers will materially improve "
    "the answer and clean scientific concepts exist.\n"
    "6. Detect the user's language (ISO code like 'en', 'hi', 'te', 'es', 'fr', etc.) and "
    "handle multilingual or code-mixed text accurately.\n"
    "7. Support multi-intent requests (list all goals in multi_intent_goals).\n"
    "8. Output JSON only. Do NOT write the final answer to the user."
)


def _apply_plan_guardrails(
    llm_raw: dict[str, Any],
    fallback: ExecutionPlan,
) -> ExecutionPlan:
    """Merge an LLM planner output with deterministic safety guardrails.

    The LLM provides universal semantic/multilingual understanding; deterministic
    guardrails guarantee filler never becomes a search query, unspecified domains
    never trigger retrieval, and explicit user constraints are never dropped.
    """
    fb_u = fallback.understanding
    excluded = list(
        dict.fromkeys(
            [str(x).strip().lower() for x in (llm_raw.get("excluded_concepts") or []) if str(x).strip()]
            + list(fb_u.excluded_concepts)
        )
    )
    raw_concepts = [
        str(x).strip()
        for x in (llm_raw.get("scientific_concepts") or [])
        if str(x).strip()
        and not is_meta_or_discourse_token(str(x))
        and str(x).strip().lower() not in excluded
    ]
    # Guard against multi-word filler concepts like "better accuracy" or "final year".
    clean_concepts: list[str] = []
    for concept in raw_concepts:
        parts = [p for p in re.findall(r"[A-Za-z0-9.+/-]+|[\u00C0-\u024F\u0400-\u1FFF\u3040-\u9FFF\uAC00-\uD7AF]+", concept)
                 if not is_meta_or_discourse_token(p) and p.lower() not in excluded]
        if parts and any(p.lower() not in GENERIC_RESEARCH_TERMS for p in parts):
            clean_concepts.append(" ".join(parts))

    domain_specified = bool(llm_raw.get("domain_specified")) and bool(clean_concepts)
    # If the LLM says domain_specified=false, strictly trust it — never invent a domain.
    if llm_raw.get("domain_specified") is False:
        domain_specified = False
    research_domain = (
        str(llm_raw.get("research_domain")).strip()
        if domain_specified and llm_raw.get("research_domain")
        else None
    )
    scientific_topic = (
        str(llm_raw.get("scientific_topic")).strip()
        if domain_specified and llm_raw.get("scientific_topic")
        else (" ".join(clean_concepts[:6]) if domain_specified else None)
    )

    # Preserve explicit constraints detected deterministically (never lose budget/timeline).
    llm_constraints = [
        str(c).strip() for c in (llm_raw.get("explicit_constraints") or []) if str(c).strip()
    ]
    merged_constraints = list(dict.fromkeys(fb_u.explicit_constraints + llm_constraints))
    budget = fb_u.budget or (str(llm_raw.get("budget")).strip() if llm_raw.get("budget") else None)
    timeline = fb_u.timeline or (str(llm_raw.get("timeline")).strip() if llm_raw.get("timeline") else None)

    raw_queries = [str(q).strip() for q in (llm_raw.get("retrieval_queries") or []) if str(q).strip()]
    sanitized_queries = _sanitize_retrieval_queries(raw_queries, clean_concepts, excluded)

    run_retrieval = bool(llm_raw.get("run_literature_retrieval")) and domain_specified and bool(sanitized_queries)
    raw_mode = str(llm_raw.get("response_mode") or fallback.response_mode)
    allowed_modes = {
        "conversational",
        "exploratory_ideas",
        "focused_answer",
        "evidence_grounded",
        "collaborative_clarification",
    }
    response_mode: ResponseMode = raw_mode if raw_mode in allowed_modes else fallback.response_mode  # type: ignore[assignment]
    if not domain_specified and response_mode == "evidence_grounded":
        response_mode = "exploratory_ideas" if llm_raw.get("generate_candidate_ideas") else "collaborative_clarification"
    if response_mode in ("conversational", "collaborative_clarification", "exploratory_ideas") and not bool(llm_raw.get("domain_specified")):
        run_retrieval = False
        sanitized_queries = []

    raw_strictness = str(llm_raw.get("evidence_strictness") or fallback.evidence_strictness)
    evidence_strictness: EvidenceStrictness = (
        raw_strictness
        if raw_strictness in ("none", "contextual", "strict_scientific")
        else ("strict_scientific" if run_retrieval else "none")
    )  # type: ignore[assignment]

    raw_amb = str(llm_raw.get("ambiguity_level") or fb_u.ambiguity_level)
    ambiguity: Literal["low", "medium", "high"] = (
        raw_amb if raw_amb in ("low", "medium", "high") else fb_u.ambiguity_level
    )  # type: ignore[assignment]
    raw_cmp = str(llm_raw.get("complexity") or fb_u.complexity)
    complexity: Literal["simple", "moderate", "complex"] = (
        raw_cmp if raw_cmp in ("simple", "moderate", "complex") else fb_u.complexity
    )  # type: ignore[assignment]

    # Minimum sufficient orchestration derived from validated plan.
    if response_mode in ("conversational", "collaborative_clarification"):
        model_tier: ModelTier = "fast"
        use_multi_draft = False
        use_verifier = False
    elif response_mode == "exploratory_ideas":
        model_tier = "balanced"
        use_multi_draft = False
        use_verifier = True
    elif run_retrieval:
        model_tier = "strong" if complexity == "complex" else "balanced"
        use_multi_draft = complexity == "complex"
        use_verifier = True
    else:
        model_tier = "balanced" if complexity != "simple" else "fast"
        use_multi_draft = False
        use_verifier = bool(llm_raw.get("include_novelty_assessment")) or complexity == "complex"

    target_count = llm_raw.get("target_idea_count")
    if isinstance(target_count, int):
        target_count = max(2, min(target_count, 10))
    else:
        target_count = fb_u.output_preferences.idea_count

    capabilities = [
        str(c).strip() for c in (llm_raw.get("capabilities") or fallback.capabilities) if str(c).strip()
    ]
    if not capabilities:
        capabilities = list(fallback.capabilities)

    clar_qs = [
        str(q).strip() for q in (llm_raw.get("clarification_questions") or []) if str(q).strip()
    ][:2]

    understanding = RequestUnderstanding(
        user_goal=str(llm_raw.get("user_goal") or fb_u.user_goal).strip()[:300],
        language=str(llm_raw.get("language") or fb_u.language).strip()[:16] or "en",
        conversation_state=ConversationState(
            is_follow_up=bool(llm_raw.get("is_follow_up", fb_u.conversation_state.is_follow_up)),
            is_topic_change=bool(llm_raw.get("is_topic_change", fb_u.conversation_state.is_topic_change)),
            is_correction=bool(llm_raw.get("is_correction", fb_u.conversation_state.is_correction)),
            references_prior_turn=bool(llm_raw.get("is_follow_up", fb_u.conversation_state.references_prior_turn)),
            prior_decisions_retained=list(
                dict.fromkeys(
                    [str(x).strip() for x in (llm_raw.get("prior_decisions_retained") or []) if str(x).strip()]
                    + fb_u.conversation_state.prior_decisions_retained
                )
            ),
            stale_context_discarded=bool(
                llm_raw.get("stale_context_discarded", fb_u.conversation_state.stale_context_discarded)
            ),
        ),
        domain_specified=domain_specified,
        research_domain=research_domain,
        scientific_topic=scientific_topic,
        scientific_concepts=clean_concepts,
        excluded_concepts=excluded,
        known_information=[str(x).strip() for x in (llm_raw.get("known_information") or fb_u.known_information) if str(x).strip()],
        missing_information=[str(x).strip() for x in (llm_raw.get("missing_information") or fb_u.missing_information) if str(x).strip()],
        justified_assumptions=[str(x).strip() for x in (llm_raw.get("justified_assumptions") or fb_u.justified_assumptions) if str(x).strip()],
        explicit_constraints=merged_constraints,
        budget=budget,
        timeline=timeline,
        output_preferences=OutputPreferences(
            desired_format=fb_u.output_preferences.desired_format,
            depth="deep" if complexity == "complex" else ("brief" if complexity == "simple" else "moderate"),
            idea_count=target_count,
            wants_citations=bool(llm_raw.get("wants_citations", False)) and run_retrieval,
            wants_tables=bool(llm_raw.get("wants_tables", fb_u.output_preferences.wants_tables)),
            wants_datasets=bool(llm_raw.get("include_dataset_sources", fb_u.output_preferences.wants_datasets)),
            wants_experiment_plan=bool(llm_raw.get("include_experiment_protocol", fb_u.output_preferences.wants_experiment_plan)),
            wants_timeline=bool(llm_raw.get("include_timeline", fb_u.output_preferences.wants_timeline)),
            wants_code=bool(llm_raw.get("wants_code", fb_u.output_preferences.wants_code)),
            wants_writing=bool(llm_raw.get("wants_writing", fb_u.output_preferences.wants_writing)),
        ),
        clarification_needed=bool(llm_raw.get("clarification_needed", fb_u.clarification_needed)),
        clarification_questions=clar_qs or fb_u.clarification_questions[:2],
        ambiguity_level=ambiguity,
        complexity=complexity,
        multi_intent_goals=[
            str(g).strip() for g in (llm_raw.get("multi_intent_goals") or fb_u.multi_intent_goals) if str(g).strip()
        ] or list(fb_u.multi_intent_goals),
    )

    return ExecutionPlan(
        understanding=understanding,
        capabilities=capabilities,
        run_literature_retrieval=run_retrieval,
        retrieval_queries=sanitized_queries if run_retrieval else [],
        retrieval_rationale=str(llm_raw.get("retrieval_rationale") or fallback.retrieval_rationale)[:300],
        evidence_strictness=evidence_strictness,
        include_literature_table=bool(llm_raw.get("include_literature_table", False)) and run_retrieval,
        include_dataset_sources=bool(llm_raw.get("include_dataset_sources", False)) and domain_specified and not (response_mode == "exploratory_ideas"),
        include_experiment_protocol=bool(llm_raw.get("include_experiment_protocol", False)) and domain_specified and not (response_mode == "exploratory_ideas"),
        include_novelty_assessment=bool(llm_raw.get("include_novelty_assessment", fallback.include_novelty_assessment)),
        include_timeline=bool(llm_raw.get("include_timeline", fallback.include_timeline)),
        generate_candidate_ideas=bool(llm_raw.get("generate_candidate_ideas", fallback.generate_candidate_ideas)),
        target_idea_count=target_count,
        model_tier=model_tier,
        use_multi_draft=use_multi_draft,
        use_independent_verifier=use_verifier,
        response_mode=response_mode,
        minimum_sufficient_reason=(
            f"mode={response_mode}, tier={model_tier}, retrieval={run_retrieval}, "
            f"multi_draft={use_multi_draft}, verifier={use_verifier}"
        ),
        planner_source="hybrid",
    )


def plan_request(
    *,
    user_message: str,
    raw_idea: str = "",
    history: list[dict[str, str]] | None = None,
    domain_hint: str | None = None,
    project_title: str | None = None,
    resolved_entities: list[str] | None = None,
    resolved_operation: str | None = None,
    llm_call: Callable[[str, str, str], dict[str, Any]] | None = None,
) -> ExecutionPlan:
    """Create the dynamic execution plan for any user request.

    In live mode with `llm_call`, uses the LLM planner for universal semantic
    understanding (any language, unseen domain, slang, typos, nuanced follow-ups)
    and wraps it in deterministic safety guardrails. Falls back cleanly to the
    deterministic planner if `llm_call` is None or fails.
    """
    fallback = build_deterministic_plan(
        user_message,
        raw_idea=raw_idea,
        history=history,
        domain_hint=domain_hint,
        project_title=project_title,
        resolved_entities=resolved_entities,
        resolved_operation=resolved_operation,
    )
    if (llm_call is None or fallback.direct_diagnostic
            or bounded_workflow_request(user_message)
            or external_search_forbidden(user_message)):
        return fallback
    # Pure greetings don't need a separate planner LLM call.
    if fallback.response_mode == "conversational" and _PURE_CONVERSATIONAL_RE.match(user_message or ""):
        return fallback

    # Preserve enough of the most recent assistant message so multi-option
    # brainstorming sets (e.g. 4 candidate ideas) are never truncated mid-list.
    scoped, epoch_seed, _ = active_topic_history(history, user_message)
    if epoch_seed:
        raw_idea, project_title, domain_hint = epoch_seed, None, None
    recent_msgs = scoped[-10:]
    hist_lines: list[str] = []
    for idx, m in enumerate(recent_msgs):
        role = (m.get("role") or "user").upper()
        cap = 2400 if (role == "ASSISTANT" and idx >= len(recent_msgs) - 2) else 900
        hist_lines.append(f"{role}: {str(m.get('content') or '')[:cap]}")
    history_block = "\n".join(hist_lines)
    planner_user = (
        f"Project title: {project_title or '(none)'}\n"
        f"Project domain hint: {domain_hint or '(none)'}\n"
        f"Original project seed/idea:\n{(raw_idea or '(none)')[:600]}\n\n"
        f"Recent conversation:\n{history_block or '(none yet)'}\n\n"
        f"Latest user message:\n{(user_message or '')[:1200]}\n\n"
        "Return the structured execution plan JSON."
    )
    try:
        raw = llm_call(PLANNER_SYSTEM_PROMPT, planner_user, PLANNER_SCHEMA_HINT)
        if not isinstance(raw, dict):
            return fallback
        return _apply_plan_guardrails(raw, fallback)
    except Exception:  # noqa: BLE001
        return fallback


def plan_to_compat_intent(plan: ExecutionPlan) -> ResearchIntent:
    """Build a ResearchIntent view for existing rendering/dataset/evidence utilities.

    Crucially, requested_sections reflects ONLY what the ExecutionPlan actually
    approved — preventing legacy forced literature/dataset/timeline sections.
    """
    u = plan.understanding
    sections: list[str] = []
    if plan.include_literature_table:
        sections.append("literature")
    if plan.include_dataset_sources:
        sections.append("datasets")
    if plan.include_timeline:
        sections.append("timeline")
    if plan.include_experiment_protocol:
        sections.append("implement")
    if plan.include_novelty_assessment:
        sections.append("novelty")
    if u.output_preferences.wants_code:
        sections.append("explain")
    if u.output_preferences.wants_writing:
        sections.append("writing")
    if not sections:
        sections.append("direct")

    search_terms = (
        [c.lower() for c in u.scientific_concepts if not is_meta_or_discourse_token(c)]
        if plan.run_literature_retrieval
        else []
    )
    return ResearchIntent(
        domain=u.research_domain or "unspecified",
        problem_statement=u.scientific_topic or (u.user_goal if u.domain_specified else ""),
        user_intent=plan.response_mode,
        research_questions=[],
        technical_constraints=list(u.explicit_constraints),
        budget=u.budget,
        timeline=u.timeline,
        dataset_requirements=[],
        requested_sections=sections,
        search_terms=search_terms[:16],
        sensors_or_technologies=[],
        methods_named=[],
        exploratory=plan.response_mode == "exploratory_ideas",
    )


def plan_telemetry(plan: ExecutionPlan) -> dict[str, Any]:
    """Safe, non-sensitive telemetry summary for logs and _meta (never exposes reasoning traces)."""
    return {
        "planner_source": plan.planner_source,
        "response_mode": plan.response_mode,
        "model_tier": plan.model_tier,
        "domain_specified": plan.understanding.domain_specified,
        "language": plan.understanding.language,
        "ambiguity_level": plan.understanding.ambiguity_level,
        "complexity": plan.understanding.complexity,
        "run_literature_retrieval": plan.run_literature_retrieval,
        "retrieval_query_count": len(plan.retrieval_queries),
        "use_multi_draft": plan.use_multi_draft,
        "use_independent_verifier": plan.use_independent_verifier,
        "capabilities": plan.capabilities[:8],
    }
