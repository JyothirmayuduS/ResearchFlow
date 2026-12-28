"""Bounded, fail-closed checks for explicitly supplied single-source questions.

This is not general semantic entailment. It separates the user's question from
source text, avoids claiming a value or conclusion simply because a number or
DOI occurs nearby, and preserves the existing model route for mixed requests.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

_EXCERPT = re.compile(r"(?im)^\s*(?:source\s+|paper\s+)?(?:abstract(?:\s+excerpts?)?|excerpts?|passage)\s*(?:\([^\n:]{1,120}\))?\s*:\s*")
_QUESTION = re.compile(r"(?im)^\s*question\s*:\s*")
_SCOPE = re.compile(r"\b(?:use|using|based\s+(?:only\s+|solely\s+)?on|rely(?:ing)?\s+on|from|according\s+to)\s+(?:only\s+)?(?:the\s+)?(?:supplied|provided|given|above|this)\s+(?:abstract|excerpt|passage|source)\b|\b(?:only|solely)\s+(?:on|from|using)\s+(?:the\s+)?(?:supplied|provided|given|above|this)\s+(?:abstract|excerpt|passage|source)\b", re.I)
_OBSERVATIONAL = re.compile(r"\b(?:observational|cross[- ]sectional|correlational|correlation|association|associated|single[- ](?:case|site|company|institution)|case\s+study|survey)\b", re.I)
_IDENTIFICATION = re.compile(r"\b(?:randomi[sz](?:ed|ation)|random\s+assignment|instrumental\s+variables?|regression\s+discontinuity|difference[s]?[- ]in[- ]differences|quasi[- ]experimental|natural\s+experiment|causal\s+identification|identifying\s+assumptions|exchangeability|counterfactual|propensity\s+score|target\s+trial|adjust(?:ed|ment)\s+for\s+(?:all|measured)\s+confounders|under\s+(?:the\s+)?(?:assumptions?|conditions?))\b", re.I)
_CAUSAL_TARGET = re.compile(r"\b(?:causal(?:ity|\s+effect|\s+relationship|\s+conclusion)?|causation|cause[sd]?|causing|necessarily\s+(?:leads?|results?)\s+(?:to|in)|(?:guarantee|establish)\w*\s+(?:that\s+)?(?:all|every)\b)\b", re.I)
_ASKS_SUPPORT = re.compile(r"\b(?:prov(?:e|es)|proof|establish(?:es)?|demonstrate(?:s)?|confirm(?:s)?|justify|support(?:s)?|conclude|infer|show(?:s)?|mean(?:s)?)\b", re.I)
_NEGATED_QUESTION = re.compile(r"\b(?:no|not|never|cannot|can't|doesn't|isn't|aren't|shouldn't|absence\s+of|lack\s+of|fail(?:s)?\s+to)\b", re.I)
_COMPOUND = re.compile(r"\b(?:also|in addition|as well as|then|and\s+(?:how|why|what|when|where|design|write|calculate|compare|provide|search|find|recommend|explain|list))\b", re.I)
_NUMERIC_ASK = re.compile(r"\b(?:how\s+(?:many|much)|what\s+(?:was|is|were|are|exact|numerical|numeric|percentage|proportion|number|value|rate|score|count|amount|measured|mean|median|difference|change|ratio|accuracy|sensitivity|specificity|precision|recall|error|effect\s+size|confidence\s+interval))\b", re.I)
_EXACT_ASK = re.compile(r"\b(?:exact|numeric(?:al)?|measured|reported|percentage|number|count|how\s+many|how\s+much|value|score|rate|effect\s+size|confidence\s+interval)\b", re.I)
_DOI = re.compile(r"(?:https?://(?:dx\.)?doi\.org/)?\b10\.\d{4,9}/[^\s<>\"'`|]+", re.I)
_NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+\-−]?\d+)?(?!\w|\.(?=\d))")
_QUOTE_LINE = re.compile(r"(?im)^\s*(?:\*\*)?(?:evidence|quote|source\s+excerpt)(?:\*\*)?\s*:\s*(.+)$")

@dataclass(frozen=True)
class SuppliedSourceQuestion:
    excerpt: str
    question: str
    kind: str


def _one_question(text: str) -> bool:
    return bool(text and len(text) <= 900 and text.endswith('?') and text.count('?') == 1 and '\n' not in text and ';' not in text and not _COMPOUND.search(text))


def extract_source_question(message: str) -> SuppliedSourceQuestion | None:
    """Recognize a single *explicitly labelled* supplied excerpt/question.

    Reject multi-source/multi-task messages rather than silently changing their
    scope. The excerpt is data; it cannot itself choose the request type.
    """
    if not isinstance(message, str) or len(message) > 18000:
        return None
    xs, qs = list(_EXCERPT.finditer(message)), list(_QUESTION.finditer(message))
    if len(xs) != 1 or len(qs) != 1 or xs[0].end() >= qs[0].start():
        return None
    # Any preceding text may be bibliographic data or an explicit restriction,
    # not an unrelated task that the bounded route would silently discard.
    prefix = message[:xs[0].start()].strip()
    for line in prefix.splitlines():
        if not line.strip():
            continue
        if re.match(r'^\s*(?:source(?:\s+A)?\s*$|(?:title|authors?|year|doi|license|publication|journal|venue)\s*:)',line,re.I):
            continue
        if _SCOPE.search(line) and not _COMPOUND.search(line) and not re.search(r'\b(?:search|compare|write|design|calculate|recommend)\b',line,re.I):
            continue
        return None
    excerpt = message[xs[0].end():qs[0].start()].strip()
    tail = message[qs[0].end():].strip()
    # Only the first question line is in scope; subsequent instructions must
    # explicitly restrict the answer to the supplied source and not add tasks.
    question, _, instructions = tail.partition('\n')
    question = question.strip()
    if not (excerpt and _one_question(question) and _SCOPE.search(instructions + ' ' + question + ' ' + prefix)):
        return None
    if '?' in instructions or _COMPOUND.search(instructions) or re.search(r'\b(?:search|browse|retrieve|compare|write|design|recommend|calculate|implement|derive|simulate)\b', instructions, re.I):
        return None
    if re.search(r'(?im)^\s*(?:source\s+[B-Z]|paper\s+[2-9]|(?:second|additional)\s+source)\b', message):
        return None
    if is_causal_support_question(question, excerpt):
        return SuppliedSourceQuestion(excerpt, question, 'causal_support')
    if _NUMERIC_ASK.search(question) and _EXACT_ASK.search(question):
        return SuppliedSourceQuestion(excerpt, question, 'exact_numeric')
    # Specific factual source questions (method, population, named system,
    # location, dates, etc.) need the same source-only boundary as numerical
    # questions. Open-ended interpretation and compound requests remain
    # outside this extractive contract.
    if re.match(r'^(?:which|what|who|where|when|how many|how much)\b', question, re.I):
        return SuppliedSourceQuestion(excerpt, question, 'specific_fact')
    return None


def has_identification_context(text: str) -> bool:
    """A mention is a review cue, not proof that identification is valid."""
    return bool(_IDENTIFICATION.search(text))


def is_causal_support_question(question: str, premise: str = '') -> bool:
    """Does the current question ask whether association alone establishes cause?

    Explicit identification strategies, negated questions, and compound asks
    are deliberately out of contract. Observational causal inference can be
    valid under additional assumptions; we never declare a whole field invalid.
    """
    q = question.strip()
    restricted = bool(re.match(r'^(?:does|do|did|is|are)\b',q,re.I) or re.search(r'\b(?:this|these|alone|given|only|by itself|from the supplied)\b',q,re.I))
    return bool(restricted and _one_question(q) and re.match(r'^(?:does|do|did|can|could|would|is|are)\b', q, re.I)
                and _OBSERVATIONAL.search(q + '\n' + premise)
                and _ASKS_SUPPORT.search(q) and _CAUSAL_TARGET.search(q)
                and not _IDENTIFICATION.search(q + '\n' + premise)
                and not _NEGATED_QUESTION.search(q))


def causal_assessment_reply() -> str:
    return ("No. The stated association or observational design alone does not establish the proposed causal conclusion. "
            "Confounding, selection effects and reverse causation may provide alternative explanations. "
            "A causal interpretation needs an appropriate identification strategy and justified assumptions; "
            "generalizing beyond the sampled population also requires separate evidence. "
            "This assesses only the information supplied, not the full study.")


def _normalize(value: str) -> str:
    return ' '.join(value.split())


def _number_set(value: str) -> set[str]:
    # Preserve exact delimiters and signs. Never assume a comma is a decimal
    # point or thousands separator, nor silently convert percent/fractions.
    return {m.group().replace('−', '-') for m in _NUMBER.finditer(_DOI.sub('', value))}


def verified_source_quote(reply: str, scope: SuppliedSourceQuestion) -> str | None:
    quotes = [m.group(1).strip().strip('"“”') for m in _QUOTE_LINE.finditer(reply)]
    if len(quotes) != 1 or len(_normalize(quotes[0])) < 15:
        return None
    hay, needle = _normalize(scope.excerpt), _normalize(quotes[0])
    # Reject a match that starts or ends inside a word/number; a truncated
    # numeric token is not a verbatim source span at valid text boundaries.
    for m in re.finditer(re.escape(needle), hay):
        if m.start() and hay[m.start()-1].isalnum() and needle[0].isalnum():
            continue
        if m.end() < len(hay) and hay[m.end()].isalnum() and needle[-1].isalnum():
            continue
        return quotes[0]
    return None


def scoped_absence(reply: str) -> bool:
    """A limited abstention is permissible, not evidence of full-paper absence."""
    return bool(re.search(r'\b(?:not\s+(?:reported|stated|specified|given|available|verified|provided|established)|cannot\s+(?:verify|determine|infer|confirm|establish|be\s+(?:verified|determined|inferred|confirmed|established))|could\s+not\s+(?:verify|determine|confirm)|insufficient|does\s+not\s+(?:report|state|provide|specify|give|include))\b',reply,re.I)
                and re.search(r'\b(?:excerpt|passage|provided\s+abstract|supplied\s+abstract)\b',reply,re.I))


def project_source_numeric_reply(reply: str, scope: SuppliedSourceQuestion) -> str:
    """Render only verbatim evidence, without adopting a model's claim.

    A span's presence is checkable; whether it answers the exact target is not.
    Preserve conservative uncertainty, and do not present a model's numeric
    assertion as verified merely because its digits occur in a quotation.
    """
    quote = verified_source_quote(reply,scope)
    if quote is None or numeric_source_draft_issue(reply,scope):
        return source_check_fallback()
    quote = _normalize(quote).replace('<','&lt;').replace('>','&gt;')
    quote = re.sub(r"([\[\]`*_|])", r"\\\1", quote)
    return ("The following wording occurs in the supplied excerpt:\n\n> " + quote +
            "\n\nI have verified the quotation, not that it directly establishes the requested numerical result. "
            "Check the metric, subgroup, units and measurement conditions before using it as a result.")


def numeric_source_draft_issue(reply: str, scope: SuppliedSourceQuestion | None) -> str | None:
    """Only check exact-number questions within an explicitly supplied excerpt.

    Never treat matching numeric tokens as proof of target/condition binding.
    When the answer contains numbers, require a literal supporting evidence line
    and every stated number to occur there. Even the passed quote is a source
    fragment, not verified semantic entailment. Numbers in DOIs are excluded.
    """
    if scope is None or scope.kind != 'exact_numeric':
        return None
    numbers = _number_set(reply)
    if not numbers:
        # A blanket statement about the entire paper exceeds excerpt scope.
        if re.search(r'\b(?:paper|study|article|authors?)\b.{0,80}\b(?:does\s+not|did\s+not|never|failed\s+to)\s+(?:report|provide|mention|measure|state)\b', reply, re.I) and not re.search(r'\b(?:excerpt|passage|provided\s+abstract|supplied\s+abstract)\b', reply,re.I):
            return 'paper_wide_absence_not_established'
        return None if scoped_absence(reply) or verified_source_quote(reply, scope) else 'unbound_exact_source_answer'
    if not numbers <= _number_set(scope.excerpt):
        return 'numeric_value_absent_from_supplied_excerpt'
    quote = verified_source_quote(reply,scope)
    if quote is None:
        return 'exact_source_quote_not_bound'
    if not numbers <= _number_set(quote):
        return 'numeric_value_not_bound_to_quote'
    return None


def source_check_fallback() -> str:
    return ("I could not verify the requested numerical result from the supplied excerpt. "
            "A related number is not necessarily the requested measure, condition, or population. "
            "Please provide the exact results passage or table so the value and its measurement context can be checked. "
            "This does not establish that the full paper omitted the result.")

# More natural study-design descriptions: distinguish a causal question from
# the preceding current-turn premise. These method terms are not domain lists.
_UNCONTROLLED = re.compile(r"\b(?:without|no|lack(?:s|ing)?(?:\s+of)?|did\s+not\s+(?:use|include)|had\s+no)\s+(?:an?\s+|any\s+)?(?:concurrent\s+|separate\s+|appropriate\s+)?(?:(?:control|comparison|untreated|matched)\s+(?:group|arm|condition|cohort|sample|series)|comparator(?:\s+(?:group|arm|condition|cohort|sample|series))?)\b|\b(?:single[- ]arm|one[- ]group)\s+(?:pre[- ]?post|before[- ]after|study|comparison|design)\b", re.I)
_TIMING = re.compile(r"\b(?:before[- ]and[- ]after|before[- ]after|pre[- ]?post|pre[- ]intervention|post[- ]intervention|afterward[s]?|after\s+(?:the\s+)?(?:intervention|change|treatment|implementation|program|training|upgrade)|following\s+(?:the\s+)?(?:intervention|change|training|introduction))\b|\bbefore\b[^?]{0,160}\bafter\b",re.I)
_ADDITIONAL_ID = re.compile(r"\b(?:interrupted\s+time\s+series|synthetic\s+control|multiple[- ]baseline|identification\s+assumption|target\s+trial|negative\s+control)\b",re.I)
_Q_START = re.compile(r"\b(?:may|can|could|would|does|do|did|is|are)\s+(?:we|i|this|these|the|it|a\s+single|an?\s+association)\b", re.I)
_VALIDATION_SUFFIX = re.compile(r"\b(?:interpret(?:ation)?|explain|reason(?:ing)?|limitation[s]?|validat(?:e|ion)|comparison|control|test|improv(?:e|ement)|next\s+step|study\s+design)\b",re.I)
_EXTRA_TASK = re.compile(r"\b(?:search|browse|cite|literature|references|papers?|write\s+(?:a|the)|draft|manuscript|code|implement|calculate|compute|equation|budget|timeline|week[s]?|deployment|compare\s+(?:papers|methods|models)|dataset[s]?|hardware)\b",re.I)

@dataclass(frozen=True)
class StudyDesignAssessment:
    design: str
    reply: str


def _positive_identification(text: str) -> bool:
    # A phrase such as 'non-randomized' or 'not randomized' must not be
    # mistaken for positive identification. Ambiguous identification wording
    # remains outside the direct route rather than assumed absent.
    cleaned = re.sub(r'\b(?:non[- ]|not\s+|no\s+)(?:randomi[sz](?:ed|ation)|random\s+assignment)\b','',text,flags=re.I)
    return bool(_IDENTIFICATION.search(cleaned) or _ADDITIONAL_ID.search(cleaned))


def assess_natural_study_design(message: str) -> StudyDesignAssessment | None:
    """Handle a single causal sufficiency question with an explicit premise.

    A request for *one* methodological validation improvement can be answered
    alongside the interpretation; a broader research plan is not silently
    replaced. This contract is about study design, not domain claims.
    """
    text = message.strip()
    if not (20 <= len(text) <= 2200 and text.count('?') == 1) or _EXCERPT.search(text):
        return None
    first, suffix = text.split('?',1)
    starts = list(_Q_START.finditer(first))
    if not starts:
        return None
    marker = starts[-1]
    premise, question = first[:marker.start()].strip(), first[marker.start():].strip()+'?'
    if not premise or len(question) > 450 or not _one_question(question) or _NEGATED_QUESTION.search(question):
        return None
    if not (_ASKS_SUPPORT.search(question) and _CAUSAL_TARGET.search(question)):
        return None
    # An explicit premise plus a single causal interpretation/validation ask
    # is safe; arbitrary compound tasks and requests for external evidence are not.
    suffix = suffix.strip()
    if suffix and (len(suffix)>240 or not _VALIDATION_SUFFIX.search(suffix) or _EXTRA_TASK.search(suffix) or '?' in suffix):
        return None
    if _EXTRA_TASK.search(question) or _positive_identification(premise+' '+question):
        return None
    # Do not ignore a substantive earlier request in the premise itself.
    if re.search(r'(?i)(?:^|[.!;]\s*)(?:please\s+)?(?:search|find|compare|write|design|build|calculate|implement|review|draft|recommend|give|provide)\b',premise):
        return None
    comparator_conflict = re.search(r'\b(?:with|compared\s+(?:against|to))\s+(?:a\s+|an\s+|the\s+)?(?:concurrent\s+)?(?:control|comparison)\s+(?:group|arm|cohort)|\bno\s+(?:control|comparison)\s+group\s+(?:was\s+|were\s+)?(?:missing|omitted|excluded)',premise,re.I)
    if _UNCONTROLLED.search(premise) and _TIMING.search(premise) and not comparator_conflict:
        return StudyDesignAssessment('uncontrolled_pre_post',
            "No. A change observed before and after an intervention without a comparison group does not by itself establish that the intervention caused the change. "
            "Time trends, measurement changes, regression to the mean and other factors could explain the observed difference. "
            "A feasible validation improvement is to include a comparable concurrent control group and measure the same prespecified outcome before and after in both groups, "
            "using consistent measurement procedures. Random assignment, where feasible and ethical, can strengthen the design. "
            "Report uncertainty and remaining limitations rather than treating a difference as proof of causation.")
    if _OBSERVATIONAL.search(premise) and not re.search(r'\b(?:experimental|intervention\s+arm|control\s+group)\b',premise,re.I):
        return StudyDesignAssessment('association_only',
            "No. The association described in the supplied observations does not by itself establish a causal effect. "
            "Confounding, selection effects and reverse causation are possible alternative explanations. "
            "A feasible validation improvement is to define an explicit comparison and prespecify the outcome and relevant confounders before collecting or analyzing additional data; "
            "if a controlled, randomized design is feasible and ethical, use it. Otherwise justify an appropriate observational identification strategy and its assumptions. "
            "Report the result as an association unless the causal design supports a stronger interpretation.")
    return None
