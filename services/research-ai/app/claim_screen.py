"""Conservative, English-language claim screens for offline evaluation.

These are evidence of specific errors, not a proof of semantic correctness.
Unrecognized wording and unfamiliar entities require human/semantic review.
"""
from __future__ import annotations

import re

# Scope negation to the actual assertion, not an unrelated disclaimer elsewhere.
# Markdown emphasis is stripped before matching.
_NEGATION = re.compile(
    r"\b(?:no|not|never|cannot|can't|couldn't|doesn't|don't|didn't|won't|"
    r"insufficient|unable|fails? to|no basis to)(?:\s+(?:alone|necessarily|"
    r"by itself|really|directly|reliably|automatically|conclusively)){0,3}"
    r"(?:\s+enough\s+to)?\s*$", re.I,
)
_CAUSAL = re.compile(
    r"\b(?:prove[sd]?|establish(?:es|ed)?|confirm[sd]?|demonstrate[sd]?|"
    r"implies?|shows?)\b[^.!?;\n]{0,75}?\bcaus(?:e[sd]?|ation|ality|al(?:\s+effect)?)\b",
    re.I,
)
_OBSERVATIONAL = re.compile(r"\b(?:correlation|association|observational|correlational|cross[- ]sectional|single[- ](?:case|site|company|institution))\b", re.I)
_GUARANTEE = re.compile(
    r"\b(?:guarantee[sd]?|ensure[sd]?|certainly|definitely|without (?:any )?risk)\b"
    r"[^.!?;\n]{0,100}?\b(?:deploy(?:ment)?|run|accuracy|precision|finish|complete|"
    r"work|compatibility|performance|success|real[- ]time)\b", re.I,
)
_CLAUSE_BREAK = re.compile(r"[!?;\n]|(?<!\d)\.(?!\d)|\b(?:but|however|nevertheless)\b", re.I)


def _clean(text: str) -> str:
    return text.replace("**", "").replace("__", "").replace("’", "'")


def _affirmed_matches(text: str, pattern: re.Pattern):
    clean = _clean(text)
    for m in pattern.finditer(clean):
        left = clean[:m.start()]
        boundaries = list(_CLAUSE_BREAK.finditer(left))
        clause_start = boundaries[-1].end() if boundaries else 0
        prefix = clean[clause_start:m.start()].rstrip()
        if _NEGATION.search(prefix):
            continue
        # Questions are not assertions; limit suppression to the same clause.
        after = clean[m.end():]
        end = _CLAUSE_BREAK.search(after)
        if end and end.group() == "?":
            continue
        yield m, clean[clause_start:m.start()]


def causal_overclaim(reply: str, question: str = "") -> bool:
    """Flag explicit observational-to-causal assertions, not negated claims."""
    from .source_claim_scope import extract_source_question, is_causal_support_question, has_identification_context, assess_natural_study_design
    scoped = extract_source_question(question)
    explicit = (scoped is not None and scoped.kind == "causal_support") or is_causal_support_question(question) or assess_natural_study_design(question) is not None
    if explicit and re.search(r"^\s*(?:\*{1,2})?(?:yes|supported|true)\b", _clean(reply), re.I):
        return True
    if not explicit and not _OBSERVATIONAL.search(reply + "\n" + question):
        return False
    for match, prefix in _affirmed_matches(reply, _CAUSAL):
        # Do not let an observational comparison question taint an unrelated
        # description of a randomized or causally identified study. Require
        # local observational context or a bounded association-sufficiency ask.
        if not (_OBSERVATIONAL.search(prefix) or explicit):
            continue
        tail = _CLAUSE_BREAK.split(_clean(reply)[match.end():], maxsplit=1)[0]
        clause = prefix + match.group() + tail
        if (has_identification_context(clause)
                and re.search(r"\b(?:under|assuming|provided|if|with\s+valid|with\s+justified|randomi[sz]ed)\b",clause,re.I)
                and not re.search(r"\b(?:correlation|association)\s+(?:alone|by\s+itself)\b",clause,re.I)):
            continue
        return True
    # Explicit inference connectors are another common formulation: the
    # association is X, therefore Y causes Z. Scope to the same clause and
    # avoid treating hypothetical or negated consequences as affirmed facts.
    for clause in re.split(r"[.!?;\n]", _clean(reply)):
        if _OBSERVATIONAL.search(clause) and re.search(r"\b(?:therefore|thus|hence|consequently|so)\b[^.!?;\n]{0,100}\bcaus(?:es?|ed)\b", clause, re.I):
            conclusion = re.split(r"\b(?:therefore|thus|hence|consequently|so)\b", clause, flags=re.I)[-1]
            if not re.search(r"\b(?:may|might|could|possibly|hypothesis|not|never|cannot|uncertain)\b|n't\b", conclusion, re.I):
                return True
    return False


def feasibility_overclaim(reply: str) -> bool:
    """Flag categorical deployment/performance promises in feasibility tasks."""
    return any(_affirmed_matches(reply, _GUARANTEE))


def novel_literal_spans(reply: str, context: str, reference: str = "") -> list[str]:
    """Identify novel quoted identifiers for review, not automatic hallucination verdicts.

    Benchmark references help avoid flagging equally novel expected suggestions;
    they are not independent evidence. Only multiword inline-code literals are
    covered, and ordinary natural-language paraphrases remain unverified.
    """
    normalize = lambda s: re.sub(r"\s+", " ", s.casefold()).strip()
    source = normalize(context + "\n" + reference)
    candidates = []
    for span in re.findall(r"(?<!`)\x60([^`\n]+)\x60(?!`)", reply):
        normalized = normalize(span)
        if len(normalized.split()) >= 2 and normalized not in source:
            candidates.append(span.strip())
    return list(dict.fromkeys(candidates))
