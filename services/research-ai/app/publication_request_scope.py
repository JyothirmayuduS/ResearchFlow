"""Bounded intent contract for evidence-driven research planning.

This is a domain-independent English guard, not a universal semantic parser.
Explicit opt-outs take precedence; ambiguous source-dependent workflows abstain
from publication claims rather than treating a missed search as permission.
"""
from __future__ import annotations

import re

_PUBLICATION = re.compile(
    r"\b(?:"
    r"(?:published|peer[- ]reviewed)\s+"
    r"(?:[a-z][a-z-]*\s+){0,3}?"
    r"(?:papers?|articles?|stud(?:y|ies)|research|literature|work|findings?|results?|evidence|methods?|reports?|frameworks?|approach(?:es)?|techniques?|designs?|observations?|investigations?|researchers?|methodolog(?:y|ies))"
    r"|(?:existing|prior|previous|earlier|documented|established)\s+(?:[a-z][a-z-]*\s+){0,3}?(?:papers?|articles?|stud(?:y|ies)|research|literature|work|findings?|results?|evidence|reports?)"
    r"|(?:literature|research|work|stud(?:y|ies)|articles?|papers?)\s+(?:already\s+)?published"
    r"|(?:from|according\s+to|based\s+on|grounded\s+in|drawing\s+on|supported\s+by|informed\s+by)\s+"
    r"(?:the\s+)?(?:(?:scientific|academic|scholarly|research|primary)\s+)?(?:literature|studies|evidence|sources|publications?)"
    r"|(?:researchers?|authors?)\s+(?:have\s+)?(?:reported|documented|published|found|demonstrated|shown)"
    r"|(?:cite|source|reference)\s+(?:a\s+|one\s+|the\s+)?(?:published\s+|peer[- ]reviewed\s+)?(?:paper|study|article|finding)"
    r")\b", re.I)
_EVIDENCE_OPTOUT = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|skip|omit|without|no\s+need\s+(?:for|to))\s+"
    r"(?:(?:using|use|citing|cite|discussing|discuss|including|include|referencing|reference|any|the)\s+){0,3}"
    r"(?:published\s+|peer[- ]reviewed\s+|prior\s+|existing\s+)?"
    r"(?:literature(?:\s+review)?|papers?|articles?|studies|publications?|prior\s+work|research\s+evidence)\b"
    r"|\bno\s+(?:literature\s+review|paper\s+search|review\s+of\s+prior\s+work)\b",
    re.I)
_SEARCH_OPTOUT = re.compile(
    r"\b(?:do\s+not|don't|never|avoid|skip|without|no)\s+"
    r"(?:(?:performing|perform|using|use|doing|do|any)\s+){0,2}"
    r"(?:(?:external|web|online|literature|internet)\s+)?(?:search(?:es|ing)?|retrieval|browsing|browse|look\s+up)\b"
    r"|\b(?:use|rely\s+on|refer\s+to)\s+only\s+(?:the\s+)?(?:supplied|provided|given|attached)\b"
    r"|\b(?:supplied|provided|given|attached)\s+(?:excerpt|text|source)\s+only\b",
    re.I)
_FINDING = re.compile(
    r"\b(?:finding|result|method|observation|technique|approach|measurement|conclusion|experiment|protocol|outcome|framework|design|evidence|analysis|material)s?\b|\b(?:methodolog(?:y|ies)|observe[ds]?|observing|measure[ds]?|measuring|analy[sz]e[ds]?|analy[sz]ing)\b",
    re.I)
_EVIDENCE_ACTION = re.compile(
    r"\b(?:what|which|how|identify|describe|summarize|explain|state|report|quote|extract|select|show|give|name|cite|present|establish|tell)\b",
    re.I)
_PROPOSAL = re.compile(
    r"(?:^|[.!?;,]\s*|\b(?:and|then|also|next|please|finally|could you|can you|can we|could we)\s+)"
    r"(?:propose|design|plan|suggest|recommend|outline|test|build|develop|evaluate|replicate|extend|give|"
    r"how\s+(?:can|could|should|would)\s+(?:i|we))\b", re.I)
_EXPERIMENT = re.compile(
    r"\b(?:follow[- ]?up|replicat\w*|extension|experiment\w*|study|validation|baseline|hypothesis|protocol|pilot|evaluation|comparison|exercise|analysis|synthesis|reproducibility\s+check)\b",
    re.I)
_MULTIPLE = re.compile(
    r"\b(?:compare\s+(?:the\s+)?(?:papers|studies|articles|publications)|systematic\s+review|meta[- ]analysis|"
    r"(?:full|comprehensive|complete)\s+(?:literature\s+)?review|"
    r"(?:multiple|several|all|two|three|four|five|six|\d+)\s+(?:(?:published|relevant|prior|existing)\s+)?"
    r"(?:papers|studies|articles|findings|results|methods|publications))\b", re.I)
_PLAN_OPTOUT = re.compile(
    r"\b(?:do\s+not|don't|skip|omit|avoid|no|without)\s+"
    r"(?:(?:proposing|propose|designing|design|planning|plan|suggesting|suggest|a|an|any)\s+){0,3}"
    r"(?:follow[- ]?up|experiment|research\s+plan|study\s+design|proposal)\b", re.I)


def publication_evidence_requested(message: str) -> bool:
    """Detect positive source dependence, not a mention of paper writing."""
    return bool(_PUBLICATION.search(message) and not _EVIDENCE_OPTOUT.search(message))


def external_search_forbidden(message: str) -> bool:
    return bool(_SEARCH_OPTOUT.search(message) or _EVIDENCE_OPTOUT.search(message))


def _prospective_action(message: str) -> bool:
    # "What did the authors design and evaluate?" is retrospective, not
    # a request to design another experiment. A later independent imperative
    # or explicit sequencing cue remains a prospective request.
    for match in _PROPOSAL.finditer(message):
        verb = re.search(r"\b(?:propose|design|plan|suggest|recommend|outline|test|build|develop|evaluate|replicate|extend|give|how)\b", match.group(), re.I)
        tail = re.split(r"[.!?;]", message[match.end():], maxsplit=1)[0]
        if verb and verb.group().casefold() in {"give", "outline", "recommend"}:
            # These verbs can request a report of existing work. Only treat
            # the object as prospective when it is an experiment/plan action,
            # not merely a published paper, study, or existing method.
            if not re.search(r"\b(?:follow[- ]?up|replicat\w*|extension|experiment\w*|validation|baseline|hypothesis|pilot|evaluation|comparison|exercise|reproducibility\s+check|research\s+plan)\b",tail,re.I):
                continue
        # Reporting the design of existing work isn't designing new work.
        if re.match(r"\s*(?:the|an?)?\s*(?:published|existing|prior|previous|reported|documented)\b",tail,re.I):
            continue
        prefix = re.split(r"[.!?;]", message[:match.start()])[-1]
        retrospective = re.search(r"\b(?:what|which|how)\b[^.!?;]{0,120}\b(?:did|was|were|has|have)\b", prefix, re.I)
        if retrospective and not (match.group().lstrip()[:1] in ".!?;" or re.search(r"\b(?:then|next|also|finally|how\s+(?:can|could|should|would))\b",match.group(),re.I)):
            continue
        return True
    return False


def bounded_workflow_request(message: str) -> bool:
    """One evidence item plus intended prospective experiment; no full review."""
    return bool(
        publication_evidence_requested(message)
        and _FINDING.search(message)
        and _EVIDENCE_ACTION.search(message)
        and _prospective_action(message)
        and _EXPERIMENT.search(message)
        and not _MULTIPLE.search(message)
        and not _PLAN_OPTOUT.search(message)
    )
