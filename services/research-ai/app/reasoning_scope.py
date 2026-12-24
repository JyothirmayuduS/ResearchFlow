"""Conservative source scope and exact comparisons for user-supplied observations.

The parser covers explicit, comparable train/held-out metrics, not arbitrary
natural-language reasoning. It abstains on ambiguous or incompatible units.
It is not a substitute for a semantic model or an independent reviewer.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import re

_METRIC = r"(?:balanced\s+accuracy|accuracy|precision|recall|f1(?:[- ]score)?|auc(?:-roc)?|auroc|rmse|mae|mse|loss|error\s+rate)"
_SPLIT = r"(?:train(?:ing)?|test(?:ing)?|validation|held[- ]out)"
_VALUE = r"(?P<value>\d{1,9}(?:\.\d{1,6})?)(?P<pct>\s*%)?(?!\w|[.,]\d|\s*[%/])"
_PATTERNS = (
    re.compile(rf"\b(?P<split>{_SPLIT})\s+(?P<metric>{_METRIC})\s*(?:[:=]|(?:is|was|of|at)\b)?\s*{_VALUE}", re.I),
    re.compile(rf"(?<![\w.,+\-]){_VALUE}\s+(?P<split>{_SPLIT})\s+(?P<metric>{_METRIC})\b", re.I),
)
# This is a request-function check, not a scientific domain taxonomy.
_EXTERNAL_REQUEST = re.compile(
    r"\b(?:papers?|literature|citations?|references?|published|studies|sources?|"
    r"benchmarks?|state[- ]of[- ]the[- ]art|novelty|doi)\b", re.I
)
_DATA_REQUEST = re.compile(
    r"\b(?:find|search|recommend|suggest|identify|list|which|where|provide|need|want|give|share|"
    r"download|access|obtain|collect|retrieve)\b[^.!?;]{0,60}\b(?:datasets?|data)\b"
    r"|\b(?:public|open|available)\s+datasets?\b", re.I
)
_DIAGNOSTIC_REQUEST = re.compile(
    r"\b(?:why|explain|interpret|diagnos[eis]+|what\s+(?:does|do|is|could)|"
    r"how\s+(?:can|should|do|to)|generaliz\w*|overfit\w*)\b", re.I
)
_PHANTOM_MATERIAL = re.compile(
    r"\b(?:from|according\s+to|as\s+(?:shown|reported|described)\s+in|based\s+on)\s+"
    r"(?:the\s+)?(?:papers?|studies|articles?|tables?|figures?|references?|datasets?|abstracts?)\s+"
    r"(?:above|below|provided|listed|retrieved)\b"
    r"|\b(?:the\s+)?(?:papers?|studies|articles?|tables?|figures?|references?|datasets?|abstracts?)\s+"
    r"(?:above|below|provided|listed|retrieved)\s+(?:show|report|demonstrate|confirm|establish|indicate)s?\b",
    re.I,
)
# If user actually supplies source material, abstain rather than falsely reject.
_SOURCE_MENTION = re.compile(
    r"\b(?:papers?|studies|articles?|tables?|figures?|references?|datasets?|abstracts?|"
    r"excerpt|source|doi)\b|https?://", re.I
)
_GAP = re.compile(r"(?<![\w.])(?P<gap>\d{1,9}(?:\.\d{1,6})?)\s*(?:percentage[- ]points?|pp)\b", re.I)


@dataclass(frozen=True)
class SplitComparison:
    metric: str
    train: Decimal
    held_out: Decimal
    held_out_label: str
    percent: bool

    @property
    def difference(self):
        return self.train - self.held_out

    def prompt_facts(self):
        unit = "%" if self.percent else ""
        delta_unit = " percentage points" if self.percent else " in the stated metric units"
        return (
            f"User reported training {self.metric}={self.train}{unit} and "
            f"{self.held_out_label} {self.metric}={self.held_out}{unit}. "
            f"Training minus {self.held_out_label} = {self.difference}{delta_unit}. "
            "This is arithmetic on user-supplied values only. The split design, sample size, "
            "model, data provenance and cause are not established by these numbers. "
            "Interpret the metric direction, state plausible explanations conditionally, "
            "and suggest discriminating checks before prescribing model-specific changes."
        )


def split_comparison(message: str) -> SplitComparison | None:
    text = re.sub(r"[*_`]", "", message)
    matches = sorted((m for p in _PATTERNS for m in p.finditer(text)), key=lambda m: m.start())
    # Refuse overlapping, repeated, missing or mismatched labels (e.g. two models).
    if len(matches) != 2 or matches[0].end() > matches[1].start():
        return None
    # Reject separated units or qualifiers after label-first measurements;
    # never subtract e.g. "2 cm" from "5 mm" without unit conversion.
    for m in matches:
        if m.start("metric") > m.start("value"):
            continue  # value-first syntax already requires the split label
        tail_word = re.match(r"\s+([A-Za-z]+)", text[m.end():])
        if tail_word and tail_word[1].lower() not in {"and","but","vs","versus","while","compared","whereas","only"}:
            return None
    a, b = matches
    train = [m for m in matches if m["split"].lower().startswith("train")]
    if len(train) != 1:
        return None
    t = train[0]
    h = b if t is a else a
    metric = lambda m: re.sub(r"\s+", " ", m["metric"].lower())
    if metric(t) != metric(h) or bool(t["pct"]) != bool(h["pct"]):
        return None
    # Percentage-valued split metrics must be within their stated range.
    vals = Decimal(t["value"]), Decimal(h["value"])
    if t["pct"] and any(v > 100 for v in vals):
        return None
    if not t["pct"] and metric(t) in {"accuracy", "balanced accuracy", "precision", "recall", "f1", "f1-score", "f1 score", "auc", "auc-roc", "auroc", "error rate"} and any(v > 1 for v in vals):
        return None
    return SplitComparison(metric(t), *vals, h["split"].lower(), bool(t["pct"]))


def direct_diagnostic(message: str) -> bool:
    """Skip unsolicited lookup only for high-confidence supplied-result questions."""
    return bool(split_comparison(message) and _DIAGNOSTIC_REQUEST.search(message)
                and not _EXTERNAL_REQUEST.search(message) and not _DATA_REQUEST.search(message))


def phantom_source_reference(reply: str, supplied_context: str, has_evidence: bool) -> bool:
    """Flag narrow assertions referring to a non-existent supplied source."""
    if has_evidence:
        return False
    clean = re.sub(r"[*_`]", "", reply)
    if not _PHANTOM_MATERIAL.search(clean):
        return False
    # Abstain when applicable user source material could have been supplied.
    # A dataset mention is not a source for a nonexistent paper.
    if re.search(r"\b(?:papers?|studies|articles?|references?|abstracts?)\b", clean, re.I):
        return not bool(re.search(r"\b(?:papers?|studies|articles?|references?|abstracts?|excerpt|doi|source)\b|https?://", supplied_context, re.I))
    return not bool(_SOURCE_MENTION.search(supplied_context))


def inconsistent_gap(message: str, reply: str) -> bool:
    pair = split_comparison(message)
    if pair is None or not pair.percent:
        return False
    # Check only an explicit gap in percentage points, not arbitrary target
    # figures or relative improvements. Compare absolute gap, with rounding.
    clean_reply = re.sub(r"[*_`]", "", reply)
    for m in _GAP.finditer(clean_reply):
        vicinity = clean_reply[max(0, m.start()-45):m.start()] + clean_reply[m.end():m.end()+45]
        if not re.search(r"\b(?:gap|difference|decrease|drop|fell|lower|higher|apart)\b", vicinity, re.I):
            continue
        # Do not treat a proposed change or hypothetical target as an assertion
        # about the supplied difference.
        if re.search(r"\b(?:target|hypothetical|aim|reduce|improve|increase|could|would|goal)\b", vicinity, re.I):
            continue
        number = Decimal(m["gap"])
        tolerance = Decimal("0.5") * Decimal(10) ** number.as_tuple().exponent
        if abs(number - abs(pair.difference)) > tolerance:
            return True
    return False
