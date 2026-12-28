"""Bounded exact arithmetic checks, independent of model and reference answers.

Only explicit, unambiguous binary confusion counts and Bonferroni inputs.
Unsupported syntax is unverified, not incorrect. No eval(), external tools,
or inference of missing counts. Values bind to metric names, not token presence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import re
from typing import Literal

Status = Literal["supported", "contradicted", "unverified", "not_applicable"]

_NAMES = {
    "precision": r"precision",
    "recall": r"(?:recall|sensitivity)",
    "f1": r"f1(?:[- ]score)?",
    "accuracy": r"(?<!balanced )accuracy",
    "balanced_accuracy": r"balanced\s+accuracy",
    "specificity": r"specificity",
}
# A last count followed by punctuation is common; reject decimal and grouped counts.
_COUNT = re.compile(r"\b(TP|FP|FN|TN)\s*[:=]\s*(\d{1,12})(?!\w|[.,]\d)", re.I)
_NUMBER = r"(?:-?\d{1,12}/\d{1,12}|-?\d{1,12}(?:\.\d{1,12})?|-?\.\d{1,12})(?:\s*%)?"
_UNDEFINED = r"(?:undefined|not defined|not computable|N/A)"
_VALUE = rf"(?P<value>{_NUMBER}|{_UNDEFINED})(?![\w/]|\.\d)"


@dataclass
class NumericReview:
    status: Status
    expected: dict[str, Fraction | None] = field(default_factory=dict)
    checked: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)
    # Exact matches may exempt an explicitly computed metric from a generic
    # published-number screen, never a separately attributed published claim.
    matches: dict[str, list[str]] = field(default_factory=dict)


def _ratio(n: int, d: int) -> Fraction | None:
    return Fraction(n, d) if d else None


def _clean(s: str) -> str:
    return re.sub(r"[*_`]", "", s).replace("≈", " = ").replace("−", "-")


def _compare(raw: str, expected: Fraction | None) -> bool:
    if re.fullmatch(_UNDEFINED, raw, re.I):
        return expected is None
    if expected is None:
        return False
    raw = raw.strip()
    pct = raw.endswith("%")
    number = raw.rstrip("%").strip()
    try:
        actual = Fraction(number) / (100 if pct else 1)
    except (ValueError, ZeroDivisionError):
        return False
    if "/" in number or ("." not in number and not pct):
        return actual == expected
    decimals = len(number.split(".")[1]) if "." in number else 0
    # Half-unit of displayed precision, with no permissive fixed tolerance.
    return abs(actual - expected) <= Fraction(1, 2 * 10**decimals * (100 if pct else 1))


def _claims(text: str, name: str) -> list[str]:
    # Bind explicit scalar assignments only. A fractional expression followed
    # by a decimal in parentheses or after '=' must agree in both forms.
    pattern = re.compile(
        rf"(?<!\w)(?:{name})(?!\w)\s*(?:[:=]|is\b|of\b)\s*{_VALUE}", re.I
    )
    values = []
    for match in pattern.finditer(text):
        values.append(match["value"])
        tail = text[match.end():]
        extra = re.match(rf"\s*(?:\(\s*|=\s*){_VALUE}", tail, re.I)
        if extra:
            values.append(extra["value"])
    return values


def _review_comparison(comparison, text: str) -> NumericReview:
    expected = comparison.expected()
    required = comparison.required()
    result = NumericReview("unverified", expected=expected)
    labels = {m.label.casefold(): m.label.lower() for m in comparison.matrices}
    label_re = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(m.label) for m in comparison.matrices) + r")(?!\w)", re.I)
    segments = {label: [] for label in labels.values()}
    markers = list(label_re.finditer(text))
    for i, mark in enumerate(markers):
        segments[labels[mark.group().casefold()]].append(text[mark.end():markers[i+1].start() if i+1 < len(markers) else len(text)])
    for key, value in expected.items():
        label, metric = key.rsplit(".",1)
        claims = []
        for segment in segments[label]:
            if metric == "total_cost":
                cost_text = re.sub(r"[₹$€£]|\b(?:INR|USD|EUR|GBP)\b", "", segment)
                cost_text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", cost_text)
                claims.extend(_claims(cost_text, r"(?:total (?:error )?cost|error cost)"))
            else:
                claims.extend(_claims(segment, _NAMES[metric]))
        if not claims:
            if key in required:
                result.missing.append(key)
        elif not all(_compare(v, value) for v in claims):
            result.conflicts.append(key)
        else:
            result.checked.append(key)
            result.matches[key] = claims
    if result.conflicts:
        result.status = "contradicted"
    elif not result.missing:
        result.status = "supported"
    return result


def review_numeric(question: str, reply: str) -> NumericReview:
    from .comparison_math import parse_comparison
    comparison = parse_comparison(question)
    if comparison:
        return _review_comparison(comparison, _clean(reply))
    q, a = _clean(question), _clean(reply)
    a = re.sub(r"(?<=\d)\s*/\s*(?=\d)", "/", a)
    counts = list(_COUNT.finditer(q))
    count_assignments = re.findall(r"\b(?:TP|FP|FN|TN)\s*[:=]", q, re.I)
    expected: dict[str, Fraction | None] = {}
    optional: dict[str, Fraction | None] = {}
    patterns = dict(_NAMES)
    # Do not infer a single matrix from two models, alternatives, or repeated labels.
    if count_assignments:
        if len(count_assignments) != 4 or len(counts) != 4 or {m[1].upper() for m in counts} != {"TP", "FP", "FN", "TN"}:
            return NumericReview("unverified")
        # Only explicit requests to calculate named metrics, not questions
        # about an unrelated experiment merely mentioning these counts.
        request = re.search(r"\b(?:compute|calculate|find|what (?:is|are))\b", q, re.I)
        if not request:
            return NumericReview("unverified")
        selected = [k for k, v in _NAMES.items() if re.search(rf"\b{v}\b", q[request.end():], re.I)]
        if not selected:
            return NumericReview("unverified")
        c = {m[1].upper(): int(m[2]) for m in counts}
        tp, fp, fn, tn = (c[k] for k in ("TP", "FP", "FN", "TN"))
        recall, spec = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
        optional = {"precision": _ratio(tp, tp + fp), "recall": recall,
                    "f1": _ratio(2 * tp, 2 * tp + fp + fn),
                    "accuracy": _ratio(tp + tn, sum(c.values())),
                    "specificity": spec,
                    "balanced_accuracy": (recall + spec) / 2 if recall is not None and spec is not None else None}
        expected = {k: optional[k] for k in selected}
    elif re.search(r"\bBonferroni\b", q, re.I):
        ks = re.findall(r"\b(\d{1,8})\s+(?:separate\s+)?(?:hypotheses|tests)\b", q, re.I)
        alphas = re.findall(r"\b(?:alpha|α)\s*[:=]\s*(0?\.\d{1,12})(?!\d|\.\d)", q, re.I)
        if len(ks) != 1 or len(alphas) != 1 or int(ks[0]) == 0:
            return NumericReview("unverified")
        alpha = Fraction(alphas[0])
        if not 0 < alpha < 1:
            return NumericReview("unverified")
        expected = optional = {"bonferroni": alpha / int(ks[0])}
        patterns = {"bonferroni": r"(?:Bonferroni(?:-adjusted)?(?: per-test)? threshold|adjusted (?:alpha|threshold))"}
    else:
        # Recognized math requests outside the exact calculator parser must not
        # be misrepresented as inapplicable and therefore implicitly cleared.
        from .research_math import recognize_calculation_request
        return NumericReview("unverified" if recognize_calculation_request(question) else "not_applicable")
    result = NumericReview("unverified", expected=expected)
    for key, value in optional.items():
        checked_text = a
        if key == "bonferroni":
            # Rewrite a named, explicit alpha/m calculation to a named
            # assignment only after checking its intermediate operands.
            formula = re.compile(
                rf"(?P<label>\b{patterns[key]}\s*(?:is|=|:)\s*)"
                rf"(?P<alpha>0?\.\d{{1,12}})/(?P<k>\d{{1,8}})\s*=\s*{_VALUE}", re.I)
            for m in formula.finditer(a):
                if Fraction(m["alpha"]) != alpha or int(m["k"]) != int(ks[0]):
                    result.conflicts.append(key)
                    break
            checked_text = formula.sub(lambda m: m["label"] + m["value"], a)
        claims = _claims(checked_text, patterns[key])
        if not claims:
            if key in expected:
                result.missing.append(key)
        elif key in result.conflicts or not all(_compare(v, value) for v in claims):
            if key not in result.conflicts:
                result.conflicts.append(key)
        else:
            result.checked.append(key)
            result.matches[key] = claims
    if result.conflicts:
        result.status = "contradicted"
    elif not result.missing:
        result.status = "supported"
    return result
