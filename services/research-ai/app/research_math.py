"""Explicit, bounded calculations from current-turn user-supplied data.

No model extraction, paper/dataset attribution, unit conversions, evaluation of
expressions, or inference of missing operands. Exact rational arithmetic for
changes and weighted means; documented decimal approximation for CI half-width.
The natural-language parser deliberately accepts only complete standalone forms.
For other wording, application callers can supply the explicit JSON contract.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext
from fractions import Fraction
import json
import re
from statistics import NormalDist
from typing import Any, Literal


MAX_INPUT = 4096
MAX_GROUPS = 32
MAX_COUNT = 10**12
_NUMBER = r"[+-]?(?:\d{1,12}(?:\.\d{1,12})?|\.\d{1,12})"
_UNIT = r"(?:%|[A-Za-zµμ°][A-Za-z0-9µμ°/·^ -]{0,23})"
_RATE = rf"(?P<base>{_NUMBER})\s*%\s+to\s+(?P<after>{_NUMBER})\s*%"
_BOTH = r"(?:report|calculate|compute|find|give)\s+both\s+(?:the\s+)?absolute\s+(?:rate\s+)?difference\s+(?:in\s+percentage\s+points|in\s+pp)\s+and\s+(?:the\s+)?relative\s+(?:percentage|percent)\s+change"
_REL = r"(?:calculate|compute|find|give|what is)\s+(?:the\s+)?relative\s+(?:percentage|percent)\s+change"
_ABS = r"(?:calculate|compute|find|give|what is)\s+(?:the\s+)?(?:absolute\s+(?:rate\s+)?difference\s+(?:in\s+percentage\s+points|in\s+pp)|percentage[- ]point\s+(?:difference|change))"
_RATE_INTENT = {"both_changes": _BOTH, "relative_change": _REL, "absolute_difference": _ABS}
_RATE_CTX = rf"(?:a|the)\s+rate\s+(?:changes?|changed|goes|went)\s+from\s+{_RATE}"
_GROUP = re.compile(
    rf"group\s+(?P<label>[A-Za-z0-9]{{1,16}})\s+has\s+(?:(?P<count>\d{{1,12}})\s+(?:observations?|samples?|participants?|records?|cases?|items?)\s+and\s+)?(?:a\s+)?mean\s+(?P<mean>{_NUMBER})\s+(?P<unit>{_UNIT})(?:\s+but\s+(?:the\s+)?(?:sample\s+count|sample\s+size|count|weight)\s+is\s+(?:missing|unknown|not\s+given))?",
    re.I,
)
_POOL_END = re.compile(
    r"(?:calculate|compute|find|give|what is)\s+(?:the\s+)?pooled\s+mean[.?]?|can\s+the\s+pooled\s+mean\s+be\s+computed(?:\s+unambiguously)?\?",
    re.I,
)
_UNIT_ALIASES = {"percent": "%", "percentages": "%", "percentage": "%", "unit": "units"}


@dataclass(frozen=True)
class MathResult:
    operation: str
    status: Literal["computed", "undefined", "insufficient", "invalid"]
    reply: str


def _result(operation: str, status: str, reply: str) -> MathResult:
    return MathResult(operation, status, reply)  # type: ignore[arg-type]


def _number(value: Any) -> Fraction:
    # bool is an int in Python; do not let true/false become measurements.
    if isinstance(value, bool) or not isinstance(value, (int, str, Decimal)):
        raise ValueError("Use an explicit finite decimal number, not a formula or boolean.")
    s = str(value)
    if not re.fullmatch(_NUMBER, s):
        raise ValueError("Use a finite decimal with at most 12 integral and 12 decimal digits.")
    return Fraction(s)


def _count(value: Any) -> int:
    f = _number(value)
    if f.denominator != 1 or not 1 <= f <= MAX_COUNT:
        raise ValueError("Sample sizes must be positive whole numbers.")
    return int(f)


def _unit(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(_UNIT, value.strip()):
        raise ValueError("Specify a measurement unit (for example %, mg/L, or unit).")
    # Preserve case: MW and mW, for example, are not compatible.
    u = value.strip()
    return _UNIT_ALIASES.get(u, u)


def _fmt(value: Fraction | Decimal, places: int = 2) -> str:
    # Round nearest using decimal HALF_UP, including negative ties.
    with localcontext() as ctx:
        ctx.prec = 100
        dec = Decimal(value.numerator) / Decimal(value.denominator) if isinstance(value, Fraction) else value
        rounded = dec.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        if not rounded:
            rounded = abs(rounded)
        return f"{rounded:.{places}f}"


def _display(value: Fraction) -> str:
    # Render exact fractions when an intermediate quantity is nonterminating.
    d = value.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d != 1:
        return str(value)
    with localcontext() as ctx:
        ctx.prec = 100
        return format(Decimal(value.numerator) / Decimal(value.denominator), "f")


def _missing(data: dict, names: tuple[str, ...]) -> list[str]:
    return [name for name in names if data.get(name) is None]


def _check_keys(data: dict, allowed: set[str]) -> None:
    if set(data) - allowed:
        raise ValueError("Unexpected fields. Provide a single supported calculation contract.")


def calculate(data: dict) -> MathResult:
    """Run one explicit operation. An invalid or incomplete request never guesses."""
    if not isinstance(data, dict):
        return _result("unknown", "invalid", "Provide one structured calculation object.")
    op = data.get("operation")
    if not isinstance(op, str) or op not in {
        "relative_change", "absolute_difference", "both_changes", "pooled_mean", "ci_halfwidth",
    }:
        return _result("unknown", "invalid", "Supported operations: relative_change, absolute_difference, both_changes, pooled_mean, ci_halfwidth.")
    try:
        if op in {"relative_change", "absolute_difference", "both_changes"}:
            return _change(op, data)
        if op == "pooled_mean":
            return _pooled(data)
        return _ci(data)
    except (ValueError, InvalidOperation, OverflowError, ZeroDivisionError) as exc:
        return _result(op, "invalid", "Cannot compute from these inputs: " + str(exc))


def _change(op: str, data: dict) -> MathResult:
    _check_keys(data, {"operation", "baseline", "after", "unit"})
    missing = _missing(data, ("baseline", "after", "unit"))
    if missing:
        return _result(op, "insufficient", "Cannot compute: missing " + ", ".join(missing) + ".")
    b, a, u = _number(data["baseline"]), _number(data["after"]), _unit(data["unit"])
    if u == "%" and not (0 <= b <= 100 and 0 <= a <= 100):
        raise ValueError("For a percentage rate, supply baseline and after values between 0 and 100.")
    if op in {"absolute_difference", "both_changes"} and u != "%":
        raise ValueError("Percentage-point difference requires two rates expressed as percentages.")
    lines = []
    if op != "relative_change":
        lines.append(f"**Signed absolute rate difference:** {_display(a)}% − {_display(b)}% = **{_fmt(a-b)} percentage points**.")
    if op != "absolute_difference":
        if b == 0:
            lines.append("**Relative percentage change:** undefined; the baseline is zero, so division by it is not defined.")
        else:
            change = (a-b) / b * 100
            lines.append(f"**Relative percentage change:** ({_display(a)} − {_display(b)}) / {_display(b)} × 100 = **{_fmt(change)}%**.")
            if b < 0:
                lines.append("The baseline is negative; the signed ratio is algebraically defined but may not have the intended scientific interpretation.")
    # Both-changes still has a valid signed point difference when relative change is undefined.
    status = "undefined" if b == 0 and op == "relative_change" else "computed"
    return _result(op, status, "\n\n".join(lines))


def _pooled(data: dict) -> MathResult:
    op = "pooled_mean"
    _check_keys(data, {"operation", "groups"})
    groups = data.get("groups")
    if groups is None or groups == []:
        return _result(op, "insufficient", "Cannot compute a pooled mean: supply each group's sample size, mean, and unit.")
    if not isinstance(groups, list) or not 2 <= len(groups) <= MAX_GROUPS:
        raise ValueError("Provide from 2 to 32 groups.")
    values = []
    for i, group in enumerate(groups, 1):
        if not isinstance(group, dict):
            raise ValueError("Every group must be an object.")
        _check_keys(group, {"n", "mean", "unit"})
        missing = _missing(group, ("n", "mean", "unit"))
        if missing:
            return _result(op, "insufficient", f"Cannot compute the pooled mean: group {i} is missing {', '.join(missing)}. All sample sizes, means and compatible units are required.")
        values.append((_count(group["n"]), _number(group["mean"]), _unit(group["unit"])))
    units = {x[2] for x in values}
    if len(units) != 1:
        return _result(op, "insufficient", "Cannot compute a defensible pooled mean: measurement units differ. Convert using a documented, scientifically appropriate conversion before combining groups.")
    total = sum(x[0] for x in values)
    weighted = sum((n*m for n,m,_ in values), Fraction(0))
    terms = " + ".join(f"{n} × ({_display(m)})" for n,m,_ in values)
    u = values[0][2]
    return _result(op, "computed", f"**Pooled mean (sample-size weighted):**\n\n({terms}) / {total} = {_display(weighted)} / {total} = **{_fmt(weighted / total)} {u}**.\n\nThis assumes that the groups are nonoverlapping and measure the same quantity in the same unit. It is not an unweighted average of the group means.")


def _ci(data: dict) -> MathResult:
    op = "ci_halfwidth"
    _check_keys(data, {"operation", "method", "confidence_pct", "n", "sd", "se", "unit", "critical_value"})
    missing = _missing(data, ("method", "confidence_pct", "unit"))
    if missing:
        return _result(op, "insufficient", "Cannot compute the confidence-interval half-width: missing " + ", ".join(missing) + ".")
    method = data["method"]
    if method not in ("normal", "student_t"):
        raise ValueError("Specify a supported, two-sided normal or Student-t interval method.")
    conf, u = _number(data["confidence_pct"]), _unit(data["unit"])
    if not 0 < conf < 100:
        raise ValueError("Confidence percentage must be strictly between 0 and 100.")
    has_sd, has_se = data.get("sd") is not None, data.get("se") is not None
    if has_sd and has_se:
        raise ValueError("Supply either the standard deviation and n or the standard error, not both.")
    if not has_sd and not has_se:
        return _result(op, "insufficient", "Cannot compute half-width: supply the standard error, or the standard deviation and sample size.")
    with localcontext() as ctx:
        ctx.prec = 60
        def dec(f: Fraction) -> Decimal:
            return Decimal(f.numerator) / Decimal(f.denominator)
        n = _count(data["n"]) if data.get("n") is not None else None
        if has_sd:
            sd = _number(data["sd"])
            if sd < 0:
                raise ValueError("Standard deviation cannot be negative.")
            if n is None:
                return _result(op, "insufficient", "Cannot compute half-width from the standard deviation alone: the sample size is missing.")
            if n < 2:
                raise ValueError("At least two observations are required for the sample standard deviation.")
            se = dec(sd) / Decimal(n).sqrt()
            source = f"SE = {_display(sd)} / √{n}"
        else:
            se = dec(_number(data["se"]))
            if se < 0:
                raise ValueError("Standard error cannot be negative.")
            source = f"supplied SE = {_display(_number(data['se']))}"
        if method == "normal":
            if data.get("critical_value") is not None:
                raise ValueError("For the normal method, the critical value is derived from the confidence level; omit critical_value.")
            # NormalDist evaluates the two-sided normal inverse CDF with
            # floating-point approximation. Reject levels that collapse to 1.
            probability = float((1 + conf / 100) / 2)
            if not 0.5 < probability < 1:
                raise ValueError("Confidence level exceeds supported inverse-CDF precision.")
            mult = Decimal(str(NormalDist().inv_cdf(probability)))
            multiplier_label = f"z ≈ {mult:.10f}, derived from the supplied confidence level"
        else:
            if n is None or n < 2:
                return _result(op, "insufficient", "A Student-t interval requires the sample size (and relevant degrees of freedom).")
            if data.get("critical_value") is None:
                return _result(op, "insufficient", "For the Student-t method, supply the appropriate two-sided t critical value; this engine does not infer it.")
            m = _number(data["critical_value"])
            if m <= 0:
                raise ValueError("The supplied t critical value must be positive.")
            mult = dec(m)
            multiplier_label = f"supplied t multiplier = {_display(m)} (its validity for this confidence level and model is not verified)"
        h = mult * se
    return _result(op, "computed", f"**Two-sided {_display(conf)}% confidence-interval half-width ({method}):**\n\n{source}; {multiplier_label}.\n\nHalf-width = critical value × SE = **{_fmt(h)} {u}**.\n\nThe numerical result does not validate independence, distributional assumptions, sampling design, or the appropriateness of this interval.")


def _strict_object(pairs: list[tuple[str, Any]]) -> dict:
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("Duplicate JSON field.")
        obj[k] = v
    return obj


def _json_constant(_: str) -> None:
    raise ValueError("Nonfinite JSON values are not valid operands.")


def parse_contract_json(text: str) -> MathResult:
    """Parse a dedicated bounded JSON calculation; never invoke a model."""
    if not isinstance(text, str) or len(text) > MAX_INPUT:
        return _result("unknown", "invalid", "Calculation JSON exceeds the permitted length.")
    try:
        data = json.loads(text, object_pairs_hook=_strict_object,
                          parse_float=Decimal, parse_constant=_json_constant)
    except (ValueError, InvalidOperation, RecursionError):
        return _result("unknown", "invalid", "Provide one valid structured calculation object, without duplicate fields, nonfinite values or extra text.")
    return calculate(data)


def parse_standalone(question: str) -> MathResult | None:
    """Only current-turn complete, bounded forms are eligible to replace chat.

    None means the normal research answer path must continue. No search of
    historical context, retrieved papers, assistant replies, or mixed tasks.
    """
    if not isinstance(question, str) or len(question) > MAX_INPUT:
        return None
    q = question.strip()
    prefix = re.match(r"^calculate research math\s*:\s*", q, re.I)
    if prefix:
        return parse_contract_json(q[prefix.end():])
    # No embedded markdown, code blocks or quoted source extracts.
    if any(c in q for c in ('"', "'", "\x60", "\n", "\r", ">", "{", "}")):
        return None
    q = q.replace("−", "-")
    for op, request in _RATE_INTENT.items():
        suffix = r"(?:\s+explain\s+if\s+either\s+is\s+undefined[.?]?)?" if op == "both_changes" else ""
        if op == "relative_change":
            intro = rf"{request}\s+from\s+{_RATE}[.?]?"
        elif op == "absolute_difference":
            intro = rf"{request}\s+from\s+{_RATE}[.?]?"
        else:
            intro = rf"{request}\s+from\s+{_RATE}[.?]?{suffix}"
        m = re.fullmatch(rf"{_RATE_CTX}[.;]\s+{request}[.?]?{suffix}", q, re.I) or re.fullmatch(intro, q, re.I)
        if m:
            return calculate({"operation":op,"baseline":m["base"],"after":m["after"],"unit":"%"})
    # The CI route accepts specified method/level and a complete SE or SD+n
    # contract. More elaborate survey, clustered or nonparametric requests
    # remain in the ordinary research pipeline.
    ci = re.fullmatch(
        rf"using\s+a\s+two-sided\s+normal\s+approximation\s+at\s+(?P<confidence>{_NUMBER})%\s+confidence,\s+with\s+(?:sample\s+)?standard\s+deviation\s+(?P<sd>{_NUMBER})\s+(?P<unit>{_UNIT})\s+and\s+(?:a\s+)?sample\s+size\s+(?P<n>\d{{1,12}}),\s+(?:calculate|compute|find)\s+the\s+confidence[- ]interval\s+half[- ]width[.?]?",
        q, re.I,
    )
    if ci:
        return calculate({"operation":"ci_halfwidth","method":"normal","confidence_pct":ci["confidence"],"sd":ci["sd"],"n":ci["n"],"unit":ci["unit"]})
    ci = re.fullmatch(
        rf"using\s+a\s+two-sided\s+normal\s+approximation\s+at\s+(?P<confidence>{_NUMBER})%\s+confidence,\s+with\s+standard\s+error\s+(?P<se>{_NUMBER})\s+(?P<unit>{_UNIT}),\s+(?:calculate|compute|find)\s+the\s+confidence[- ]interval\s+half[- ]width[.?]?",
        q, re.I,
    )
    if ci:
        return calculate({"operation":"ci_halfwidth","method":"normal","confidence_pct":ci["confidence"],"se":ci["se"],"unit":ci["unit"]})
    # Standalone group inputs must be all clauses, not a substring of a study.
    # Allow repeated semicolon-separated group clauses and one final request.
    groups_text, sep, request = q.rpartition(". ")
    if sep and _POOL_END.fullmatch(request):
        groups = []
        labels = set()
        for clause in groups_text.split(";"):
            m = _GROUP.fullmatch(clause.strip())
            if not m or m["label"].casefold() in labels:
                return None
            labels.add(m["label"].casefold())
            groups.append({"n":m["count"],"mean":m["mean"],"unit":m["unit"]})
        if len(groups) >= 2:
            return calculate({"operation":"pooled_mean", "groups":groups})
    return None

# A recognizer is not an operand parser. Use it only to decline a standalone
# calculation safely, or attach a warning to a mixed task; never infer values.
_MATH_TARGETS = (
    ("relative_change", re.compile(r"\b(?:relative\s+(?:(?:percentage|percent)\s+)?(?:change|increase|decrease)|percent(?:age)?\s+(?:change|increase|decrease))\b", re.I)),
    ("absolute_difference", re.compile(r"\b(?:absolute\s+(?:rate\s+)?difference|percentage[- ]points?\s+(?:difference|change))\b", re.I)),
    ("pooled_mean", re.compile(r"\b(?:pooled|weighted)(?:\s+arithmetic)?\s+mean\b", re.I)),
    ("ci_halfwidth", re.compile(r"\b(?:confidence[- ]interval|CI)\s+half[- ]?width\b|\bmargin of error\b", re.I)),
)
_CALC_REQUEST = re.compile(r"\b(?:calculate|computation|compute|find|give|report|what\s+is|what\s+are|how\s+much|can\s+.{0,50}\s+be\s+computed)\b", re.I)
_MIXED_TASK = re.compile(
    r"\b(?:paper|papers|published|publication|citations?|DOI|literature|references?|"
    r"systematic review|research proposal|manuscript|abstract|"
    r"suggest|recommend|design|implement|write|draft|generate|compare methods|"
    r"methodology|roadmap|experiment plan|dataset recommendation)\b",
    re.I,
)
_CONCEPT_ONLY = re.compile(r"\b(?:define|definition|difference between|what does|meaning of|how (?:to|do i|should i|can i))\b", re.I)


def recognize_calculation_request(question: str) -> str | None:
    """Identify an explicit request for a supported operation family, not its data.

    Numeric input or explicit missing-data context separates a calculation from a
    conceptual definition. Mixed research requests remain ordinary chat turns.
    """
    if not isinstance(question, str):
        return None
    if re.match(r"^\s*calculate research math\s*:", question, re.I):
        return "structured"
    if not _CALC_REQUEST.search(question):
        return None
    matches = [name for name, pattern in _MATH_TARGETS if pattern.search(question)]
    if not matches:
        return None
    numeric_inputs = re.search(r"(?<!\w)[+-]?\d+(?:\.\d+)?", question)
    missing_context = re.search(r"\b(?:missing|unknown|not given|not provided|my\s+(?:data|groups?))\b", question, re.I)
    imperative = re.match(r"^\s*(?:please\s+)?(?:calculate|compute|find|give|report)\b", question, re.I)
    conceptual = _CONCEPT_ONLY.search(question) or re.search(r"\b(?:formula|definition|example)\b", question, re.I)
    if not numeric_inputs and ((not missing_context and not imperative) or conceptual):
        return None
    if {"relative_change", "absolute_difference"} <= set(matches):
        return "both_changes"
    return matches[0] if len(matches) == 1 else "multiple"


def unsupported_standalone_clarification(question: str) -> MathResult | None:
    """Withhold unsupported standalone arithmetic; do not route mixed tasks away."""
    op = recognize_calculation_request(question)
    if op is None:
        return None
    if op != "structured":
        if len(question) > 700 or _MIXED_TASK.search(question):
            return None
        # Multiple different operation families are compound work, not an
        # unambiguous calculator-only request.
        if op == "multiple":
            return None
    hints = {
        "relative_change": "Specify baseline, after, and one common unit (for a percentage rate: Calculate the relative percentage change from <baseline>% to <after>%).",
        "absolute_difference": "Specify the two rates in percent and that you want the signed difference in percentage points.",
        "both_changes": "Specify both rates in percent and request the signed difference in percentage points and relative percentage change.",
        "pooled_mean": "For a sample-size-weighted pooled mean, provide each group's sample count, mean, and matching measurement unit. Arbitrary non-sample weights are not supported by this calculator.",
        "ci_halfwidth": "Specify a two-sided interval method, confidence level, measurement unit, and either standard error or sample standard deviation with sample size. Student-t also needs the applicable critical value.",
        "structured": "Provide one valid structured calculation object of at most 4,096 characters.",
    }
    return _result(
        op, "insufficient",
        "I recognize the calculation, but I could not bind its inputs to the verified calculator's explicit format. I have not computed a numerical answer rather than guess.\n\n" + hints[op],
    )
