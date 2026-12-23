"""Structured abstract evidence. Methods stay as stated, or unknown."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field


class ExtractedResult(BaseModel):
    method: str = "unknown"
    metric: str
    value: str
    unit: str | None = None
    uncertainty: str = ""
    dataset: str = "unknown"
    protocol: str = "unknown"
    condition: str = ""
    relationship_confidence: str = "low"
    source_id: str = ""
    quote: str = ""
    verified: bool = True


class PaperEvidence(BaseModel):
    source_id: str = ""
    title: str = ""
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    results: list[ExtractedResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


_METHOD_NAMES: tuple[tuple[str, str], ...] = (
    ("decision tree", "Decision Tree"),
    ("random forest", "Random Forest"),
    ("random forests", "Random Forest"),
    ("xgboost", "XGBoost"),
    ("gradient boosting", "gradient boosting"),
    ("extra trees", "Extra Trees"),
    ("lightgbm", "LightGBM"),
    ("catboost", "CatBoost"),
    ("densenet121", "DenseNet121"),
    ("densenet", "DenseNet"),
    ("convolutional neural network", "CNN"),
    ("neural network", "neural network"),
    ("support vector", "SVM"),
    ("gaussian process", "Gaussian process"),
    ("k-nearest", "k-NN"),
    ("polynomial regression", "polynomial regression"),
    ("linear regression", "linear regression"),
    ("logistic regression", "logistic regression"),
    ("lstm", "LSTM"),
    ("bpnn", "BPNN"),
    ("cnn", "CNN"),
    ("svm", "SVM"),
    ("svr", "SVR"),
    ("knn", "k-NN"),
    ("mlp", "MLP"),
)

_PRODUCER = re.compile(
    r"(?P<method>"
    + "|".join(re.escape(name) for name, _label in _METHOD_NAMES)
    + r"|dt|rf)"
    r"(?:\s*\([^)]{0,24}\))?"
    r"(?:\s+(?:regression|classifier|classification|model|models)){0,3}"
    r"\s+(?:achieved|achieving|attained|attaining|showing|showed|reached|reaching|obtained|had|yielded|gave|produced|reported)",
    re.I,
)
_SHOWING = re.compile(
    r"(?:with\s+)?(?P<method>"
    + "|".join(re.escape(name) for name, _label in _METHOD_NAMES)
    + r"|dt|rf)"
    r"\s+showing",
    re.I,
)
_ABBREV = {"dt": "DT", "rf": "RF"}

_METRIC_PATTERNS: tuple[tuple[str, str], ...] = (
    ("nRMSE", r"\bn(?:ormalized\s+)?rmse\b|\bnrmse\b"),
    ("RMSE", r"(?<![A-Za-z])rmse\b|root[- ]mean[- ]square(?:d)? error"),
    ("MAE", r"(?<![A-Za-z])mae\b|mean absolute error"),
    ("MAPE", r"(?<![A-Za-z])mape\b|mean absolute percentage error"),
    ("R2", r"\br\s*(?:²|\^2|2)\b|coefficient of determination"),
    ("accuracy", r"\baccuracy\b"),
    ("F1", r"\bf1(?:-score)?\b"),
    ("precision", r"\bprecision\b"),
    ("recall", r"\brecall\b"),
)


def _canonical_method(raw: str, sentence: str) -> str:
    key = re.sub(r"\s+", " ", raw.strip().lower())
    if key == "dt":
        if re.search(r"decision tree", sentence, re.I):
            return "Decision Tree"
        return "DT"
    if key == "rf":
        if re.search(r"random forests?\s*\(\s*rf\s*\)", sentence, re.I):
            return "Random Forest"
        return "RF"
    for name, label in _METHOD_NAMES:
        if key == name or key.startswith(name):
            return label
    return raw.strip()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text or "").strip())
    return [part.strip() for part in parts if part.strip()]


def _producer_before(sentence: str, index: int) -> str:
    window = sentence[:index]
    hits: list[tuple[int, str]] = []
    for pattern in (_PRODUCER, _SHOWING):
        for match in pattern.finditer(window):
            hits.append((match.start(), _canonical_method(match.group("method"), sentence)))
    # "with DenseNet121 showing the highest accuracy (R² = ..., RMSE = ...)"
    for match in re.finditer(
        r"(?:with\s+)?(?P<method>"
        + "|".join(re.escape(name) for name, _label in _METHOD_NAMES)
        + r"|dt|rf)\s+showing",
        window,
        re.I,
    ):
        hits.append((match.start(), _canonical_method(match.group("method"), sentence)))
    if not hits:
        return "unknown"
    hits.sort()
    return hits[-1][1]


def _value_near(sentence: str, start: int, end: int) -> tuple[str, str | None] | None:
    """Bind numbers to the metric's immediate clause, preserving uncertainty."""
    after = sentence[end : end + 80]
    before = sentence[max(0, start - 80) : start]
    numeral = r"\d+(?:\.\d+)?"
    value_expr = (
        rf"(?P<value>{numeral}(?:\s*(?:–|-|to)\s*{numeral})?)"
        r"\s*(?P<unit>%|percent|bpm|NTU|ms)?"
        rf"(?:\s*(?:±|\+/-)\s*(?P<uncertainty>{numeral})"
        r"\s*(?P<uncertainty_unit>%|percent|bpm|NTU|ms)?)?"
    )
    # Anchor the number: a metric mention followed by an unrelated year,
    # number of observations, or another metric is not a reported value.
    match = re.match(
        r"\s*(?:range\s+)?(?:of|was|were|=|:|is|at|attaining|reaching)?\s*" + value_expr,
        after, re.I,
    )
    if not match:
        match = re.search(
            r"(?<![\d.])" + value_expr + r"\s*$",
            before, re.I,
        )
    if not match:
        return None
    value = match.group("value").replace(" ", "")
    unit = match.group("unit")
    if match.group("uncertainty"):
        uncertainty_unit = match.group("uncertainty_unit")
        if unit and uncertainty_unit and unit.lower() != uncertainty_unit.lower():
            return None
        value += " ± " + match.group("uncertainty")
        unit = unit or uncertainty_unit
    return value, unit


_PROTOCOL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("leave-one-subject-out", r"\bleave[- ]one[- ](?:subject|person|patient|user)[- ]out\b|\bloso\b"),
    ("leave-one-site-out", r"\bleave[- ]one[- ](?:site|soil|location|group)[- ]out\b"),
    ("time-blocked validation", r"\btime[- ]blocked\b|\bchronological split\b|\btemporal split\b"),
    ("cross-validation", r"\b(?:\d+[- ]?fold\s+)?cross[- ]validation\b"),
    ("held-out test set", r"\bheld[- ]out (?:test|validation|set|subjects?|split)\b"),
    ("randomized controlled trial", r"\brandomized controlled trial\b|\brct\b"),
    ("zero-shot", r"\bzero[- ]shot\b"),
)

_CONDITION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(under\s+(?:motion|noise|low[- ]light|occlusion|stress|drought|high\s+humidity|load|distribution\s+shift))\b", re.I),
    re.compile(r"\b(during\s+(?:walking|jogging|running|exercise|rest|sleep|training|deployment))\b", re.I),
    re.compile(r"\b(on\s+(?:imbalanced|noisy|shifted|cross[- ]domain|out[- ]of[- ]distribution)\s+(?:data|datasets?|sets?|benchmarks?))\b", re.I),
    re.compile(r"\b(at\s+(?:rest|night|room\s+temperature))\b", re.I),
)

_DATASET_IN_CLAUSE_RE = re.compile(
    r"\b(?:on|using|across|from|evaluated\s+on|tested\s+on|trained\s+on|validated\s+on)\s+"
    r"(?:the\s+)?"
    r"([A-Z][A-Za-z0-9+._/-]{1,28}(?:\s+[A-Z0-9][A-Za-z0-9+._/-]{0,20}){0,3})"
    r"(?:\s+(?:dataset|benchmark|corpus|cohort|archive))?\b"
)

_NON_DATASET_HEADS = frozenset(
    {
        "the", "this", "that", "these", "those", "our", "we", "their", "a", "an",
        "accuracy", "rmse", "mae", "mape", "nrmse", "f1", "precision", "recall",
        "auc", "decision", "random", "xgboost", "lightgbm", "catboost", "lstm",
        "cnn", "svm", "svr", "knn", "mlp", "densenet", "densenet121", "table",
        "figure", "results", "data", "dataset", "benchmark", "test", "validation",
        "held", "cross", "leave", "average", "mean", "median", "both", "all",
    }
)


def _extract_protocol(sentence: str, full_text: str) -> str:
    for label, pat in _PROTOCOL_PATTERNS:
        if re.search(pat, sentence, re.I):
            return label
    # Fall back to whole abstract only for unambiguous validation protocols.
    for label, pat in _PROTOCOL_PATTERNS:
        if re.search(pat, full_text, re.I):
            return label
    return "unknown"


def _extract_condition(sentence: str) -> str:
    for pat in _CONDITION_PATTERNS:
        m = pat.search(sentence)
        if m:
            return m.group(1).strip().lower()
    return ""


def _extract_dataset_for_clause(sentence: str, all_datasets: list[str]) -> str:
    """Associate a benchmark/dataset name ONLY when explicitly stated in context."""
    for ds in all_datasets:
        if ds.lower() in sentence.lower():
            return ds
    for m in _DATASET_IN_CLAUSE_RE.finditer(sentence):
        cand = m.group(1).strip(" .,;:")
        first = cand.split()[0].lower()
        if first in _NON_DATASET_HEADS or len(cand) < 3:
            continue
        # Require either explicit 'dataset/benchmark/corpus' suffix or an uppercase/numeric identifier.
        matched_span = m.group(0).lower()
        if (
            any(k in matched_span for k in ("dataset", "benchmark", "corpus", "cohort", "archive"))
            or re.search(r"[-_/0-9]|[A-Z]{2,}", cand)
        ):
            return cand
    if len(all_datasets) == 1:
        return all_datasets[0]
    return "unknown"


def _relationship_confidence(method: str, dataset: str, protocol: str) -> str:
    score = 0
    if method != "unknown":
        score += 1
    if dataset != "unknown":
        score += 1
    if protocol != "unknown":
        score += 1
    if score >= 2:
        return "high"
    if score == 1:
        return "medium"
    return "low"


def extract_results(abstract: str, *, source_id: str = "") -> list[ExtractedResult]:
    text = (
        (abstract or "")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2212", "-")
        .replace("–", "-")
    )
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    all_datasets = _datasets(text)
    found: list[ExtractedResult] = []
    seen: set[tuple[str, str, str]] = set()
    for sentence in _sentences(text):
        occupied: list[tuple[int, int]] = []
        sent_protocol = _extract_protocol(sentence, text)
        sent_condition = _extract_condition(sentence)
        sent_dataset = _extract_dataset_for_clause(sentence, all_datasets)
        for metric, pattern in _METRIC_PATTERNS:
            for match in re.finditer(pattern, sentence, re.I):
                if any(not (match.end() <= a or match.start() >= b) for a, b in occupied):
                    continue
                parsed = _value_near(sentence, match.start(), match.end())
                if not parsed:
                    continue
                value, unit = parsed
                uncertainty = ""
                if " ± " in value:
                    uncertainty = value.split(" ± ", 1)[1].strip()
                key = (metric, value, sentence[:40])
                if key in seen:
                    continue
                seen.add(key)
                occupied.append((match.start(), match.end()))
                quote = sentence[:280]
                method = _producer_before(sentence, match.start())
                if method == "DT" and re.search(r"decision tree", text, re.I):
                    method = "Decision Tree"
                rel_conf = _relationship_confidence(method, sent_dataset, sent_protocol)
                found.append(
                    ExtractedResult(
                        method=method,
                        metric=metric,
                        value=value,
                        unit=unit,
                        uncertainty=uncertainty,
                        dataset=sent_dataset,
                        protocol=sent_protocol,
                        condition=sent_condition,
                        relationship_confidence=rel_conf,
                        source_id=source_id,
                        quote=quote,
                        verified=True,
                    )
                )
                if len(found) >= 12:
                    return found
    return found


def _named_methods(abstract: str) -> list[str]:
    low = (abstract or "").lower()
    found: list[str] = []
    for name, label in _METHOD_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", low) and label not in found:
            found.append(label)
    if re.search(r"\bdecision tree\s*\(\s*dt\s*\)|\bdt\b", low) and "Decision Tree" not in found:
        if "decision tree" in low:
            found.append("Decision Tree")
    return found


def _datasets(abstract: str) -> list[str]:
    found: list[str] = []
    for match in re.finditer(
        r"\b([A-Z][A-Za-z0-9+./-]{1,40}(?:\s+[A-Z][A-Za-z0-9+./-]{1,20}){0,3})\s+dataset\b",
        abstract or "",
    ):
        name = match.group(0).strip()
        if name not in found:
            found.append(name)
    return found[:6]


def _limitations(abstract: str) -> list[str]:
    out: list[str] = []
    for sentence in _sentences(abstract or ""):
        low = sentence.lower()
        if any(word in low for word in ("limitation", "however", "limited", "future work", "challenge")):
            out.append(sentence[:240])
    return out[:4]


def _findings(abstract: str) -> list[str]:
    out: list[str] = []
    for sentence in _sentences(abstract or ""):
        low = sentence.lower()
        if any(word in low for word in ("achieved", "results", "showed", "outperform", "accuracy")):
            out.append(sentence[:240])
    return out[:4]


def extract_paper_evidence(paper: dict[str, Any]) -> PaperEvidence:
    abstract = str(paper.get("abstract") or "")
    source = str(paper.get("doi") or paper.get("title") or "")
    return PaperEvidence(
        source_id=source,
        title=str(paper.get("title") or ""),
        methods=_named_methods(abstract),
        datasets=_datasets(abstract),
        results=extract_results(abstract, source_id=source),
        limitations=_limitations(abstract),
        findings=_findings(abstract),
    )


def evidence_completeness(evidence: PaperEvidence) -> float:
    fields = (
        bool(evidence.methods),
        bool(evidence.results),
        bool(evidence.datasets),
        bool(evidence.findings),
        bool(evidence.limitations),
        bool(evidence.source_id),
    )
    return sum(1 for item in fields if item) / len(fields)


def metric_lines(evidence: PaperEvidence) -> list[str]:
    """Prompt lines that keep the stated method, or unknown."""
    lines: list[str] = []
    for item in evidence.results:
        unit = f" {item.unit}" if item.unit else ""
        lines.append(
            f"method={item.method} | {item.metric} = {item.value}{unit} | {item.source_id}"
        )
    return lines
