"""Structured abstract evidence. Methods stay as stated, or unknown."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

VerificationStatus = Literal[
    "abstract_only",
    "full_text_verified",
    "incomplete",
    "unverified",
]


class ExtractedResult(BaseModel):
    """One metric claim tied to its source passage. Never invent missing fields."""

    metric: str
    value: str
    unit: str | None = None
    prediction_target: str | None = None
    dataset: str | None = None
    evaluation_protocol: str | None = None
    method: str = "unknown"
    source_id: str = ""
    quote: str = ""
    evidence_location: str = "abstract"
    verification_status: VerificationStatus = "abstract_only"
    verified: bool = True  # kept for older callers; means "extracted as written"


class PaperEvidence(BaseModel):
    source_id: str = ""
    title: str = ""
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    results: list[ExtractedResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)
    relevance_class: str | None = None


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
    ("swin-transformer", "Swin-Transformer"),
    ("swin transformer", "Swin-Transformer"),
    ("depthwise separable convolutional neural network", "DSCNN"),
    ("tinyml", "TinyML"),
    ("tensorflow lite", "TensorFlow Lite"),
    ("convolutional neural network", "CNN"),
    ("neural network", "neural network"),
    ("support vector", "SVM"),
    ("gaussian process", "Gaussian process"),
    ("k-nearest", "k-NN"),
    ("polynomial regression", "polynomial regression"),
    ("linear regression", "linear regression"),
    ("logistic regression", "logistic regression"),
    ("isolation forest", "Isolation Forest"),
    ("one-class svm", "One-Class SVM"),
    ("temporal convolutional", "TCN"),
    ("smd-nlms", "SMD-NLMS"),
    ("normalized least mean squares", "NLMS"),
    ("superlet transform", "Superlet"),
    ("superlet", "Superlet"),
    ("welch", "Welch PSD"),
    ("peak detector", "peak detector"),
    ("find_peaks", "peak detector"),
    ("troika", "TROIKA"),
    ("joss", "JOSS"),
    ("knowledge distillation", "knowledge distillation"),
    ("post-training quantization", "quantization"),
    ("quantization", "quantization"),
    ("quantized", "quantization"),
    ("lstm", "LSTM"),
    ("tcn", "TCN"),
    ("nlms", "NLMS"),
    ("pulse", "PULSE"),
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
_METHOD_WITH_ACC = re.compile(
    r"(?P<method>"
    + "|".join(re.escape(name) for name, _label in _METHOD_NAMES)
    + r")"
    r"[^.]{0,220}?\b(?:with|at|to)\s+\d+(?:\.\d+)?\s*%?\s*"
    r"(?:accuracy|f1(?:-score)?|precision|recall|rmse|mae|r\s*(?:²|\^2|2))\b",
    re.I,
)

_METRIC_PATTERNS: tuple[tuple[str, str], ...] = (
    ("nRMSE", r"\bn(?:ormalized\s+)?rmse\b|\bnrmse\b"),
    ("RMSE", r"(?<![A-Za-z])rmse\b|root[- ]mean[- ]square(?:d)? error"),
    ("MAE", r"(?<![A-Za-z])mae\b|mean absolute error"),
    ("MAPE", r"(?<![A-Za-z])mape\b|mean absolute percentage error"),
    ("R2", r"\br\s*(?:²|\^2|2)\b|coefficient of determination"),
    ("F1", r"\bf1(?:-score)?\b"),
    ("precision", r"\bprecision\b"),
    ("recall", r"\brecall\b"),
    ("accuracy", r"\baccuracy\b"),
)

_NUMBER = r"(\d+(?:\.\d+)?(?:\s*(?:±|\+/-)\s*\d+(?:\.\d+)?)?(?:\s*(?:–|-|to)\s*\d+(?:\.\d+)?)?)"
_UNIT = r"(%|percent|beats?\s+per\s+minute|bpm|BPM|NTU|ms)?"
_NON_HR_UNITS = re.compile(r"\b(?:mJ|uJ|µJ|kB|KB|MB|mW|mA|mAh|Hz|kHz)\b", re.I)
_BPM_OF_MAE = re.compile(
    r"(?P<value>\d+(?:\.\d+)?)\s*(?:Beats?\s+Per\s+Minute|BPM|bpm)\s*"
    r"(?:\([^)]{0,12}\)\s*)?of\s+(?:Mean\s+Absolute\s+Error|MAE)\b",
    re.I,
)
_RELATIVE_MAE = re.compile(
    # Relative/percentage change only — not "reduced the MAE to 7.1 bpm".
    r"(?:reduc(?:e|ing|ed)|improv(?:e|ing|ed))\s+(?:the\s+)?(?:mean\s+absolute\s+error|mae)\b"
    r".{0,24}\bby\s+\d+(?:\.\d+)?\s*%"
    r"|(?:mean\s+absolute\s+error|mae)\b.{0,24}\bby\s+\d+(?:\.\d+)?\s*%",
    re.I,
)


def _normalize_unit(unit: str | None) -> str | None:
    if not unit:
        return None
    raw = re.sub(r"\s+", " ", unit.strip())
    low = raw.lower()
    if low in {"bpm", "beat per minute", "beats per minute"} or "beat" in low and "minute" in low:
        return "bpm"
    if low in {"%", "percent"}:
        return "%"
    return raw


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


def _sentence_method(sentence: str) -> str:
    """Fallback when no producer verb: one named method in the sentence, or with-accuracy pattern."""
    for match in _METHOD_WITH_ACC.finditer(sentence):
        return _canonical_method(match.group("method"), sentence)
    found: list[str] = []
    low = sentence.lower()
    for name, label in _METHOD_NAMES:
        if re.search(rf"\b{re.escape(name)}\b", low) and label not in found:
            found.append(label)
    if len(found) == 1:
        return found[0]
    return "unknown"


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


def _dominant_method(abstract: str, sentence: str) -> str:
    """When the sentence has no producer, use a single dominant method from abstract inventory."""
    local = _sentence_method(sentence)
    if local != "unknown":
        return local
    named = _named_methods(abstract)
    if len(named) == 1:
        return named[0]
    # Prefer the most specific algorithm name present in the abstract inventory.
    preferred = (
        "SMD-NLMS",
        "NLMS",
        "TCN",
        "LSTM",
        "CNN",
        "PULSE",
        "Superlet",
        "Welch PSD",
        "TROIKA",
        "JOSS",
        "quantization",
        "knowledge distillation",
        "neural network",
    )
    for name in preferred:
        if name in named:
            return name
    return "unknown"


def _value_for_metric(sentence: str, start: int, end: int) -> tuple[str, str | None] | None:
    """Prefer `98.21% accuracy` (value immediately before) over the next metric's number."""
    bpm_mae = _BPM_OF_MAE.search(sentence)
    if bpm_mae and abs(bpm_mae.end() - end) < 12:
        return bpm_mae.group("value"), "bpm"

    before = sentence[max(0, start - 72) : start]
    after = sentence[end : end + 80]

    # Strongest: NUMBER [%] right before the metric token.
    match = re.search(
        _NUMBER + r"\s*" + _UNIT + r"\s*$",
        before,
        re.I,
    )
    if match:
        return re.sub(r"\s+", "", match.group(1)), _normalize_unit(match.group(2) or None)

    # `accuracy of 98.21%` / `MAE) equals 0.008` / `MAE to 7.1 BPM` / bare `MAE 8 BPM`.
    match = re.search(
        r"^\s*(?:\)\s*)?(?:score\s+)?(?:obtained\s+therein\s+)?"
        r"(?:(?:of|was|were|=|:|is|at|to|equals?|equal to|attaining|reaching|above|below)\s+)?"
        + _NUMBER
        + r"\s*"
        + _UNIT,
        after,
        re.I,
    )
    if match:
        unit = _normalize_unit(match.group(2) or None)
        span = after[: match.end() + 12]
        # Reject energy/memory numbers near MAE ("of 47.65 mJ").
        if _NON_HR_UNITS.search(span) and (unit or "").lower() not in {"bpm", "%"}:
            pass
        elif re.search(r"energy|memory|footprint|consum", after[: max(1, match.start())], re.I):
            pass
        else:
            # Require a connector OR an explicit bpm/% unit so "MAE, with ..." does not steal 47.65.
            has_connector = bool(
                re.match(
                    r"^\s*(?:\)\s*)?(?:score\s+)?(?:obtained\s+therein\s+)?"
                    r"(?:of|was|were|=|:|is|at|to|equals?|equal to|attaining|reaching|above|below)\b",
                    after,
                    re.I,
                )
            )
            if has_connector or (unit or "").lower() in {"bpm", "%"}:
                # Keep only the leading mean when ± stderr is inside the capture.
                value = re.sub(r"\s+", "", match.group(1))
                value = re.split(r"±|\+/-", value, maxsplit=1)[0]
                return value, unit

    # Looser: first NUMBER within a short window after the metric, but stop before
    # another metric name so we do not steal the next label's value.
    window = after[:48]
    stop = len(window)
    for other, _pat in _METRIC_PATTERNS:
        m2 = re.search(rf"\b{re.escape(other)}\b", window, re.I)
        # Skip self-abbreviation echoes like "mean absolute error (MAE)".
        if m2 and m2.start() > 0:
            stop = min(stop, m2.start())
    for barrier in re.finditer(r"\b(?:energy|memory|footprint|consum)", window, re.I):
        stop = min(stop, barrier.start())
    match = re.search(_NUMBER + r"\s*" + _UNIT, window[:stop], re.I)
    if match and re.search(
        r"(?:of|was|were|=|:|is|at|equals?|equal to|attaining|reaching|above|below)",
        window[: match.start() + 1],
        re.I,
    ):
        unit = _normalize_unit(match.group(2) or None)
        span = window[match.start() : match.end() + 8]
        if _NON_HR_UNITS.search(span) and (unit or "").lower() != "bpm":
            return None
        return re.sub(r"\s+", "", match.group(1)), unit
    return None


def _prediction_target(sentence: str, abstract: str) -> str | None:
    # Prefer the local sentence, then the full abstract (not a truncated head).
    for blob in (sentence.lower(), (abstract or "").lower()):
        patterns = (
            (r"water quality index|\bwqi\b", "water quality index (WQI)"),
            (r"water quality class(?:es)?\b|\bwqc\b", "water quality class (WQC)"),
            (r"water potability|\bpotability\b", "water potability"),
            (
                r"impurity profiles|impurity events|anomaly (?:detection|class)",
                "water impurity / anomaly class",
            ),
            (r"\bheart rate|\bhr estimation|\bhr tracking|\bhrv\b", "heart rate (bpm)"),
            (r"\bturbidity\b", "turbidity"),
            (r"\bph\b", "pH"),
        )
        for pattern, label in patterns:
            if re.search(pattern, blob, re.I) and label.startswith("water"):
                return label
        for pattern, label in patterns:
            if re.search(pattern, blob, re.I):
                return label
    return None


def _dataset_for_result(sentence: str, abstract: str, datasets: list[str]) -> str | None:
    low = f"{sentence} {abstract}".lower()
    for name in datasets:
        if name.lower() in low:
            return name
    m = re.search(
        r"\b(kaggle(?:\s+water(?:\s+potability)?)?(?:\s+dataset)?|"
        r"ppg-?dalia|"
        r"ieee\s+signal\s+processing\s+cup(?:\s+2015)?|"
        r"wesad|"
        r"custom\s+[\d,]+\s*-?\s*point(?:s)?\s+dataset|"
        r"[\d,]+\s+water samples)\b",
        low,
        re.I,
    )
    if m:
        return re.sub(r"\s+", " ", m.group(0)).strip()
    return datasets[0] if len(datasets) == 1 else None


def _evaluation_protocol(sentence: str, abstract: str = "") -> str | None:
    low = f"{sentence} {abstract}".lower()
    subjects = re.search(r"(\d+)\s+subjects?\b", low)
    protocols = (
        (r"10-fold cross-validation|ten-fold cross-validation", "10-fold cross-validation"),
        (r"80\s*:\s*20|80/20", "80:20 train/test split"),
        (r"leave[- ]one[- ]subject[- ]out|\bloso\b", "leave-one-subject-out"),
        (r"primary evaluation set", "primary evaluation set"),
        (r"cross-validation", "cross-validation"),
        (r"hold[- ]out", "hold-out evaluation"),
        (r"six motion conditions", "six motion conditions"),
    )
    for pattern, label in protocols:
        if re.search(pattern, low):
            if subjects and label == "primary evaluation set":
                return f"{label}; {subjects.group(1)} subjects"
            if subjects and label == "six motion conditions":
                return f"{subjects.group(1)} subjects; {label}"
            return label
    if subjects:
        return f"{subjects.group(1)} subjects"
    return None


def extract_results(abstract: str, *, source_id: str = "") -> list[ExtractedResult]:
    text = (
        (abstract or "")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2212", "-")
        .replace("–", "-")
        .replace("±", "±")
    )
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    datasets = _datasets(text)
    found: list[ExtractedResult] = []
    seen: set[tuple[str, str, str]] = set()
    for sentence in _sentences(text):
        occupied: list[tuple[int, int]] = []
        protocol = _evaluation_protocol(sentence, text)
        target = _prediction_target(sentence, text)
        dataset = _dataset_for_result(sentence, text, datasets)
        for metric, pattern in _METRIC_PATTERNS:
            for match in re.finditer(pattern, sentence, re.I):
                if any(not (match.end() <= a or match.start() >= b) for a, b in occupied):
                    continue
                # Relative MAE reductions (e.g. "reducing MAE by 22.6%") are not bpm errors.
                if metric == "MAE" and _RELATIVE_MAE.search(
                    sentence[max(0, match.start() - 40) : match.end() + 40]
                ):
                    continue
                parsed = _value_for_metric(sentence, match.start(), match.end())
                if not parsed:
                    continue
                value, unit = parsed
                unit = _normalize_unit(unit)
                # Drop ± stderr into value when present next to mean accuracy.
                if "±" in sentence[max(0, match.start() - 8) : match.end() + 24]:
                    pm = re.search(
                        re.escape(value) + r"\s*%?\s*±\s*(\d+(?:\.\d+)?)",
                        sentence[max(0, match.start() - 40) : match.end() + 40],
                    )
                    if pm:
                        value = f"{value}±{pm.group(1)}"
                method = _producer_before(sentence, match.start())
                if method == "unknown":
                    method = _dominant_method(text, sentence)
                if method == "DT" and re.search(r"decision tree", text, re.I):
                    method = "Decision Tree"
                key = (metric, value, method)
                if key in seen:
                    continue
                seen.add(key)
                occupied.append((match.start(), match.end()))
                item_target = target
                if metric in {"MAE", "R2", "RMSE", "nRMSE", "MAPE"}:
                    # Regression metrics: prefer WQI when the abstract forecasts it.
                    if re.search(r"water quality index|\bwqi\b", text, re.I):
                        item_target = "water quality index (WQI)"
                    elif re.search(
                        r"\bheart rate|\bhr estimation|\bppg\b|\bphotoplethysm",
                        text,
                        re.I,
                    ):
                        item_target = "heart rate (bpm)"
                    elif not item_target:
                        item_target = _prediction_target(text, text)
                elif metric == "accuracy" and re.search(
                    r"classification accuracy|water quality class|\bwqc\b", sentence, re.I
                ):
                    item_target = "water quality class (WQC)"
                status: VerificationStatus = "abstract_only"
                if method == "unknown" or not value:
                    status = "incomplete"
                found.append(
                    ExtractedResult(
                        method=method,
                        metric=metric,
                        value=value,
                        unit=unit,
                        prediction_target=item_target,
                        dataset=dataset,
                        evaluation_protocol=protocol,
                        source_id=source_id,
                        quote=sentence[:320],
                        evidence_location="abstract",
                        verification_status=status,
                        verified=True,
                    )
                )
                if len(found) >= 12:
                    return found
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
    for match in re.finditer(
        r"\b(Kaggle(?:\s+Water(?:\s+Potability)?)?(?:\s+dataset)?|"
        r"PPG-?DaLiA|"
        r"IEEE\s+Signal\s+Processing\s+Cup(?:\s+2015)?|"
        r"WESAD|"
        r"custom\s+[\d,]+\s*-?\s*point(?:s)?\s+dataset)\b",
        abstract or "",
        re.I,
    ):
        name = re.sub(r"\s+", " ", match.group(0)).strip()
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
        relevance_class=str(paper.get("relevance_class") or "") or None,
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
        target = f" | target={item.prediction_target}" if item.prediction_target else ""
        proto = f" | protocol={item.evaluation_protocol}" if item.evaluation_protocol else ""
        data = f" | dataset={item.dataset}" if item.dataset else ""
        lines.append(
            f"method={item.method} | {item.metric} = {item.value}{unit}{target}{data}{proto} "
            f"| status={item.verification_status} | {item.source_id}"
        )
    return lines


def format_result_bullet(item: ExtractedResult) -> str:
    unit = f" {item.unit}" if item.unit else ""
    bits = [
        f"{item.metric} = {item.value}{unit}",
        f"method: {item.method}",
        f"source: {item.source_id}",
        f"evidence: {item.evidence_location}/{item.verification_status}",
    ]
    if item.prediction_target:
        bits.insert(1, f"target: {item.prediction_target}")
    else:
        bits.insert(1, "target: not stated in abstract")
    if item.dataset:
        bits.append(f"dataset: {item.dataset}")
    if item.evaluation_protocol:
        bits.append(f"protocol: {item.evaluation_protocol}")
    return "- " + "; ".join(bits)
