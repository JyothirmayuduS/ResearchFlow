"""Open-vocabulary abstract evidence. Methods stay as stated, or unknown.

Recognition is driven by source wording. Synonym maps may normalize a stated
name, but a method, metric, dataset, or unit does not need to appear in a
supported-term catalog before it can be extracted.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field


class ExtractedResult(BaseModel):
    method: str = "unknown"
    metric: str
    value: str
    unit: str | None = None
    source_id: str = ""
    quote: str = ""
    verified: bool = False
    dataset: str = ""
    protocol: str = ""
    uncertainty: str = ""
    sample: str = ""
    role: str = "unknown"
    confidence: str = "low"
    condition: str = ""
    result_type: str = "absolute"
    extraction_method: str = "open_vocabulary_abstract"
    verification_status: str = "abstract_only"


class PaperEvidence(BaseModel):
    source_id: str = ""
    title: str = ""
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    results: list[ExtractedResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    findings: list[str] = Field(default_factory=list)


# Rejection lists only. They are not allowlists of supported methods or metrics.
_NON_METHOD = frozenset(
    """
    a an the this that these those our we they it its their
    ppg ecg eeg hr hrv mae rmse mape maep mse nrmse r2 doi ieee
    bpm ntu dl ma imu acc ci pi stft spo2
    abstract paper study result results data dataset datasets
    accuracy error errors performance using based with from for and or of to in on by
    class proposed student teacher supervised baseline
    """.split()
)
_GENERIC_HEADS = frozenset(
    "classifier sensor calibrated proposed student teacher supervised baseline several wearable the a an this our".split()
)
_METRIC_ACRONYMS = frozenset(
    "mae rmse mape maep mse nrmse r2 f1 pi thd+n ae ccc sdnn rmssd ibi apen dfa lf hf".split()
)
_UNIT_STOP = frozenset(
    """
    and or of for with to from in on at by the a an as is was were than less within
    per subjects subject recordings recording participants participant samples sample
    windows window folds fold datasets dataset papers paper
    """.split()
)
_DATASET_STOP = frozenset(
    """
    the a an this that these those our its their most extensive available public
    publicly clinical prospective retrospective held held-out using from on for with
    two both each any some such same independent
    """.split()
)
_NUMBER = r"[+-]?\d+(?:\.\d+)?"
_KNOWN_UNIT = (
    r"%\s*dry\s+mass|beats per minute|micrometres?|micrometers?|degrees?|mmhg|bpm|ntu|ms|%"
)
# Normalization only. A metric absent from this map can still be extracted.
_METRIC_SYNONYMS: tuple[tuple[str, str], ...] = (
    ("nRMSE", r"\bn(?:ormalized\s+)?rmse\b|\bnrmse\b"),
    ("MAEP", r"\bmaep\b|mean absolute error percentage"),
    ("MAPE", r"\bmape\b|mean absolute percentage error"),
    ("RMSE", r"(?<![A-Za-z])rmse\b|root[- ]mean[- ]square(?:d)? error"),
    ("MAE", r"(?<![A-Za-z])mae\b|mean absolute errors?"),
    ("R2", r"\br\s*(?:²|\^2|2)\b|coefficient of determination"),
    ("accuracy", r"\baccuracy\b"),
    ("F1", r"\bf1(?:-score)?\b"),
    ("precision", r"\bprecision\b"),
    ("recall", r"\brecall\b"),
)
_METRIC_HEADS = frozenset(
    """
    error errors deviation effect accuracy score index loss correlation rate bias
    mae rmse mape maep mse nrmse
    """.split()
)
_LEFT_STOP = frozenset(
    "the a an our this that these those of and with by for from to in on at as its their".split()
)
_LEFT_VERBS = frozenset(
    """
    achieves achieved achieve reports reported report reaches reached reach
    reduced reduces reduce estimated estimates estimate yielded yields yield
    found finds show shows showed using proposes proposed presents presented
    is was were are be been being has have had
    """.split()
)


def _normalize_text(text: str) -> str:
    cleaned = (
        (text or "")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2212", "-")
        .replace("’", "'")
    )
    # A dash between a word and a following number is punctuation, not a sign.
    cleaned = re.sub(r"(?<=[A-Za-z0-9])[–—-](?=\d)", " ", cleaned)
    cleaned = cleaned.replace("–", "-").replace("—", "-")
    cleaned = re.sub(r"\$\\pm\\ \\boldsymbol\{\s*([0-9.]+)\}\$", r" ± \1", cleaned)
    cleaned = cleaned.replace("\\pm", "±").replace("\\boldsymbol", "")
    cleaned = cleaned.replace("$", " ")
    cleaned = cleaned.replace("|", " ± ")
    return re.sub(r"\s+", " ", cleaned).strip()


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", _normalize_text(text))
    return [part.strip() for part in parts if part.strip()]


def _canonical_method(raw: str, text: str = "") -> str:
    label = re.sub(r"\s+", " ", (raw or "").strip(" ,;:()[]"))
    label = re.sub(r"^(?:the|a|an|this|our)\s+", "", label, flags=re.I)
    low = label.lower()
    if low in {"dt", "decision tree"} and re.search(r"decision tree", text, re.I):
        return "Decision Tree"
    if low in {"rf", "random forest", "random forests", "random forest regression"} and re.search(
        r"random forests?", text, re.I
    ):
        return "Random Forest"
    if low == "random forest regression model":
        return "Random Forest"
    return label


def _valid_method(name: str) -> bool:
    token = re.sub(r"\s+", " ", (name or "").strip())
    if len(token) < 2 or len(token) > 48:
        return False
    low = token.lower()
    if low in _NON_METHOD or low in _METRIC_ACRONYMS:
        return False
    if low in {"method", "methods", "algorithm", "algorithms", "framework", "model"}:
        return False
    if low.endswith("-based"):
        return False
    words = low.split()
    if words[0] in _GENERIC_HEADS:
        return False
    if any(word in {"the", "and", "from", "using", "with", "to", "a", "an", "of", "for"} for word in words):
        return False
    if any(word in {"outperforming", "existing", "state-of-the-art", "non-invasive", "relevant"} for word in words):
        return False
    if low.endswith("relevant") or low.endswith("-relevant"):
        return False
    if re.search(r"\d{4}", token) and "cup" in low:
        return False
    return True


def _add(found: list[str], name: str, text: str) -> None:
    label = _canonical_method(name, text)
    if _valid_method(label) and label not in found:
        found.append(label)


def _alias_map(text: str) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for match in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9+./-]*(?:\s+[A-Za-z][A-Za-z0-9+./-]*){0,4})\s*"
        r"\(\s*([A-Za-z][A-Za-z0-9+./-]{1,16})\s*\)",
        text,
    ):
        full, acronym = match.group(1).strip(), match.group(2).strip()
        if acronym.lower() in _METRIC_ACRONYMS or acronym.lower() in _NON_METHOD:
            continue
        canonical = _canonical_method(full, text)
        if not _valid_method(canonical):
            continue
        aliases[acronym.lower()] = canonical
        aliases[full.lower()] = canonical
    if re.search(r"\bdecision tree\b", text, re.I):
        aliases["dt"] = "Decision Tree"
        aliases["decision tree"] = "Decision Tree"
    if re.search(r"\brandom forests?\b", text, re.I):
        aliases["rf"] = "Random Forest"
        aliases["random forest"] = "Random Forest"
        aliases["random forest regression"] = "Random Forest"
    return aliases


def extract_methods(abstract: str) -> list[str]:
    """Identify method names from source wording. No closed method catalog."""
    text = _normalize_text(abstract)
    if not text:
        return []
    found: list[str] = []
    aliases = _alias_map(text)

    for match in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9+./-]*(?:\s+[A-Za-z][A-Za-z0-9+./-]*){0,4})\s*"
        r"\(\s*([A-Za-z][A-Za-z0-9+./-]{1,16})\s*\)",
        text,
    ):
        full, acronym = match.group(1).strip(), match.group(2).strip()
        if acronym.lower() in _METRIC_ACRONYMS or acronym.lower() in _NON_METHOD:
            continue
        if not re.search(r"\b(?:error|accuracy|deviation|drives|using|from|of|the)\b", full, re.I):
            _add(found, full, text)
        _add(found, acronym, text)

    for match in re.finditer(
        r"\b((?:[A-Z][A-Za-z0-9+./-]*)(?:-[A-Za-z0-9+./-]+)+|"
        r"[A-Z][a-z]+[A-Z][A-Za-z0-9+./-]*|"
        r"[A-Z]{2,}[A-Za-z0-9+./-]{0,12}|"
        r"[a-z]{1,4}-[A-Z]{2,}[A-Za-z0-9+./-]*)\b",
        text,
    ):
        name = match.group(1)
        tail = text[match.end() : match.end() + 32]
        extra = re.match(r"\s+((?:[a-z]+\s+){0,2}(?:amplifier|estimator|filter|network|model))", tail)
        if extra:
            name = f"{name} {extra.group(1)}"
        _add(found, name, text)

    for match in re.finditer(
        r"\b([A-Za-z][A-Za-z0-9+./-]*(?:\s+[A-Za-z][A-Za-z0-9+./-]*){0,3})\s+"
        r"(?:algorithm|method|framework|model|estimator|filter|network|architecture|baseline|smoother|logger)s?\b",
        text,
        re.I,
    ):
        phrase = re.sub(r"^(?:the|a|an|this|our|proposed)\s+", "", match.group(1).strip(), flags=re.I)
        cue = re.search(
            r"(algorithm|method|framework|model|estimator|filter|network|architecture|baseline|smoother|logger)s?\b",
            match.group(0),
            re.I,
        )
        if cue and cue.group(1).lower() not in phrase.lower():
            phrase = f"{phrase} {cue.group(1)}"
        if phrase.lower() not in _GENERIC_HEADS:
            _add(found, phrase, text)

    for match in re.finditer(r"\b((?:Method|Model|Algorithm)\s+[A-Z][A-Za-z0-9-]*)\b", text):
        _add(found, match.group(1), text)

    kept: list[str] = []
    for name in found:
        kept.append(name)
        canonical = aliases.get(name.lower())
        if canonical and _valid_method(canonical) and canonical not in kept:
            kept.append(canonical)
    deduped: list[str] = []
    for name in kept:
        if name.lower() in _METRIC_ACRONYMS:
            continue
        if name not in deduped:
            deduped.append(name)
    if "Decision Tree" in aliases.values() and "Decision Tree" not in deduped:
        deduped.append("Decision Tree")
    if "Random Forest" in aliases.values() and "Random Forest" not in deduped:
        deduped.append("Random Forest")
    return deduped[:12]


def _looks_like_dataset(name: str) -> bool:
    token = (name or "").strip()
    if len(token) < 3 or token.lower() in _NON_METHOD or token.lower() in _DATASET_STOP:
        return False
    if token.lower() in {"two", "held-out", "overall", "motion", "publicly", "modified", "blood", "signal"}:
        return False
    if re.search(r"\b(?:dataset|corpus|cohort|benchmark|database|recordings)\b", token, re.I):
        return True
    return bool(re.search(r"[A-Z0-9-]", token))


def _dataset_mentions(text: str) -> list[str]:
    found: list[str] = []

    def remember(name: str) -> None:
        cleaned = re.sub(r"\s+", " ", (name or "").strip(" .,;:"))
        cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.I)
        if not cleaned or cleaned.lower() in {"no dataset", "dataset", "datasets"}:
            return
        if cleaned.lower().startswith("no "):
            return
        if re.search(r"\b(?:of|from|collected from|available)$", cleaned, re.I):
            return
        head = cleaned.split()[0]
        if not (_looks_like_dataset(cleaned) or _looks_like_dataset(head)):
            return
        if cleaned.lower() in {item.lower() for item in found}:
            return
        found.append(cleaned)

    for match in re.finditer(r"\bdatasets?\b", text, re.I):
        left = re.split(r"[.!?]", text[: match.start()])[-1]
        words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+./'-]*", left)
        span: list[str] = []
        for word in reversed(words):
            low = word.lower().strip("'")
            if low in _DATASET_STOP or low in {"dataset", "datasets", "built", "also", "we"}:
                if span:
                    break
                continue
            if word[:1].isupper() or re.search(r"\d|-", word) or word.islower():
                span.append(word)
                if len(span) >= 6:
                    break
                continue
            break
        if span:
            name = " ".join(reversed(span))
            if re.search(re.escape(name) + r"\s+datasets?\b", text, re.I):
                remember(f"{name} dataset")
            else:
                remember(name)

    for match in re.finditer(
        r"\bdatasets?\s*:\s*((?:[a-z]\)\s*)?[A-Z][A-Za-z0-9-]{2,}(?:\s*(?:,|and)\s*(?:[a-z]\)\s*)?[A-Z][A-Za-z0-9-]{2,})*)",
        text,
    ):
        for name in re.findall(r"\b([A-Z][A-Za-z0-9-]{2,})\b", match.group(1)):
            remember(name)

    for match in re.finditer(
        r"\b([A-Z]{2,}-[A-Za-z0-9]+)\b(?=[^.]{0,40}\b(?:dataset|experiments|recordings|cohort)\b)",
        text,
    ):
        remember(match.group(1))

    for match in re.finditer(
        r"\b(?:on|from|to)\s+(?:the\s+)?([A-Za-z][A-Za-z0-9+./'-]*(?:\s+[A-Za-z][A-Za-z0-9+./'-]*){0,4})"
        r"(?:\s+(dataset|recordings|cohort|benchmark|corpus|database))?\b",
        text,
        re.I,
    ):
        name = match.group(1)
        kind = match.group(2) or ""
        tail = text[match.end() : match.end() + 56]
        benchmark_id = bool(re.fullmatch(r"[A-Za-z0-9]*\d[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+", name)) or bool(
            re.fullmatch(r"[A-Za-z]+-[A-Za-z]+(?:-[A-Za-z]+)*", name)
            and not re.search(r"-(?:channel|based|axis|sensor|wavelength|learning|living|free|wise)$", name, re.I)
        )
        near_record = bool(kind) or bool(
            re.search(r"\b(?:dataset|recordings|cohort|benchmark|corpus|database)\b", f"{name} {tail}", re.I)
        )
        if benchmark_id or near_record:
            remember(f"{name} {kind}".strip() if kind else name)

    for match in re.finditer(
        r"\b([A-Z][A-Za-z0-9+./-]{1,40})'s\b(?=[^.]{0,48}\b(?:recordings|dataset|cohort)\b)",
        text,
    ):
        remember(match.group(1))

    for match in re.finditer(
        r"\b([A-Z][A-Za-z0-9+./-]{1,40})\s*,\s+(?:a|an|the)\s+[^.]{0,48}\bdataset\b",
        text,
    ):
        remember(match.group(1))

    compacted: list[str] = []
    for name in found:
        low = name.lower()
        if any(low != other.lower() and (low in other.lower().split() or other.lower().startswith(low + " ")) for other in found):
            continue
        compacted.append(name)
    return compacted[:6]


def _protocol_spans(text: str) -> list[tuple[int, str]]:
    spans: list[tuple[int, str]] = []
    for pattern in (
        r"\b\d+-subject(?:\s+(?:primary|evaluation|set|cohort|test|split)){0,3}",
        r"\bn\s*=\s*\d+\b",
        r"\bheld-out(?:\s+[A-Za-z-]+){0,4}",
        r"\bprimary evaluation set\b",
        r"\b\d+\s+subjects?\b",
        r"\b\d+\s+recordings\b",
        r"\b\d+\s+participants\b",
    ):
        for match in re.finditer(pattern, text, re.I):
            spans.append((match.start(), match.group(0).strip()))
    spans.sort()
    return spans


def _protocol_in(text: str) -> str:
    bits: list[str] = []
    for _, snippet in _protocol_spans(text):
        if snippet not in bits:
            bits.append(snippet)
    return "; ".join(bits)


def _protocol_near(sentence: str, at: int, fallback: str) -> str:
    spans = _protocol_spans(sentence)
    if not spans:
        return _protocol_in(fallback)
    spans.sort(key=lambda item: abs(item[0] - at))
    chosen = spans[0][1]
    # Keep a second nearby protocol only when it names the same evaluation.
    extras = [snippet for start, snippet in spans[1:] if abs(start - at) <= 28 and snippet != chosen]
    bits = [chosen, *extras]
    return "; ".join(bits)


def _canonical_metric(phrase: str) -> str:
    text = phrase or ""
    for label, pattern in _METRIC_SYNONYMS:
        if re.search(pattern, text, re.I):
            return label
    return re.sub(r"\s+", " ", text).strip()


def _looks_like_metric_phrase(phrase: str, *, unit_follows: bool) -> bool:
    token = re.sub(r"\s+", " ", (phrase or "").strip(" ."))
    if len(token) < 2 or len(token) > 48:
        return False
    low = token.lower()
    words = low.split()
    if words and words[0] in {"it", "this", "that", "they", "which"}:
        return False
    if any(word in {"changes", "change", "changed", "substituting", "less", "than"} for word in words):
        return False
    if not words or words[-1] in _UNIT_STOP or words[0] in _LEFT_VERBS:
        return False
    if low in _UNIT_STOP:
        return False
    if low in _NON_METHOD and low not in _METRIC_ACRONYMS and low not in {"accuracy", "error", "errors"}:
        return False
    if any(re.search(pattern, token, re.I) for _, pattern in _METRIC_SYNONYMS):
        return True
    if words[-1] in _METRIC_HEADS or any(head in words for head in ("error", "errors", "deviation", "effect")):
        return True
    if "+" in token or re.fullmatch(r"[A-Z]{2,}[A-Z0-9+./-]{0,12}", token):
        return True
    # Unseen metric names stay extractable when the source attaches a unit.
    if any(word in {"data", "collected", "participants", "participant", "subjects", "neonates"} for word in words):
        return False
    return unit_follows and len(words) <= 3 and not any(word in _LEFT_VERBS for word in words)


def _phrase_before(sentence: str, connector_at: int) -> tuple[int, int, str] | None:
    prefix = sentence[:connector_at].rstrip()
    words = list(re.finditer(r"[A-Za-z][A-Za-z0-9+./%-]*", prefix))
    chosen: list[re.Match[str]] = []
    for match in reversed(words):
        word = match.group(0)
        low = word.lower()
        if low in _LEFT_VERBS:
            break
        if low in _LEFT_STOP:
            if chosen:
                break
            continue
        chosen.append(match)
        if len(chosen) >= 4:
            break
    if not chosen:
        return None
    chosen.reverse()
    phrase = " ".join(item.group(0) for item in chosen)
    return chosen[0].start(), chosen[-1].end(), phrase


def _metric_spans(sentence: str) -> list[tuple[int, int, str]]:
    hits: list[tuple[int, int, str]] = []
    occupied: list[tuple[int, int]] = []

    def remember(start: int, end: int, label: str) -> None:
        if any(not (end <= a or start >= b) for a, b in occupied):
            return
        # A phrase inside a defining parenthesis is not the measured metric.
        # Acronym glosses and parenthetical result lists stay extractable.
        if _inside_definition(sentence, start):
            return
        # A bare head that only completes an earlier name, including after a gloss,
        # is not a second metric. "F1 (macro) score" stays F1.
        if label.lower() in {"error", "errors", "accuracy", "correlation", "score", "index", "loss", "bias"}:
            prior = [item for item in hits if item[1] <= start]
            if prior:
                last_end = max(item[1] for item in prior)
                if _after_leading_glosses(sentence[last_end:start]).strip() == "":
                    return
        hits.append((start, end, label))
        occupied.append((start, end))

    for label, pattern in _METRIC_SYNONYMS:
        for match in re.finditer(pattern, sentence, re.I):
            remember(match.start(), match.end(), label)

    for match in re.finditer(r"(?<![\w-])(?:of|was|were|is|are|=|:|from)(?![\w-])", sentence, re.I):
        tail = sentence[match.end() : match.end() + 40]
        if not re.match(rf"\s*(?:about|approximately|around|less than)?\s*{_NUMBER}", tail):
            continue
        located = _phrase_before(sentence, match.start())
        if not located:
            continue
        start, end, phrase = located
        unit_follows = bool(
            re.search(
                rf"{_NUMBER}\s*(?:{_KNOWN_UNIT}|[A-Za-zµμ%][A-Za-z0-9µμ%/.-]{{0,16}})",
                tail,
                re.I,
            )
        )
        if _looks_like_metric_phrase(phrase, unit_follows=unit_follows):
            remember(start, end, _canonical_metric(phrase))

    # Metric heads such as "estimation error" stay extractable when the number
    # is not immediately after a connector, as in "error is found to be 2.09".
    for match in re.finditer(
        r"\b((?:[A-Za-z][A-Za-z0-9+./%-]*\s+){0,4}"
        r"(?:errors?|deviation|effect|accuracy|correlation|score|index|loss|bias))\b",
        sentence,
        re.I,
    ):
        phrase = match.group(1)
        if _value_near(sentence, match.start(1), match.end(1)) and _looks_like_metric_phrase(
            phrase, unit_follows=True
        ):
            remember(match.start(1), match.end(1), _canonical_metric(phrase))

    hits.sort()
    return hits


def _canon_unit(unit: str | None) -> str | None:
    if not unit:
        return unit
    cleaned = re.sub(r"\s+", " ", unit).strip()
    if cleaned.lower() == "beats per minute":
        return "bpm"
    return cleaned


def _open_unit(after_number: str) -> str | None:
    match = re.match(r"\s*([A-Za-zµμ%][A-Za-z0-9µμ%/.-]{0,20})", after_number or "")
    if not match:
        return None
    token = match.group(1)
    if token.lower() in _UNIT_STOP or token.lower() in _METRIC_ACRONYMS:
        return None
    if token.lower() in {"human", "humans", "neonates", "neonate", "subjects", "subject"}:
        return None
    return _canon_unit(token)


def _uncertain_number_unit(window: str, *, at_end: bool = False) -> tuple[str, str | None, str] | None:
    """Keep a value and its uncertainty together even when both have units."""
    body = (
        rf"(?<![\d.])(?P<value>{_NUMBER})\s*(?P<unit>{_KNOWN_UNIT})?"
        rf"\s*(?:±|\+/-)\s*(?P<error>{_NUMBER})\s*(?P<error_unit>{_KNOWN_UNIT})?"
    )
    pattern = body + r"\s*$" if at_end else r"^[\s:=,]*(?:of|was|were|is|at|to|from|by)?\s*" + body
    match = re.search(pattern, window, re.I)
    if not match:
        return None
    unit = _canon_unit(match.group("unit") or match.group("error_unit"))
    if match.group("unit") and match.group("error_unit") and _canon_unit(match.group("unit")) != _canon_unit(match.group("error_unit")):
        return None
    return match.group("value"), unit, f"± {match.group('error')}"


def _immediate_number_unit(window: str) -> tuple[str, str | None, str] | None:
    """A value this metric states at the start of its own window, before any later number."""
    uncertain = _uncertain_number_unit(window)
    if uncertain:
        return uncertain
    immediate = re.search(
        rf"^[\s:=,]*(?:of|was|were|is|at|to|from|by)?\s*"
        rf"({_NUMBER})(?:\s*[±]\s*({_NUMBER}))?(?:\s*({_KNOWN_UNIT}))?"
        rf"(?:\s*(?:to|[-–])\s*({_NUMBER})\s*({_KNOWN_UNIT})?)?",
        window,
        re.I,
    )
    if not immediate:
        return None
    unit = immediate.group(5) or immediate.group(3)
    if not unit:
        unit = _open_unit(window[immediate.end(1) :])
    uncertainty = f"± {immediate.group(2)}" if immediate.group(2) else ""
    if immediate.group(4):
        return f"{immediate.group(1)} to {immediate.group(4)}", _canon_unit(unit), uncertainty
    return immediate.group(1), _canon_unit(unit), uncertainty


def _parse_number_unit(window: str) -> tuple[str, str | None, str] | None:
    uncertain = _uncertain_number_unit(window)
    if uncertain:
        return uncertain
    immediate = re.search(
        rf"^[\s:=,]*(?:of|was|were|is|at|to|from|by)?\s*"
        rf"({_NUMBER})(?:\s*[±]\s*({_NUMBER}))?(?:\s*({_KNOWN_UNIT}))?"
        rf"(?:\s*(?:to|[-–])\s*({_NUMBER})\s*({_KNOWN_UNIT})?)?",
        window,
        re.I,
    )
    if immediate:
        unit = immediate.group(5) or immediate.group(3)
        end = immediate.end()
        if not unit:
            unit = _open_unit(window[immediate.end(1) :])
        uncertainty = f"± {immediate.group(2)}" if immediate.group(2) else ""
        if immediate.group(4):
            return f"{immediate.group(1)} to {immediate.group(4)}", _canon_unit(unit), uncertainty
        return immediate.group(1), _canon_unit(unit), uncertainty
    from_to = re.search(
        rf"from\s+({_NUMBER})\s*(?:{_KNOWN_UNIT}|[A-Za-zµμ%][A-Za-z0-9µμ%/.-]{{0,16}})?\s+to\s+"
        rf"({_NUMBER})\s*({_KNOWN_UNIT}|[A-Za-zµμ%][A-Za-z0-9µμ%/.-]{{0,16}})?",
        window,
        re.I,
    )
    if from_to:
        unit = from_to.group(3)
        if unit and unit.lower() in _UNIT_STOP:
            unit = None
        return f"{from_to.group(1)} to {from_to.group(2)}", _canon_unit(unit), ""
    hyphen = re.search(
        rf"({_NUMBER})\s*[-–]\s*({_NUMBER})\s*({_KNOWN_UNIT})?",
        window,
        re.I,
    )
    if hyphen and hyphen.group(1) != hyphen.group(2):
        return (
            f"{hyphen.group(1)} to {hyphen.group(2)}",
            _canon_unit(hyphen.group(3)),
            "",
        )
    match = re.search(
        rf"({_NUMBER})(?:\s*[±]\s*({_NUMBER}))?\s*({_KNOWN_UNIT})?",
        window,
        re.I,
    )
    if not match:
        return None
    unit = match.group(3) or _open_unit(window[match.end(1) :])
    uncertainty = f"± {match.group(2)}" if match.group(2) else ""
    return match.group(1), _canon_unit(unit), uncertainty


def _inside_definition(sentence: str, position: int) -> bool:
    depth = 0
    open_at = -1
    for index, char in enumerate(sentence[:position]):
        if char == "(":
            if depth == 0:
                open_at = index
            depth += 1
        elif char == ")" and depth:
            depth -= 1
    if depth <= 0 or open_at < 0:
        return False
    close = sentence.find(")", position)
    inner = sentence[open_at + 1 : close if close >= 0 else position]
    if "=" in inner or re.fullmatch(r"\s*[A-Za-z0-9+./-]{1,16}\s*", inner):
        return False
    return True


def _skip_glosses(text: str) -> str:
    cleaned = (text or "").lstrip(" ,")
    while cleaned.startswith("("):
        depth = 0
        closed = False
        for index, char in enumerate(cleaned):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    cleaned = cleaned[index + 1 :].lstrip(" ,")
                    closed = True
                    break
        if not closed:
            break
    return cleaned


def _after_leading_glosses(text: str) -> str:
    """Drop a leading parenthetical gloss, but keep a list separator after it."""
    cleaned = (text or "").lstrip()
    while cleaned.startswith("("):
        depth = 0
        closed = False
        for index, char in enumerate(cleaned):
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    cleaned = cleaned[index + 1 :].lstrip()
                    closed = True
                    break
        if not closed:
            break
    return cleaned


def _continues_metric_name(raw_after: str) -> bool:
    """A head continues the current name only when no list separator comes first."""
    rest = _after_leading_glosses(raw_after)
    return bool(re.match(r"(?:errors?|accuracy|correlation|score|index|loss|bias)\b", rest, re.I))


def _next_metric_at(text: str, *, continuation: bool = False) -> int | None:
    """Index of the next metric name, so a later metric cannot donate its number."""
    search = text or ""
    offset = 0
    # A head that immediately continues the current metric, as in "F1 score",
    # is part of that name rather than the start of a later metric.
    # A comma or similar separator means the head belongs to the next metric.
    if continuation:
        head = re.match(
            r"^\s*(?:errors?|accuracy|correlation|score|index|loss|bias)\b",
            search,
            re.I,
        )
        if head:
            offset = head.end()
            search = search[offset:]
    earliest: int | None = None
    for _, pattern in _METRIC_SYNONYMS:
        match = re.search(pattern, search, re.I)
        if match and (earliest is None or match.start() < earliest):
            earliest = match.start()
    head = re.search(
        r"\b(?:errors?|accuracy|correlation|score|index|loss|bias)\b",
        search,
        re.I,
    )
    if head and (earliest is None or head.start() < earliest):
        earliest = head.start()
    if earliest is None:
        return None
    return earliest + offset


def _adjacent_before(sentence: str, start: int) -> tuple[str, str | None, str] | None:
    before = sentence[max(0, start - 56) : start]
    uncertain = _uncertain_number_unit(before, at_end=True)
    if uncertain:
        return uncertain
    parsed_before = _parse_number_unit(before)
    adjacent = before.rstrip(" ,;")
    if parsed_before and re.search(
        rf"{re.escape(parsed_before[0])}(?:\s*[±]\s*{_NUMBER})?\s*(?:{_KNOWN_UNIT})?\s*$",
        adjacent,
        re.I,
    ):
        return parsed_before
    return None


def _value_near(sentence: str, start: int, end: int) -> tuple[str, str | None, str] | None:
    raw_after = re.split(r",\s+and\s+|;\s+", sentence[end : end + 220], maxsplit=1)[0]
    # Decide continuation before gloss skipping removes the comma in "F1, accuracy".
    continuation = _continues_metric_name(raw_after)
    after = _skip_glosses(raw_after)
    after = re.sub(r"^[\s)]*", "", after)
    # A number immediately before the metric belongs to that metric when the
    # following text names another metric before any number of its own.
    adjacent = _adjacent_before(sentence, start)
    cut = _next_metric_at(after, continuation=continuation)
    window = after if cut is None else after[:cut]
    # Keep a value written immediately after or immediately before this metric.
    # A later number in the same clause belongs to another comparison or metric.
    immediate = _immediate_number_unit(window)
    if immediate:
        return immediate
    if adjacent:
        return adjacent
    return _parse_number_unit(window)


def _uncertainty_near(sentence: str, value: str, parsed: str) -> str:
    if parsed:
        window_start = sentence.find(value.split()[0])
        window = sentence[window_start : window_start + 48] if window_start >= 0 else sentence
        unit_match = re.search(rf"{re.escape(parsed)}\s*([A-Za-zµμ%]+)", window)
        if unit_match and unit_match.group(1).lower() not in _UNIT_STOP:
            return f"{parsed} {unit_match.group(1)}"
        return parsed
    anchor = value.split()[0]
    start = sentence.find(anchor)
    window = sentence[start : start + 88] if start >= 0 else sentence
    ci = re.search(
        r"(\d+%\s*CI\s*[+-]?\d+(?:\.\d+)?\s+to\s+[+-]?\d+(?:\.\d+)?)",
        window,
        re.I,
    )
    if ci:
        return ci.group(1)
    paren = re.search(r"\(\s*([+-]\s*\d+(?:\.\d+)?\s*[A-Za-z%]*)\s*\)", window)
    if paren:
        return re.sub(r"\s+", " ", paren.group(1)).strip()
    return ""


def _metric_label(label: str, unit: str | None, sentence: str) -> str:
    unit_low = (unit or "").lower()
    if label == "MAE" and ("mmhg" in unit_low or re.search(r"blood pressure", sentence, re.I)):
        if re.search(r"systolic", sentence, re.I):
            return "systolic blood pressure error"
        return "blood pressure error"
    return label


def _relative_change(sentence: str, value: str) -> bool:
    """True only when this number is the amount of a relative change."""
    number = (value or "").split()[0]
    if not number:
        return False
    # A trailing word boundary also matches inside a longer decimal, so
    # "by 2" must not treat "by 2.43" as the same number.
    return bool(re.search(rf"\bby\s+{re.escape(number)}(?!\.?\d)", sentence, re.I))


_COUNT_UNITS = frozenset(
    "ppg recording recordings subject subjects participant participants sample samples interview interviews window windows".split()
)
_RELATIVE_CUES = re.compile(
    r"\b(?:improv(?:e|ed|es|ement|ements)|reduction|reduced|ranging|relative to|compared with)\b",
    re.I,
)


def _condition_for(sentence: str) -> str:
    """Keep a stated subset, threshold, split, or setting that changes the result."""
    text = sentence or ""
    patterns = (
        r"\breporting only the ([^.]{3,60}?)(?=\s+reduces\b)",
        r"\bon\s+the\s+([^.]{3,60}?)\s+only\b",
        r"(?<![\w-])only the ([^.]{3,60})",
        r"\bfor\s+(high|low)\s+([A-Za-z][A-Za-z\-]+)",
        r"\bon\s+(motion windows|the overall [A-Za-z\- ]{3,40}|the untouched test partition|the held-out [A-Za-z\- ]{2,40})",
        r"\b(?:under|during)\s+((?:walking|jogging|running|night[- ]shift|exercise|sleep)[^.]{0,40})",
    )
    for pattern in patterns:
        match = re.search(pattern, text, re.I)
        if match:
            captured = " ".join(part for part in match.groups() if part).strip(" ,;")
            if captured:
                return captured[:120]
    return ""


def _result_supported(sentence: str, metric: str, value: str, unit: str | None) -> bool:
    """Reject a number whose source sentence does not support that metric reading."""
    metric_low = (metric or "").lower().strip()
    unit_low = (unit or "").lower().strip()
    if not metric_low or metric_low.startswith(("and ", "or ")):
        return False
    if any(word in metric_low for word in ("database", "dataset", "corpus", "recordings", "ranging")):
        return False
    if unit_low in _COUNT_UNITS:
        return False
    number = (value or "").split()[0]
    if number and re.search(
        rf"\b{re.escape(number)}\s+(?:PPG\s+)?(?:recordings|subjects|participants|samples|interviews|windows)\b",
        sentence,
        re.I,
    ):
        return False
    if number and re.search(rf"\b{re.escape(number)}\s+times\s+(?:lower|higher)\b", sentence, re.I):
        return False
    if unit_low == "%" and _RELATIVE_CUES.search(sentence) and re.search(
        rf"{re.escape(number)}\s*%",
        sentence,
    ):
        # A percentage attached to an improvement is not the absolute metric.
        window_at = sentence.lower().find(number)
        window = sentence[max(0, window_at - 48) : window_at + 24]
        if _RELATIVE_CUES.search(window) or re.search(r"\bin\s+(?:MAE|RMSE|error)\b", sentence, re.I):
            return False
    if metric_low in {"mae", "rmse", "mse", "mape", "maep"} and unit_low == "%" and "percent" not in metric_low:
        if re.search(r"\b(?:improvement|ranging|relative)\b", sentence, re.I):
            return False
    if metric_low == "maep" and unit_low and unit_low != "%":
        return False
    if metric_low in {"mae", "rmse", "mse"} and unit_low == "bpm" and re.search(
        rf"within\s+[±+\-]?\s*{re.escape(number)}\s*bpm",
        sentence,
        re.I,
    ):
        return False
    return True


def _method_hits(span: str, methods: list[str], aliases: dict[str, str] | None = None) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    low = span.lower()
    names = list(methods)
    for acronym, full in (aliases or {}).items():
        if acronym not in {item.lower() for item in names}:
            names.append(acronym)
        if full not in names:
            names.append(full)
    occupied: list[tuple[int, int]] = []
    for method in sorted(names, key=len, reverse=True):
        needle = method.lower()
        start = 0
        while True:
            idx = low.find(needle, start)
            if idx < 0:
                break
            before = low[idx - 1] if idx else " "
            after = low[idx + len(needle)] if idx + len(needle) < len(low) else " "
            end = idx + len(needle)
            if (
                not before.isalnum()
                and not after.isalnum()
                and not any(not (end <= a or idx >= b) for a, b in occupied)
            ):
                alias = (aliases or {}).get(needle)
                if alias and alias.lower() in {"random forest", "decision tree"}:
                    label = alias
                else:
                    label = method
                hits.append((idx, label))
                occupied.append((idx, end))
                break
            start = idx + 1
    hits.sort()
    return hits


def _proposed_methods(text: str, methods: list[str]) -> list[str]:
    proposed: list[str] = []
    for method in methods:
        if re.search(
            rf"\b(?:propose[sd]?|present[sd]?|novel|architecture,)\b.{{0,70}}{re.escape(method)}",
            text,
            re.I,
        ) or re.search(
            rf"\b{re.escape(method)}\b.{{0,48}}\b(?:algorithm|framework|estimator|approach)\b",
            text,
            re.I,
        ):
            proposed.append(method)
    return proposed


def associate_method(
    sentence: str,
    metric_start: int,
    methods: list[str],
    *,
    proposed: list[str],
    prior_sentence: str = "",
    aliases: dict[str, str] | None = None,
    value_at: int | None = None,
) -> tuple[str, str, str]:
    """Associate a result with a method only when the source supports the link."""
    anchor = value_at if value_at is not None else metric_start
    clause_start = 0
    for boundary in re.finditer(r",\s+and\s+|;\s+", sentence[:anchor]):
        clause_start = boundary.end()
    clause = sentence[clause_start:]
    clause_anchor = max(anchor - clause_start, 0)
    before = _method_hits(clause[:clause_anchor], methods, aliases)
    comparison = re.search(r"\b(?:versus|compared with|against)\b", sentence, re.I)
    # A comparison names the later baseline. It must not relabel a value that
    # appears before that clause.
    if comparison and anchor > comparison.start():
        hits = _method_hits(sentence[comparison.start() :], methods, aliases)
        if hits:
            return hits[-1][1], "baseline", "high"
    baseline_near = re.search(
        r"((?:[A-Za-z][A-Za-z0-9+./-]*\s+){0,4}baseline)(?:'s)?(?:\s+[A-Za-z]+)?\s*(?:of\s*)?$",
        clause[:clause_anchor],
        re.I,
    )
    if baseline_near:
        label = re.sub(r"^(?:against|versus|compared with)\s+(?:a|an|the)\s+", "", baseline_near.group(1), flags=re.I)
        return re.sub(r"\s+", " ", label).strip(), "baseline", "high"
    if before:
        method = before[-1][1]
        if re.search(rf"{re.escape(method)}\s+baseline", sentence, re.I):
            role = "baseline"
        elif method in proposed:
            role = "proposed"
        else:
            role = "unknown"
        return method, role, "high"
    if re.search(
        r"\b(?:the student model|the proposed (?:method|model|system|approach|algorithm)|"
        r"this (?:method|framework|approach|paper)|the performance of|the model|the same configuration)\b",
        sentence,
        re.I,
    ) and proposed:
        return proposed[0], "proposed", "medium"
    if prior_sentence and re.search(r"\bproposed (?:approach|method|model|system)\b", sentence, re.I):
        prior_hits = _method_hits(prior_sentence, methods, aliases)
        named = [
            name
            for _, name in prior_hits
            if name in proposed or re.fullmatch(r"[A-Z][A-Z0-9+./-]{1,15}", name)
        ]
        if named:
            return named[-1], "proposed", "medium"
        if prior_hits:
            return prior_hits[-1][1], "proposed", "medium"
    if prior_sentence and proposed:
        prior_hits = _method_hits(prior_sentence, proposed, aliases)
        if prior_hits and re.search(r"\b(?:error|performance|tested|found to be)\b", sentence, re.I):
            return prior_hits[-1][1], "proposed", "medium"
    if prior_sentence:
        prior_hits = _method_hits(prior_sentence, methods, aliases)
        if prior_hits and re.search(
            r"\b(?:the model|the same configuration|this method)\b",
            sentence,
            re.I,
        ):
            chosen = prior_hits[-1][1]
            role = "proposed" if chosen in proposed else "unknown"
            return chosen, role, "medium"
    subject = re.match(
        r"^(?:and\s+)?(.{3,72}?)\s+(?:reduce|reduces|reach|reaches|achieve|achieves|yield|yields)\b",
        clause.strip(),
        re.I,
    )
    if subject:
        phrase = re.sub(r"^(?:a|an|the)\s+", "", subject.group(1).strip(), flags=re.I)
        if (
            phrase
            and _valid_method(phrase)
            and phrase.lower() not in _NON_METHOD
            and not re.search(r"\b(?:reporting|windows|dataset|cohort|results|show)\b", phrase, re.I)
        ):
            role = "baseline" if re.search(r"\bbaseline\b", phrase, re.I) else "unknown"
            return phrase, role, "medium"
    return "unknown", "unknown", "low"


def _dataset_for(sentence: str, paper_datasets: list[str]) -> str:
    """Attach a dataset only when this sentence names it."""
    del paper_datasets
    sentence_datasets = _dataset_mentions(sentence)
    if sentence_datasets:
        return sentence_datasets[0]
    return ""


def _context_dataset(sentence: str, prior: str, abstract: str, title: str) -> str:
    """Use a neighbouring evaluation sentence, not an unrelated paper-level mention."""
    local = _dataset_for(sentence, [])
    if local:
        return local
    if re.search(r"\bno dataset\b", sentence, re.I):
        return ""
    if prior and not re.search(r"\b(?:mae|rmse|accuracy|error)\b.{0,24}\d", prior, re.I):
        prior_datasets = _dataset_mentions(prior)
        if prior_datasets and re.search(r"\b(?:evaluation|evaluated|dataset|partition|held-out)\b", prior, re.I):
            return prior_datasets[0]
    refers = re.search(
        r"\b(?:test partition|held-out|same (?:dataset|configuration)|that dataset|this dataset)\b",
        sentence,
        re.I,
    )
    if not refers:
        return ""
    mentioned = _dataset_mentions(abstract)
    title_low = (title or "").lower()
    titled = [name for name in mentioned if name.lower().split()[0] in title_low]
    if len(mentioned) == 1:
        return mentioned[0]
    if len(titled) == 1:
        return titled[0]
    return ""


def _context_protocol(sentence: str, prior: str, at: int) -> str:
    current = _protocol_near(sentence, at, sentence)
    if current:
        return current
    if prior and not re.search(r"\b(?:mae|rmse|accuracy)\b", prior, re.I):
        return _protocol_in(prior)
    return ""


def _quote_for(sentence: str, value: str, unit: str | None) -> str:
    """Keep the source sentence. If normalization dropped units from a range, keep that value too."""
    if not value or value in sentence:
        return sentence
    normalized = value if not unit else f"{value} {unit}"
    return f"{sentence} [{normalized}]"


def extract_results(abstract: str, *, source_id: str = "", title: str = "") -> list[ExtractedResult]:
    text = _normalize_text(abstract)
    if not text:
        return []
    datasets = _dataset_mentions(text)
    dataset_low = {name.lower().replace(" dataset", "") for name in datasets}
    methods = [
        name
        for name in extract_methods(text)
        if name.lower() not in dataset_low and name.lower() not in {item.lower() for item in datasets}
    ]
    aliases = _alias_map(text)
    proposed = _proposed_methods(text, methods)
    found: list[ExtractedResult] = []
    seen: set[tuple[str, str]] = set()
    sentences = _sentences(text)
    for index, sentence in enumerate(sentences):
        spans = _metric_spans(sentence)
        for match in re.finditer(rf"({_NUMBER})\s*%\s+(?:test\s+)?accuracy\b", sentence, re.I):
            if re.search(r"(?:±|\+/-)\s*$", sentence[:match.start()]):
                continue
            spans.append((match.start(), match.end(), "accuracy"))
        spans.sort()
        occupied: list[tuple[int, int]] = []
        for start, end, raw_metric in spans:
            if any(not (end <= a or start >= b) for a, b in occupied):
                continue
            number_first = bool(re.match(rf"{_NUMBER}\s*%", sentence[start:end]))
            parsed = (
                _parse_number_unit(sentence[start:end])
                if number_first
                else _value_near(sentence, start, end)
            )
            if not parsed:
                continue
            value, unit, uncertainty = parsed
            metric = _metric_label(re.sub(r"^(?:and|or)\s+", "", raw_metric, flags=re.I), unit, sentence)
            if re.fullmatch(r"(?:19|20)\d{2}", value) and not unit:
                continue
            if _relative_change(sentence, value):
                continue
            if re.search(rf"\b(?:less|more)\s+than\s+{re.escape(value)}\b", sentence, re.I):
                continue
            if not _result_supported(sentence, metric, value, unit):
                continue
            value_at = sentence.find(value.split()[0], start)
            method, role, confidence = associate_method(
                sentence,
                start,
                methods,
                proposed=proposed,
                prior_sentence=" ".join(sentences[max(0, index - 3) : index]),
                aliases=aliases,
                value_at=value_at if value_at >= 0 else start,
            )
            key = (method.lower(), metric.lower(), value)
            if key in seen:
                continue
            seen.add(key)
            occupied.append((start, end))
            compared = re.search(
                rf"compared with\s+({_NUMBER})\s*(%|[A-Za-z]+)?\s+for the\s+([A-Za-z0-9+./ -]+?)(?:\s+baseline)?(?:[.,]|$)",
                sentence,
                re.I,
            )
            prior = sentences[index - 1] if index else ""
            local_dataset = _context_dataset(sentence, prior, text, title)
            condition = _condition_for(sentence)
            if compared and compared.group(1) not in {item.value for item in found}:
                baseline_unit = compared.group(2) or unit
                if baseline_unit == "%":
                    baseline_unit = "%"
                found.append(
                    ExtractedResult(
                        method=compared.group(3).strip(),
                        metric=metric,
                        value=compared.group(1),
                        unit=baseline_unit if baseline_unit != metric else unit,
                        source_id=source_id,
                        quote=_quote_for(sentence, compared.group(1), baseline_unit),
                        dataset=local_dataset,
                        protocol=_context_protocol(sentence, prior, value_at if value_at >= 0 else start),
                        condition=condition,
                        role="baseline",
                        confidence="high",
                    )
                )
            sample = ""
            sample_match = re.search(r"\bn\s*=\s*\d+\b", sentence, re.I)
            if sample_match:
                sample = sample_match.group(0)
            found.append(
                ExtractedResult(
                    method=method,
                    metric=metric,
                    value=value,
                    unit=unit,
                    source_id=source_id,
                    quote=_quote_for(sentence, value, unit),
                    verified=False,
                    dataset=local_dataset,
                    protocol=_context_protocol(sentence, prior, value_at if value_at >= 0 else start),
                    condition=condition,
                    uncertainty=_uncertainty_near(sentence, value, uncertainty),
                    sample=sample,
                    role=role,
                    confidence=confidence,
                )
            )
            if len(found) >= 12:
                return found
        metric_in_sentence = next(
            (item.metric for item in found if item.quote == sentence or sentence in item.quote),
            "",
        )
        if metric_in_sentence:
            for clause in re.split(r",\s+and\s+|;\s+", sentence)[1:]:
                carried_clause = re.search(
                    rf"({_NUMBER})(?:\s*[±]\s*{_NUMBER})?\s*({_KNOWN_UNIT})",
                    clause,
                    re.I,
                )
                if not carried_clause:
                    continue
                value = carried_clause.group(1)
                if any(item.value == value for item in found):
                    continue
                if re.search(rf"\b(?:less|more)\s+than\s+{re.escape(value)}\b", clause, re.I):
                    continue
                if not _result_supported(sentence, metric_in_sentence, value, carried_clause.group(2)):
                    continue
                method, role, confidence = associate_method(
                    clause,
                    carried_clause.start(),
                    methods,
                    proposed=proposed,
                    prior_sentence=sentence,
                    aliases=aliases,
                    value_at=carried_clause.start(),
                )
                unit = _canon_unit(carried_clause.group(2))
                found.append(
                    ExtractedResult(
                        method=method,
                        metric=metric_in_sentence,
                        value=value,
                        unit=unit,
                        source_id=source_id,
                        quote=sentence,
                        dataset=_context_dataset(sentence, sentences[index - 1] if index else "", text, title),
                        protocol=_context_protocol(sentence, sentences[index - 1] if index else "", carried_clause.start()),
                        condition=_condition_for(sentence),
                        role=role,
                        confidence=confidence,
                    )
                )
        if any(item.quote == sentence or sentence in item.quote for item in found):
            continue
        carried = re.search(
            rf"(?:yields|reaches|reports)\s+({_NUMBER})\s*({_KNOWN_UNIT})",
            sentence,
            re.I,
        )
        if not carried or not re.search(r"\b(?:same configuration|transferr(?:ed|ing)|without re-tuning)\b", sentence, re.I):
            continue
        prior = sentences[index - 1] if index else ""
        usable = [name for name in methods if name.lower() not in {item.lower() for item in datasets}]
        prior_hits = _method_hits(prior + " " + sentence, usable, aliases)
        named_proposed = [
            name
            for name in proposed
            if name.lower() in (prior + " " + sentence).lower()
        ]
        if named_proposed:
            method = max(named_proposed, key=len)
        elif proposed:
            method = max(proposed, key=len)
        else:
            method = prior_hits[-1][1] if prior_hits else "unknown"
        unit = _canon_unit(carried.group(2))
        metric = "MAE" if (unit or "").lower() == "bpm" and any(item.metric == "MAE" for item in found) else (unit or "result")
        found.append(
            ExtractedResult(
                method=method,
                metric=metric,
                value=carried.group(1),
                unit=unit,
                source_id=source_id,
                quote=sentence,
                dataset=_context_dataset(sentence, prior, text, title),
                protocol=_context_protocol(sentence, prior, carried.start()),
                condition=_condition_for(sentence),
                role="proposed" if method in proposed else "unknown",
                confidence="medium",
            )
        )
        if len(found) >= 12:
            return found
    return found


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
    methods = extract_methods(abstract)
    datasets = _dataset_mentions(abstract)
    dataset_low = {name.lower().replace(" dataset", "") for name in datasets}
    methods = [
        name
        for name in methods
        if name.lower() not in dataset_low and name.lower() not in {item.lower() for item in datasets}
    ]
    return PaperEvidence(
        source_id=source,
        title=str(paper.get("title") or ""),
        methods=methods,
        datasets=datasets,
        results=extract_results(abstract, source_id=source, title=str(paper.get("title") or "")),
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
