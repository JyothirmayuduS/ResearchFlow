"""Topic and DOI gates for retrieved papers. Never pad with off-topic hits."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Literal

from .research_intent import ResearchIntent

RelevanceClass = Literal["direct", "methodological", "background", "irrelevant"]


_CONTENT_STOP = frozenset(
    """
    the and for with from that this during using into than then were was are
    can whether which while will would your you about after again also been
    being both could does doing each have having here just more most only
    other over same some such their them there these they those through
    under until very what when where who why how not but any all its our
    out per via between within without across based using used use study
    paper studies result results method methods approach system data
    analysis research work proposed show shown using
    """.split()
)

_WEAK_TARGETS = frozenset(
    {"water", "soil", "air", "sample", "samples", "signal", "signals", "image", "images"}
)

# Trailing measurement nouns are not the analyte. "anthocyanin concentrations"
# is still an anthocyanin paper.
_MEASUREMENT_HEADS = frozenset(
    {
        "concentration",
        "concentrations",
        "content",
        "contents",
        "level",
        "levels",
        "amount",
        "amounts",
        "value",
        "values",
        "index",
        "indices",
    }
)

# A bare head noun is too broad when the student named a longer analyte.
_WEAK_HEADS = frozenset(
    {"carbon", "nitrogen", "phosphorus", "oxygen", "matter", "gas", "gases", "substance", "substances"}
)

# Instruments, analysis methods, and framing words are not measurement targets.
# A paper that only shares these words is not a direct match for the asked analyte.
_NON_TARGET_WORDS = frozenset(
    """
    smartphone smartphones smartphone-based camera cameras computer computers
    vision imaging photograph photographs photography image images
    machine learning model models regression classification classifier
    based deep performance learning-based
    there whether what which this that these those here
    colorimetric colorimetry chemical chemicals concentration concentrations
    measurement measurements estimation prediction detection monitoring analysis
    optical hyperspectral spectroscopic
    literature environmental agricultural monitoring available relevant
    underlying project research student undergraduate affordable low-cost
    cheap practical system systems method methods data study paper papers
    sensor sensors probe probes device devices wearable
    artefact artefacts artifact artifacts noise
    voltammetry voltammetric fluorescence fluorescent fluorimetry
    spectroscopy spectrometry chromatography potentiometry colorimetry
    stripping anodic
    """.split()
)

_TARGET_ALIASES = {
    "heart_rate": ("heart rate", "heart-rate"),
    "blood_pressure": ("blood pressure", "blood-pressure"),
    "respiration": ("respiration", "respiratory", "respiratory rate", "respiratory-rate", "breathing"),
    "spo2": ("spo2", "oxygen saturation"),
    "soil_moisture": ("soil moisture", "soil water"),
}


def _tokens(text: str) -> set[str]:
    terms = {
        word for word in re.findall(r"[a-z0-9]{2,}", (text or "").lower())
        if word not in _CONTENT_STOP and
        (len(word) >= 3 or word in {"ai", "ml", "vr", "ar", "uv", "rf", "ph", "ec"})
    }
    if re.search(r"\b(?:artificial intelligence|machine learning|deep learning|neural networks?)\b", text, re.I):
        terms.add("ai")
    if re.search(r"\bagricultur(?:e|al)\b", text, re.I):
        terms.add("agriculture")
    return terms


def normalize_doi(doi: str | None) -> str:
    """Strip URL prefixes so the same work dedupes across providers."""
    raw = str(doi or "").strip()
    if not raw:
        return ""
    raw = re.sub(r"^https?://(dx\.)?doi\.org/", "", raw, flags=re.I)
    return raw.strip().rstrip("/").lower()


def _target_words(phrase: str) -> list[str]:
    return [
        word
        for word in re.findall(r"[a-z0-9]+", (phrase or "").lower().replace("-", " "))
        if len(word) >= 3
    ]


def is_measurement_target(phrase: str) -> bool:
    """True when a phrase names a measurand rather than a sensor or method."""
    key = (phrase or "").strip().lower()
    if not key or key in _WEAK_TARGETS:
        return False
    if key in {name for name, _pattern in _TARGET_PATTERNS}:
        return True
    words = _target_words(key)
    if not words:
        return False
    # A disturbance named after the activity is not the measurand.
    if words[-1] in {"artefact", "artefacts", "artifact", "artifacts"}:
        return False
    return any(word not in _NON_TARGET_WORDS and word not in _WEAK_TARGETS for word in words)


def _stem_token(word: str) -> str:
    key = (word or "").lower()
    if len(key) > 4 and key.endswith("ies"):
        return key[:-3] + "y"
    if len(key) > 4 and key.endswith(("ses", "xes", "zes")):
        return key[:-2]
    if len(key) > 3 and key.endswith("s") and not key.endswith("ss"):
        return key[:-1]
    return key


def _normalize_target(phrase: str) -> str:
    words = [
        _stem_token(word)
        for word in _target_words(phrase)
        if word not in _MEASUREMENT_HEADS and _stem_token(word) not in _MEASUREMENT_HEADS
    ]
    return " ".join(words)


def _prefer_specific_targets(found: set[str]) -> set[str]:
    """Keep the asked analyte. Drop measurement heads and bare weak nouns."""
    cleaned: set[str] = set()
    for item in found:
        normalized = _normalize_target(item)
        if normalized and is_measurement_target(normalized):
            cleaned.add(normalized)
        elif item and is_measurement_target(item):
            cleaned.add(item)
    preferred: set[str] = set()
    for item in cleaned:
        tokens = item.split()
        if len(tokens) == 1 and tokens[0] in _WEAK_HEADS:
            if any(other != item and other.endswith(" " + item) for other in cleaned):
                continue
        # A suffix phrase is not enough when the student named a longer analyte,
        # unless the shorter phrase is itself a specific singleton analyte.
        if any(
            other != item and other.endswith(" " + item) and len(item.split()) > 1
            for other in cleaned
        ):
            continue
        preferred.add(item)
    return preferred or cleaned


def specific_targets(text: str) -> set[str]:
    """Measurement targets that are more specific than the sample medium."""
    found = research_targets(text)
    specific = {item for item in found if is_measurement_target(item)}
    return _prefer_specific_targets(specific)


def intent_targets(intent: ResearchIntent) -> set[str]:
    return specific_targets(
        f"{intent.problem_statement} {intent.domain} {' '.join(intent.search_terms)}"
    )


def paper_target_text(paper: dict[str, Any]) -> str:
    return f"{paper.get('title') or ''} {paper.get('abstract') or ''}"


_MEASURE_NEAR = re.compile(
    r"concentrat|estimat|determin|quantif|detect|measur|monitor|predict|analys|"
    r"record|calibrat|retriev|mapping|mapped|\bmap\b|invers"
)
_REAGENT_BEFORE = re.compile(
    r"\b(?:silver|copper|sodium|potassium|ammonium|lead|iron|zinc)\s+$"
)


def _target_acronym(target: str) -> str:
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", (target or "").lower().replace("-", " ").replace("_", " "))
        if len(word) >= 3 and word not in _CONTENT_STOP
    ]
    if len(words) < 3:
        return ""
    acronym = "".join(word[0] for word in words)
    return acronym if len(acronym) >= 3 else ""


def _target_phrases(target: str) -> tuple[str, ...]:
    aliases = _TARGET_ALIASES.get(target, ())
    base = target.replace("_", " ").replace("-", " ")
    acronym = _target_acronym(base)
    extra = (acronym,) if acronym else ()
    return (base,) + aliases + extra


def _phrase_span(text: str, phrase: str) -> int:
    """Start of a whole-word phrase. A short target must not match inside another word."""
    blob = (text or "").lower().replace("-", " ").replace("_", " ")
    folded = " ".join((phrase or "").lower().replace("-", " ").replace("_", " ").split())
    if not folded:
        return -1
    pattern = r"(?<![a-z0-9])" + re.escape(folded).replace(r"\ ", r"\s+") + r"(?![a-z0-9])"
    match = re.search(pattern, blob)
    return match.start() if match else -1


def _token_matches(part: str, tokens: set[str]) -> bool:
    if part in tokens:
        return True
    stem = _stem_token(part)
    return any(_stem_token(token) == stem for token in tokens)


def _text_mentions_phrase(text: str, phrase: str) -> bool:
    if _phrase_span(text, phrase) >= 0:
        return True
    blob = (text or "").lower().replace("-", " ").replace("_", " ")
    folded = " ".join((phrase or "").lower().replace("-", " ").replace("_", " ").split())
    tokens = _tokens(blob)
    parts = [part for part in folded.split() if len(part) >= 3 and part not in _CONTENT_STOP]
    return bool(parts) and all(_token_matches(part, tokens) for part in parts)


def paper_addresses_target(paper: dict[str, Any], targets: set[str]) -> bool:
    """True when the paper is about measuring the asked target, not a passing mention."""
    if not targets:
        return False
    title = str(paper.get("title") or "")
    abstract = str(paper.get("abstract") or "")
    # The measurement cue must sit with the target. A paper that only names the
    # chemical, then discusses an unrelated measurement, is not a direct match.
    for sentence in [title, *re.split(r"(?<=[.!?])\s+", abstract)]:
        low = sentence.lower()
        if not _MEASURE_NEAR.search(low):
            continue
        for target in targets:
            for phrase in _target_phrases(target):
                folded = phrase.replace("-", " ").replace("_", " ")
                sentence = low.replace("-", " ")
                start = _phrase_span(sentence, folded)
                matched = folded
                if start < 0:
                    # Plurals still name the analyte: anthocyanins, concentrations.
                    stemmed = " ".join(_stem_token(part) for part in folded.split())
                    start = _phrase_span(sentence, stemmed)
                    if start < 0:
                        stem_hit = re.search(
                            rf"(?<![a-z0-9]){re.escape(_stem_token(folded))}(?:s|es)?(?![a-z0-9])",
                            sentence,
                        )
                        if not stem_hit or " " in folded:
                            continue
                        start = stem_hit.start()
                        matched = stem_hit.group(0)
                if _REAGENT_BEFORE.search(sentence[:start]):
                    continue
                # An index named after the analyte is a feature, not a measurement
                # of that analyte. "Anthocyanin Reflectance Index" is not enough.
                tail = sentence[start : start + len(matched) + 28]
                head = sentence[max(0, start - 28) : start]
                if re.search(r"\b(?:index|indices)\b", tail) or re.search(
                    r"\b(?:index|indices)\s+for\s+$", head
                ):
                    continue
                # Estimating the analyte through a named index is an index reading,
                # not a direct measurement of the asked target.
                index_window = sentence[start : start + len(matched) + 90]
                if re.search(
                    r"\b(?:through|using|via|from)\b.{0,70}\b(?:index|indices)\b",
                    index_window,
                ):
                    continue
                folded = matched
                # The measurement cue must sit with the target, not merely in the
                # same sentence as a passing mention.
                window = sentence[max(0, start - 48) : start + len(folded) + 48]
                if not _MEASURE_NEAR.search(window):
                    continue
                return True
    return False


def paper_mentions_target(paper: dict[str, Any], targets: set[str]) -> bool:
    if not targets:
        return False
    blob = paper_target_text(paper).lower().replace("-", " ").replace("_", " ")
    tokens = _tokens(blob)
    for target in targets:
        phrases = _target_phrases(target)
        for phrase in phrases:
            folded = phrase.replace("-", " ")
            if _text_mentions_phrase(blob, folded):
                return True
            parts = [part for part in folded.split() if len(part) >= 3 and part not in _CONTENT_STOP]
            if parts and all(_token_matches(part, tokens) for part in parts):
                return True
    return False


_GENERIC_OVERLAP = frozenset(
    """
    sensor sensors probe system based using data study paper studies result
    results method methods approach analysis research work machine learning
    computer vision model models smartphone camera low cost cheap
    """.split()
)


def _measurement_context_terms(intent: ResearchIntent) -> list[str]:
    from .research_intent import _MEASUREMENT_CUE, _sample_terms

    terms = _sample_terms(f"{intent.problem_statement} {' '.join(intent.search_terms)}")
    for term in intent.search_terms + intent.sensors_or_technologies:
        key = term.lower()
        if key in {"measurement", "measurements", "estimation"}:
            continue
        if _MEASUREMENT_CUE.search(key) or key in intent.sensors_or_technologies or key in {
            "smartphone",
            "smartphone-based",
            "camera",
            "photographs",
            "photography",
            "colorimetric",
            "reflectance",
            "hyperspectral",
            "imagery",
            "imaging",
            "uav",
            "drone",
            "rgb",
            "voltammetry",
            "fluorescence",
            "spectroscopy",
            "spectrometry",
            "chromatography",
        }:
            if key not in terms:
                terms.append(key)
    return terms


_SETUP_TERMS = frozenset(
    {
        "smartphone",
        "smartphone-based",
        "camera",
        "cameras",
        "photographs",
        "photography",
        "colorimetric",
        "reflectance",
        "hyperspectral",
        "imagery",
        "imaging",
        "uav",
        "drone",
        "rgb",
        "ppg",
        "voltammetry",
        "fluorescence",
        "spectroscopy",
        "spectrometry",
        "chromatography",
    }
)

# A named camera, UAV, PPG, or imaging setup is stricter than an assay word.
_IMAGING_SETUP = frozenset(
    {
        "smartphone",
        "smartphone-based",
        "camera",
        "cameras",
        "photographs",
        "photography",
        "reflectance",
        "hyperspectral",
        "imagery",
        "imaging",
        "uav",
        "drone",
        "rgb",
        "ppg",
    }
)

_WATER_SAMPLES = frozenset(
    {
        "water",
        "waters",
        "stormwater",
        "stream",
        "streams",
        "river",
        "rivers",
        "lake",
        "lakes",
        "wetland",
        "wetlands",
        "wastewater",
        "seawater",
        "groundwater",
        "freshwater",
        "drinking",
    }
)
# Named water matrices: generic "water" must not satisfy a more specific ask.
_SPECIFIC_WATER_SAMPLES = _WATER_SAMPLES - frozenset({"water", "waters"})
_CONFLICTING_SAMPLES = (
    ("blood", re.compile(r"\b(?:blood|serum|plasma)\b")),
    ("saliva", re.compile(r"\b(?:saliva|salivary)\b")),
    ("soil", re.compile(r"\bsoils?\b")),
    ("food", re.compile(r"\b(?:food|fruit|leaf tissue|strawberry|strawberries)\b")),
)

_METHOD_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("voltammetry", ("voltammetry", "voltammetric", "stripping voltammetry")),
    ("fluorescence", ("fluorescence", "fluorescent", "fluorimetry", "fluorometric")),
    ("spectroscopy", ("spectroscopy", "spectrometry", "spectrophotometr")),
    ("chromatography", ("chromatography", "chromatographic")),
    ("potentiometry", ("potentiometry", "potentiometric")),
    ("colorimetry", ("colorimetry", "colorimetric")),
)

_CONTEXT_ALIASES = {
    "photographs": (
        "photograph",
        "photographs",
        "photo",
        "photos",
        "image",
        "images",
        "imaging",
        "rgb",
    ),
    "photography": ("photograph", "photography", "image", "images", "imaging"),
    "camera": ("camera", "cameras", "imaging", "image", "images", "rgb"),
    "imagery": ("imagery", "imaging", "hyperspectral", "remote sensing"),
    "imaging": ("imaging", "image", "images", "imagery", "camera"),
    "hyperspectral": ("hyperspectral", "reflectance"),
    "uav": ("uav", "drone", "uncrewed", "unmanned"),
    "drone": ("drone", "uav", "uncrewed", "unmanned"),
    "canopy": ("canopy", "canopies", "leaf", "leaves", "foliar"),
    "leaf": ("leaf", "leaves", "foliar", "canopy"),
    "foliar": ("foliar", "leaf", "leaves", "canopy"),
    "water": ("water", "waters", "aqueous"),
    "stormwater": ("stormwater", "runoff"),
    "seawater": ("seawater", "sea-water", "ocean water", "marine water"),
    "wastewater": ("wastewater", "sewage", "effluent"),
    "groundwater": ("groundwater", "ground-water", "ground water", "aquifer", "borehole"),
    "freshwater": ("freshwater", "fresh-water", "fresh water", "inland water", "inland waters"),
    "drinking": ("drinking water", "drinking-water", "potable water", "tap water"),
    "stream": ("stream", "streams", "river", "rivers", "inland water", "inland waters"),
    "streams": ("stream", "streams", "river", "rivers", "inland water", "inland waters"),
    "river": ("river", "rivers", "stream", "streams"),
    "rivers": ("river", "rivers", "stream", "streams"),
    "lake": ("lake", "lakes"),
    "lakes": ("lake", "lakes"),
    "wetland": ("wetland", "wetlands"),
    "wetlands": ("wetland", "wetlands"),
}
# Generic "water" asks may still retrieve papers that name a specific matrix.
_GENERIC_WATER_TYPE_ALIASES = _SPECIFIC_WATER_SAMPLES


def _term_in_blob(term: str, blob: str) -> bool:
    aliases = _CONTEXT_ALIASES.get(term, (term,))
    return any(re.search(rf"\b{re.escape(alias)}\b", blob) for alias in aliases)


# Title exception for soil/food conflicts: name the sample, not a location alias.
_TITLE_WATER_SAMPLE_NAMES = (
    "drinking-water",
    "drinking water",
    "ground-water",
    "ground water",
    "groundwater",
    "fresh-water",
    "fresh water",
    "freshwater",
    "sea-water",
    "sea water",
    "seawater",
    "storm-water",
    "storm water",
    "stormwater",
    "waste-water",
    "waste water",
    "wastewater",
    "sewage",
    "effluent",
    "potable water",
    "wetlands",
    "wetland",
    "streams",
    "stream",
    "rivers",
    "river",
    "lakes",
    "lake",
    "waters",
    "water",
)
_TITLE_NON_SAMPLE_WATER_ALIASES = (
    "tap water",
    "borehole",
    "aquifer",
    "runoff",
)


def _title_names_water_matrix(title: str) -> bool:
    """True when a title itself names a water sample, including compound tokens.

    A whole-word match for water does not catch groundwater, freshwater, or seawater.
    True sample synonyms such as sewage, effluent, and potable water count as
    naming a water sample. Location or process aliases such as borehole,
    aquifer, runoff, and tap water do not.
    """
    cleaned = title
    for alias in _TITLE_NON_SAMPLE_WATER_ALIASES:
        cleaned = re.sub(rf"\b{re.escape(alias)}\b", " ", cleaned)
    return any(
        re.search(rf"\b{re.escape(name)}\b", cleaned)
        for name in _TITLE_WATER_SAMPLE_NAMES
    )


def _method_families_in(text: str) -> set[str]:
    low = (text or "").lower()
    found: set[str] = set()
    for name, aliases in _METHOD_FAMILIES:
        if any(re.search(rf"\b{re.escape(alias)}", low) for alias in aliases):
            found.add(name)
    return found


def _asked_method_families(intent: ResearchIntent) -> set[str]:
    return _method_families_in(
        " ".join(
            [
                intent.problem_statement or "",
                " ".join(intent.methods_named),
                " ".join(intent.sensors_or_technologies),
            ]
        )
    )


def _paper_matches_asked_method(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    """A named analytical method is required. Matching the analyte is not enough."""
    asked = _asked_method_families(intent)
    if not asked:
        return True
    found = _method_families_in(paper_target_text(paper))
    if asked & found:
        return True
    # A named imaging setup can carry a colorimetric assay even when the paper
    # does not repeat the word colorimetric. A conflicting assay family still fails.
    if found and asked.isdisjoint(found):
        return False
    blob = paper_target_text(paper).lower()
    if "colorimetry" in asked and "colorimetry" not in found:
        # A different optical assay is not the asked colorimetric method.
        if re.search(r"\b(?:absorbance|spectrophotometr|voltammetr|fluorescen)", blob):
            return False
        if _paper_shares_measurement_context(paper, intent):
            return True
    return False


def _paper_shares_measurement_context(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    terms = _measurement_context_terms(intent)
    if not terms:
        return True
    blob = paper_target_text(paper).lower()
    setup = [term for term in terms if term in _SETUP_TERMS]
    imaging = [term for term in setup if term in _IMAGING_SETUP]
    # A named imaging or PPG setup is required. An assay word such as
    # colorimetric does not replace the camera, UAV, or sensor the student named.
    if imaging and not any(_term_in_blob(term, blob) for term in imaging):
        return False
    if setup and not imaging and not any(_term_in_blob(term, blob) for term in setup):
        return False
    return any(_term_in_blob(term, blob) for term in terms)


def _paper_matches_asked_sample(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    from .research_intent import _sample_terms

    samples = _sample_terms(f"{intent.problem_statement} {' '.join(intent.search_terms)}")
    if not samples:
        return True
    blob = paper_target_text(paper).lower()
    title = str(paper.get("title") or "").lower()
    asked_water = any(sample in _WATER_SAMPLES for sample in samples)
    # A title that names a different matrix is not direct evidence for the asked sample.
    if asked_water:
        for name, pattern in _CONFLICTING_SAMPLES:
            if not pattern.search(title):
                continue
            # A saliva or blood title is a different matrix even when it also
            # mentions the water assay it was adapted from.
            if name in {"blood", "saliva"}:
                return False
            # A title that already names a water matrix is not soil-only or
            # food-only, even when it also mentions soil or food.
            if not _title_names_water_matrix(title):
                return False

    water_asked = [sample for sample in samples if sample in _WATER_SAMPLES]
    non_water = [sample for sample in samples if sample not in _WATER_SAMPLES]

    water_ok = False
    if water_asked:
        specific_water = [sample for sample in water_asked if sample in _SPECIFIC_WATER_SAMPLES]
        if specific_water:
            water_ok = any(_term_in_blob(sample, blob) for sample in specific_water)
        elif any(_term_in_blob(sample, blob) for sample in water_asked):
            water_ok = True
        else:
            water_ok = any(
                _term_in_blob(sample, blob) for sample in _GENERIC_WATER_TYPE_ALIASES
            )

    non_water_ok = bool(non_water) and any(
        _term_in_blob(sample, blob) for sample in non_water
    )

    if water_asked and non_water:
        return water_ok or non_water_ok
    if water_asked:
        return water_ok
    return non_water_ok


def _scientific_needles(intent: ResearchIntent) -> set[str]:
    """Problem words that are more specific than a shared method or instrument."""
    needles = problem_needles(intent) | {
        word
        for target in intent_targets(intent)
        for word in _target_words(target)
    }
    return {
        word
        for word in needles
        if word not in _GENERIC_OVERLAP and word not in _NON_TARGET_WORDS and len(word) >= 4
    }


def problem_needles(intent: ResearchIntent) -> set[str]:
    return _tokens(
        " ".join(
            intent.search_terms
            + intent.sensors_or_technologies
            + intent.methods_named
            + sorted(intent_targets(intent))
        )
    )


def topic_overlap(paper: dict[str, Any], intent: ResearchIntent) -> int:
    blob = _tokens(f"{paper.get('title') or ''} {paper.get('abstract') or ''}")
    needles = problem_needles(intent)
    if not needles or not blob:
        return 0
    return len(needles & blob)


def paper_passes_topic_gate(
    paper: dict[str, Any],
    intent: ResearchIntent,
    *,
    min_hits: int = 2,
) -> bool:
    """Require title/abstract overlap with the student's problem terms.

    Does not require the exact words "hostel" or "water tank". Sensor/tech
    overlap alone is enough when the student named those sensors.
    """
    hits = topic_overlap(paper, intent)
    targets = intent_targets(intent)
    blob_text = paper_target_text(paper)
    blob = _tokens(blob_text)
    if targets and paper_mentions_target(paper, targets) and hits >= 1:
        return True
    if hits >= min_hits and (not targets or paper_mentions_target(paper, targets)):
        return True
    # A named method or sensor can keep a method neighbour, but generic
    # machine-learning overlap alone is not enough when a target was asked.
    sensors = _tokens(" ".join(intent.sensors_or_technologies + intent.methods_named))
    scientific = _scientific_needles(intent)
    if targets:
        if scientific and (scientific & blob) and hits >= 1:
            return True
        if sensors and (sensors & blob) and scientific and (scientific & blob):
            return True
        return False
    if sensors and (sensors & blob) and hits >= 1:
        return True
    if hits >= min_hits:
        return True
    return False


# Site phrases only. Bare "ear" is omitted so it cannot match inside "heart".
_SITE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wrist", re.compile(r"\bwrist(?:[- ]worn)?\b")),
    ("in-ear", re.compile(r"\bin[- ]ear\b|\bear[- ]?canal\b|\bearlobe\b")),
    ("finger", re.compile(r"\bfinger(?:[- ]worn)?\b")),
    ("chest", re.compile(r"\bchest\b")),
    ("forehead", re.compile(r"\bforehead\b")),
    ("ankle", re.compile(r"\bankle\b")),
    ("arm", re.compile(r"\b(?:upper[- ]?)arm\b")),
)


def _sites(text: str) -> set[str]:
    low = (text or "").lower()
    return {name for name, pattern in _SITE_PATTERNS if pattern.search(low)}


def _placement_mismatch(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    """A paper whose title names a different measurement site is not direct."""
    wanted = _sites(
        " ".join(
            [
                intent.problem_statement or "",
                " ".join(intent.search_terms),
                " ".join(intent.sensors_or_technologies),
            ]
        )
    )
    if not wanted:
        return False
    # Use the title. An abstract aside about another site is not the paper's site.
    found = _sites(str(paper.get("title") or ""))
    if not found:
        return False
    return wanted.isdisjoint(found)


_TARGET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("heart_rate", re.compile(r"heart[- ]rate|\bhr\b")),
    ("blood_pressure", re.compile(r"blood[- ]pressure")),
    ("respiration", re.compile(r"respiratory(?:[- ]rate)?|respiration|breathing")),
    ("spo2", re.compile(r"\bspo2\b|oxygen saturation")),
    ("temperature", re.compile(r"\btemperature\b")),
    ("soil_moisture", re.compile(r"soil moisture|soil water")),
    ("turbidity", re.compile(r"\bturbidity\b")),
    ("ph", re.compile(r"\bph\b")),
)


_TARGET_STOP = frozenset(
    """
    the a an of and or for from with using during in on to by a low cost cheap
    wearable wrist finger chest system method approach model sensor sensors probe
    device data signal recordings recording accuracy estimation measurement
    detection classification prediction monitoring analysis paper study
    ppg ecg imu camera reflectance concentration mapping
    rate error errors voltammetry fluorescence spectroscopy spectrometry
    chromatography potentiometry
    """.split()
)


def _remember_target(found: set[str], phrase: str) -> None:
    cleaned = re.sub(r"\s+", " ", (phrase or "").strip().lower())
    cleaned = re.split(r"\b(?:from|with|using|during|for|in|on|rather|against|via|and)\b", cleaned)[0]
    cleaned = re.sub(r"^(?:the|a|an|low-cost|cheap|wearable|wrist)\s+", "", cleaned).strip()
    if not cleaned:
        return
    for name, pattern in _TARGET_PATTERNS:
        if pattern.search(cleaned):
            found.add(name)
            return
    words = [
        word
        for word in re.findall(r"[a-z0-9\-]{3,}", cleaned)
        if word not in _TARGET_STOP and word not in {"estimate", "predict", "measure", "detect", "classify", "monitor", "quantify"}
    ]
    while words and (
        words[-1] in _MEASUREMENT_HEADS or _stem_token(words[-1]) in _MEASUREMENT_HEADS
    ):
        words.pop()
    if not words:
        return
    found.add(words[-1])
    if len(words) >= 2:
        found.add(" ".join(words[-2:]))
    if len(words) >= 3:
        found.add(" ".join(words[-3:]))


def research_targets(text: str) -> set[str]:
    """Measurement targets named in the student's wording or a paper title.

    Known phrases are normalized. Unfamiliar targets stay as the words the
    source used. A contrasted alternative is not treated as the asked target.
    """
    low = (text or "").lower()
    found: set[str] = set()
    contrast = [
        match.span()
        for match in re.finditer(
            r"\b(?:rather than|instead of|as opposed to|don't want|do not want|not another)\b[^,.?;]*",
            low,
        )
    ]

    def contrasted(position: int) -> bool:
        return any(start <= position < end for start, end in contrast)

    for name, pattern in _TARGET_PATTERNS:
        for match in pattern.finditer(low):
            if not contrasted(match.start()):
                found.add(name)
    verb = (
        r"(?:estimate|estimation of|predict|prediction of|measure|measurement of|"
        r"detect|detection of|classify|classification of|monitor|quantify|"
        r"determine|determination of|quantify|quantification of)"
    )
    for match in re.finditer(
        rf"\b{verb}\s+(?:the\s+|a\s+|an\s+)?([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){{0,3}})",
        low,
    ):
        captured = match.group(1)
        if not contrasted(match.start(1)) and not captured.startswith(("whether", "if ", "that ")):
            _remember_target(found, captured)
    for match in re.finditer(
        r"\b([a-z][a-z0-9\-]*(?:\s+[a-z][a-z0-9\-]*){0,2})\s+"
        r"(?:estimation|prediction|measurement|detection|classification|"
        r"concentration|determination|quantification)\b",
        low,
    ):
        if not contrasted(match.start(1)):
            _remember_target(found, match.group(1))
    return {
        item
        for item in found
        if item not in {"estimate", "can", "whether"}
        and not item.startswith(("can ", "whether "))
        and is_measurement_target(item)
    }


def _targets(text: str) -> set[str]:
    return research_targets(text)


def _target_mismatch(paper: dict[str, Any], intent: ResearchIntent) -> bool:
    """A paper whose title names a different measurement target is not direct."""
    wanted = intent_targets(intent)
    # A bare sensor name is not a measurement target. Do not assume heart rate.
    if not wanted:
        return False
    # Use the title. An abstract aside about another target is not the paper's target.
    found = specific_targets(str(paper.get("title") or ""))
    if not found:
        return False
    wanted_norm = {_normalize_target(item) or item for item in wanted}
    found_norm = {_normalize_target(item) or item for item in found}
    if not wanted_norm.isdisjoint(found_norm):
        return False
    # A plural or longer title phrase still names the asked analyte.
    # Character containment is not enough: "ph" sits inside "phosphate".
    for asked in wanted_norm:
        for named in found_norm:
            if asked and named and (
                _phrase_span(named, asked) >= 0 or _phrase_span(asked, named) >= 0
            ):
                return False
    return True


def classify_relevance(paper: dict[str, Any], intent: ResearchIntent) -> RelevanceClass:
    """Label how closely a paper matches the student's measurement question."""
    blob = _tokens(paper_target_text(paper))
    problem = problem_needles(intent)
    methods = _tokens(" ".join(intent.methods_named + intent.sensors_or_technologies))
    # Exclude ultra-generic tokens so "sensor" alone is not "direct".
    generic = {"sensor", "sensors", "probe", "system", "based", "using", "data", "study"}
    problem_core = problem - generic
    method_core = methods - generic
    problem_hits = len(problem_core & blob)
    method_hits = len(method_core & blob)
    if not paper_passes_topic_gate(paper, intent):
        return "irrelevant"
    if _placement_mismatch(paper, intent) or _target_mismatch(paper, intent):
        return "methodological" if method_hits or problem_hits else "background"
    wanted = intent_targets(intent)
    mentions_target = paper_addresses_target(paper, wanted)
    scientific_hits = len(_scientific_needles(intent) & blob)
    # Direct requires the paper to address the asked measurement target.
    # A reagent mention or generic overlap is not enough.
    if wanted:
        sample_ok = _paper_matches_asked_sample(paper, intent)
        if (
            mentions_target
            and not _target_mismatch(paper, intent)
            and sample_ok
            and _paper_shares_measurement_context(paper, intent)
            and _paper_matches_asked_method(paper, intent)
        ):
            return "direct"
        if scientific_hits and (method_hits or problem_hits):
            return "methodological"
        if method_hits or problem_hits:
            return "background"
        return "irrelevant"
    if method_hits >= 1 and problem_hits >= 1:
        return "direct"
    if method_hits >= 1 or problem_hits >= 2:
        return "methodological"
    if problem_hits >= 1 or method_hits >= 1:
        return "background"
    return "irrelevant"


def has_stable_source_id(paper: dict[str, Any]) -> bool:
    """DOI is preferred but not mandatory when a stable URL or provider id exists."""
    doi = normalize_doi(str(paper.get("doi") or ""))
    if doi and re.match(r"^10\.\d{4,9}/\S+", doi):
        return True
    source = str(
        paper.get("source_id")
        or paper.get("id")
        or paper.get("openalex_id")
        or paper.get("arxiv_id")
        or ""
    ).strip()
    if source:
        return True
    url = str(paper.get("url") or "").strip()
    return bool(re.match(r"^https?://\S+", url, flags=re.I))


def has_usable_publication_metadata(paper: dict[str, Any]) -> bool:
    """Non-DOI keep path: title + authors + venue/source + stable URL/id."""
    title = str(paper.get("title") or "").strip()
    if not title:
        return False
    authors = paper.get("authors") or []
    if isinstance(authors, str):
        authors = [authors] if authors.strip() else []
    if not authors:
        return False
    venue = str(paper.get("venue") or paper.get("source") or paper.get("provider") or "").strip()
    if not venue and not has_stable_source_id(paper):
        return False
    return has_stable_source_id(paper)


_DOI_CACHE: dict[str, dict[str, Any] | None] = {}


def resolve_doi(doi: str) -> dict[str, Any] | None:
    """Resolve a DOI against Crossref. A failed lookup stays unresolved."""
    key = normalize_doi(doi)
    if not key or not re.match(r"^10\.\d{4,9}/\S+", key):
        return None
    if key in _DOI_CACHE:
        return _DOI_CACHE[key]
    request = urllib.request.Request(
        f"https://api.crossref.org/works/{key}",
        headers={"User-Agent": "ResearchFlow/1.0 (mailto:researchflow@local)"},
    )
    try:
        with urllib.request.urlopen(request, timeout=4) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        # A timeout is not a permanent miss. Leave the DOI unresolved and retry later.
        return None
    message = payload.get("message") or {}
    title = ""
    titles = message.get("title") or []
    if titles:
        title = str(titles[0])
    year = None
    issued = ((message.get("issued") or {}).get("date-parts") or [[]])[0]
    if issued:
        year = issued[0]
    record = {"doi": key, "title": title, "year": year}
    _DOI_CACHE[key] = record
    return record


def _titles_agree(left: str, right: str) -> bool:
    def tokens(text: str) -> set[str]:
        return {word for word in re.findall(r"[a-z0-9]{4,}", (text or "").lower())}

    a, b = tokens(left), tokens(right)
    if not a or not b:
        return False
    return len(a & b) >= min(3, len(a), len(b))


def verify_paper(
    paper: dict[str, Any],
    intent: ResearchIntent,
    *,
    resolved_record: dict[str, Any] | None = None,
    resolve: bool = False,
) -> dict[str, Any]:
    """Attach verification fields. Preserve abstract and provider identifiers."""
    item = dict(paper)
    doi = normalize_doi(str(item.get("doi") or ""))
    if doi:
        item["doi"] = doi
    doi_ok = bool(doi and re.match(r"^10\.\d{4,9}/\S+", doi))
    relevant = paper_passes_topic_gate(item, intent)
    source_ok = has_stable_source_id(item) or has_usable_publication_metadata(item)
    item["doi_verified"] = doi_ok
    item["topic_relevant"] = relevant
    item["relevance_class"] = classify_relevance(item, intent)
    record = resolved_record
    if record is None and resolve and doi_ok:
        record = resolve_doi(doi)
    if not doi_ok:
        item["doi_resolution"] = "unresolved"
    elif record:
        title_ok = _titles_agree(str(item.get("title") or ""), str(record.get("title") or ""))
        try:
            year_ok = int(item.get("year") or 0) == int(record.get("year") or 0)
        except (TypeError, ValueError):
            year_ok = False
        if title_ok and year_ok:
            item["doi_resolution"] = "resolved"
            item["resolved_year"] = record.get("year")
            item["resolved_title"] = record.get("title")
        else:
            item["doi_resolution"] = "metadata_mismatch"
            item["resolved_year"] = record.get("year")
            item["resolved_title"] = record.get("title")
    elif item.get("title") and item.get("year"):
        item["doi_resolution"] = "metadata_matched"
    else:
        item["doi_resolution"] = "unresolved"
    item["source_id"] = doi or str(
        item.get("id") or item.get("openalex_id") or item.get("url") or item.get("title") or ""
    )
    item["provider"] = str(item.get("source") or item.get("provider") or "")
    abstract_ok = bool(str(item.get("abstract") or "").strip())
    item["verification_status"] = (
        "topic_rejected"
        if not relevant
        else "abstract_available"
        if doi_ok and abstract_ok
        else "doi_syntax_ok"
        if doi_ok
        else "doi_missing"
        if not source_ok
        else "partial"
    )
    if not relevant:
        item["rejection_reason"] = (
            f"topic_gate: overlap={topic_overlap(item, intent)} "
            f"(need ≥2 problem tokens or a sensor hit); class={item['relevance_class']}"
        )
    elif not source_ok:
        item["rejection_reason"] = "source_missing: no DOI, provider id, or stable URL"
    else:
        item.pop("rejection_reason", None)
    return item


def filter_verified_papers(
    papers: list[dict[str, Any]],
    intent: ResearchIntent,
) -> list[dict[str, Any]]:
    """Drop off-topic and sourceless hits. Do not pad to three."""
    kept: list[dict[str, Any]] = []
    seen: set[str] = set()
    for paper in papers:
        prior_resolution = paper.get("doi_resolution")
        prior_year = paper.get("resolved_year")
        prior_title = paper.get("resolved_title")
        item = verify_paper(paper, intent)
        if prior_resolution in {"resolved", "metadata_mismatch"}:
            item["doi_resolution"] = prior_resolution
            if prior_year is not None:
                item["resolved_year"] = prior_year
            if prior_title:
                item["resolved_title"] = prior_title
        if not item.get("topic_relevant"):
            continue
        if not (has_stable_source_id(item) or has_usable_publication_metadata(item)):
            continue
        doi_key = normalize_doi(str(item.get("doi") or ""))
        title_key = re.sub(r"[^a-z0-9]+", " ", str(item.get("title") or "").lower()).strip()
        keys = {part for part in (f"doi:{doi_key}" if doi_key else "", f"title:{title_key}" if title_key else "") if part}
        if not keys or keys & seen:
            continue
        seen.update(keys)
        kept.append(item)
    return kept


def explain_topic_rejection(paper: dict[str, Any], intent: ResearchIntent) -> str:
    return (
        f"topic_gate: overlap={topic_overlap(paper, intent)} "
        f"class={classify_relevance(paper, intent)}"
    )
