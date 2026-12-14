"""Novelty-overlap detection: block recommending already-demonstrated stacks as novel."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from .doi_verify import classify_relevance
from .evidence import PaperEvidence, extract_paper_evidence
from .research_intent import ResearchIntent

OverlapKind = Literal["already_done", "partial_overlap", "open_gap"]

_SIGNAL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\b(?:single[- ]channel\s+)?ppg\b|\bphotoplethysmograph", "PPG"),
    (r"\baccelerometer|\binertial|\bimu\b|\baccel\b", "accelerometer"),
    (r"\becg\b|\belectrocardiogram|\bchest[- ]strap", "ECG/reference"),
    (r"\bwrist\b", "wrist"),
)

_ALGO_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsmd-?nlms\b|\bnormalized least mean squares\b|\bnlms\b", "NLMS"),
    (r"\btemporal convolutional|\btcn\b", "TCN"),
    (r"\blstm\b", "LSTM"),
    (r"\bcnn\b|\bconvolutional neural", "CNN"),
    (r"\badaptive filter", "adaptive filter"),
    (r"\bspectral peak|\bwelch\b|\bpsd\b", "spectral peak tracking"),
    (r"\bpeak detector|\bfind_peaks\b", "peak detector"),
    (r"\bquantiz", "quantization"),
    (r"\bsuperlet\b", "Superlet"),
    (r"\bsensor[- ]less|\bwithout (?:an )?aux(?:iliary)?|\bno accel", "sensor-less / no-accel"),
    (r"\bsingle[- ]channel", "single-channel"),
)

_CANDIDATE_CLAIM_PATTERNS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        r"single[- ]channel.{0,40}(?:nlms|adaptive filter)|(?:nlms|adaptive filter).{0,40}single[- ]channel|"
        r"without (?:auxiliary )?(?:accelerometer|inertial|imu)|sensor[- ]less.{0,30}ppg|"
        r"ppg.{0,30}(?:without|no).{0,20}(?:accel|imu|inertial)",
        frozenset({"NLMS", "adaptive filter", "single-channel", "sensor-less / no-accel", "PPG"}),
    ),
)


class NoveltyOverlap(BaseModel):
    doi: str = ""
    title: str = ""
    kind: OverlapKind = "partial_overlap"
    problem_overlap: str = ""
    input_signals: list[str] = Field(default_factory=list)
    algorithms: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    demonstrated: str = ""
    untested: str = ""
    justification: str = ""


def _blob(paper: dict[str, Any]) -> str:
    return f"{paper.get('title') or ''} {paper.get('abstract') or ''}"


def _match_labels(text: str, patterns: tuple[tuple[str, str], ...]) -> list[str]:
    low = (text or "").lower()
    out: list[str] = []
    for pattern, label in patterns:
        if re.search(pattern, low, re.I) and label not in out:
            out.append(label)
    return out


def _paper_algorithms(paper: dict[str, Any], evidence: PaperEvidence) -> list[str]:
    found: list[str] = []
    for method in evidence.methods:
        if method and method not in found:
            found.append(method)
    for item in evidence.results:
        if item.method and item.method != "unknown" and item.method not in found:
            found.append(item.method)
    for label in _match_labels(_blob(paper), _ALGO_PATTERNS):
        if label not in found:
            found.append(label)
    return found


def _demonstrated(evidence: PaperEvidence) -> str:
    bits: list[str] = []
    for item in evidence.results[:3]:
        unit = f" {item.unit}" if item.unit else ""
        bits.append(f"{item.metric}={item.value}{unit} (method={item.method})")
    if evidence.datasets:
        bits.append("datasets: " + ", ".join(evidence.datasets[:3]))
    if evidence.results and evidence.results[0].evaluation_protocol:
        bits.append("protocol: " + evidence.results[0].evaluation_protocol)
    return "; ".join(bits) if bits else "abstract does not state a numeric result — verify full text"


def _student_constraints(intent: ResearchIntent) -> str:
    blob = " ".join(
        intent.search_terms
        + intent.sensors_or_technologies
        + [intent.problem_statement or "", intent.timeline or ""]
    ).lower()
    bits: list[str] = []
    if any(t in blob for t in ("walk", "jog", "run", "exercise", "ambulatory")):
        bits.append("walk/jog (or ambulatory) evaluation reported separately")
    if any(t in blob for t in ("cheap", "low-cost", "budget", "undergrad", "three week", "3 week", "three-week")):
        bits.append("undergrad / short-timeline / low-budget constraints")
    if "peak" in blob or "baseline" in blob:
        bits.append("beat a naive peak-detector baseline on the student's own protocol")
    if not bits:
        bits.append("the student's exact sensor, protocol, and baseline comparison")
    return "; ".join(bits)


def analyze_novelty_overlaps(
    papers: list[dict[str, Any]],
    intent: ResearchIntent,
    *,
    proposed_claim: str = "",
) -> list[NoveltyOverlap]:
    """Compare retrieved papers to the student's problem / likely contribution stack."""
    constraints = _student_constraints(intent)
    proposed = proposed_claim or " ".join(
        intent.methods_named + intent.sensors_or_technologies + intent.search_terms
    )
    proposed_algos = set(_match_labels(proposed, _ALGO_PATTERNS))
    # Default PPG walk/jog coaching often drifts to single-channel adaptive filtering.
    ppg_like = any(
        t in " ".join(intent.search_terms + [intent.problem_statement or ""]).lower()
        for t in ("ppg", "photoplethysm", "heart rate", "heart-rate", "wearable")
    )
    if ppg_like and not proposed_algos:
        proposed_algos = {"NLMS", "adaptive filter", "single-channel", "sensor-less / no-accel", "PPG"}

    overlaps: list[NoveltyOverlap] = []
    for paper in papers[:10]:
        if paper.get("topic_relevant") is False:
            continue
        evidence: PaperEvidence = paper.get("_evidence") or extract_paper_evidence(paper)
        label = str(paper.get("relevance_class") or evidence.relevance_class or "")
        if label not in {"direct", "methodological", "background"}:
            label = classify_relevance(paper, intent)
        if label == "irrelevant":
            continue

        signals = _match_labels(_blob(paper), _SIGNAL_PATTERNS)
        algos = _paper_algorithms(paper, evidence)
        algo_set = set(algos)
        shared = proposed_algos & algo_set
        strong_nlms = {"NLMS", "SMD-NLMS", "adaptive filter", "single-channel", "sensor-less / no-accel"}
        nlms_hit = bool(shared & strong_nlms) and (
            "NLMS" in algo_set or "SMD-NLMS" in algo_set or "adaptive filter" in algo_set
        )
        problem_hits = len(
            set(t.lower() for t in intent.search_terms[:10])
            & set(re.findall(r"[a-z0-9]{3,}", _blob(paper).lower()))
        )

        if nlms_hit and problem_hits >= 2:
            kind: OverlapKind = "already_done"
            justification = (
                "Retrieved paper already demonstrates single-channel / sensor-less PPG "
                "motion-artifact handling with adaptive filtering (NLMS). Do not recommend "
                "that stack as the novel contribution."
            )
            untested = (
                f"Still open relative to this paper: {constraints}. "
                "Differentiate on protocol, baseline, hardware, or evaluation — not on re-proposing NLMS."
            )
        elif shared and problem_hits >= 1:
            kind = "partial_overlap"
            justification = (
                "Overlapping algorithms/signals exist; a candidate gap must name what differs "
                "(dataset, protocol, hardware, baseline, or held-out split)."
            )
            untested = constraints
        elif label == "direct":
            kind = "partial_overlap"
            justification = (
                "Directly related prior work — compare methods and metrics before claiming novelty."
            )
            untested = constraints
        else:
            continue

        overlaps.append(
            NoveltyOverlap(
                doi=str(paper.get("doi") or ""),
                title=str(paper.get("title") or "Untitled")[:120],
                kind=kind,
                problem_overlap=(
                    "wrist PPG heart-rate under motion artifacts"
                    if ppg_like
                    else "shared problem tokens with the student idea"
                ),
                input_signals=signals,
                algorithms=algos,
                datasets=list(evidence.datasets)[:4],
                demonstrated=_demonstrated(evidence),
                untested=untested,
                justification=justification,
            )
        )
    return overlaps


def render_novelty_overlaps(overlaps: list[NoveltyOverlap]) -> str:
    if not overlaps:
        return ""
    lines = [
        "## Overlap with proposed contribution",
        "These checks compare retrieved abstracts to the likely contribution. "
        "A candidate gap is not a verified research gap until the difference is explicit.",
    ]
    for item in overlaps:
        lines.append(f"### {item.title} (DOI {item.doi or 'n/a'}) — {item.kind}")
        lines.append(f"- Overlapping problem: {item.problem_overlap}")
        lines.append(
            "- Input signals: " + (", ".join(item.input_signals) if item.input_signals else "not stated")
        )
        lines.append(
            "- Algorithms: " + (", ".join(item.algorithms) if item.algorithms else "not stated")
        )
        if item.datasets:
            lines.append("- Datasets in abstract: " + ", ".join(item.datasets))
        lines.append(f"- Already demonstrated (abstract): {item.demonstrated}")
        lines.append(f"- Remains untested vs this student: {item.untested}")
        lines.append(f"- Coaching rule: {item.justification}")
    already = [o for o in overlaps if o.kind == "already_done"]
    if already:
        dois = ", ".join(o.doi for o in already if o.doi) or "the overlapping paper(s)"
        lines.append(
            "Recommended contribution direction when NLMS/single-channel adaptive filtering "
            f"is already covered ({dois}): defend a cheap-wrist, walk-vs-jog separated "
            "evaluation against a naive peak-detector baseline on the student's own sensor/"
            "protocol (subject-held-out), citing how it differs from the overlapping papers — "
            "do not claim inventing single-channel NLMS."
        )
    return "\n".join(lines)


def has_already_done_overlap(overlaps: list[NoveltyOverlap]) -> bool:
    return any(item.kind == "already_done" for item in overlaps)


def scrub_overlapping_novelty_claims(reply: str, overlaps: list[NoveltyOverlap]) -> str:
    """Rewrite prose that sells an already-done stack as novel."""
    text = reply or ""
    if not has_already_done_overlap(overlaps):
        return text
    text = re.sub(
        r"(?i)that is your contribution[- ]pure novelty sentence\.?",
        "That sentence would overlap retrieved single-channel NLMS work — "
        "differentiate on evaluation/protocol instead.",
        text,
    )
    text = re.sub(
        r"(?i)\b(?:your |the )?contribution[- ]pure novelty sentence\b[:\s]*",
        "Candidate differentiation (not inventing NLMS): ",
        text,
    )
    text = re.sub(
        r"(?i)\b(?:propose|recommend|contribution is)\b(.{0,80}?)(?:single[- ]channel|sensor[- ]less)"
        r"(.{0,40}?)(?:nlms|adaptive filter)",
        "do not propose as novel\\1\\2 (NLMS/single-channel already covered — differentiate instead)",
        text,
    )
    # Append a short coaching note once if NLMS DOI is present and reply never mentions overlap.
    nlms = next((o for o in overlaps if o.kind == "already_done"), None)
    if nlms and nlms.doi and nlms.doi.lower() not in text.lower():
        text = (
            text.rstrip()
            + "\n\n**Overlap check:** DOI "
            + nlms.doi
            + " already covers single-channel / sensor-less PPG with NLMS adaptive filtering. "
            "Treat NLMS as prior art; defend a differentiated evaluation or protocol instead of re-proposing it as novelty.\n"
        )
    return text
