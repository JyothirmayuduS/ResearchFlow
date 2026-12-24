"""Conservative request-function and supplied-group scope, not domain guesses."""
from __future__ import annotations
from dataclasses import dataclass
import re

# Explicit search requests override default local treatment. Mentioning research
# in a description of *missing* evidence is deliberately not itself a request.
_LOOKUP = re.compile(r"\b(?:find|search|retrieve|list|cite|show|look up|identify|recommend|provide|compare|review)\b[^.!?;]{0,65}\b(?:papers?|literature|citations?|studies|references?|prior work|published (?:methods|results)|datasets?|public data)\b|\b(?:which|what)\s+(?:published\s+)?(?:papers|studies|datasets)\b",re.I)
_MISSING_REVIEW = re.compile(r"\b(?:have not|haven't|has not|hasn't|did not|didn't|never)\s+(?:yet\s+)?(?:conducted|done|performed|completed|carried out|searched|reviewed|read)\b[^.!?;]{0,65}\b(?:literature|prior work|papers|studies|research)\b|\b(?:no|without (?:a|any))\s+(?:independent\s+)?(?:literature review|prior[- ]work review|published evidence)\b",re.I)
_INTEGRITY = re.compile(r"\b(?:claim|novelty|first of its kind|research contribution|publication|scientifically defensible|scientific integrity|research integrity|evidence)\b",re.I)
_GROUP = re.compile(r"\b(?P<n>\d{1,3}(?:,\d{3})+|\d{1,9})\s+(?P<obs>[A-Za-z-]+)\s+(?:(?:obtained|collected|derived|extracted|taken|sampled|recorded|generated)\s+)?from\s+(?:only|just\s+|the same\s+)?\s*(?P<g>\d{1,3}(?:,\d{3})+|\d{1,9})\s+(?P<unit>[A-Za-z-]+)\b",re.I)
_GROUP_TASK = re.compile(r"\b(?:leakage|split|validat\w*|generaliz\w*|test accuracy|evaluation|held[- ]out)\b",re.I)
_MIXED_TASK = re.compile(r"\b(?:write|implement|develop|design|build|train|search|retrieve|cite|publication|literature|code|datasets?)\b",re.I)

@dataclass(frozen=True)
class GroupedObservation:
    n: int
    observations: str
    groups: int
    unit: str

    def guidance(self):
        return (f"User supplied {self.n} {self.observations} from {self.groups} {self.unit}. "
                f"Keep all observations from the same individual source ({self.unit}) together in each split; "
                "do not substitute an unprovided category such as variety, label or location for individual source identity. "
                "Fit preprocessing and model selection only within training folds. If source IDs are absent, "
                "explain the validation limitation and request them. A distinct deployment site/time cohort, "
                "when available, should remain untouched until final evaluation. Discuss potential leakage "
                "and distribution shift as hypotheses, not established causes.")

def grouped_observation(question):
    matches=list(_GROUP.finditer(question))
    if len(matches)!=1 or not _GROUP_TASK.search(question): return None
    m=matches[0]
    n,g=(int(m[k].replace(",","")) for k in ("n","g"))
    if not 1<g<n: return None
    return GroupedObservation(n,m["obs"],g,m["unit"])

def explicit_lookup(question):
    return bool(_LOOKUP.search(question))

def integrity_planning(question):
    return bool(_MISSING_REVIEW.search(question) and _INTEGRITY.search(question) and not explicit_lookup(question))

def local_task(question):
    """Local analysis when the task is explicitly anchored in supplied data."""
    from .comparison_math import parse_comparison
    if explicit_lookup(question): return ""
    if parse_comparison(question): return "computed_comparison"
    if grouped_observation(question): return "grouped_validation"
    if integrity_planning(question): return "integrity_planning"
    return ""

def standalone_comparison(question):
    # Mixed design/research tasks retain the model draft; never silently truncate
    # their other deliverables to a numerical answer.
    return local_task(question)=="computed_comparison" and not _MIXED_TASK.search(question)

def planning_guidance(question):
    from .comparison_math import parse_comparison,render_comparison
    kind=local_task(question)
    if kind=="computed_comparison":
        return ("Use these exact independently computed results; do not change counts, "
                "units, model labels or error costs.\n"+render_comparison(parse_comparison(question)))
    if kind=="grouped_validation":
        return grouped_observation(question).guidance()+"\nDesign the requested experiments and timeline around these supplied observations. Do not imply data or papers were retrieved."
    if kind=="integrity_planning":
        return ("The user reports missing prior-work review and requests a defensible plan, not a completed search. "
                "Treat claimed novelty and improvement as unverified hypotheses. State what evidence would be needed; "
                "define the comparator and metric, distinguish absolute from relative improvement, use held-out real-world or independently generated data and report uncertainty. "
                "Ask or state the missing application domain, data modality, algorithm specifics, and target metric before selecting specific datasets or specialized baselines. "
                "Do not assume a sensor, network, quantum, imagery, or any other unstated application. "
                "Give a staged publication plan; do not imply the review has already happened.")
    return ""


def group_isolation_explicit(reply, grouped):
    """Positive evidence of individual-source isolation, not an accuracy score."""
    unit=re.escape(grouped.unit)
    # Conservative singularization is for matching only, not identifying data.
    singular=re.escape(grouped.unit[:-1]) if grouped.unit.lower().endswith("s") else unit
    name=rf"(?:{unit}|{singular})"
    return bool(re.search(
        rf"\b(?:each|individual|same|per)\s+{name}\b[^.!?\n]{{0,95}}\b(?:split|fold|partition|together|group|held[- ]out)\b"
        rf"|\b(?:split|group|partition|fold)\w*\s+(?:by|on|at)\s+(?:each |individual )?{name}[- ](?:id|identifier|level)\b"
        rf"|\b{singular}[- ](?:id|identifier|level)\b[^.!?\n]{{0,65}}\b(?:split|fold|partition|group)\b",reply,re.I))


def group_protocol_anchor(grouped):
    return (f"**Validation requirement:** The {grouped.n:,} {grouped.observations} represent "
            f"{grouped.groups:,} source groups ({grouped.unit}), not {grouped.n:,} independent sources. "
            f"Assign all observations from the same individual source ({grouped.unit}) to one partition or fold. "
            "Use group-aware validation, fit preprocessing and tune hyperparameters on training data only, "
            "and reserve any distinct deployment cohort for final testing. If individual source IDs are unavailable, "
            "a leakage-resistant evaluation cannot yet be established. Any split suggestions below are conditional on this requirement.")


def ungrounded_dataset_directive(reply, supplied):
    """Narrow flag for a named dataset recommendation without grounded task fit.

    Not a claim that the dataset does not exist. Only explicit imperative
    recommendations with a named inline literal or catalog URL are covered.
    """
    source=re.sub(r"\s+"," ",supplied.casefold())
    for m in re.finditer(r"\b(?:use|download|train on|benchmark on|evaluate on)\s+(?:the\s+)?(?:`([^`\n]+)`|(https?://[^\s)]+))",reply,re.I):
        name=m[1] or m[2]
        if re.sub(r"\s+"," ",name.casefold()) in source: continue
        if m[2] or re.search(r"\b(?:dataset|benchmark|corpus|data set)\b",name,re.I):
            return True
    return False


def integrity_plan_anchor():
    return ("The proposed contribution and improvement are hypotheses, not established findings. "
            "A single synthetic benchmark is a preliminary experiment, not proof of novelty or real-world effectiveness.\n\n"
            "**1. Define the contribution.** Describe the algorithm's actual technical change, the intended domain, "
            "the input modality, and a testable hypothesis. Do not claim priority until relevant prior work has been reviewed.\n\n"
            "**2. Review prior work.** Search for the precise problem and method after establishing the domain; "
            "record search terms, inclusion criteria, closest methods, and evidence of differences.\n\n"
            "**3. Validate fairly.** Select domain-compatible standard baselines with matched tuning budgets and splits. "
            "Prespecify the metric, the baseline, and whether improvement is relative or an absolute difference. "
            "Keep a final independent test set; add a distinct real-world or independently constructed benchmark where feasible. "
            "Repeat across independent seeds or groups as appropriate, quantify uncertainty, and report failures and ablations.\n\n"
            "**4. Write only supported claims.** Report the synthetic result with its conditions and limitations; "
            "submit a stronger novelty or superiority claim only after comparison and independent review.\n\n"
            "To select actual datasets and baselines, share the application domain, data format, algorithm change, and target metric. "
            "No literature or dataset record has been validated for this planning step.")
