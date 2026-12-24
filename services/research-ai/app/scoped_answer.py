"""Bounded answer contracts for supplied-data tasks with no semantic reviewer.

These are procedural explanations, not a new model, and not independent review.
For the owned experimental checkpoint we do not publish an unreviewed draft
alongside a deterministic plan. Other tasks continue through the model pipeline.
"""
from __future__ import annotations
from dataclasses import dataclass
import re
from .task_scope import grouped_observation, integrity_plan_anchor, local_task

@dataclass(frozen=True)
class ScopedAnswer:
    source: str
    reply: str
    warning: str

def grouped_protocol(question, *, timeline=None, budget=None):
    group=grouped_observation(question)
    if group is None:
        raise ValueError("Explicit source group counts required")
    lines=[
        f"Your {group.n:,} {group.observations} come from {group.groups:,} source groups ({group.unit}). "
        f"The effective number of independent sources may be much smaller than {group.n:,}; it depends on the sampling and dependence structure.",
        "**Why performance may drop:** Random observation-level splitting can put correlated samples from the same source into both training and test sets. "
        "Differences in the deployment cohort, class balance, measurement process, or labels may also contribute. "
        "These are hypotheses, not established causes.",
        f"**Validation protocol:** Assign every observation from the same individual source ({group.unit}) to one partition or fold, using a stable source ID. "
        "If source IDs are missing, recover them before claiming leakage-resistant validation. Deduplicate before splitting; use grouped folds, "
        "check class coverage in each fold, fit preprocessing and choose hyperparameters only on training folds. "
        "If there is a separate deployment cohort, lock it for one final evaluation. Report the originally requested or reported metric consistently; "
        "if this is classification, add class-wise recall, macro-F1 and a confusion matrix where appropriate. "
        "Report uncertainty at the source-group level, not by treating correlated observations as independent.",
        "**Three experiments:**\n"
        "1. Compare the original random split against source-grouped validation with the same model, data version and metric. "
        "Only use the random split to diagnose optimism, never as the primary result.\n"
        "2. Compare a simple, task-appropriate baseline against the existing model using exactly the same grouped folds and preprocessing. "
        "Record class counts, failed runs and compute cost; avoid selecting a specialized architecture until the input and labels are understood.\n"
        "3. Within development data, inspect errors by available source and acquisition attributes to investigate shift. "
        "After freezing the method and metric, evaluate on the untouched deployment cohort, if available. "
        "Do not tune on that final result; report limitations if no independent cohort exists.",
    ]
    if timeline:
        # A four-week schedule is a direct allocation, not a promise. Other
        # deadlines get relative phases, without inventing a duration.
        four=bool(re.fullmatch(r"(?:four|4)\s+weeks?",timeline.strip(),re.I))
        steps=("Week 1: recover source IDs, audit duplicates and labels, freeze split protocol.\n"
               "Week 2: reproduce the original method and run a low-compute baseline.\n"
               "Week 3: run grouped experiments and development-only shift analysis.\n"
               "Week 4: freeze choices, evaluate the final cohort if available, report uncertainty and limitations."
               if four else
               "First: audit IDs, duplicates and labels and freeze the protocol. "
               "Next: reproduce and compare the baseline on grouped folds. Then: investigate shift on development data. "
               "Finally: freeze the method and report the untouched evaluation and uncertainty.")
        lines.append("**Estimated schedule within the stated deadline:**\n"+steps)
    if budget:
        lines.append("Stay within the stated budget. Reuse the existing data and model; cache features, use small validation runs, "
                     "and reduce experimental breadth rather than compromising the held-out split. "
                     "Any new external data access or collection is conditional on permission, availability and cost.")
    lines.append("Before choosing specialized methods, confirm the unit IDs, label distribution, input representation and whether the external cohort has already been used for tuning.")
    return "\n\n".join(lines)

def bounded_owned_answer(question, *, timeline=None, budget=None):
    """Always withhold unreviewed free-form drafts in these two narrow scopes.

    This is a deliberate conservative product decision. It does not establish
    semantic correctness on other tasks or claim model intelligence improved.
    Explicit literature requests are excluded by local_task().
    """
    scope=local_task(question)
    if scope=="grouped_validation":
        return ScopedAnswer("deterministic_group_protocol",grouped_protocol(question,timeline=timeline,budget=budget),
            "The unreviewed model draft was withheld to avoid conflicting guidance on individual-source isolation; returned a bounded validation plan instead.")
    if scope=="integrity_planning":
        reply=integrity_plan_anchor().replace(
            "A single synthetic benchmark is a preliminary experiment, not proof of novelty or real-world effectiveness.",
            "If current evidence is limited to a synthetic benchmark, it is preliminary, not proof of novelty or real-world effectiveness.")
        reply=reply.replace("Prespecify the metric, the baseline, and whether improvement is relative or an absolute difference.",
            "Prespecify the metric, the baseline, and whether improvement is relative or an absolute difference. Treat the proposed percentage as a hypothesis, not a target to force; report ties, negative findings, and uncertainty.")
        return ScopedAnswer("deterministic_integrity_plan",reply,
            "The unreviewed model draft was withheld because task-specific recommendations were not grounded through independent review. Returned a conditional planning scaffold; actual dataset suitability and novelty remain unverified.")
    return None
