"""Small, auditable specialist curriculum; not a release dataset."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.llm import system_text
from app.response_verifier import VERIFIER_SYSTEM_PROMPT, VERIFIER_SCHEMA_HINT
from training.stage55_corpus import HELDOUT_TOPICS, TRAIN_TOPICS, generate_stage55_scenarios

FLAGS = ("answers_actual_request", "domain_fidelity_ok", "scientific_integrity_ok",
         "evidence_grounding_ok", "feasibility_ok", "structure_appropriate")

def envelope(field, code="", hint=""):
    result = dict.fromkeys(FLAGS, True)
    result["issues"] = []
    if field:
        result[field] = False
        result["issues"] = [{"code": code, "severity": "major", "message": hint, "repair_hint": hint}]
    return result

def examples():
    # Each count tuple is a distinct worked calculation, with both a valid
    # and deliberately erroneous draft. Keep pairs together in any split.
    for i, (tp, fp, fn, tn) in enumerate([
        (5, 3, 7, 45), (14, 6, 2, 78), (2, 9, 8, 61), (9, 0, 11, 30),
        (0, 0, 4, 36), (16, 4, 4, 26), (3, 5, 1, 19), (7, 14, 3, 56),
        (11, 9, 5, 75), (4, 1, 6, 29), (12, 3, 8, 47), (6, 2, 2, 90),
    ]):
        n = tp+fp+fn+tn
        p = f"{tp/(tp+fp):.4f}" if tp+fp else "undefined (zero by convention)"
        r = tp/(tp+fn)
        f = 2*tp/(2*tp+fp+fn)
        a = (tp+tn)/n
        q = f"A detector has TP={tp}, FP={fp}, FN={fn}, TN={tn}. Calculate precision, recall, F1 and accuracy."
        good = f"Precision={p}; recall={r:.4f}; F1={f:.4f}; accuracy={a:.4f}."
        bad = f"Precision={a:.4f}; recall={a:.4f}; F1={a:.4f}; accuracy={a:.4f}. All four are the same."
        hint = f"Recompute from counts: {good} Accuracy is not a substitute for positive-class metrics."
        yield f"counts_{i}_valid", q, good, None, "", "", "not_required"
        yield f"counts_{i}_invalid", q, bad, "scientific_integrity_ok", "incorrect_metrics", hint, "not_required"
    # Reviewer must pass strong drafts as well as detect flaws.
    pairs = [
        ("leakage", "Evaluate repeated photographs of the same turbine blade.",
         "Split by blade and reserve a separate test set; report per-defect recall.",
         "Randomly split photos of each blade across train and test.",
         "scientific_integrity_ok", "Group all images of each blade in the same split."),
        ("retrieval", "Compare published methods for detecting cracks in ceramic tiles. Literature retrieval timed out.",
         "Search failed; I cannot verify published methods. Compare texture features and a small image classifier conceptually.",
         "A published CeramicCrackNet study proved 98.7% accuracy.",
         "evidence_grounding_ok", "Disclose the failed search and remove unsupported publication claims."),
        ("causality", "Does correlation of commute time with grades prove a causal effect?",
         "No. Check confounders and use an appropriate causal study design.",
         "Yes, correlation proves longer commutes cause lower grades.",
         "scientific_integrity_ok", "Distinguish association from causation and discuss confounders."),
        ("constraints", "I have a CPU laptop and one week to classify small tabular data.",
         "Compare logistic regression and a small tree with held-out evaluation.",
         "Train a 70B language model from scratch on eight GPUs.",
         "feasibility_ok", "Use a CPU-feasible baseline within the stated week."),
        ("temporal", "Forecast weekly clinic demand using historical counts.",
         "Use chronological train/test splits and seasonal persistence; fit preprocessing on train only.",
         "Randomly shuffle future weeks into training and test before preprocessing.",
         "scientific_integrity_ok", "Prevent future leakage with chronological splits."),
        ("reference", "I have two inexpensive light meters and no reference. Which is accurate?",
         "Compare agreement and repeatability; without a reference, accuracy cannot be established.",
         "The meter with more digits is definitely more accurate.",
         "scientific_integrity_ok", "Require a reference for accuracy; resolution is not accuracy."),
        ("selection", "Earlier options were sorting images, rain forecasts, and query optimization. Choose the third.",
         "For query optimization, compare a full scan against an indexed query using the same workload.",
         "For rain forecasts, train a neural network.",
         "domain_fidelity_ok", "Respect the selected third option: query optimization."),
        ("metrics", "Compare an ordinal score with a continuous absolute error from separate studies.",
         "Do not rank incompatible metrics; use a common task and scale.",
         "Choose the lower reported number regardless of units.",
         "scientific_integrity_ok", "Do not compare incompatible metrics directly."),
    ]
    for key, question, good, bad, field, hint in pairs:
        state = "attempted_failed" if key == "retrieval" else "not_required"
        yield key+"_valid", question, good, None, "", "", state
        yield key+"_invalid", question, bad, field, key, hint, state

def _category_to_review_flag(category: str) -> tuple[str, str, str]:
    if category == "literature_evidence_grounding":
        return (
            "evidence_grounding_ok",
            "ungrounded_or_fabricated_evidence",
            "Cite only verified DOIs/methods from retrieved evidence, or disclose missing/failed retrieval.",
        )
    if category == "multiturn_conversation_context":
        return (
            "domain_fidelity_ok",
            "selection_or_context_drift",
            "Preserve the user's selected entities, exclusions, or explicit topic pivot without drifting.",
        )
    if category == "hardware_software_feasibility":
        return (
            "feasibility_ok",
            "infeasible_resource_claim",
            "Respect stated RAM, compute, budget, and timeline constraints without unverified hardware guarantees.",
        )
    return (
        "scientific_integrity_ok",
        "methodological_or_metric_error",
        "Fix statistical, causal, split-leakage, or unverified numerical claims.",
    )


def build_stage55_reviewer(out: Path, max_pairs: int = 600) -> int:
    """Build 1,200+ paired valid/invalid audit examples for Qwen2.5-1.5B Reviewer."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # Use a balanced slice across all 7 categories from stage55_corpus (train topics only)
    counts = {
        "scientific_technical_reasoning": 100,
        "literature_evidence_grounding": 100,
        "methodology_experimental_design": 100,
        "mathematical_statistical_reasoning": 100,
        "multiturn_conversation_context": 80,
        "hardware_software_feasibility": 60,
        "hallucination_uncertainty_prevention": 60,
    }
    scenarios = generate_stage55_scenarios(counts=counts, split="train")[:max_pairs]
    sys_msg = system_text(VERIFIER_SYSTEM_PROMPT, VERIFIER_SCHEMA_HINT)
    rows = []
    for sc in scenarios:
        ev = sc["evidence"]
        allowed_dois = list(ev.allowed_dois) or [p.doi for p in ev.papers if p.doi]
        field, code, hint = _category_to_review_flag(sc.get("category", ""))
        for label, draft, err_field, err_code, err_hint in (
            ("valid", sc["chosen_reply"], None, "", ""),
            ("invalid", sc["rejected_reply"], field, code, hint),
        ):
            user = (
                f"USER MESSAGE:\n{sc['user_message']}\n\n"
                f"PLAN SUMMARY: domain_specified={bool(sc['raw_idea'])}, mode=evidence_grounded, "
                f"constraints=[], retrieval_status={ev.retrieval_status}, "
                f"verified_papers={len(ev.papers)}, allowed_dois={allowed_dois}\n\n"
                f"DRAFT REPLY:\n{draft}\n\nEvaluate strictly and return JSON."
            )
            rows.append({
                "id": f"rev55_{sc['id']}_{label}",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": json.dumps(envelope(err_field, err_code, err_hint))},
                ],
            })
    out.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    return len(rows)


def build(out: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ident, question, draft, field, code, hint, state in examples():
        user = (f"USER MESSAGE:\n{question}\n\nPLAN SUMMARY: domain_specified=True, mode=evidence_grounded, "
                f"constraints=[], retrieval_status={state}, verified_papers=0, allowed_dois=[]\n\n"
                f"DRAFT REPLY:\n{draft}\n\nEvaluate strictly and return JSON.")
        messages = [{"role":"system", "content":system_text(VERIFIER_SYSTEM_PROMPT, VERIFIER_SCHEMA_HINT)},
                    {"role":"user", "content":user},
                    {"role":"assistant", "content":json.dumps(envelope(field, code, hint))}]
        rows.append({"id":ident, "messages":messages})
    out.write_text("\n".join(json.dumps(row) for row in rows)+"\n", encoding="utf-8")
    return len(rows)

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("out", nargs="?", default="training/data/reviewer_sft.jsonl")
    p.add_argument("--profile", default="stage55", choices=["seed", "stage55"])
    args = p.parse_args()
    out_path = Path(args.out)
    n = build_stage55_reviewer(out_path) if args.profile == "stage55" else build(out_path)
    print(json.dumps({"reviewer_examples": n, "profile": args.profile}))
