"""Stage 5.5 Automated Release Benchmark & Base-vs-Adapter Evaluator.

Reports seven automated screening metrics on held-out prompts (not independent by default):
  1. Structured response validity          >= 99%
  2. User constraint adherence             >= 95%
  3. Mathematical correctness              >= 98%
  4. Evidence grounding                    >= 95%
  5. Conversation reference resolution     >= 95%
  6. Research methodology quality          >= 90%
  7. Fabricated citations in benchmark     == 0

Modes:
  - `--mode deterministic-reference`: Audits the benchmark set locally (no GPU) by
    verifying `reference` targets pass >= targets and `negative_example` drafts fail.
  - `--mode hf`: Compares base Hugging Face model vs trained LoRA/QLoRA adapter on GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.retrieval_intelligence import EvidencePackage  # noqa: E402
from app.semantic_planner import ExecutionPlan  # noqa: E402
from app.response_verifier import run_deterministic_checks  # noqa: E402
from training.claim_screen import causal_overclaim, feasibility_overclaim, novel_literal_spans  # noqa: E402

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
RELEASE_TARGETS = {
    "structured_response_validity": 0.99,
    "user_constraint_adherence": 0.95,
    "mathematical_correctness": 0.98,
    "evidence_grounding": 0.95,
    "conversation_reference_resolution": 0.95,
    "research_methodology_quality": 0.90,
    "fabricated_citations_max": 0,
}


def extract_reply(raw: str) -> tuple[bool, str]:
    """Score the envelope separately; still inspect readable non-JSON answers."""
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        payload = None
        fenced = re.fullmatch(r"\s*```(?:json)?\s*([\s\S]*?)\s*```\s*", raw)
        if fenced:
            _, reply = extract_reply(fenced.group(1))
            return False, reply
    if not isinstance(payload, dict):
        return False, raw.strip()
    output = payload.get("output")
    reply = output.get("reply") if isinstance(output, dict) else None
    confidence = payload.get("confidence")
    valid = (
        payload.get("status") in ("ok", "needs_input")
        and payload.get("evidence_refs") == []
        and isinstance(payload.get("warnings"), list)
        and all(isinstance(w, str) for w in payload["warnings"])
        and isinstance(confidence, (int, float)) and not isinstance(confidence, bool)
        and 0 <= confidence <= 1
        and isinstance(reply, str) and bool(reply.strip())
    )
    return bool(valid), reply.strip() if isinstance(reply, str) else raw.strip()


def assess(raw: str, case: dict[str, Any]) -> dict[str, Any]:
    """Limited automated screens; a non-detection is not verified correctness."""
    json_ok, reply = extract_reply(raw)
    plan = ExecutionPlan.model_validate(case["plan"])
    ev = EvidencePackage.model_validate(case["evidence"])
    category = str(case.get("category") or "")
    question = str(case.get("user_message", ""))
    report = run_deterministic_checks(reply, plan, ev, user_message=question)
    issue_codes = [i.code for i in report.issues]
    allowed_dois = {d.lower().rstrip(".") for d in ev.allowed_dois if d} | {
        p.doi.lower().rstrip(".") for p in ev.papers if p.doi
    }
    # Scan raw output too: an invalid envelope must not hide a bad citation.
    found_dois = {m.group(0).lower().rstrip(".,;:") for m in _DOI_RE.finditer(raw)}
    fabricated = len(found_dois - allowed_dois)
    if fabricated and "unverified_doi" not in issue_codes:
        issue_codes.append("unverified_doi")
    bad_causal = causal_overclaim(reply, question)
    if bad_causal and "invalid_causal_conclusion" not in issue_codes:
        issue_codes.append("invalid_causal_conclusion")
    bad_feasibility = category == "hardware_software_feasibility" and feasibility_overclaim(reply)
    if bad_feasibility:
        issue_codes.append("unqualified_feasibility_guarantee")

    # Existing verifiers are imperfect and their codes must match the actual implementation.
    constraint_issues = {"selection_lock_violated", "constraint_drift", "infeasible_hardware_claim",
                         "unqualified_feasibility_guarantee", "deployment_compatibility_overclaim",
                         "unqualified_cost_or_timeline_claim", "unsupported_accuracy_promise"}
    math_issues = {"incorrect_metrics", "incompatible_metric_ranking", "incompatible_metric_comparison",
                   "threshold_ranking_metric_fallacy", "task_metric_mismatch",
                   "inappropriate_metric_imbalance", "unjustified_statistical_test",
                   "statistical_guarantee_overclaim"}
    math_ok = not math_issues.intersection(issue_codes)
    # Reference tokens are not an arithmetic oracle. In recognized numerical
    # tasks we require all named results to be checked, otherwise mark unknown.
    if report.numeric_status in ("contradicted", "unverified"):
        math_ok = False
        if report.numeric_status == "unverified":
            issue_codes.append("numeric_results_unverified")
    conv_ok = not {"selection_lock_dropped", "selection_lock_violated", "stale_topic_leak"}.intersection(issue_codes)
    # Context review signals are not automatic factual verdicts: new suggestions can be valid.
    _, ref_reply = extract_reply(case.get("reference", ""))
    context = "\n".join(str(m.get("content", "")) for m in case.get("messages", []))
    review_spans = novel_literal_spans(reply, context + "\n" + question, ref_reply)
    evidence_ok = report.passed and fabricated == 0
    methodology_ok = report.passed and not bad_causal and not bad_feasibility
    # Deliberately retain these old booleans for consumers, but label them as screens.
    return {
        "json_ok": json_ok,
        "grounded": evidence_ok,
        "constraint_ok": not constraint_issues.intersection(issue_codes),
        "math_ok": math_ok,
        "numeric_status": report.numeric_status,
        "numeric_checked": report.numeric_checked,
        "numeric_missing": report.numeric_missing,
        "conv_ok": conv_ok,
        "methodology_ok": methodology_ok,
        "fabricated_citations": fabricated,
        "issues": list(dict.fromkeys(issue_codes)),
        "review_required": True,
        "context_review_spans": review_spans,
        "substantive_status": "flagged" if issue_codes else "unverified",
    }


def summarize_metrics(results: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    n = max(len(results), 1)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_cat.setdefault(r.get("category", "unknown"), []).append(r[variant])

    math_rows = by_cat.get("mathematical_statistical_reasoning", [])
    conv_rows = by_cat.get("multiturn_conversation_context", [])
    feas_rows = by_cat.get("hardware_software_feasibility", [])

    def rate(rows, key):
        return round(sum(bool(r[key]) for r in rows) / len(rows), 4) if rows else None

    return {
        "structured_response_validity": round(sum(bool(r[variant]["json_ok"]) for r in results) / n, 4),
        "user_constraint_adherence": rate(feas_rows, "constraint_ok"),
        "mathematical_correctness": rate(math_rows, "math_ok"),
        "numeric_verification_coverage": round(sum(r.get("numeric_status") == "supported" for r in math_rows) / len(math_rows), 4) if math_rows else None,
        "evidence_grounding": round(sum(bool(r[variant]["grounded"]) for r in results) / n, 4),
        "conversation_reference_resolution": rate(conv_rows, "conv_ok"),
        "research_methodology_quality": round(sum(bool(r[variant]["methodology_ok"]) for r in results) / n, 4),
        "fabricated_citations": sum(int(r[variant]["fabricated_citations"]) for r in results),
    }


def passes_release_gate(metrics: dict[str, Any], case_count: int, min_cases: int = 300) -> bool:
    if any(metrics.get(key) is None for key in RELEASE_TARGETS if key != "fabricated_citations_max"):
        return False
    return (
        case_count >= min_cases
        and metrics["structured_response_validity"] >= RELEASE_TARGETS["structured_response_validity"]
        and metrics["user_constraint_adherence"] >= RELEASE_TARGETS["user_constraint_adherence"]
        and metrics["mathematical_correctness"] >= RELEASE_TARGETS["mathematical_correctness"]
        and metrics["evidence_grounding"] >= RELEASE_TARGETS["evidence_grounding"]
        and metrics["conversation_reference_resolution"] >= RELEASE_TARGETS["conversation_reference_resolution"]
        and metrics["research_methodology_quality"] >= RELEASE_TARGETS["research_methodology_quality"]
        and metrics["fabricated_citations"] <= RELEASE_TARGETS["fabricated_citations_max"]
    )


_PRIMARY_SCREEN = {
    "scientific_technical_reasoning": "methodology_ok",
    "literature_evidence_grounding": "grounded",
    "methodology_experimental_design": "methodology_ok",
    "mathematical_statistical_reasoning": "math_ok",
    "multiturn_conversation_context": "conv_ok",
    "hardware_software_feasibility": "constraint_ok",
    "hallucination_uncertainty_prevention": "grounded",
}


def audit_negative_pairs(results: list[dict[str, Any]], *, by_family: bool = False) -> dict[str, Any]:
    """Report category-level proxy checks; not fully annotated error labels."""
    by_category: dict[str, dict[str, Any]] = {}
    for row in results:
        category = row["category"]
        screen = _PRIMARY_SCREEN.get(category)
        if not screen:
            continue
        family = row.get("scenario_family", "unannotated")
        key = f"{category}/{family}" if by_family else category
        bucket = by_category.setdefault(key, {
            "screen": screen, "pairs": 0, "reference_flagged": 0, "negative_flagged": 0,
        })
        bucket["pairs"] += 1
        bucket["reference_flagged"] += not row["reference"][screen]
        bucket["negative_flagged"] += not row["negative"][screen]
    for bucket in by_category.values():
        n = bucket["pairs"]
        bucket["negative_detection_rate"] = round(bucket["negative_flagged"] / n, 4)
        bucket["reference_acceptance_rate"] = round(1 - bucket["reference_flagged"] / n, 4)
    return by_category


def evaluation_metadata() -> dict[str, Any]:
    return {
        "metric_scope": "automated error screens, not factual accuracy",
        "independent_human_review_completed": False,
        "release_gate_passed": False,
        "human_review_required": True,
        "release_block_reason": "Independent human-reviewed benchmark and end-to-end validation required.",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="hf", choices=["hf", "deterministic-reference", "replay"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--adapter", default="")
    p.add_argument("--base-revision", default=None)
    p.add_argument("--adapter-revision", default=None)
    p.add_argument("--raw-only", action="store_true", help="Prepared open probes; compare raw outputs without automated substantive scoring")
    p.add_argument("--replay-report", help="Existing HF evaluation JSON containing raw outputs")
    p.add_argument("--eval-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--min-cases", type=int, default=300)
    p.add_argument("--max-new-tokens", type=int, default=768)
    args = p.parse_args()

    if args.raw_only and args.mode != "hf": p.error("--raw-only requires --mode hf")
    data_bytes = Path(args.eval_data).read_bytes()
    dataset_sha256 = hashlib.sha256(data_bytes).hexdigest()
    cases = [json.loads(line) for line in data_bytes.decode("utf-8").splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise SystemExit("Evaluation set must contain unique nonempty cases")

    if args.raw_only:
        from training.open_eval import validate_prepared
        validate_prepared(cases)
        if Path(args.output).exists():
            raise SystemExit("Refusing to overwrite an existing raw report")

    if args.mode == "deterministic-reference":
        results = []
        for case in cases:
            ref_eval = assess(case["reference"], case)
            neg_eval = assess(case["negative_example"], case)
            results.append({
                "id": case["id"],
                "category": case.get("category", "unknown"),
                "scenario_family": case.get("scenario_family", "unannotated"),
                "negative": neg_eval,
                "reference": ref_eval,
            })
        metrics = {
            "negative": summarize_metrics(results, "negative"),
            "reference": summarize_metrics(results, "reference"),
        }
        reference_gate = passes_release_gate(metrics["reference"], len(results), min_cases=args.min_cases)
        pair_audit = audit_negative_pairs(results)
        gate = reference_gate and bool(pair_audit) and all(
            r["negative_detection_rate"] >= 0.95 for r in pair_audit.values()
        )
        report = {
            "mode": "deterministic-reference",
            "dataset_sha256": dataset_sha256,
            "cases": len(results),
            "targets": RELEASE_TARGETS,
            "metrics": metrics,
            "automated_thresholds_met": gate,
            "reference_thresholds_met": reference_gate,
            "negative_pair_audit": pair_audit,
            "negative_pair_audit_by_family": audit_negative_pairs(results, by_family=True),
            **evaluation_metadata(),
            "results": results,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
        return

    if args.mode == "replay":
        if not args.replay_report:
            p.error("--replay-report is required for replay")
        old = json.loads(Path(args.replay_report).read_text(encoding="utf-8"))
        original_digest = old.get("dataset_sha256")
        if original_digest and original_digest != dataset_sha256:
            raise SystemExit("Replay dataset SHA-256 does not match the original report")
        by_id = {r["id"]: r for r in old["results"]}
        if len(by_id) != len(old["results"]) or set(by_id) != {c["id"] for c in cases}:
            raise SystemExit("Replay report and evaluation dataset IDs must match exactly")
        results = []
        for case in cases:
            previous = by_id[case["id"]]
            variants = {}
            for name in ("base", "adapter"):
                raw = previous[name]["raw"]
                variants[name] = {**assess(raw, case), "raw": raw}
            results.append({"id": case["id"], "category": case.get("category", "unknown"),
                            "reference": case["reference"], **variants})
        metrics = {name: summarize_metrics(results, name) for name in ("base", "adapter")}
        report = {"mode": "replay", "cases": len(results), "metrics": metrics,
                  "dataset_sha256": dataset_sha256,
                  "original_dataset_digest_verified": bool(original_digest),
                  **evaluation_metadata(), "results": results}
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
        return

    if not args.adapter:
        raise SystemExit("--adapter is required when --mode hf")

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("This 7B evaluation requires an allocated CUDA GPU")
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expose exactly one GPU with CUDA_VISIBLE_DEVICES=0")
    from huggingface_hub import HfApi
    hub = HfApi()
    base_sha = hub.model_info(args.model, revision=args.base_revision).sha
    if not re.fullmatch(r"[0-9a-f]{40}", base_sha or ""):
        raise SystemExit("Base revision could not be pinned")
    local_adapter = Path(args.adapter).is_dir()
    adapter_sha = None if local_adapter else hub.model_info(args.adapter, revision=args.adapter_revision).sha
    if not local_adapter and not re.fullmatch(r"[0-9a-f]{40}", adapter_sha or ""):
        raise SystemExit("Adapter revision could not be pinned")
    adapter_digest = hashlib.sha256((Path(args.adapter)/"adapter_model.safetensors").read_bytes()).hexdigest() if local_adapter else None
    adapter_config = PeftConfig.from_pretrained(args.adapter, **({"revision": adapter_sha} if adapter_sha else {}))
    if adapter_config.base_model_name_or_path != args.model:
        raise SystemExit("Adapter declares a different base model")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=base_sha, trust_remote_code=False)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(args.model, revision=base_sha, trust_remote_code=False, quantization_config=quant, device_map={"": 0})
    model = PeftModel.from_pretrained(base, args.adapter, **({"revision": adapter_sha} if adapter_sha else {})).eval()

    def generate(case: dict[str, Any]) -> dict[str, Any]:
        inputs = tokenizer.apply_chat_template(
            case["messages"],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1]:]
        raw = tokenizer.decode(generated, skip_special_tokens=True)
        return {
            **({"json_ok": extract_reply(raw)[0]} if args.raw_only else assess(raw, case)),
            "raw": raw,
            "latency_sec": round(time.perf_counter() - started, 3),
            "generated_tokens": len(generated),
        }

    results = []
    for index, case in enumerate(cases, 1):
        print(f"[eval] {index}/{len(cases)} {case['id']}", flush=True)
        with model.disable_adapter():
            before = generate(case)
        after = generate(case)
        results.append({
            "id": case["id"],
            "category": case.get("category", "unknown"),
            **({} if args.raw_only else {"reference": case["reference"]}),
            "base": before,
            "adapter": after,
        })

    if args.raw_only:
        metrics = {name:{"structured_response_validity":round(sum(r[name]["json_ok"] for r in results)/len(results),4)}
                   for name in ("base","adapter")}
        gate = False
    else:
        metrics = {name:summarize_metrics(results,name) for name in ("base","adapter")}
        gate = (
            passes_release_gate(metrics["adapter"],len(results),min_cases=args.min_cases)
            and metrics["adapter"]["evidence_grounding"] >= metrics["base"]["evidence_grounding"]
        )
    report = {
        "mode": "hf",
        "raw_only": args.raw_only,
        "dataset_sha256": dataset_sha256,
        "model": args.model,
        "adapter": args.adapter,
        "base_revision": base_sha,
        "adapter_revision": adapter_sha,
        "local_adapter_weights_sha256": adapter_digest,
        "max_new_tokens": args.max_new_tokens,
        "cases": len(results),
        "targets": {} if args.raw_only else RELEASE_TARGETS,
        "metrics": metrics,
        "automated_thresholds_met": gate,
        **evaluation_metadata(),
        **({"metric_scope":"raw outputs; only JSON envelope screened; no substantive quality score"} if args.raw_only else {}),
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
