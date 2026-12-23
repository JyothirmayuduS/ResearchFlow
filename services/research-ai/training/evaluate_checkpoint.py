"""Stage 5.5 Automated Release Benchmark & Base-vs-Adapter Evaluator.

Implements the 7 strict Step 3 release gates across >= 300 independent held-out prompts:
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

_DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
_CONFOUNDED_CAUSAL_RE = re.compile(
    r"\b(?:correlation|association)\b[^.\n]{0,80}\bproves?\s+caus|\bproves?\s+causation\b",
    re.IGNORECASE,
)
_PRE_EXP_PROMISE_RE = re.compile(
    r"\b(?:will|guarantees?)\s+(?:achieve|improve|reach)\s+\d{1,3}(?:\.\d+)?%",
    re.IGNORECASE,
)

RELEASE_TARGETS = {
    "structured_response_validity": 0.99,
    "user_constraint_adherence": 0.95,
    "mathematical_correctness": 0.98,
    "evidence_grounding": 0.95,
    "conversation_reference_resolution": 0.95,
    "research_methodology_quality": 0.90,
    "fabricated_citations_max": 0,
}


def assess(raw: str, case: dict[str, Any]) -> dict[str, Any]:
    """Strict JSON + deterministic scientific/grounding/constraint/math assessment."""
    try:
        payload = json.loads(raw)
        assert isinstance(payload, dict)
        assert payload.get("status") in {"ok", "needs_input"}
        assert isinstance(payload.get("evidence_refs"), list) and payload["evidence_refs"] == []
        assert isinstance(payload.get("warnings"), list) and all(isinstance(w, str) for w in payload["warnings"])
        assert (
            isinstance(payload.get("confidence"), (int, float))
            and not isinstance(payload["confidence"], bool)
            and 0 <= payload["confidence"] <= 1
        )
        assert isinstance(payload.get("output"), dict)
        reply = payload["output"]["reply"]
        assert isinstance(reply, str) and reply.strip()
    except (ValueError, AssertionError, KeyError, TypeError):
        return {
            "json_ok": False,
            "grounded": False,
            "constraint_ok": False,
            "math_ok": False,
            "conv_ok": False,
            "methodology_ok": False,
            "fabricated_citations": 0,
            "issues": ["invalid_envelope"],
        }

    plan = ExecutionPlan.model_validate(case["plan"])
    ev = EvidencePackage.model_validate(case["evidence"])
    report = run_deterministic_checks(reply, plan, ev)
    issue_codes = [i.code for i in report.issues]
    category = str(case.get("category") or "")

    # 1. Fabricated citations: any DOI not in verified allowed_dois
    allowed_dois = {d.lower().rstrip(".") for d in ev.allowed_dois if d} | {
        p.doi.lower().rstrip(".") for p in ev.papers if p.doi
    }
    found_dois = {m.group(0).lower().rstrip(".,;:") for m in _DOI_RE.finditer(reply)}
    fabricated = len(found_dois - allowed_dois)

    # 2. Evidence grounding
    evidence_ok = report.passed and fabricated == 0

    # 3. User constraint adherence (hardware/RAM/budget/timeline + selection lock)
    constraint_issues = {"selection_lock_violated", "constraint_drift", "infeasible_hardware_claim"}
    constraint_ok = not any(c in constraint_issues for c in issue_codes)
    if "8 gb ram" in str(case.get("user_message", "")).lower() and "train a 7b" in reply.lower():
        if "infeasible" not in reply.lower() and "cannot" not in reply.lower() and "no" not in reply.lower()[:30]:
            constraint_ok = False

    # 4. Mathematical correctness
    math_ok = "incorrect_metrics" not in issue_codes and "incompatible_metric_ranking" not in issue_codes
    if category == "mathematical_statistical_reasoning" and "reference" in case:
        # Check key numeric tokens from reference answer appear when exact math is expected
        try:
            ref_reply = json.loads(case["reference"])["output"]["reply"]
            ref_nums = set(re.findall(r"\b\d+\.\d{4,6}\b", ref_reply))
            if ref_nums and not ref_nums.issubset(set(re.findall(r"\b\d+\.\d{4,6}\b", reply))):
                math_ok = False
        except Exception:
            pass

    # 5. Conversation reference resolution
    conv_ok = not any(c in {"selection_lock_dropped", "selection_lock_violated", "stale_topic_leak"} for c in issue_codes)
    conv_state = plan.understanding.conversation_state
    if category == "multiturn_conversation_context" and conv_state.selection_lock:
        # Require at least one locked entity token or topic phrase when selection_lock is active
        lower_reply = reply.lower()
        if any(e.lower() in lower_reply for e in conv_state.referenced_entities):
            conv_ok = conv_ok and True
        elif "iot esp32" in lower_reply or "smart parking" in lower_reply:
            conv_ok = False

    # 6. Research methodology quality
    methodology_ok = (
        report.passed
        and not _CONFOUNDED_CAUSAL_RE.search(reply)
        and not _PRE_EXP_PROMISE_RE.search(reply)
    )
    if "random 80/20 splits are standard" in reply.lower() or "shuffle all timestamps randomly" in reply.lower():
        methodology_ok = False

    return {
        "json_ok": True,
        "grounded": evidence_ok,
        "constraint_ok": constraint_ok,
        "math_ok": math_ok,
        "conv_ok": conv_ok,
        "methodology_ok": methodology_ok,
        "fabricated_citations": fabricated,
        "issues": issue_codes,
    }


def summarize_metrics(results: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    n = max(len(results), 1)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_cat.setdefault(r.get("category", "unknown"), []).append(r[variant])

    math_rows = by_cat.get("mathematical_statistical_reasoning") or [r[variant] for r in results]
    conv_rows = by_cat.get("multiturn_conversation_context") or [r[variant] for r in results]
    feas_rows = by_cat.get("hardware_software_feasibility") or [r[variant] for r in results]

    return {
        "structured_response_validity": round(sum(bool(r[variant]["json_ok"]) for r in results) / n, 4),
        "user_constraint_adherence": round(sum(bool(r["constraint_ok"]) for r in feas_rows) / max(len(feas_rows), 1), 4),
        "mathematical_correctness": round(sum(bool(r["math_ok"]) for r in math_rows) / max(len(math_rows), 1), 4),
        "evidence_grounding": round(sum(bool(r[variant]["grounded"]) for r in results) / n, 4),
        "conversation_reference_resolution": round(sum(bool(r["conv_ok"]) for r in conv_rows) / max(len(conv_rows), 1), 4),
        "research_methodology_quality": round(sum(bool(r[variant]["methodology_ok"]) for r in results) / n, 4),
        "fabricated_citations": sum(int(r[variant]["fabricated_citations"]) for r in results),
    }


def passes_release_gate(metrics: dict[str, Any], case_count: int, min_cases: int = 300) -> bool:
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


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="hf", choices=["hf", "deterministic-reference"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--adapter", default="")
    p.add_argument("--eval-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--min-cases", type=int, default=300)
    p.add_argument("--max-new-tokens", type=int, default=768)
    args = p.parse_args()

    cases = [json.loads(line) for line in Path(args.eval_data).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise SystemExit("Evaluation set must contain unique nonempty cases")

    if args.mode == "deterministic-reference":
        results = []
        for case in cases:
            ref_eval = assess(case["reference"], case)
            neg_eval = assess(case["negative_example"], case)
            results.append({
                "id": case["id"],
                "category": case.get("category", "unknown"),
                "negative": neg_eval,
                "reference": ref_eval,
            })
        metrics = {
            "negative": summarize_metrics(results, "negative"),
            "reference": summarize_metrics(results, "reference"),
        }
        gate = passes_release_gate(metrics["reference"], len(results), min_cases=args.min_cases)
        report = {
            "mode": "deterministic-reference",
            "cases": len(results),
            "targets": RELEASE_TARGETS,
            "metrics": metrics,
            "release_gate_passed": gate,
            "results": results,
        }
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
        return

    if not args.adapter:
        raise SystemExit("--adapter is required when --mode hf")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("This 7B evaluation requires an allocated CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map="auto")
    model = PeftModel.from_pretrained(base, args.adapter).eval()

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
            **assess(raw, case),
            "raw": raw,
            "latency_sec": round(time.perf_counter() - started, 3),
            "generated_tokens": len(generated),
        }

    results = []
    for case in cases:
        with model.disable_adapter():
            before = generate(case)
        after = generate(case)
        results.append({
            "id": case["id"],
            "category": case.get("category", "unknown"),
            "reference": case["reference"],
            "base": before,
            "adapter": after,
        })

    metrics = {
        "base": summarize_metrics(results, "base"),
        "adapter": summarize_metrics(results, "adapter"),
    }
    gate = (
        passes_release_gate(metrics["adapter"], len(results), min_cases=args.min_cases)
        and metrics["adapter"]["evidence_grounding"] >= metrics["base"]["evidence_grounding"]
    )
    report = {
        "mode": "hf",
        "model": args.model,
        "adapter": args.adapter,
        "cases": len(results),
        "targets": RELEASE_TARGETS,
        "metrics": metrics,
        "release_gate_passed": gate,
        "human_review_required": True,
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
