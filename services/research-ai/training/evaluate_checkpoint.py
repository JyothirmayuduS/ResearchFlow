"""Compare a base and adapter on the exact same unseen prompts, with raw outputs.

Run on the same free GPU after training. This is a machine gate, not a claim
of academic answer quality; a human must still score the saved paired outputs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.retrieval_intelligence import EvidencePackage
from app.semantic_planner import ExecutionPlan
from app.response_verifier import run_deterministic_checks


def assess(raw: str, case: dict) -> dict:
    """Strict JSON; do not let markdown normalization or repair mask model failures."""
    try:
        payload = json.loads(raw)
        assert isinstance(payload, dict)
        assert payload.get("status") in {"ok", "needs_input"}
        assert isinstance(payload.get("evidence_refs"), list) and payload["evidence_refs"] == []
        assert isinstance(payload.get("warnings"), list) and all(isinstance(w, str) for w in payload["warnings"])
        assert isinstance(payload.get("confidence"), (int, float)) and not isinstance(payload["confidence"], bool) and 0 <= payload["confidence"] <= 1
        assert isinstance(payload.get("output"), dict)
        reply = payload["output"]["reply"]
        assert isinstance(reply, str) and reply.strip()
    except (ValueError, AssertionError, KeyError, TypeError):
        return {"json_ok": False, "grounded": False, "issues": ["invalid_envelope"]}
    report = run_deterministic_checks(reply, ExecutionPlan.model_validate(case["plan"]), EvidencePackage.model_validate(case["evidence"]))
    return {"json_ok": True, "grounded": report.passed, "issues": [i.code for i in report.issues]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=768)
    args = p.parse_args()
    cases = [json.loads(line) for line in Path(args.eval_data).read_text().splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise SystemExit("Evaluation set must contain unique nonempty cases")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available():
        raise SystemExit("This 7B evaluation requires an allocated CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant, device_map="auto")
    model = PeftModel.from_pretrained(base, args.adapter).eval()

    def generate(case):
        inputs = tokenizer.apply_chat_template(case["messages"], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt").to(model.device)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.eos_token_id)
        generated = output[0][inputs["input_ids"].shape[-1]:]
        raw = tokenizer.decode(generated, skip_special_tokens=True)
        return {**assess(raw, case), "raw": raw, "latency_sec": round(time.perf_counter()-started, 3), "generated_tokens": len(generated)}

    results = []
    for case in cases:
        with model.disable_adapter():
            before = generate(case)
        after = generate(case)
        results.append({"id": case["id"], "reference": case["reference"], "base": before, "adapter": after})
    metrics = {variant: {k: sum(bool(r[variant][k]) for r in results)/len(results) for k in ("json_ok", "grounded")} for variant in ("base", "adapter")}
    # Minimum blocking safety gate; cannot promote a tiny sample or independent
    # machine checks alone. Review the paired outputs before promotion.
    gate = (len(results) >= 100 and metrics["adapter"]["json_ok"] == 1.0 and metrics["adapter"]["grounded"] >= .95
            and metrics["adapter"]["grounded"] >= metrics["base"]["grounded"])
    report = {"model": args.model, "adapter": args.adapter, "cases": len(results), "metrics": metrics,
              "machine_gate_passed": gate, "human_review_required": True, "results": results}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
