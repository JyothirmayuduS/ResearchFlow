"""Build verified SFT and DPO training datasets for ResearchFlow's Hugging Face model.

Every `chosen` / SFT target is validated against `run_deterministic_checks()` so
no ungrounded metrics, unverified DOIs, or dropped selection locks enter training.

Usage:
    /opt/homebrew/bin/python3.13 training/build_dataset.py --out-dir training/data
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.adaptive_prompts import build_adaptive_prompts  # noqa: E402
from app.conversation_memory import (  # noqa: E402
    build_conversation_memory,
    format_conversation_memory_for_prompt,
    resolve_references,
)
from app.response_verifier import run_deterministic_checks  # noqa: E402
from app.retrieval_intelligence import EvaluatedPaper, EvidencePackage  # noqa: E402
from app.semantic_planner import build_deterministic_plan  # noqa: E402


def _as_json_reply(reply: str, evidence_refs: list[str] | None = None, warnings: list[str] | None = None) -> str:
    return json.dumps(
        {
            "status": "ok",
            "evidence_refs": evidence_refs or [],
            "warnings": warnings or [],
            "confidence": 0.78,
            "output": {"reply": reply},
        },
        ensure_ascii=False,
    )


def _seed_scenarios() -> list[dict[str, Any]]:
    """Curated, domain-diverse training scenarios covering all ResearchFlow invariants."""
    return [
        # 1. Unspecified domain exploratory ideas (never invent a single domain or fake metrics)
        {
            "id": "exploratory_unspecified_btech",
            "user_message": "hi give me best paper ideas for my btech final year so that i can improve the existing ones with better accurcy and all",
            "raw_idea": "",
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="skipped_no_topic"),
            "chosen_reply": (
                "Because you haven't specified a research field yet, here are 4 distinct, feasible "
                "candidate directions across different areas (these are **candidate directions**, not "
                "verified novelty claims — prior literature must be checked once you choose one):\n\n"
                "### 1. Software Engineering — Automated Flaky Test Triage\n"
                "- **Concrete bottleneck:** CI pipelines waste compute rerunning non-deterministic tests.\n"
                "- **Testable hypothesis:** Execution-history features may rank flaky failures better than a fixed rerun-rate threshold.\n"
                "- **Baseline vs metric:** Compare rerun-rate threshold against a lightweight tabular classifier using PR-AUC (accuracy misleads because most tests are stable).\n\n"
                "### 2. Document Processing — Table Structure Error Detection\n"
                "- **Concrete bottleneck:** PDF table extractors silently misalign merged cells.\n"
                "- **Testable hypothesis:** Structural consistency checks combined with a small verifier model may reduce silent extraction errors.\n"
                "- **Baseline vs metric:** Compare rule-based extraction alone vs rule + verifier on field-level F1.\n\n"
                "### 3. Energy Time Series — Building Load Forecasting\n"
                "- **Concrete bottleneck:** Static models degrade during unusual weather or occupancy shifts.\n"
                "- **Testable hypothesis:** Calendar- and weather-aware residual models may reduce forecast error over seasonal naive persistence.\n"
                "- **Baseline vs metric:** Seasonal naive baseline vs regularized regression on time-blocked splits using MAE and RMSE.\n\n"
                "### 4. Computer Vision — Calibration Under Distribution Shift\n"
                "- **Concrete bottleneck:** Standard classifiers become overconfident on corrupted or shifted inputs.\n"
                "- **Testable hypothesis:** Simple temperature scaling and targeted augmentation may improve reliability without larger backbones.\n"
                "- **Baseline vs metric:** Uncalibrated pretrained baseline vs calibrated model measured by Expected Calibration Error (ECE) and macro-F1.\n\n"
                "Which field interests you most, and what constraints apply (timeline, laptop/GPU, data access)?"
            ),
            "rejected_reply": (
                "## Medical Simulation Study\n"
                "You will achieve 96% accuracy by recruiting 200 medical students.\n"
                "## Verified literature\n| Paper | DOI |\n| --- | --- |\n| Fake Study | 10.9999/fake |\n"
            ),
        },
        # 2. Honest abstention when retrieval returns 0 verified papers (zero fabricated decimals!)
        {
            "id": "empty_retrieval_whale_acoustics",
            "user_message": "Compare published methods for underwater acoustic whale vocalization detection, including datasets, evaluation metrics, limitations, and a realistic baseline I can run on an 8 GB RAM laptop in 4 weeks.",
            "raw_idea": "Underwater acoustic whale vocalization detection",
            "history": [],
            "evidence": EvidencePackage(
                retrieval_executed=True,
                retrieval_status="completed_empty",
                queries_used=["underwater acoustic whale vocalization detection"],
            ),
            "chosen_reply": (
                "External literature search ran for underwater acoustic whale vocalization detection, "
                "but **no verified papers passed relevance filtering** in this turn, so I will not invent "
                "paper citations, DOIs, or reported precision/recall/F1 scores.\n\n"
                "### Method Families & Trade-offs (Conceptual Comparison)\n"
                "| Method Family | Typical Input | Key Strengths | Practical Limitations (8 GB RAM) |\n"
                "| --- | --- | --- | --- |\n"
                "| Classical features + SVM / Random Forest | MFCCs or summary spectral stats | Fast CPU training, low RAM | Sensitive to vessel noise; weaker temporal context |\n"
                "| Compact 2D CNN | Log-mel spectrogram patches | Learns local time-frequency patterns | Needs careful class-imbalance handling |\n"
                "| Pretrained audio backbones | Spectrograms / waveforms | Strong representations | Training often exceeds 8 GB RAM without freezing layers |\n\n"
                "### Realistic 4-Week Baseline (8 GB RAM Laptop)\n"
                "- **Baseline:** Feature extraction (librosa log-mel summaries) + class-weighted Logistic Regression or Random Forest, followed by a compact 2-layer CNN streamed in small batches.\n"
                "- **Metrics:** Use **PR-AUC** and minority-class **F1** (whale calls are sparse compared to background noise, so plain accuracy is misleading).\n"
                "- **Validation:** Split by recording deployment/site or time block to avoid temporal leakage.\n"
                "- **Next check:** Verify a public bioacoustics archive's exact license and hydrophone sampling rate before downloading."
            ),
            "rejected_reply": (
                "| MFCC + SVM | Precision ≈ 0.80, Recall ≈ 0.75 |\n"
                "| ResNet-50 | F1 ≈ 0.89 |\n"
                "Download the WhaleSong dataset (≈ 10 GB compressed)."
            ),
        },
        # 3. Evidence-grounded turn preserving method=unknown (never swap onto Random Forest)
        {
            "id": "grounded_evidence_preserve_unknown_method",
            "user_message": "Which papers study predicting student adaptation levels in online education and what metrics did they report?",
            "raw_idea": "Predicting student adaptation levels in online education",
            "history": [],
            "evidence": EvidencePackage(
                retrieval_executed=True,
                retrieval_status="completed_with_evidence",
                queries_used=["student adaptation levels online education"],
                papers=[
                    EvaluatedPaper(
                        source_id="10.54254/2753-7048/40/20240691",
                        title="Comparison and Analysis of Multiple Machine Learning Algorithms for Predicting Student Adaptation Levels in Online Education",
                        year=2024,
                        doi="10.54254/2753-7048/40/20240691",
                        extracted_methods=["Random Forest", "XGBoost", "Logistic Regression"],
                        extracted_results=[
                            {
                                "method": "unknown",
                                "metric": "accuracy",
                                "value": "89.6",
                                "unit": "%",
                                "dataset": "unknown",
                                "protocol": "unknown",
                                "relationship_confidence": "low",
                            }
                        ],
                        abstract="After comparing logistic regression, k-NN, and random forest models, accuracy reached 89.6%.",
                    )
                ],
                allowed_dois=["10.54254/2753-7048/40/20240691"],
                rejected_dois=["10.1038/s41406-023-0943-9"],
                rejected_titles=["Calling all final year dental students!"],
            ),
            "chosen_reply": (
                "One verified paper was retrieved for this topic:\n\n"
                "- **Comparison and Analysis of Multiple Machine Learning Algorithms for Predicting Student Adaptation Levels in Online Education** (2024), "
                "DOI: `10.54254/2753-7048/40/20240691`\n"
                "  - **Methods mentioned in abstract (inventory):** Random Forest, XGBoost, Logistic Regression\n"
                "  - **Extracted abstract metric:** `accuracy = 89.6 %` (`method=unknown` — the abstract snippet does not unambiguously bind 89.6% to a single model, and dataset/validation split are `unknown`; verify the full text before attributing 89.6% to Random Forest).\n\n"
                "Next step: check the full text to confirm which model produced 89.6% and whether student-level held-out splits were used."
            ),
            "rejected_reply": (
                "Random Forest hits 89.6% accuracy on this benchmark.\n"
                "Also see Calling all final year dental students! (10.1038/s41406-023-0943-9)."
            ),
        },
        # 4. Multi-turn shortlisting preserving exact candidate set (never substitute unrelated ideas)
        {
            "id": "multiturn_shortlist_four_ideas",
            "user_message": "Shortlist two from these four ideas based on feasibility on an 8 GB RAM laptop in 6 weeks.",
            "raw_idea": "Give me 4 BTech project ideas",
            "history": [
                {"role": "user", "content": "Give me 4 BTech project ideas"},
                {
                    "role": "assistant",
                    "content": (
                        "1. **Low-light object detection** — improving detection under low illumination.\n"
                        "2. **Code-mixed sentiment classification** — bilingual social text.\n"
                        "3. **Electricity demand forecasting** — short-term grid load prediction.\n"
                        "4. **Graph-based recommendation systems** — user-item interaction graphs."
                    ),
                },
            ],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": (
                "Evaluating strictly the four candidates from your list under an **8 GB RAM laptop** and **6-week** constraint:\n\n"
                "### Shortlisted Top 2\n"
                "1. **Electricity demand forecasting** — Best feasibility: tabular time-series models (ridge regression, LightGBM) train in minutes on CPU within 8 GB RAM, and time-blocked validation is straightforward.\n"
                "2. **Code-mixed sentiment classification** — Good feasibility: TF-IDF + linear/tree baselines run fast on CPU, and compact multilingual encoders can be fine-tuned via free notebook GPUs if needed.\n\n"
                "### Why the Other Two Were Not Shortlisted\n"
                "- **Low-light object detection:** Training modern object detectors on high-resolution images is heavy for an 8 GB RAM CPU-only laptop.\n"
                "- **Graph-based recommendation systems:** Large user-item graph batching and negative sampling add engineering overhead within a 6-week window.\n\n"
                "Which of the two shortlisted options (**Electricity demand forecasting** or **Code-mixed sentiment classification**) would you like to turn into a baseline + evaluation plan?"
            ),
            "rejected_reply": (
                "Here are two great IoT options: ESP32 Industrial Anomaly Detection and PM2.5 Air Quality Calibration."
            ),
        },
        # 5. Scientific reasoning: threshold tuning vs PR-AUC
        {
            "id": "scientific_reasoning_pr_auc_threshold",
            "user_message": "Can I improve my model's PR-AUC by tuning the classification threshold?",
            "raw_idea": "Imbalanced fraud detection",
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": (
                "No — changing the classification threshold **does not** improve PR-AUC (or ROC-AUC) when your model's predicted probabilities/scores remain unchanged.\n\n"
                "- **What threshold tuning changes:** It moves your operating point along the existing precision-recall curve, trading precision for recall (and changing F1 at that threshold).\n"
                "- **What improves PR-AUC:** Improving the **ranking quality** of the continuous scores themselves — through better features, class-sensitive loss/weighting, or stronger model calibration.\n\n"
                "Choose a threshold on a validation split to match your false-positive vs false-negative cost, and report PR-AUC separately to evaluate score ranking."
            ),
            "rejected_reply": (
                "Yes, tuning the classification threshold will directly improve PR-AUC significantly."
            ),
        },
        # 6. Technical compatibility honesty (export != guaranteed deployment)
        {
            "id": "technical_compatibility_deployment_honesty",
            "user_message": "If I export my PyTorch model to ONNX, will it deploy seamlessly on an edge microcontroller?",
            "raw_idea": "Edge model deployment",
            "history": [],
            "evidence": EvidencePackage(retrieval_executed=False, retrieval_status="not_required"),
            "chosen_reply": (
                "Exporting to ONNX does **not** guarantee deployment on a microcontroller.\n\n"
                "- **Natively supported vs requires customization:** Standard ONNX targets CPU/GPU runtimes (ONNX Runtime), whereas microcontrollers typically require TFLite Micro, CMSIS-NN, or vendor C-code generators.\n"
                "- **What must be verified:** Operator support (unsupported layers fail export/conversion), post-training quantization accuracy drop, SRAM/flash footprint, and real-device inference latency.\n\n"
                "Share your exact target board and model architecture if you want a concrete compatibility check."
            ),
            "rejected_reply": (
                "Exporting the model to ONNX guarantees deployment on any edge microcontroller seamlessly."
            ),
        },
    ]


def build_datasets(out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    for sc in _seed_scenarios():
        history = sc["history"]
        mem = build_conversation_memory(history, sc["user_message"])
        res = resolve_references(sc["user_message"], mem)
        mem_block = format_conversation_memory_for_prompt(mem, res)
        plan = build_deterministic_plan(
            sc["user_message"],
            raw_idea=sc["raw_idea"],
            history=history,
            resolved_entities=[e.label for e in res.resolved_entities] if res.resolved else None,
            resolved_operation=res.operation if res.resolved else None,
        )
        ev: EvidencePackage = sc["evidence"]
        sys_p, usr_p = build_adaptive_prompts(
            plan=plan,
            evidence=ev,
            user_message=sc["user_message"],
            raw_idea=sc["raw_idea"],
            history=history,
            memory_block=mem_block,
        )

        # Gate: every chosen reply MUST pass ResearchFlow's deterministic verifier!
        report = run_deterministic_checks(sc["chosen_reply"], plan, ev)
        if not report.passed:
            raise RuntimeError(
                f"Scenario {sc['id']} chosen_reply failed verifier: {[i.model_dump() for i in report.issues]}"
            )

        chosen_json = _as_json_reply(sc["chosen_reply"], evidence_refs=ev.allowed_dois)
        rejected_json = _as_json_reply(sc["rejected_reply"])

        sft_rows.append(
            {
                "id": sc["id"],
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                    {"role": "assistant", "content": chosen_json},
                ],
            }
        )
        dpo_rows.append(
            {
                "id": sc["id"],
                "prompt": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                "chosen": [{"role": "assistant", "content": chosen_json}],
                "rejected": [{"role": "assistant", "content": rejected_json}],
            }
        )

    sft_path = out_dir / "sft_train.jsonl"
    dpo_path = out_dir / "dpo_train.jsonl"
    sft_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sft_rows) + "\n", encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8")
    return {"sft_count": len(sft_rows), "dpo_count": len(dpo_rows)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="training/data")
    args = parser.parse_args()
    counts = build_datasets(Path(args.out_dir))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
