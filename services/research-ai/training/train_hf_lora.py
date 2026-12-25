"""Fine-tune an open-weights Hugging Face model for ResearchFlow (SFT + optional DPO).

Supports:
  - CUDA (Colab T4 / Kaggle GPU): 4-bit QLoRA with `Qwen/Qwen2.5-7B-Instruct` (or 3B)
  - Apple Silicon MPS / CPU: standard LoRA with `Qwen/Qwen2.5-0.5B-Instruct`

Prerequisites:
    pip install torch transformers datasets peft trl accelerate huggingface_hub
    # On CUDA for 4-bit QLoRA:
    pip install bitsandbytes

Usage:
    python training/train_hf_lora.py --model Qwen/Qwen2.5-7B-Instruct --sft-data training/data/sft_train.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def preflight_rows(path: str, tokenizer, max_length: int, *, dpo: bool = False) -> dict:
    """Fail before loading model weights if a complete target would be truncated."""
    if max_length <= 0:
        raise ValueError("max_length must be positive")
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path}: empty dataset")
    oversized = []
    longest = 0
    for i, row in enumerate(rows):
        ident = row.get("id", i + 1)
        if dpo:
            prompt = row["prompt"]
            targets = [row["chosen"], row["rejected"]]
        else:
            prompt, targets = row["messages"][:-1], [row["messages"][-1:]]
        for target in targets:
            if len(target) != 1 or target[0].get("role") != "assistant" or not target[0].get("content", "").strip():
                raise ValueError(f"{path}: {ident} has no complete assistant target")
            # Match the conversational template used by the trainers, including
            # assistant markers and special tokens, without any truncation.
            tokens = tokenizer.apply_chat_template(prompt + target, tokenize=True, return_dict=False)
            length = len(tokens)
            longest = max(longest, length)
            if length > max_length:
                oversized.append(f"{ident}: {length} tokens")
    if oversized:
        raise ValueError(f"{path}: {len(oversized)} sequence(s) exceed --max-seq-len {max_length}: "
                         + "; ".join(oversized) + ". Increase context or shorten examples; training aborted.")
    return {"examples": len(rows), "longest_sequence": longest, "max_length": max_length}


def native_bf16_supported(cuda) -> bool:
    """BF16 tensor emulation is not native BF16 CUDA GEMM support."""
    return bool(cuda.is_available() and cuda.get_device_capability()[0] >= 8)


def require_reviewed_dataset(path: str, *, expected_file: str | None = None) -> dict:
    """Reproduce the content-bound candidate package before model loading."""
    from training.reviewed_curriculum import verify_candidate
    return verify_candidate(path, expected_file=expected_file)


def _pick_default_model() -> str:
    import torch

    if torch.cuda.is_available():
        return "Qwen/Qwen2.5-7B-Instruct"
    return "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="", help="Hugging Face model ID")
    parser.add_argument("--sft-data", default="training/data/sft_train.jsonl")
    parser.add_argument("--dpo-data", default="training/data/dpo_train.jsonl")
    parser.add_argument("--run-dpo", action="store_true", help="Run DPO after SFT")
    parser.add_argument("--output-dir", default="training/checkpoints/researchflow-lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--save-steps", type=int, default=100, help="Periodic SFT and DPO checkpoint interval")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Number of recent local periodic checkpoints to retain")
    parser.add_argument("--push-to-hub", default="", help="Optional HF repo id (e.g. user/researchflow-qwen)")
    parser.add_argument("--audit-only", action="store_true", help="Validate reviewed dataset and prior audit on CPU; no model or tokenizer loading")
    parser.add_argument("--preflight-only", action="store_true", help="Validate token lengths without loading model weights")
    parser.add_argument("--smoke-test", action="store_true", help="Explicitly permit small seed runs; never upload a smoke adapter")
    parser.add_argument("--prior-sft")
    parser.add_argument("--prior-dpo")
    parser.add_argument("--fresh-base-run", action="store_true")
    parser.add_argument("--base-revision", help="Immutable base model commit SHA")
    parser.add_argument("--confirm-reviewed-training", action="store_true")
    args = parser.parse_args()
    if args.save_steps < 1 or args.save_total_limit < 1:
        parser.error("Checkpoint interval and retention must be positive")

    from training.run_integrity import (dpo_reference_digest, require_empty_output, sha_file,
                                        snapshot_adapter, verify_exports, write_manifest)
    if args.audit_only and (args.smoke_test or args.preflight_only or args.push_to_hub):
        parser.error("--audit-only is a candidate audit, not a smoke test, token preflight or upload")
    readiness = None
    data_paths = {'sft': Path(args.sft_data)}
    if args.run_dpo:
        data_paths['dpo'] = Path(args.dpo_data)
    if Path(args.sft_data).name == "heldout_eval.jsonl" or (args.run_dpo and Path(args.dpo_data).name == "heldout_eval.jsonl"):
        raise SystemExit("Evaluation files cannot be passed to the trainer")
    try:
        input_digests = {name: sha_file(path) for name, path in data_paths.items()}
    except OSError as exc:
        raise SystemExit(f"Cannot read training data: {exc}") from exc

    def check_inputs():
        if any(sha_file(path) != input_digests[name] for name, path in data_paths.items()):
            raise SystemExit("Training data changed after initial audit; abort rather than train on different bytes")

    if not args.preflight_only:
        if not args.audit_only:
            try:
                require_empty_output(Path(args.output_dir))
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        if args.push_to_hub:
            raise SystemExit("Automatic publishing is disabled. Evaluate and human-review the checkpoint before publishing separately.")
        if not args.smoke_test:
            try:
                require_reviewed_dataset(args.sft_data, expected_file="sft_train.jsonl")
                from training.candidate_readiness import verify_readiness
                import re
                if not args.audit_only and (not args.confirm_reviewed_training or not re.fullmatch(r"[0-9a-f]{40}", args.base_revision or "")):
                    raise ValueError("Candidate requires explicit training confirmation and pinned --base-revision")
                readiness = verify_readiness(args.sft_data, prior_sft=args.prior_sft,
                    prior_dpo=args.prior_dpo, fresh_base=args.fresh_base_run)
                print("[candidate readiness]", readiness)
                if args.run_dpo:
                    if Path(args.sft_data).resolve().parent != Path(args.dpo_data).resolve().parent:
                        raise ValueError("SFT and DPO must come from the same reviewed package")
                    # Candidate verification recompiles and checks both files.
                    if Path(args.dpo_data).name != "dpo_train.jsonl":
                        raise ValueError("DPO must use the compiled dpo_train.jsonl")
            except (ValueError, OSError) as exc:
                raise SystemExit(str(exc)) from exc
            if args.audit_only:
                check_inputs()
                print("[audit-only] Reviewed package checks passed; no training authorized or model loaded.")
                return

    # Even in explicit smoke-test mode, a compiled bundle must reproduce.
    # Legacy smoke datasets remain allowed, but are never candidate eligible.
    if args.smoke_test and not args.preflight_only:
        try:
            from training.reviewed_curriculum import BUNDLE_NAME, read_json, verify_candidate
            for path, expected in [(args.sft_data, "sft_train.jsonl")] + ([(args.dpo_data, "dpo_train.jsonl")] if args.run_dpo else []):
                parent = Path(path).parent
                manifest_path = parent / "dataset_manifest.json"
                declared = read_json(manifest_path) if manifest_path.exists() else {}
                if (parent/BUNDLE_NAME).exists() or declared.get("profile") == "reviewed-curriculum-v1":
                    verify_candidate(path, expected_file=expected, require_eligible=False)
                    if args.run_dpo and Path(args.sft_data).resolve().parent != Path(args.dpo_data).resolve().parent:
                        raise ValueError("Compiled SFT and DPO must use the same bundle")
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from exc

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise SystemExit(
            f"Missing ML dependency ({exc}). Install with:\n"
            "  pip install torch transformers datasets peft trl accelerate huggingface_hub"
        ) from exc

    model_id = args.model.strip() or _pick_default_model()
    use_cuda = args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
    use_mps = args.device == "mps" or (
        args.device == "auto"
        and (not use_cuda)
        and getattr(torch.backends, "mps", None)
        and torch.backends.mps.is_available()
    )
    if args.device == "cpu":
        use_cuda = False
        use_mps = False

    print(f"[train] model={model_id} | cuda={use_cuda} | mps={use_mps} | device={args.device}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, **({"revision": args.base_revision} if args.base_revision else {}))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        sft_stats = preflight_rows(args.sft_data, tokenizer, args.max_seq_len)
        print("[preflight] SFT:", sft_stats)
        if args.run_dpo:
            dpo_stats = preflight_rows(args.dpo_data, tokenizer, args.max_seq_len, dpo=True)
            print("[preflight] DPO:", dpo_stats)
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    check_inputs()
    if args.preflight_only:
        return
    if not args.smoke_test and (sft_stats["examples"] < 500 or (args.run_dpo and dpo_stats["examples"] < 250)):
        raise SystemExit("Too few examples for a candidate run. Use --smoke-test for pipeline verification or expand a reviewed corpus first.")

    if use_cuda and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise SystemExit("This trainer supports exactly one visible CUDA GPU. Set CUDA_VISIBLE_DEVICES=0; distributed training is not implemented.")
    use_bf16 = use_cuda and native_bf16_supported(torch.cuda)
    use_fp16 = use_cuda and not use_bf16
    print(f"[precision] fp16={use_fp16} | bf16={use_bf16}")
    model_kwargs: dict = {"trust_remote_code": False}
    if args.base_revision:
        model_kwargs["revision"] = args.base_revision
    if use_cuda:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = {"": 0}
            model_kwargs["torch_dtype"] = torch.bfloat16 if use_bf16 else torch.float16
        except ImportError as exc:
            raise SystemExit("CUDA training requires 4-bit bitsandbytes; refusing costly full-precision fallback") from exc
    elif use_mps:
        model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.float32

    # Write a run-specific manifest before expensive model loading. It never
    # turns a smoke run into a candidate or claims historical adapter lineage.
    out_dir = Path(args.output_dir)
    require_empty_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_manifest = {
        "schema": 1, "phase": "loading_model", "model": model_id,
        "base_revision_requested": args.base_revision, "smoke_test": args.smoke_test,
        "initialization": "fresh_base", "candidate_readiness": readiness,
        "sft_sha256": input_digests["sft"],
        "dpo_sha256": input_digests.get("dpo"),
        "versions": {name: version(name) for name in ("torch", "transformers", "peft", "trl", "datasets", "accelerate")},
        "settings": {"epochs": args.epochs, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
                     "lr": args.lr, "max_seq_len": args.max_seq_len, "lora_rank": args.lora_rank,
                     "save_steps": args.save_steps, "save_total_limit": args.save_total_limit,
                     "device": args.device, "fp16": use_fp16, "bf16": use_bf16, "seed": 42},
        "exports": {}, "release_eligible": False,
    }
    write_manifest(out_dir, run_manifest, initial=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    sft_ds = load_dataset("json", data_files=args.sft_data, split="train")
    check_inputs()
    # Train on assistant completions instead of learning to reproduce the
    # long system/user prompt. The preflight has already checked full lengths.
    sft_ds = sft_ds.map(lambda row: {"prompt": row["messages"][:-1], "completion": row["messages"][-1:]},
                        remove_columns=sft_ds.column_names)
    run_manifest["phase"] = "sft_running"
    write_manifest(out_dir, run_manifest)

    sft_args = SFTConfig(
        output_dir=str(out_dir / "sft"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        use_cpu=(args.device == "cpu"),
        dataloader_pin_memory=False,
        fp16=use_fp16,
        bf16=use_bf16,
        max_length=args.max_seq_len,
        completion_only_loss=True,
        gradient_checkpointing=use_cuda,
        seed=42,
        report_to="none",
    )

    sft_trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=sft_ds,
        peft_config=lora_config,
        args=sft_args,
    )
    sft_trainer.train()
    sft_final = out_dir / "sft_final"
    # Export only the policy and tokenizer, without unsafe pickle artifacts.
    sft_trainer.model.save_pretrained(str(sft_final), selected_adapters=["default"], safe_serialization=True)
    tokenizer.save_pretrained(str(sft_final))
    run_manifest["exports"]["sft_final"] = snapshot_adapter(sft_final)
    run_manifest["phase"] = "sft_complete"
    write_manifest(out_dir, run_manifest)
    verify_exports(out_dir)
    print(f"[train] SFT saved to {sft_final}")

    if args.run_dpo:
        trained_model = sft_trainer.model
        del sft_trainer
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        check_inputs()
        dpo_ds = load_dataset("json", data_files=args.dpo_data, split="train")
        check_inputs()
        dpo_args = DPOConfig(
            output_dir=str(out_dir / "dpo"),
            num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=5e-5,
            beta=0.1,
            logging_steps=1,
            save_strategy="steps",
            save_steps=args.save_steps,
            save_total_limit=args.save_total_limit,
            use_cpu=(args.device == "cpu"),
            dataloader_pin_memory=False,
            fp16=use_fp16,
            bf16=use_bf16,
            max_length=args.max_seq_len,
            gradient_checkpointing=use_cuda,
            seed=42,
            report_to="none",
        )
        # A trained SFT policy needs a frozen copy of itself for DPO, not
        # the original base model. Verify the reference after TRL initializes.
        dpo_trainer = DPOTrainer(
            model=trained_model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=dpo_ds,
            args=dpo_args,
        )
        if len(dpo_trainer.train_dataset) == 0:
            raise SystemExit("DPO dataset is empty after preprocessing; SFT adapter preserved, DPO aborted.")
        else:
            def ref_digest(compare_initial):
                return dpo_reference_digest(dpo_trainer.model, equal=torch.equal,
                    tensor_bytes=lambda p: p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes(),
                    compare_initial=compare_initial)
            ref_before = ref_digest(True)
            run_manifest["dpo_reference"] = {"kind": "frozen_sft_adapter", "before_sha256": ref_before}
            run_manifest["phase"] = "dpo_running"
            write_manifest(out_dir, run_manifest)
            dpo_trainer.train()
            ref_after = ref_digest(False)
            if ref_after != ref_before:
                raise SystemExit("DPO reference changed; preserved SFT, refusing DPO export")
            run_manifest["dpo_reference"]["after_sha256"] = ref_after
            dpo_final = out_dir / "dpo_final"
            dpo_trainer.model.save_pretrained(str(dpo_final), selected_adapters=["default"], safe_serialization=True)
            tokenizer.save_pretrained(str(dpo_final))
            run_manifest["exports"]["dpo_final"] = snapshot_adapter(dpo_final)
            run_manifest["phase"] = "dpo_complete"
            write_manifest(out_dir, run_manifest)
            verify_exports(out_dir)
            print(f"[train] DPO saved to {dpo_final}")


if __name__ == "__main__":
    main()
