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
import json
import os
from pathlib import Path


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


def _pick_default_model() -> str:
    import torch

    if torch.cuda.is_available():
        return "Qwen/Qwen2.5-7B-Instruct"
    return "Qwen/Qwen2.5-0.5B-Instruct"


def main() -> None:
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
    parser.add_argument("--push-to-hub", default="", help="Optional HF repo id (e.g. user/researchflow-qwen)")
    parser.add_argument("--preflight-only", action="store_true", help="Validate token lengths without loading model weights")
    args = parser.parse_args()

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

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        print("[preflight] SFT:", preflight_rows(args.sft_data, tokenizer, args.max_seq_len))
        if args.run_dpo:
            print("[preflight] DPO:", preflight_rows(args.dpo_data, tokenizer, args.max_seq_len, dpo=True))
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.preflight_only:
        return

    model_kwargs: dict = {"trust_remote_code": True}
    if use_cuda:
        try:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model_kwargs["device_map"] = "auto"
        except ImportError:
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["device_map"] = "auto"
    elif use_mps:
        model_kwargs["torch_dtype"] = torch.float16
    else:
        model_kwargs["torch_dtype"] = torch.float32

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
    # Train on assistant completions instead of learning to reproduce the
    # long system/user prompt. The preflight has already checked full lengths.
    sft_ds = sft_ds.map(lambda row: {"prompt": row["messages"][:-1], "completion": row["messages"][-1:]},
                        remove_columns=sft_ds.column_names)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_args = SFTConfig(
        output_dir=str(out_dir / "sft"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=1,
        save_strategy="epoch",
        use_cpu=(args.device == "cpu"),
        dataloader_pin_memory=False,
        fp16=bool(use_cuda and not torch.cuda.is_bf16_supported()),
        bf16=bool(use_cuda and torch.cuda.is_bf16_supported()),
        max_length=args.max_seq_len,
        completion_only_loss=True,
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
    sft_trainer.save_model(str(sft_final))
    tokenizer.save_pretrained(str(sft_final))
    print(f"[train] SFT saved to {sft_final}")

    final_dir = sft_final
    if args.run_dpo:
        dpo_ds = load_dataset("json", data_files=args.dpo_data, split="train")
        dpo_args = DPOConfig(
            output_dir=str(out_dir / "dpo"),
            num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=5e-5,
            beta=0.1,
            logging_steps=1,
            use_cpu=(args.device == "cpu"),
            dataloader_pin_memory=False,
            max_length=args.max_seq_len,
            report_to="none",
        )
        dpo_trainer = DPOTrainer(
            model=sft_trainer.model,
            ref_model=None,
            processing_class=tokenizer,
            train_dataset=dpo_ds,
            args=dpo_args,
        )
        if len(dpo_trainer.train_dataset) == 0:
            raise SystemExit("DPO dataset is empty after preprocessing; SFT adapter preserved, DPO aborted.")
        else:
            dpo_trainer.train()
            dpo_final = out_dir / "dpo_final"
            dpo_trainer.save_model(str(dpo_final))
            tokenizer.save_pretrained(str(dpo_final))
            final_dir = dpo_final
            print(f"[train] DPO saved to {dpo_final}")

    if args.push_to_hub:
        from huggingface_hub import HfApi

        token = os.getenv("HF_TOKEN", "").strip()
        if not token:
            raise SystemExit("Set HF_TOKEN to push to Hugging Face Hub.")
        api = HfApi(token=token)
        api.create_repo(args.push_to_hub, exist_ok=True)
        api.upload_folder(folder_path=str(final_dir), repo_id=args.push_to_hub)
        print(f"[train] Pushed model to https://huggingface.co/{args.push_to_hub}")


if __name__ == "__main__":
    main()
