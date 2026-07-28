"""
LoRA fine-tuning for Qwen3 reasoning classification.

This is the parameter-efficient counterpart to train_qwen3_reasoning.py. It
trains LoRA adapters while keeping the base Qwen model frozen.

Expected JSON format:
[
    {
        "text": "...",
        "label": "depression",
        "thinking": "..."
    }
]

Install PyTorch for your GPU first, then:
    pip install -U transformers trl datasets accelerate peft

Example:
    python train_qwen3_reasoning_lora.py \
        --data reason.json \
        --out ./qwen3-reasoning-lora \
        --epochs 3 \
        --batch-size 8

The output directory contains a PEFT adapter and tokenizer. Load it for
inference with AutoPeftModelForCausalLM.from_pretrained(output_directory).
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


MODEL_ID = "Qwen/Qwen3-0.6B"

SYSTEM_PROMPT = (
    "You are a careful classifier. Given a short social-media style text, "
    "decide whether it should be labeled 'depression' or 'non-depression'.\n\n"
    "Criteria for 'depression': suicidal ideation or self-harm, hopelessness, "
    "worthlessness, or emptiness, anhedonia, inability to function / fatigue "
    "/ numbness, feeling trapped or like a burden, or no sense of a future.\n\n"
    "Criteria for 'non-depression': neutral, factual, or informational text; "
    "ordinary situational stress; or positive, stable, or curious tone, "
    "without the clinical markers above.\n\n"
    "Think step by step through the criteria, then give exactly one of the "
    "two labels as your final answer."
)

VALID_LABELS = {"depression", "non-depression"}

# Qwen3 uses these names for its attention and MLP linear projections.
DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def load_examples(path: str) -> list[dict]:
    """Load and validate the input JSON examples."""

    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path_obj.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON list of objects.")
    if not data:
        raise ValueError("Dataset is empty.")

    cleaned = []
    skipped = {
        "not_object": 0,
        "missing_text": 0,
        "missing_label": 0,
        "invalid_label": 0,
        "missing_thinking": 0,
    }

    for index, example in enumerate(data):
        if not isinstance(example, dict):
            print(f"[WARNING] Example {index} is not an object. Skipping.")
            skipped["not_object"] += 1
            continue

        text = str(example.get("text") or "").strip()
        label = str(example.get("label") or "").strip().lower()
        thinking = str(example.get("thinking") or "").strip()

        if not text:
            print(f"[WARNING] Example {index} has empty text. Skipping.")
            skipped["missing_text"] += 1
            continue
        if not label:
            print(f"[WARNING] Example {index} has empty label. Skipping.")
            skipped["missing_label"] += 1
            continue
        if label not in VALID_LABELS:
            print(
                f"[WARNING] Example {index} has invalid label {label!r}; "
                f"expected one of {sorted(VALID_LABELS)}. Skipping."
            )
            skipped["invalid_label"] += 1
            continue
        if not thinking:
            print(f"[WARNING] Example {index} has empty thinking. Skipping.")
            skipped["missing_thinking"] += 1
            continue

        cleaned.append(
            {"text": text, "label": label, "thinking": thinking}
        )

    print("\nDataset validation summary:")
    print(f"  Original examples:       {len(data):,}")
    print(f"  Valid examples:          {len(cleaned):,}")
    print(f"  Skipped examples:        {sum(skipped.values()):,}")
    print(f"    Non-object entries:    {skipped['not_object']:,}")
    print(f"    Missing text:          {skipped['missing_text']:,}")
    print(f"    Missing label:         {skipped['missing_label']:,}")
    print(f"    Invalid label:         {skipped['invalid_label']:,}")
    print(f"    Missing thinking:      {skipped['missing_thinking']:,}")

    if not cleaned:
        raise ValueError("No valid training examples remain after validation.")

    return cleaned


def build_dataset(raw: list[dict]) -> Dataset:
    """Convert examples to TRL conversational prompt/completion records."""

    records = []
    for example in raw:
        assistant_content = (
            f"<think>\n{example['thinking']}\n</think>\n\n{example['label']}"
        )
        records.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": example["text"]},
                ],
                "completion": [
                    {"role": "assistant", "content": assistant_content}
                ],
            }
        )

    return Dataset.from_list(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Qwen3 with LoRA adapters."
    )
    parser.add_argument("--data", required=True, help="Path to JSON dataset.")
    parser.add_argument(
        "--out",
        default="./qwen3-reasoning-lora",
        help="Output directory for the adapter and tokenizer.",
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="Hugging Face model ID or local base-model path.",
    )
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument(
        "--lr",
        type=float,
        default=2e-4,
        help="Learning rate (LoRA commonly uses a higher rate than full SFT).",
    )
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.02,
        help="Fraction of examples used for evaluation; use 0 to disable.",
    )
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--target-modules",
        nargs="+",
        default=DEFAULT_TARGET_MODULES,
        help="Module-name suffixes to receive LoRA adapters.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Trainer checkpoint directory from which to resume.",
    )

    args = parser.parse_args()

    if args.epochs <= 0:
        parser.error("--epochs must be greater than 0.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than 0.")
    if args.grad_accum <= 0:
        parser.error("--grad-accum must be greater than 0.")
    if args.lr <= 0:
        parser.error("--lr must be greater than 0.")
    if args.max_len <= 0:
        parser.error("--max-len must be greater than 0.")
    if not 0 <= args.val_fraction < 1:
        parser.error("--val-fraction must be >= 0 and < 1.")
    if args.lora_r <= 0:
        parser.error("--lora-r must be greater than 0.")
    if args.lora_alpha <= 0:
        parser.error("--lora-alpha must be greater than 0.")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be >= 0 and < 1.")

    return args


def main() -> None:
    args = parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU is visible through torch.cuda. On AMD GPUs, ROCm exposes "
            "the GPU through PyTorch's torch.cuda API."
        )
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The detected GPU/PyTorch configuration does not support bf16."
        )

    print("=" * 70)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__}")
    print(f"ROCm/HIP: {torch.version.hip}")
    print(f"CUDA runtime field: {torch.version.cuda}")
    print("=" * 70)

    print(f"\nLoading tokenizer: {args.model_id}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading frozen base model: {args.model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    print(f"\nLoading dataset: {args.data}")
    dataset = build_dataset(load_examples(args.data))

    if args.val_fraction > 0:
        if len(dataset) < 2:
            raise ValueError(
                "At least 2 examples are required when validation is enabled."
            )
        split = dataset.train_test_split(
            test_size=args.val_fraction,
            seed=args.seed,
        )
        train_ds = split["train"]
        eval_ds = split["test"]
        print(
            f"Train examples: {len(train_ds):,} | "
            f"Eval examples: {len(eval_ds):,}"
        )
    else:
        train_ds = dataset
        eval_ds = None
        print(f"Train examples: {len(train_ds):,} | Evaluation disabled")

    preview_messages = train_ds[0]["prompt"] + train_ds[0]["completion"]
    preview = tokenizer.apply_chat_template(
        preview_messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    print("\nExample training conversation:")
    print("-" * 70)
    print(preview[:4000])
    if len(preview) > 4000:
        print("\n... [preview truncated]")
    print("-" * 70)

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules,
        bias="none",
    )

    sft_config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_len,
        packing=False,
        completion_only_loss=True,
        logging_strategy="steps",
        logging_steps=10,
        eval_strategy="epoch" if eval_ds is not None else "no",
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    print("\nLoRA configuration:")
    print(f"  Rank:                   {args.lora_r}")
    print(f"  Alpha:                  {args.lora_alpha}")
    print(f"  Dropout:                {args.lora_dropout}")
    print(f"  Target modules:         {', '.join(args.target_modules)}")
    trainer.model.print_trainable_parameters()

    print("\nStarting LoRA training...\n")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print("\nSaving LoRA adapter and tokenizer...")
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    print("\n" + "=" * 70)
    print(f"Done. LoRA adapter saved to: {args.out}")
    print("Keep the base model available when loading this adapter.")
    print("=" * 70)


if __name__ == "__main__":
    main()
