"""
train_smollm2_reasoning.py

python train_smollm2_reasoning.py --data reason.json --out ./smollm2-reasoning-ft --epochs 3 --batch-size 8

Fine-tune SmolLM2-135M-Instruct to produce:

<think>
reasoning trace...
</think>

depression

or:

<think>
reasoning trace...
</think>

non-depression

Designed for current Transformers + TRL and AMD ROCm GPUs using bf16.

Expected JSON format:
[
    {
        "text": "...",
        "label": "depression",
        "thinking": "..."
    },
    ...
]

Install:
    pip install -U transformers trl datasets accelerate

Usage:
    python train_smollm2_reasoning.py \
        --data reason.json \
        --out ./smollm2-reasoning-ft

Example (compute-limited, subsample to 40k examples):
    python train_smollm2_reasoning.py \
        --data reason.json \
        --out ./ckpt \
        --epochs 3 \
        --batch-size 4 \
        --max-examples 40000
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer


MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"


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


VALID_LABELS = {
    "depression",
    "non-depression",
}


def load_examples(path: str) -> list[dict]:
    """Load dataset, skipping examples with missing/empty thinking or label."""

    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    with path_obj.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Dataset must be a JSON list of objects.")

    if not data:
        raise ValueError("Dataset is empty.")

    cleaned = []

    skipped_missing_thinking = 0
    skipped_missing_label = 0
    skipped_missing_text = 0
    skipped_invalid_label = 0

    for i, example in enumerate(data):

        if not isinstance(example, dict):
            print(
                f"[WARNING] Example {i} is not a JSON object. Skipping."
            )
            continue

        # -----------------------------------------------------
        # Text
        # -----------------------------------------------------

        text = str(example.get("text") or "").strip()

        if not text:
            print(
                f"[WARNING] Example {i} has missing/empty text. "
                "Skipping."
            )
            skipped_missing_text += 1
            continue

        # -----------------------------------------------------
        # Label
        # -----------------------------------------------------

        label = str(example.get("label") or "").strip().lower()

        if not label:
            print(
                f"[WARNING] Example {i} has missing/empty label. "
                "Skipping."
            )
            skipped_missing_label += 1
            continue

        if label not in VALID_LABELS:
            print(
                f"[WARNING] Example {i} has invalid label "
                f"{label!r}. Expected one of {sorted(VALID_LABELS)}. "
                "Skipping."
            )
            skipped_invalid_label += 1
            continue

        # -----------------------------------------------------
        # Thinking
        # -----------------------------------------------------

        thinking = str(example.get("thinking") or "").strip()

        if not thinking:
            print(
                f"[WARNING] Example {i} has missing/empty thinking. "
                "Skipping."
            )
            skipped_missing_thinking += 1
            continue

        # -----------------------------------------------------
        # Valid example
        # -----------------------------------------------------

        cleaned.append(
            {
                "text": text,
                "label": label,
                "thinking": thinking,
            }
        )

    # ---------------------------------------------------------
    # Summary
    # ---------------------------------------------------------

    total_skipped = (
        skipped_missing_text
        + skipped_missing_label
        + skipped_missing_thinking
        + skipped_invalid_label
    )

    print("\nDataset validation summary:")
    print(f"  Original examples:       {len(data):,}")
    print(f"  Valid examples:          {len(cleaned):,}")
    print(f"  Skipped examples:        {total_skipped:,}")
    print(f"    Missing text:          {skipped_missing_text:,}")
    print(f"    Missing label:         {skipped_missing_label:,}")
    print(f"    Missing thinking:      {skipped_missing_thinking:,}")
    print(f"    Invalid label:         {skipped_invalid_label:,}")

    if not cleaned:
        raise ValueError(
            "No valid training examples remain after validation."
        )

    return cleaned


def build_dataset(raw: list[dict], max_thinking_chars: int) -> Dataset:
    """
    Convert raw examples into TRL conversational prompt/completion format.

    Prompt:
        system + user

    Completion:
        assistant with <think> reasoning </think> + final label

    TRL will calculate loss only on the completion.

    The 'thinking' field is hard-capped in length before assembly. Without
    this, a rare very-long reasoning trace can push the tokenized sequence
    past the trainer's max_length, which truncates from the end — silently
    dropping the label, </think>, and the stop token from the training
    target. Capping here guarantees those always survive.
    """

    records = []
    num_truncated = 0

    for example in raw:
        thinking = example["thinking"]

        if len(thinking) > max_thinking_chars:
            thinking = thinking[:max_thinking_chars].rstrip()
            num_truncated += 1

        assistant_content = (
            f"<think>\n"
            f"{thinking}\n"
            f"</think>\n\n"
            f"{example['label']}"
        )

        records.append(
            {
                "prompt": [
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": example["text"],
                    },
                ],
                "completion": [
                    {
                        "role": "assistant",
                        "content": assistant_content,
                    }
                ],
            }
        )

    if num_truncated > 0:
        print(
            f"[INFO] Truncated 'thinking' field on {num_truncated:,} "
            f"example(s) to {max_thinking_chars:,} chars to guarantee "
            "the label and stop token survive tokenization."
        )

    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data",
        required=True,
        help="Path to JSON dataset.",
    )

    parser.add_argument(
        "--out",
        default="./smollm2-reasoning-ft",
        help="Output directory.",
    )

    parser.add_argument(
        "--epochs",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--grad-accum",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=2e-5,
    )

    parser.add_argument(
        "--max-len",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.02,
        help="Fraction of examples used for evaluation.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help=(
            "If set, randomly subsample the dataset down to this many "
            "examples (after cleaning, before train/eval split). Useful "
            "when compute budget doesn't allow training on the full set."
        ),
    )

    parser.add_argument(
        "--max-thinking-chars",
        type=int,
        default=4000,
        help=(
            "Hard cap on the length (in characters) of the 'thinking' "
            "field. Prevents rare very-long reasoning traces from pushing "
            "the tokenized sequence past --max-len, which would silently "
            "truncate off the label and stop token during training."
        ),
    )

    args = parser.parse_args()

    # ---------------------------------------------------------
    # GPU / ROCm checks
    # ---------------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU is visible through torch.cuda.\n\n"
            "On AMD GPUs this usually means your ROCm PyTorch "
            "installation is missing or not working. ROCm exposes "
            "AMD GPUs through PyTorch's torch.cuda API."
        )

    device_name = torch.cuda.get_device_name(0)

    print("=" * 70)
    print(f"GPU: {device_name}")
    print(f"PyTorch: {torch.__version__}")
    print(f"ROCm/HIP: {torch.version.hip}")
    print(f"CUDA runtime field: {torch.version.cuda}")
    print("=" * 70)

    if not torch.cuda.is_bf16_supported():
        raise RuntimeError(
            "The detected GPU/PyTorch configuration does not report "
            "bf16 support."
        )

    # ---------------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------------

    print(f"\nLoading tokenizer: {MODEL_ID}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Right padding for causal LM training.
    tokenizer.padding_side = "right"

    # Add <think> / </think> as dedicated special tokens rather than
    # letting them be split into ordinary subword pieces.
    special_tokens = {"additional_special_tokens": ["<think>", "</think>"]}
    num_added = tokenizer.add_special_tokens(special_tokens)

    if num_added > 0:
        print(f"Added {num_added} new special tokens: <think>, </think>")

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    print(f"Loading model: {MODEL_ID}")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
    )

    # Resize embeddings to match the tokenizer if new tokens were added.
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))

    # Gradient checkpointing and KV caching should not be used together.
    model.config.use_cache = False

    # ---------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------

    print(f"\nLoading dataset: {args.data}")

    raw = load_examples(args.data)

    print(f"Loaded {len(raw):,} examples.")

    if args.max_examples is not None and len(raw) > args.max_examples:
        import random
        from collections import defaultdict

        rng = random.Random(args.seed)

        by_label = defaultdict(list)
        for example in raw:
            by_label[example["label"]].append(example)

        labels_present = sorted(by_label.keys())
        per_label_target = args.max_examples // len(labels_present)

        print(
            f"\nBalancing subsample across {len(labels_present)} label(s): "
            f"{labels_present}"
        )
        for label in labels_present:
            print(f"  Available for '{label}': {len(by_label[label]):,}")

        balanced = []
        shortfall = 0

        for label in labels_present:
            pool = by_label[label]
            take = min(per_label_target, len(pool))

            if take < per_label_target:
                shortfall += per_label_target - take
                print(
                    f"  [WARNING] '{label}' has only {len(pool):,} examples, "
                    f"fewer than the {per_label_target:,} needed for an "
                    "even split. Taking all available."
                )

            balanced.extend(rng.sample(pool, take))

        # If one label came up short, backfill from whichever label(s)
        # still have a surplus, so --max-examples is still honored overall
        # even though the split may no longer be perfectly even.
        if shortfall > 0:
            used_ids = {id(ex) for ex in balanced}
            leftover_pool = [
                ex for label in labels_present
                for ex in by_label[label]
                if id(ex) not in used_ids
            ]
            rng.shuffle(leftover_pool)
            balanced.extend(leftover_pool[:shortfall])

        rng.shuffle(balanced)
        raw = balanced

        final_counts = defaultdict(int)
        for ex in raw:
            final_counts[ex["label"]] += 1

        print(
            f"Subsampled down to {len(raw):,} examples "
            f"(--max-examples {args.max_examples:,}, seed {args.seed})."
        )
        print(f"  Final label counts: {dict(final_counts)}")

    dataset = build_dataset(raw, max_thinking_chars=args.max_thinking_chars)

    if not 0 <= args.val_fraction < 1:
        raise ValueError(
            "--val-fraction must be >= 0 and < 1."
        )

    if args.val_fraction > 0:
        if len(dataset) < 2:
            raise ValueError(
                "At least 2 examples are required when validation "
                "splitting is enabled."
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

        print(
            f"Train examples: {len(train_ds):,} | "
            "Evaluation disabled"
        )

    # ---------------------------------------------------------
    # Show one formatted example before training
    # ---------------------------------------------------------

    print("\nExample training conversation:")
    print("-" * 70)

    preview_messages = (
        train_ds[0]["prompt"]
        + train_ds[0]["completion"]
    )

    preview = tokenizer.apply_chat_template(
        preview_messages,
        tokenize=False,
        add_generation_prompt=False,
    )

    print(preview[:4000])

    if len(preview) > 4000:
        print("\n... [preview truncated]")

    print("-" * 70)

    # ---------------------------------------------------------
    # TRL configuration
    # ---------------------------------------------------------

    sft_config = SFTConfig(
        output_dir=args.out,

        # Training
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,

        # Precision
        bf16=True,
        fp16=False,

        # Memory
        gradient_checkpointing=True,

        # Dataset / tokenization
        max_length=args.max_len,
        packing=False,

        # IMPORTANT:
        #
        # Dataset has:
        #
        # prompt     = system + user
        # completion = assistant reasoning + label
        #
        # Therefore only assistant completion tokens contribute
        # to the training loss.
        completion_only_loss=True,

        # Logging
        logging_strategy="steps",
        logging_steps=10,

        # Evaluation
        eval_strategy=(
            "epoch"
            if eval_ds is not None
            else "no"
        ),

        # Saving
        save_strategy="epoch",
        save_total_limit=2,

        # Misc
        report_to="none",
        seed=args.seed,
    )

    # ---------------------------------------------------------
    # Trainer
    # ---------------------------------------------------------

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )

    # ---------------------------------------------------------
    # Train
    # ---------------------------------------------------------

    print("\nStarting training...\n")

    trainer.train()

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    print("\nSaving model...")

    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    print("\n" + "=" * 70)
    print(f"Done. Model saved to: {args.out}")
    print("=" * 70)


if __name__ == "__main__":
    main()