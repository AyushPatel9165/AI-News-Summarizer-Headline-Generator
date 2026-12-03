"""
train_summarizer.py
-------------------
Fine-tunes a pretrained Hugging Face seq2seq model (`facebook/bart-base` if GPU
is available, otherwise `t5-small`) on the preprocessed `article -> highlights`
dataset and saves the fine-tuned model to `models/summarizer/`.
"""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
MODEL_OUT_DIR = PROJECT_ROOT / "models" / "summarizer"


def get_model_name() -> str:
    """Use facebook/bart-base if GPU is available, otherwise t5-small."""
    return "facebook/bart-base" if torch.cuda.is_available() else "t5-small"


def main() -> None:
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed data not found at {PROCESSED_DIR}. Run `python preprocess.py` first."
        )

    has_gpu = torch.cuda.is_available()
    model_name = get_model_name()
    print(f"CUDA GPU available: {has_gpu}")
    print(f"Selected model    : {model_name}")

    dataset = load_from_disk(str(PROCESSED_DIR))
    train_ds = dataset["train"]
    val_ds = dataset["validation"]
    print(f"Training on full train split: {len(train_ds)} rows | val split: {len(val_ds)} rows")

    # Remove raw text columns so DataCollator only sees tokenized tensors
    keep_cols = {"input_ids", "attention_mask", "labels"}
    train_ds = train_ds.remove_columns([c for c in train_ds.column_names if c not in keep_cols])
    val_ds = val_ds.remove_columns([c for c in val_ds.column_names if c not in keep_cols])

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    checkpoints_dir = MODEL_OUT_DIR / "checkpoints"
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(checkpoints_dir),
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        learning_rate=3e-5,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4 if has_gpu else 2,
        gradient_accumulation_steps=8,
        num_train_epochs=1,
        weight_decay=0.01,
        fp16=has_gpu,
        logging_steps=100,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    # Resume automatically if a checkpoint already exists
    resume_ckpt = None
    if checkpoints_dir.exists() and any(checkpoints_dir.glob("checkpoint-*")):
        resume_ckpt = True
        print(f"Resuming from latest checkpoint in {checkpoints_dir}...")

    print("\nStarting fine-tuning...")
    trainer.train(resume_from_checkpoint=resume_ckpt)

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(MODEL_OUT_DIR))
    tokenizer.save_pretrained(str(MODEL_OUT_DIR))
    print(f"\nFine-tuned summarizer saved to: {MODEL_OUT_DIR}")


if __name__ == "__main__":
    main()
