"""
evaluate.py
-----------
Evaluates the fine-tuned summarizer (`models/summarizer/`) on the test split
from `processed_data/` and computes ROUGE-1, ROUGE-2, and ROUGE-L.
"""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from datasets import load_from_disk
from rouge_score import rouge_scorer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
MODEL_DIR = PROJECT_ROOT / "models" / "summarizer"

# Number of test articles to evaluate (full 5,000 test split)
EVAL_SAMPLES = 5000
BATCH_SIZE = 8


def main() -> None:
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {MODEL_DIR}. Run `python train_summarizer.py` first."
        )
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(
            f"Processed data not found at {PROCESSED_DIR}. Run `python preprocess.py` first."
        )

    dataset_splits = load_from_disk(str(PROCESSED_DIR))
    train_count = len(dataset_splits["train"])
    val_count = len(dataset_splits["validation"])
    test_count = len(dataset_splits["test"])
    total_count = train_count + val_count + test_count
    print(
        f"Dataset Splits -> train: {train_count:,} | validation: {val_count:,} | "
        f"test: {test_count:,} | total: {total_count:,}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading fine-tuned model from {MODEL_DIR} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()

    test_ds = dataset_splits["test"]
    eval_count = min(EVAL_SAMPLES, len(test_ds))
    test_subset = test_ds.select(range(eval_count))
    print(f"Evaluating on {eval_count:,} test articles...")

    is_t5 = "t5" in str(model.config.model_type).lower()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    r1_scores, r2_scores, rl_scores = [], [], []

    for start in range(0, eval_count, BATCH_SIZE):
        batch = test_subset[start : start + BATCH_SIZE]
        articles = batch["article"]
        references = batch["highlights"]
        prompts = [f"summarize: {a}" for a in articles] if is_t5 else articles

        inputs = tokenizer(
            prompts,
            max_length=512,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=inputs["input_ids"].to(device),
                attention_mask=inputs["attention_mask"].to(device),
                max_new_tokens=128,
                min_new_tokens=20,
                num_beams=4,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        predictions = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        for ref, pred in zip(references, predictions):
            scores = scorer.score(ref, pred.strip())
            r1_scores.append(scores["rouge1"].fmeasure)
            r2_scores.append(scores["rouge2"].fmeasure)
            rl_scores.append(scores["rougeL"].fmeasure)

        done = min(start + BATCH_SIZE, eval_count)
        if done % 200 == 0 or done == eval_count:
            print(f"Evaluated {done}/{eval_count} articles...")

    avg_r1 = sum(r1_scores) / len(r1_scores)
    avg_r2 = sum(r2_scores) / len(r2_scores)
    avg_rl = sum(rl_scores) / len(rl_scores)

    print("\n=== Test Set ROUGE Results ===")
    print(f"Evaluated Articles : {eval_count}")
    print(f"ROUGE-1 (F1)       : {avg_r1:.4f}")
    print(f"ROUGE-2 (F1)       : {avg_r2:.4f}")
    print(f"ROUGE-L (F1)       : {avg_rl:.4f}")


if __name__ == "__main__":
    main()
