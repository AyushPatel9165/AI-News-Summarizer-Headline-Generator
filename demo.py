"""
demo.py
-------
Command-line demo for the full pipeline:
    article text -> preprocessing (preprocess.py)
                 -> fine-tuned BART summary (models/summarizer/)
                 -> Gemini headline (headline.py)

Usage:
    python demo.py            # Paste an article interactively
    python demo.py --test 3   # Run on 3 random articles from processed_data/test
    python demo.py --cpu      # Force CPU (useful if GPU is busy)
"""

import argparse
import os
from pathlib import Path
import random

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from datasets import load_from_disk
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from headline import generate_headline
from preprocess import clean_article_text


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
MODEL_DIR = PROJECT_ROOT / "models" / "summarizer"


def load_summarizer(force_cpu: bool = False):
    """Load the fine-tuned BART summarizer from models/summarizer/."""
    if not MODEL_DIR.exists() or not (MODEL_DIR / "config.json").exists():
        return None, None, None

    device = torch.device(
        "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    )
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()
    return tokenizer, model, device


def summarize_with_bart(text: str, tokenizer, model, device) -> str:
    """Clean text with preprocess.py and generate summary with fine-tuned BART."""
    cleaned = clean_article_text(text)
    if not cleaned:
        raise ValueError("Article text is empty after cleaning.")

    is_t5 = "t5" in str(model.config.model_type).lower()
    prompt = f"summarize: {cleaned}" if is_t5 else cleaned

    inputs = tokenizer(
        prompt,
        max_length=512,
        truncation=True,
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
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def read_pasted_article() -> str:
    """Read multi-line article input from stdin until END."""
    print("Paste your news article below. Type END on a new line and press Enter:")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip().upper() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def run_test_mode(n: int, tokenizer, model, device) -> None:
    """Run the full pipeline on N random articles from processed_data/test."""
    if not PROCESSED_DIR.exists():
        print(f"Processed dataset not found at {PROCESSED_DIR}.")
        return

    test_ds = load_from_disk(str(PROCESSED_DIR))["test"]
    count = min(max(1, n), len(test_ds))
    indices = random.sample(range(len(test_ds)), count)

    for num, idx in enumerate(indices, start=1):
        row = test_ds[idx]
        article = row["article"]
        reference = row["highlights"]
        snippet = article[:300].replace("\n", " ") + ("..." if len(article) > 300 else "")

        summary = summarize_with_bart(article, tokenizer, model, device)
        try:
            headline = generate_headline(summary)
        except Exception as exc:
            headline = f"[Gemini error: {exc}]"

        print(f"\n================ SAMPLE {num} (test idx {idx}) ================")
        print(f"Article Snippet   : {snippet}")
        print(f"BART Summary      : {summary}")
        print(f"Gemini Headline   : {headline}")
        print(f"Reference Summary : {reference}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CLI demo: Preprocessing -> Fine-tuned BART Summary -> Gemini Headline"
    )
    parser.add_argument(
        "--test",
        type=int,
        default=0,
        metavar="N",
        help="Evaluate on N random articles from processed_data/test",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference (recommended if GPU is busy)",
    )
    args = parser.parse_args()

    tokenizer, model, device = load_summarizer(force_cpu=args.cpu)
    if model is None:
        print("Training not finished yet (final model not found in models/summarizer/).")
        return

    if args.test > 0:
        run_test_mode(args.test, tokenizer, model, device)
        return

    article = read_pasted_article()
    if not article:
        print("Error: No article text provided.")
        return

    summary = summarize_with_bart(article, tokenizer, model, device)
    try:
        headline = generate_headline(summary)
    except Exception as exc:
        headline = f"[Gemini error: {exc}]"

    print("\n=== GEMINI HEADLINE ===")
    print(headline)
    print("\n=== BART SUMMARY ===")
    print(summary)


if __name__ == "__main__":
    main()
