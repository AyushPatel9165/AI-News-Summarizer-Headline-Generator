"""
app.py
------
Simple CLI script: paste a news article and it prints the Summary
(using the fine-tuned model in `models/summarizer/`) and the Headline
(using `google/flan-t5-base` in `headline.py`).
"""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from headline import generate_headline
from preprocess import clean_article_text


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / "models" / "summarizer"


def summarize_text(text: str) -> str:
    """Clean text and generate a summary using the fine-tuned model."""
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {MODEL_DIR}. Run `python train_summarizer.py` first."
        )

    cleaned = clean_article_text(text)
    if not cleaned:
        raise ValueError("Article text is empty after cleaning.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR))
    model.to(device)
    model.eval()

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


def read_multiline_input() -> str:
    """Read multi-line article input from the user until they type END."""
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


def main() -> None:
    article = read_multiline_input()
    if not article:
        print("Error: No article text provided.")
        return

    print("\nGenerating summary and headline...")
    summary = summarize_text(article)
    headline = generate_headline(summary)

    print("\n=== HEADLINE ===")
    print(headline)
    print("\n=== SUMMARY ===")
    print(summary)


if __name__ == "__main__":
    main()
