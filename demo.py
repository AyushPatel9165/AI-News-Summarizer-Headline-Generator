"""CLI demo for preprocessing, BART summarization, and Gemini headline generation."""

import argparse
import random

from datasets import load_from_disk

from config import PROCESSED_DIR
from headline import generate_headline
from summarizer import load_fine_tuned_summarizer, summarize_article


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


def run_test_mode(n: int, force_cpu: bool = False) -> None:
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

        res = summarize_article(article, force_cpu=force_cpu)
        try:
            headline = generate_headline(article, res["summary"])
        except Exception as exc:
            headline = f"[Gemini error: {exc}]"

        print(f"\n================ SAMPLE {num} (test idx {idx}) ================")
        print(f"Article Snippet   : {snippet}")
        print(f"BART Summary      : {res['summary']}")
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
        help="Force CPU inference",
    )
    args = parser.parse_args()

    try:
        load_fine_tuned_summarizer(force_cpu=args.cpu)
    except FileNotFoundError:
        print("Training not finished yet (final model not found in models/summarizer/).")
        return

    if args.test > 0:
        run_test_mode(args.test, force_cpu=args.cpu)
        return

    article = read_pasted_article()
    if not article:
        print("Error: No article text provided.")
        return

    res = summarize_article(article, force_cpu=args.cpu)
    try:
        headline = generate_headline(article, res["summary"])
    except Exception as exc:
        headline = f"[Gemini error: {exc}]"

    print("\n=== GEMINI HEADLINE ===")
    print(headline)
    print("\n=== BART SUMMARY ===")
    print(res["summary"])


if __name__ == "__main__":
    main()
