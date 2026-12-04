"""Optional CLI evaluation script using ROUGE-1, ROUGE-2, ROUGE-L, and BLEU."""

import argparse
from datasets import load_from_disk

from config import PROCESSED_DIR
from evaluation.metrics import compute_similarity_metrics
from summarizer import load_fine_tuned_summarizer, summarize_article


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned BART on processed_data/test.")
    parser.add_argument("--samples", type=int, default=20, help="Number of test samples to evaluate.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference.")
    args = parser.parse_args()

    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(f"Processed dataset not found at {PROCESSED_DIR}.")

    load_fine_tuned_summarizer(force_cpu=args.cpu)
    test_ds = load_from_disk(str(PROCESSED_DIR))["test"]
    count = min(max(1, args.samples), len(test_ds))

    r1, r2, rl, bleu = [], [], [], []
    for idx in range(count):
        row = test_ds[idx]
        res = summarize_article(row["article"], force_cpu=args.cpu)
        scores = compute_similarity_metrics(res["summary"], row["highlights"])
        r1.append(scores["rouge1"])
        r2.append(scores["rouge2"])
        rl.append(scores["rougeL"])
        bleu.append(scores["bleu"])

    print(f"\nEvaluated {count} test samples:")
    print(f"ROUGE-1 : {sum(r1)/len(r1):.4f}")
    print(f"ROUGE-2 : {sum(r2)/len(r2):.4f}")
    print(f"ROUGE-L : {sum(rl)/len(rl):.4f}")
    print(f"BLEU    : {sum(bleu)/len(bleu):.4f}")


if __name__ == "__main__":
    main()
