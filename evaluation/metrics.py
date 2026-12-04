"""Simplified text similarity metrics: ROUGE-1, ROUGE-2, ROUGE-L, and optional BLEU."""

import re
from typing import Dict

from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from rouge_score import rouge_scorer


def compute_similarity_metrics(prediction: str, reference: str) -> Dict[str, float]:
    """Compute ROUGE-1, ROUGE-2, ROUGE-L, and BLEU for a generated summary."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge = scorer.score(reference, prediction)

    ref_tokens = re.findall(r"\w+", reference.lower())
    pred_tokens = re.findall(r"\w+", prediction.lower())
    smooth = SmoothingFunction().method1
    bleu = (
        float(sentence_bleu([ref_tokens], pred_tokens, smoothing_function=smooth))
        if ref_tokens and pred_tokens
        else 0.0
    )

    return {
        "rouge1": round(rouge["rouge1"].fmeasure, 4),
        "rouge2": round(rouge["rouge2"].fmeasure, 4),
        "rougeL": round(rouge["rougeL"].fmeasure, 4),
        "bleu": round(bleu, 4),
    }
