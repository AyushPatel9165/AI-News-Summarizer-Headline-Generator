"""
End-to-end evaluation runner for the fine-tuned BART checkpoint:
    models/summarizer/checkpoints/checkpoint-2500
Evaluates on processed_data/test (never training data) and generates CSV, JSON,
and Markdown reports (with best 5, worst 5, and error analysis).
"""

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from datasets import load_from_disk
from transformers import BartForConditionalGeneration, BartTokenizer

from config import MAX_TARGET_LENGTH, PROCESSED_DIR, PROJECT_ROOT, get_logger
from evaluation.factuality import (
    compute_content_coverage,
    detect_hallucinations,
    evaluate_nli_factuality,
    verify_qa_factuality,
)
from evaluation.headline_evaluation import evaluate_headline
from evaluation.metrics import compute_bertscore_batch, compute_sample_similarity
from evaluation.quality import evaluate_language_quality
from headline import generate_headline


logger = get_logger(__name__)

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "summarizer" / "checkpoints" / "checkpoint-2500"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _load_checkpoint(force_cpu: bool = False):
    """Load checkpoint-2500 and measure loading time."""
    if not CHECKPOINT_DIR.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_DIR}")

    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    t0 = time.perf_counter()
    tokenizer = BartTokenizer.from_pretrained(str(CHECKPOINT_DIR))
    model = BartForConditionalGeneration.from_pretrained(str(CHECKPOINT_DIR))
    model.to(device)
    model.eval()
    load_time = time.perf_counter() - t0
    return tokenizer, model, device, round(load_time, 3)


def _generate_bart_summary(article: str, tokenizer, model, device) -> tuple:
    """Generate summary with checkpoint-2500 and measure inference time."""
    inputs = tokenizer(
        article,
        max_length=512,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    t0 = time.perf_counter()
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_TARGET_LENGTH,
            min_new_tokens=20,
            num_beams=4,
            no_repeat_ngram_size=3,
            length_penalty=2.0,
            early_stopping=True,
            do_sample=False,
        )
    elapsed = time.perf_counter() - t0
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    return summary, round(elapsed, 4)


def _safe_mean(values: List[Optional[float]]) -> Optional[float]:
    valid = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def run_evaluation(
    num_samples: int = 20,
    enable_qa: bool = False,
    headline_eval_count: int = 5,
    force_cpu: bool = False,
) -> Dict[str, object]:
    """
    Run full evaluation on `num_samples` from `processed_data/test`.
    Never uses training data. Saves CSV, JSON, and Markdown reports in outputs/.
    """
    if not PROCESSED_DIR.exists():
        raise FileNotFoundError(f"Processed dataset not found at {PROCESSED_DIR}.")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    test_ds = load_from_disk(str(PROCESSED_DIR))["test"]
    eval_n = min(max(1, num_samples), len(test_ds))
    subset = test_ds.select(range(eval_n))

    logger.info("Starting evaluation on %d test samples using %s", eval_n, CHECKPOINT_DIR)
    tokenizer, model, device, model_load_time = _load_checkpoint(force_cpu=force_cpu)
    logger.info("Checkpoint loaded on %s in %.2fs", device, model_load_time)

    # 1. Generate summaries and compute per-sample metrics
    records: List[Dict[str, object]] = []
    predictions: List[str] = []
    references: List[str] = []

    for idx, row in enumerate(subset):
        article = str(row["article"])
        reference = str(row["highlights"])
        article_id = str(row.get("id", f"test_{idx}"))

        summary, gen_time = _generate_bart_summary(article, tokenizer, model, device)
        predictions.append(summary)
        references.append(reference)

        in_words = len(article.split())
        out_words = len(summary.split())
        compression = round(out_words / max(1, in_words), 4)

        sim = compute_sample_similarity(summary, reference)
        # Run NLI on CPU to keep 4 GB VRAM free for BART
        nli = evaluate_nli_factuality(article, summary, force_cpu=True)
        halluc = detect_hallucinations(article, summary)
        cov = compute_content_coverage(article, reference, summary)
        qa = verify_qa_factuality(article, summary, enable_qa=enable_qa)
        qual = evaluate_language_quality(summary)

        # Evaluate Gemini headline for the first `headline_eval_count` samples
        hl_text = ""
        hl_eval: Dict[str, object] = {}
        if idx < headline_eval_count:
            try:
                hl_text = generate_headline(article, summary)
                hl_eval = evaluate_headline(article, summary, hl_text, force_cpu=True)
                time.sleep(1.0)
            except Exception as hl_exc:
                logger.warning("Headline eval skipped at idx %d: %s", idx, hl_exc)
                hl_eval = {"status": "unavailable", "reason": str(hl_exc)}

        records.append(
            {
                "sample_index": idx,
                "article_id": article_id,
                "article": article,
                "reference_summary": reference,
                "generated_summary": summary,
                "gemini_headline": hl_text,
                "input_words": in_words,
                "output_words": out_words,
                "compression_ratio": compression,
                "generation_time_sec": gen_time,
                "rouge1": sim["rouge1"],
                "rouge2": sim["rouge2"],
                "rougeL": sim["rougeL"],
                "bleu": sim["bleu"],
                "meteor": sim["meteor"],
                "nli_entailment": nli["entailment"],
                "nli_contradiction": nli["contradiction"],
                "nli_neutral": nli["neutral"],
                "unsupported_claims_count": nli["unsupported_count"],
                "unsupported_claims": nli["unsupported_claims"],
                "hallucinated_tokens_count": halluc["hallucinated_token_count"],
                "unsupported_numbers": halluc["unsupported_numbers"],
                "unsupported_entities": halluc["unsupported_entities"],
                "reference_coverage": cov["reference_coverage"],
                "article_keyword_coverage": cov["article_keyword_coverage"],
                "qa_status": qa["status"],
                "qa_mismatches": qa["qa_mismatches"],
                "grammar_errors": qual["grammar_errors"],
                "grammar_issues": qual["grammar_issues"],
                "is_complete": qual["is_complete"],
                "has_repetition": qual["has_repetition"],
                "boilerplate_matches": qual["boilerplate_matches"],
                "flesch_reading_ease": qual["flesch_reading_ease"],
                "coherence": qual["coherence"],
                "headline_eval": hl_eval,
            }
        )

        if (idx + 1) % 10 == 0 or (idx + 1) == eval_n:
            logger.info("Evaluated %d / %d samples", idx + 1, eval_n)

    # 2. Batch BERTScore (CPU fallback handled inside)
    bert_res = compute_bertscore_batch(predictions, references, device="cpu")
    for i, rec in enumerate(records):
        rec["bertscore_precision"] = bert_res["precision"][i]
        rec["bertscore_recall"] = bert_res["recall"][i]
        rec["bertscore_f1"] = bert_res["f1"][i]

    # 3. Aggregate summary statistics
    df = pd.DataFrame(records)
    gen_times = df["generation_time_sec"].tolist()

    hl_valid = [
        r["headline_eval"]
        for r in records
        if isinstance(r.get("headline_eval"), dict) and r["headline_eval"].get("status") == "ok"
    ]

    summary_stats = {
        "checkpoint": str(CHECKPOINT_DIR),
        "dataset_split": "processed_data/test",
        "samples_evaluated": eval_n,
        "device": str(device),
        "model_load_time_sec": model_load_time,
        "avg_inference_time_sec": round(sum(gen_times) / len(gen_times), 4),
        "min_inference_time_sec": round(min(gen_times), 4),
        "max_inference_time_sec": round(max(gen_times), 4),
        "avg_article_words": round(float(df["input_words"].mean()), 1),
        "avg_summary_words": round(float(df["output_words"].mean()), 1),
        "avg_compression_ratio": round(float(df["compression_ratio"].mean()), 4),
        "rouge1": _safe_mean(df["rouge1"].tolist()),
        "rouge2": _safe_mean(df["rouge2"].tolist()),
        "rougeL": _safe_mean(df["rougeL"].tolist()),
        "bleu": _safe_mean(df["bleu"].tolist()),
        "meteor": _safe_mean(df["meteor"].tolist()),
        "bertscore_status": bert_res["status"],
        "bertscore_precision": _safe_mean(df["bertscore_precision"].tolist()),
        "bertscore_recall": _safe_mean(df["bertscore_recall"].tolist()),
        "bertscore_f1": _safe_mean(df["bertscore_f1"].tolist()),
        "nli_entailment": _safe_mean(df["nli_entailment"].tolist()),
        "nli_contradiction": _safe_mean(df["nli_contradiction"].tolist()),
        "nli_neutral": _safe_mean(df["nli_neutral"].tolist()),
        "total_unsupported_claims": int(df["unsupported_claims_count"].sum()),
        "total_hallucinated_tokens": int(df["hallucinated_tokens_count"].sum()),
        "reference_coverage": _safe_mean(df["reference_coverage"].tolist()),
        "article_keyword_coverage": _safe_mean(df["article_keyword_coverage"].tolist()),
        "total_grammar_errors": int(df["grammar_errors"].sum()),
        "complete_sentences_pct": round(float(df["is_complete"].mean()) * 100, 1),
        "repetition_rate_pct": round(float(df["has_repetition"].mean()) * 100, 1),
        "avg_flesch_reading_ease": _safe_mean(df["flesch_reading_ease"].tolist()),
        "avg_coherence": _safe_mean(df["coherence"].tolist()),
        "headlines_evaluated": len(hl_valid),
        "headline_avg_topic_overlap": _safe_mean([h.get("article_topic_overlap") for h in hl_valid]),
        "headline_avg_nli_entailment": _safe_mean([h.get("nli_entailment") for h in hl_valid]),
        "headline_total_hallucinations": sum(int(h.get("hallucinated_tokens", 0)) for h in hl_valid),
    }

    # 4. Best 5 and Worst 5 summaries (ranked by ROUGE-L + NLI entailment if available)
    df_sorted = df.sort_values(by=["rougeL", "nli_entailment"], ascending=[False, False])
    best_5 = df_sorted.head(5)[
        ["sample_index", "article_id", "rougeL", "nli_entailment", "generated_summary", "reference_summary"]
    ].to_dict(orient="records")
    worst_5 = df_sorted.tail(5)[
        ["sample_index", "article_id", "rougeL", "nli_entailment", "unsupported_claims_count", "generated_summary", "reference_summary"]
    ].to_dict(orient="records")

    payload = {
        "summary_stats": summary_stats,
        "best_5": best_5,
        "worst_5": worst_5,
        "limitations": [
            "ROUGE, BLEU, METEOR, and BERTScore measure n-gram or semantic overlap, NOT factual accuracy.",
            "NLI scores provide evidence of semantic support against matched article chunks, not guaranteed truth.",
            "Grammar checking uses a deterministic rule-based checker (LanguageTool Java server not required).",
            f"QA verification enabled: {enable_qa}. Headline evaluation ran on first {len(hl_valid)} samples to respect Gemini API limits.",
        ],
        "records": records,
    }

    # Save CSV, JSON, and Markdown reports
    csv_path = OUTPUTS_DIR / f"evaluation_report_{eval_n}.csv"
    json_path = OUTPUTS_DIR / f"evaluation_report_{eval_n}.json"
    md_path = OUTPUTS_DIR / f"evaluation_summary_{eval_n}.md"
    latest_csv = OUTPUTS_DIR / "latest_evaluation.csv"
    latest_json = OUTPUTS_DIR / "latest_evaluation.json"

    df.to_csv(csv_path, index=False, encoding="utf-8")
    df.to_csv(latest_csv, index=False, encoding="utf-8")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    with open(latest_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    _write_markdown_report(md_path, summary_stats, best_5, worst_5, payload["limitations"])

    return {
        "summary_stats": summary_stats,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "md_path": str(md_path),
    }


def _write_markdown_report(
    md_path: Path,
    stats: Dict[str, object],
    best_5: List[dict],
    worst_5: List[dict],
    limitations: List[str],
) -> None:
    lines = [
        f"# Evaluation Summary ({stats['samples_evaluated']} Test Samples)",
        "",
        "| Metric | Score |",
        "| :--- | :---: |",
        f"| ROUGE-1 | {stats['rouge1']} |",
        f"| ROUGE-2 | {stats['rouge2']} |",
        f"| ROUGE-L | {stats['rougeL']} |",
        f"| BLEU | {stats['bleu']} |",
        f"| METEOR | {stats['meteor']} |",
        f"| BERTScore F1 | {stats['bertscore_f1']} |",
        f"| Factual Entailment (NLI) | {stats['nli_entailment']} |",
        f"| Contradiction (NLI) | {stats['nli_contradiction']} |",
        f"| Unsupported Claims (Total) | {stats['total_unsupported_claims']} |",
        f"| Content Coverage (Ref) | {stats['reference_coverage']} |",
        f"| Grammar Errors (Total) | {stats['total_grammar_errors']} |",
        f"| Avg Inference Time (sec) | {stats['avg_inference_time_sec']} |",
        "",
        "## Best 5 Summaries",
    ]
    for item in best_5:
        lines.append(f"- **Sample {item['sample_index']}** (ROUGE-L: {item['rougeL']}, NLI Entailment: {item['nli_entailment']}): {item['generated_summary']}")

    lines.append("\n## Worst 5 Summaries (Error Analysis)")
    for item in worst_5:
        lines.append(f"- **Sample {item['sample_index']}** (ROUGE-L: {item['rougeL']}, NLI Entailment: {item['nli_entailment']}, Unsupported Claims: {item['unsupported_claims_count']}): {item['generated_summary']}")

    lines.append("\n## Limitations & Accuracy Notes")
    for lim in limitations:
        lines.append(f"- {lim}")

    md_path.write_text("\n".join(lines), encoding="utf-8")
