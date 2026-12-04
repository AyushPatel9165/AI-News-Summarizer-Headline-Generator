"""Inference module for the fine-tuned BART summarizer with long-article chunking."""

import re
import time
from typing import List, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config import CHUNK_TOKEN_LIMIT, MAX_INPUT_LENGTH, MAX_TARGET_LENGTH, MODEL_DIR, get_logger
from preprocess import clean_article_text


logger = get_logger(__name__)
_CACHE: dict = {}


def load_fine_tuned_summarizer(
    force_cpu: bool = False,
) -> Tuple[AutoTokenizer, AutoModelForSeq2SeqLM, torch.device]:
    """Load and cache the fine-tuned model and tokenizer from models/summarizer/."""
    if not MODEL_DIR.exists() or not (MODEL_DIR / "config.json").exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {MODEL_DIR}. Run `python train_summarizer.py` first."
        )

    device = torch.device(
        "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
    )
    cache_key = str(device)

    if cache_key not in _CACHE:
        logger.info("Loading fine-tuned summarizer from %s on %s", MODEL_DIR, device)
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = AutoModelForSeq2SeqLM.from_pretrained(str(MODEL_DIR))
        model.to(device)
        model.eval()
        _CACHE[cache_key] = (tokenizer, model, device)

    return _CACHE[cache_key]


def _split_into_chunks(text: str, tokenizer, max_tokens: int = CHUNK_TOKEN_LIMIT) -> List[str]:
    """Split cleaned text into sentence-boundary chunks that fit the model token limit."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if not sentences:
        return [text]

    chunks: List[str] = []
    current: List[str] = []

    for sentence in sentences:
        candidate = " ".join(current + [sentence])
        token_count = len(tokenizer.encode(candidate, add_special_tokens=False))
        if token_count <= max_tokens:
            current.append(sentence)
        else:
            if current:
                chunks.append(" ".join(current))
                current = [sentence]
            else:
                chunks.append(sentence)
                current = []

    if current:
        chunks.append(" ".join(current))
    return chunks


def _generate_summary_chunk(
    text: str,
    tokenizer: AutoTokenizer,
    model: AutoModelForSeq2SeqLM,
    device: torch.device,
    min_new_tokens: int = 20,
    max_new_tokens: int = MAX_TARGET_LENGTH,
) -> str:
    """Run sequence-to-sequence generation on a single chunk."""
    is_t5 = "t5" in str(model.config.model_type).lower()
    prompt = f"summarize: {text}" if is_t5 else text

    inputs = tokenizer(
        prompt,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"].to(device),
            attention_mask=inputs["attention_mask"].to(device),
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


def summarize_article(
    raw_text: str,
    force_cpu: bool = False,
    min_new_tokens: int = 20,
    max_new_tokens: int = MAX_TARGET_LENGTH,
) -> dict:
    """
    Clean raw article text, handle long articles by chunking, and generate
    an abstractive summary using the fine-tuned BART model.
    """
    cleaned = clean_article_text(raw_text)
    if not cleaned:
        raise ValueError("Article text is empty after cleaning.")

    t0 = time.perf_counter()
    tokenizer, model, device = load_fine_tuned_summarizer(force_cpu=force_cpu)
    chunks = _split_into_chunks(cleaned, tokenizer)

    chunk_summaries = [
        _generate_summary_chunk(
            chunk,
            tokenizer=tokenizer,
            model=model,
            device=device,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
        )
        for chunk in chunks
    ]

    if len(chunk_summaries) == 1:
        final_summary = chunk_summaries[0]
    else:
        merged = " ".join(chunk_summaries)
        final_summary = _generate_summary_chunk(
            merged,
            tokenizer=tokenizer,
            model=model,
            device=device,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
        )

    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "cleaned_text": cleaned,
        "summary": final_summary,
        "num_chunks": len(chunks),
        "device": str(device),
        "word_count": len(cleaned.split()),
        "summary_words": len(final_summary.split()),
        "elapsed_sec": elapsed,
    }
