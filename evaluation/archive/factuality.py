"""
Factual accuracy evaluation:
A. NLI-based factual consistency (entailment, contradiction, neutral)
B. Hallucination / unsupported entity, date, and number detection
C. Content coverage (article + reference key-term recall)
D. QA-based factual verification (lightweight extractive QA check)
"""

import re
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForQuestionAnswering, AutoModelForSequenceClassification, AutoTokenizer

from config import get_logger


logger = get_logger(__name__)

NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
QA_MODEL_NAME = "deepset/roberta-base-squad2"

_NLI_CACHE: Optional[Tuple[AutoTokenizer, AutoModelForSequenceClassification, torch.device]] = None
_NLI_UNAVAILABLE: Optional[str] = None
_QA_CACHE: Optional[Tuple[AutoTokenizer, AutoModelForQuestionAnswering, torch.device]] = None
_QA_UNAVAILABLE: Optional[str] = None

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "that", "this", "these", "those", "it", "its", "he", "she",
    "they", "them", "his", "her", "their", "who", "which", "what", "when", "where",
    "new", "said", "says", "also", "after", "before", "during", "about", "over",
}


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _chunk_article(article: str, chunk_words: int = 250) -> List[str]:
    """Split long articles into overlapping word chunks for NLI/QA matching."""
    words = article.split()
    if len(words) <= chunk_words:
        return [article]
    chunks = []
    step = max(100, chunk_words - 50)
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start : start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def _select_relevant_chunk(claim: str, chunks: List[str]) -> str:
    """Pick the article chunk with highest lexical overlap with the claim."""
    claim_terms = {
        w.lower() for w in re.findall(r"[A-Za-z0-9]+", claim) if w.lower() not in _STOPWORDS
    }
    if not claim_terms or len(chunks) == 1:
        return chunks[0]

    best_chunk = chunks[0]
    best_overlap = -1
    for ch in chunks:
        ch_terms = set(re.findall(r"[A-Za-z0-9]+", ch.lower()))
        overlap = len(claim_terms & ch_terms)
        if overlap > best_overlap:
            best_overlap = overlap
            best_chunk = ch
    return best_chunk


def _get_nli_model(force_cpu: bool = False):
    """Lazily load and cache NLI model (uses CPU fallback on low VRAM)."""
    global _NLI_CACHE, _NLI_UNAVAILABLE
    if _NLI_UNAVAILABLE is not None:
        raise RuntimeError(_NLI_UNAVAILABLE)
    if _NLI_CACHE is not None:
        return _NLI_CACHE

    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    logger.info("Loading NLI model (%s) on %s", NLI_MODEL_NAME, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
        model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
    except Exception as exc:
        _NLI_UNAVAILABLE = str(exc)
        raise

    try:
        model.to(device)
    except torch.cuda.OutOfMemoryError:
        logger.warning("NLI GPU OOM; falling back to CPU.")
        torch.cuda.empty_cache()
        device = torch.device("cpu")
        model.to(device)
    model.eval()
    _NLI_CACHE = (tokenizer, model, device)
    return _NLI_CACHE


def evaluate_nli_factuality(article: str, summary: str, force_cpu: bool = False) -> Dict[str, object]:
    """
    A. Compare each summary sentence against the most relevant article chunk using NLI.
    Returns entailment, contradiction, neutral averages, and unsupported claims.
    """
    sentences = _split_sentences(summary)
    if not sentences:
        return {
            "status": "ok",
            "entailment": 0.0,
            "contradiction": 0.0,
            "neutral": 1.0,
            "unsupported_count": 0,
            "unsupported_claims": [],
        }

    try:
        tokenizer, model, device = _get_nli_model(force_cpu=force_cpu)
        chunks = _chunk_article(article)

        # Map label indices dynamically from model config
        id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        entail_idx = next((i for i, lbl in id2label.items() if "entail" in lbl), 1)
        contra_idx = next((i for i, lbl in id2label.items() if "contradict" in lbl), 0)
        neut_idx = next((i for i, lbl in id2label.items() if "neutral" in lbl), 2)

        entail_scores, contra_scores, neut_scores = [], [], []
        unsupported_claims: List[str] = []

        for sent in sentences:
            premise = _select_relevant_chunk(sent, chunks)
            inputs = tokenizer(
                premise,
                sent,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)

            with torch.inference_mode():
                logits = model(**inputs).logits
                probs = torch.softmax(logits, dim=-1)[0].detach().cpu().tolist()

            e_p = float(probs[entail_idx])
            c_p = float(probs[contra_idx])
            n_p = float(probs[neut_idx])

            entail_scores.append(e_p)
            contra_scores.append(c_p)
            neut_scores.append(n_p)

            # Flag sentence as unsupported if contradiction is notable or entailment is low
            if c_p >= 0.40 or e_p < 0.35:
                unsupported_claims.append(sent)

        return {
            "status": "ok",
            "entailment": round(sum(entail_scores) / len(entail_scores), 4),
            "contradiction": round(sum(contra_scores) / len(contra_scores), 4),
            "neutral": round(sum(neut_scores) / len(neut_scores), 4),
            "unsupported_count": len(unsupported_claims),
            "unsupported_claims": unsupported_claims,
        }
    except Exception as exc:
        logger.error("NLI evaluation failed: %s", exc)
        return {
            "status": "unavailable",
            "reason": str(exc),
            "entailment": None,
            "contradiction": None,
            "neutral": None,
            "unsupported_count": 0,
            "unsupported_claims": [],
        }


def detect_hallucinations(article: str, summary: str) -> Dict[str, object]:
    """
    B. Identify numbers, dates/years, and capitalized entities in the summary
    that do not appear in the original source article.
    """
    article_lower = article.lower()
    article_norm = re.sub(r"[^a-z0-9\s]", " ", article_lower)

    # Numbers and years
    summary_numbers = set(re.findall(r"\b\d+(?:[.,]\d+)?%?\b", summary))
    unsupported_numbers = [
        num for num in sorted(summary_numbers) if num.lower() not in article_lower
    ]

    # Capitalized proper-noun candidates (skip sentence-initial words unless multi-word)
    sentences = _split_sentences(summary)
    entity_candidates = set()
    for sent in sentences:
        words = re.findall(r"\b[A-Za-z][A-Za-z'-]{2,}\b", sent)
        for idx, word in enumerate(words):
            if idx > 0 and word[0].isupper() and word.lower() not in _STOPWORDS:
                entity_candidates.add(word)

    unsupported_entities = [
        ent
        for ent in sorted(entity_candidates)
        if ent.lower() not in article_lower and ent.lower() not in article_norm
    ]

    total_flagged = len(unsupported_numbers) + len(unsupported_entities)
    return {
        "unsupported_numbers": unsupported_numbers,
        "unsupported_entities": unsupported_entities,
        "hallucinated_token_count": total_flagged,
    }


def compute_content_coverage(article: str, reference: str, summary: str) -> Dict[str, float]:
    """
    C. Measure key content-word coverage of the summary against both
    the reference highlights and the top article keywords.
    """
    def keywords(text: str) -> set:
        return {
            w.lower()
            for w in re.findall(r"[A-Za-z0-9]{3,}", text)
            if w.lower() not in _STOPWORDS
        }

    ref_kw = keywords(reference)
    art_kw = keywords(article)
    sum_kw = keywords(summary)

    ref_cov = len(ref_kw & sum_kw) / len(ref_kw) if ref_kw else 0.0
    art_cov = len(art_kw & sum_kw) / min(40, len(art_kw)) if art_kw else 0.0

    return {
        "reference_coverage": round(min(1.0, ref_cov), 4),
        "article_keyword_coverage": round(min(1.0, art_cov), 4),
    }


def _get_qa_model(force_cpu: bool = True):
    """Lazily load lightweight extractive QA model (defaults to CPU to preserve VRAM)."""
    global _QA_CACHE, _QA_UNAVAILABLE
    if _QA_UNAVAILABLE is not None:
        raise RuntimeError(_QA_UNAVAILABLE)
    if _QA_CACHE is not None:
        return _QA_CACHE

    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    logger.info("Loading QA verification model (%s) on %s", QA_MODEL_NAME, device)
    try:
        tokenizer = AutoTokenizer.from_pretrained(QA_MODEL_NAME)
        model = AutoModelForQuestionAnswering.from_pretrained(QA_MODEL_NAME)
    except Exception as exc:
        _QA_UNAVAILABLE = str(exc)
        raise
    model.to(device)
    model.eval()
    _QA_CACHE = (tokenizer, model, device)
    return _QA_CACHE


def verify_qa_factuality(article: str, summary: str, enable_qa: bool = True) -> Dict[str, object]:
    """
    D. Generate simple factual questions from entities/numbers in the summary
    and verify whether the article supports an answer.
    """
    if not enable_qa:
        return {"status": "skipped", "qa_checked": 0, "qa_mismatches": 0, "details": []}

    numbers = re.findall(r"\b\d+(?:[.,]\d+)?%?\b", summary)
    entities = re.findall(r"\b[A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})?\b", summary)

    questions = []
    for ent in entities[:2]:
        questions.append((ent, f"What happened involving {ent}?"))
    for num in numbers[:1]:
        questions.append((num, f"What does {num} refer to?"))

    if not questions:
        return {"status": "ok", "qa_checked": 0, "qa_mismatches": 0, "details": []}

    try:
        tokenizer, model, device = _get_qa_model(force_cpu=True)
        chunks = _chunk_article(article, chunk_words=300)
        mismatches = 0
        details = []

        for target, question in questions:
            context = _select_relevant_chunk(target, chunks)
            inputs = tokenizer(
                question,
                context,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)

            with torch.inference_mode():
                out = model(**inputs)
                start_idx = int(torch.argmax(out.start_logits))
                end_idx = int(torch.argmax(out.end_logits))
                score = float(torch.max(out.start_logits) + torch.max(out.end_logits))

            answer = ""
            if end_idx >= start_idx:
                answer = tokenizer.decode(
                    inputs["input_ids"][0][start_idx : end_idx + 1],
                    skip_special_tokens=True,
                ).strip()

            supported = bool(answer) and score > 0.0
            if not supported:
                mismatches += 1
            details.append({"question": question, "answer": answer, "supported": supported})

        return {
            "status": "ok",
            "qa_checked": len(questions),
            "qa_mismatches": mismatches,
            "details": details,
        }
    except Exception as exc:
        logger.error("QA verification failed: %s", exc)
        return {
            "status": "unavailable",
            "reason": str(exc),
            "qa_checked": 0,
            "qa_mismatches": 0,
            "details": [],
        }
