"""
Headline evaluation module:
Evaluates Gemini-generated headlines separately against the original article
(relevance, factual consistency, main-event coverage, hallucinated tokens,
length & readability, and topic similarity).
"""

import re
from typing import Dict

from evaluation.factuality import detect_hallucinations, evaluate_nli_factuality
from evaluation.quality import _flesch_reading_ease


_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "was", "are", "were", "be", "has", "have",
}


def evaluate_headline(article: str, summary: str, headline: str, force_cpu: bool = True) -> Dict[str, object]:
    """Evaluate a Gemini-generated headline against the original article."""
    if not headline or not headline.strip():
        return {
            "status": "empty",
            "word_count": 0,
            "length_ok": False,
            "article_topic_overlap": 0.0,
            "main_event_coverage": 0.0,
            "nli_entailment": None,
            "nli_contradiction": None,
            "hallucinated_tokens": 0,
            "flesch_reading_ease": 0.0,
        }

    words = headline.split()
    word_count = len(words)
    length_ok = 3 <= word_count <= 12

    # Relevance / topic overlap with the first 200 words (lead) of the article
    lead_text = " ".join(article.split()[:200])
    hl_terms = {
        w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", headline) if w.lower() not in _STOPWORDS
    }
    lead_terms = {
        w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", lead_text) if w.lower() not in _STOPWORDS
    }
    sum_terms = {
        w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", summary) if w.lower() not in _STOPWORDS
    }

    topic_overlap = len(hl_terms & lead_terms) / len(hl_terms) if hl_terms else 0.0
    event_coverage = len(hl_terms & sum_terms) / len(hl_terms) if hl_terms else 0.0

    # Factual consistency against the original article
    nli = evaluate_nli_factuality(article, headline, force_cpu=force_cpu)
    hallucinations = detect_hallucinations(article, headline)

    readability = _flesch_reading_ease(headline)

    return {
        "status": "ok",
        "word_count": word_count,
        "length_ok": length_ok,
        "article_topic_overlap": round(topic_overlap, 4),
        "main_event_coverage": round(event_coverage, 4),
        "nli_entailment": nli.get("entailment"),
        "nli_contradiction": nli.get("contradiction"),
        "hallucinated_tokens": hallucinations["hallucinated_token_count"],
        "flesch_reading_ease": readability,
    }
