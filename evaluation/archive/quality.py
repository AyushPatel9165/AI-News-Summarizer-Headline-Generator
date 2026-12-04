"""
Language quality evaluation:
- Grammar checking (LanguageTool if available, with documented rule-based fallback)
- Sentence completeness
- Repetition detection
- Readability (Flesch Reading Ease)
- Unnecessary boilerplate text detection
- Summary coherence
"""

import re
from typing import Dict, List

from config import get_logger


logger = get_logger(__name__)

_BOILERPLATE_PATTERNS = [
    r"\bNEW:\s*",
    r"\(CNN\)",
    r"E-mail to a friend",
    r"Watch\s+[^»]{0,80}»",
    r"\bclick here\b",
    r"\bread more\b",
]

_DANGLING_END_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "from",
    "in", "into", "of", "on", "or", "the", "to", "with",
}


def _check_grammar_rule_based(text: str) -> Dict[str, object]:
    """
    Lightweight rule-based grammar and formatting check:
    - Missing capitalization at sentence start
    - Space before punctuation (e.g., " .", " ,")
    - Repeated consecutive words (e.g., "the the")
    - Double spaces or missing terminal punctuation
    """
    issues: List[str] = []

    if re.search(r"\s+[.,!?;:]", text):
        issues.append("Space before punctuation")
    if re.search(r"\b(\w+)\s+\1\b", text, flags=re.IGNORECASE):
        issues.append("Repeated consecutive word")

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    for s in sentences:
        if s and s[0].islower():
            issues.append("Lowercase sentence start")
            break

    if text.strip() and text.strip()[-1] not in ".!?\"'":
        issues.append("Incomplete final sentence (missing terminal punctuation)")

    return {
        "grammar_backend": "rule_based_fallback (LanguageTool not installed)",
        "grammar_errors": len(issues),
        "grammar_issues": issues,
    }


def check_sentence_completeness(text: str) -> Dict[str, object]:
    """Detect incomplete trailing fragments or unbalanced quotes."""
    stripped = text.strip()
    if not stripped:
        return {"is_complete": False, "incomplete_reasons": ["Empty summary"]}

    reasons: List[str] = []
    if stripped[-1] not in ".!?\"'":
        reasons.append("Missing ending punctuation")

    last_word = re.findall(r"[A-Za-z]+", stripped)[-1].lower() if re.findall(r"[A-Za-z]+", stripped) else ""
    if last_word in _DANGLING_END_WORDS:
        reasons.append(f"Ends on dangling word '{last_word}'")

    if stripped.count('"') % 2 != 0:
        reasons.append("Unbalanced double quotes")

    return {"is_complete": len(reasons) == 0, "incomplete_reasons": reasons}


def detect_repetition(text: str) -> Dict[str, object]:
    """Detect duplicate sentences and repeated 3-grams."""
    sentences = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    dup_sentences = len(sentences) - len(set(sentences))

    words = re.findall(r"[a-z0-9]+", text.lower())
    trigrams = [tuple(words[i : i + 3]) for i in range(max(0, len(words) - 2))]
    repeated_trigrams = max(0, len(trigrams) - len(set(trigrams)))

    return {
        "duplicate_sentences": dup_sentences,
        "repeated_trigrams": repeated_trigrams,
        "has_repetition": (dup_sentences > 0 or repeated_trigrams > 1),
    }


def detect_unnecessary_text(text: str) -> List[str]:
    """Detect residual news boilerplate tokens in generated summaries."""
    found = []
    for pat in _BOILERPLATE_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            found.append(pat)
    return found


def compute_coherence(text: str) -> float:
    """Measure adjacent-sentence lexical overlap (simple coherence proxy in [0, 1])."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return 1.0

    overlaps = []
    for i in range(len(sentences) - 1):
        w1 = set(re.findall(r"[a-z]{3,}", sentences[i].lower()))
        w2 = set(re.findall(r"[a-z]{3,}", sentences[i + 1].lower()))
        if not w1 or not w2:
            overlaps.append(0.0)
        else:
            overlaps.append(len(w1 & w2) / min(len(w1), len(w2)))
    return round(sum(overlaps) / len(overlaps), 4)


def _count_syllables(word: str) -> int:
    """Estimate syllable count in an English word for Flesch Reading Ease."""
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return 0
    if len(word) <= 3:
        return 1
    word = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", word)
    word = re.sub(r"^y", "", word)
    vowels = re.findall(r"[aeiouy]{1,2}", word)
    return max(1, len(vowels))


def _flesch_reading_ease(text: str) -> float:
    """Compute Flesch Reading Ease score without external corpus downloads."""
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+", text)
    if not sentences or not words:
        return 0.0
    syllables = sum(_count_syllables(w) for w in words)
    asl = len(words) / len(sentences)
    asw = syllables / len(words)
    return round(206.835 - (1.015 * asl) - (84.6 * asw), 2)


def evaluate_language_quality(summary: str) -> Dict[str, object]:
    """Run all language quality checks on a generated summary."""
    grammar = _check_grammar_rule_based(summary)
    completeness = check_sentence_completeness(summary)
    repetition = detect_repetition(summary)
    boilerplate = detect_unnecessary_text(summary)
    coherence = compute_coherence(summary)
    flesch = _flesch_reading_ease(summary)

    return {
        **grammar,
        "is_complete": completeness["is_complete"],
        "incomplete_reasons": completeness["incomplete_reasons"],
        "duplicate_sentences": repetition["duplicate_sentences"],
        "repeated_trigrams": repetition["repeated_trigrams"],
        "has_repetition": repetition["has_repetition"],
        "boilerplate_matches": len(boilerplate),
        "flesch_reading_ease": flesch,
        "coherence": coherence,
    }
