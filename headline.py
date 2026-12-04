"""Generates a short one-line news headline using the Gemini API."""

import os
import random
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

from config import DEFAULT_GEMINI_MODEL, ENV_PATH, get_logger


logger = get_logger(__name__)


def _get_client_and_model():
    """Load GEMINI_API_KEY and GEMINI_MODEL from .env without printing or hardcoding."""
    load_dotenv(dotenv_path=ENV_PATH, override=True)

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise EnvironmentError(
            f"GEMINI_API_KEY is missing. Create {ENV_PATH} and set GEMINI_API_KEY."
        )

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    return genai.Client(api_key=api_key), model_name


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for HTTP 429 rate-limit or 500/502/503/504 transient errors."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "500",
            "502",
            "503",
            "504",
            "resource_exhausted",
            "rate limit",
            "unavailable",
            "high demand",
        )
    )


def _is_model_not_found_error(exc: Exception) -> bool:
    """Return True if the requested Gemini model was not found."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 404:
        return True
    msg = str(exc).lower()
    return "not found" in msg or "404" in msg or "is not supported" in msg


def generate_headline(
    article_text: str,
    summary_text: str = "",
    max_retries: int = 5,
) -> str:
    """
    Generate a short, neutral one-line headline (max 12 words) using the
    original news article and its BART summary via the Gemini API.
    """
    if not isinstance(article_text, str) or not article_text.strip():
        raise ValueError("Input article text for headline generation cannot be empty.")

    client, model_name = _get_client_and_model()

    summary_block = (
        f"Summary:\n{summary_text.strip()}\n\n"
        if isinstance(summary_text, str) and summary_text.strip()
        else ""
    )

    prompt = (
        "Generate ONE short news headline (maximum 12 words) based on the news article "
        "and summary below.\n"
        "Rules:\n"
        "- Use only facts present in the article and summary.\n"
        "- Keep the headline neutral, accurate, and non-clickbait.\n"
        "- Return ONLY the headline text on a single line, with no quotes or extra text.\n\n"
        f"{summary_block}"
        f"Article:\n{article_text.strip()[:6000]}"
    )

    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.2),
            )
            raw = (response.text or "").strip()
            if not raw:
                raise ValueError("Gemini returned an empty headline.")

            first_line = raw.splitlines()[0].strip().strip('"\'')
            words = first_line.split()[:12]
            return " ".join(words).rstrip(".,;:- ").strip()

        except Exception as exc:
            last_error = exc
            if _is_retryable_error(exc):
                if attempt < max_retries - 1:
                    delay = (2 ** (attempt + 1)) + random.uniform(0.0, 1.0)
                    logger.warning("Gemini transient error (attempt %d/%d), retrying in %.1fs", attempt + 1, max_retries, delay)
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"Gemini model {model_name!r} is temporarily busy or rate-limited "
                    f"after {max_retries} attempts. Please try again shortly. ({exc})"
                ) from exc
            if _is_model_not_found_error(exc):
                raise RuntimeError(
                    f"Gemini model {model_name!r} was not found. "
                    f"Check GEMINI_MODEL in {ENV_PATH}. ({exc})"
                ) from exc
            raise RuntimeError(f"Gemini API error: {exc}") from exc

    raise RuntimeError(f"Gemini API failed after {max_retries} attempts: {last_error}")


if __name__ == "__main__":
    import sys

    sample = " ".join(sys.argv[1:]).strip()
    if not sample:
        print('Usage: python headline.py "<article text>"')
    else:
        print("Headline:", generate_headline(sample))
