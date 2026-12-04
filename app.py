"""Streamlit web application for AI-Powered News Summarizer & Headline Generator."""

import html
import random

import streamlit as st
from datasets import load_from_disk

from config import PROCESSED_DIR, get_logger
from headline import generate_headline
from summarizer import load_fine_tuned_summarizer, summarize_article


logger = get_logger(__name__)

st.set_page_config(
    page_title="AI-Powered News Summarizer & Headline Generator",
    layout="centered",
)

EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:wght@400;600;700&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: #FAF8F4 !important;
    color: #1A1A1A !important;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

.block-container {
    max-width: 980px !important;
    padding-top: 2rem !important;
    padding-bottom: 3rem !important;
}

/* MASTHEAD */
.masthead {
    text-align: left;
    margin-bottom: 24px;
}
.masthead-kicker {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #B3261E;
    margin: 0 0 8px 0;
}
.masthead-title {
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-size: 38px;
    font-weight: 700;
    line-height: 1.15;
    color: #1A1A1A;
    margin: 0 0 8px 0;
}
.masthead-subtitle {
    font-size: 15px;
    color: #5F5B55;
    margin: 0 0 16px 0;
}
.rule-thick {
    border: none;
    border-top: 2px solid #1A1A1A;
    margin: 0 0 4px 0;
}
.rule-thin {
    border: none;
    border-top: 1px solid #D9D4CB;
    margin: 0 0 24px 0;
}

/* SECTION LABELS */
.section-label {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: #5F5B55;
    border-bottom: 1px solid #D9D4CB;
    padding-bottom: 6px;
    margin: 16px 0 12px 0;
}
.section-label-accent {
    color: #B3261E;
}

/* INPUT */
.stTextArea textarea {
    background-color: #FFFFFF !important;
    border: 1px solid #CFC9BE !important;
    border-radius: 4px !important;
    color: #1A1A1A !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 15px !important;
    line-height: 1.6 !important;
    padding: 12px !important;
    box-shadow: none !important;
}
.stTextArea textarea:focus {
    border-color: #1A1A1A !important;
    box-shadow: none !important;
}

.plain-count {
    font-size: 13px;
    color: #5F5B55;
    margin: 4px 0 12px 0;
}

/* BUTTONS */
.stButton > button[kind="primary"] {
    background-color: #B3261E !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 10px 18px !important;
    font-weight: 600 !important;
    font-size: 15px !important;
    box-shadow: none !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #8F1E18 !important;
}

.stButton > button[kind="secondary"] {
    background-color: transparent !important;
    color: #1A1A1A !important;
    border: 1px solid #1A1A1A !important;
    border-radius: 4px !important;
    padding: 8px 14px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    box-shadow: none !important;
}
.stButton > button[kind="secondary"]:hover {
    background-color: #F2EFE9 !important;
}

/* PIPELINE & STORY RESULTS */
.pipeline-line {
    font-size: 12px;
    color: #5F5B55;
    letter-spacing: 0.4px;
    margin: 20px 0 8px 0;
}
.story-headline {
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-size: 34px;
    font-weight: 700;
    line-height: 1.2;
    color: #1A1A1A;
    margin: 8px 0 16px 0;
}
.story-summary {
    font-family: 'Source Serif 4', Georgia, serif !important;
    font-size: 18px;
    line-height: 1.7;
    color: #1A1A1A;
    max-width: 72ch;
    margin: 8px 0 12px 0;
}
.story-byline {
    font-size: 13px;
    color: #5F5B55;
    margin: 0 0 16px 0;
}

/* METRICS INLINE ROW */
.metrics-inline {
    font-size: 13px;
    color: #5F5B55;
    padding: 10px 0;
    border-top: 1px solid #D9D4CB;
    border-bottom: 1px solid #D9D4CB;
    margin: 16px 0;
}
.metrics-inline strong {
    color: #1A1A1A;
    font-weight: 600;
}
.metrics-sep {
    color: #CFC9BE;
    margin: 0 10px;
}

/* ABOUT COLUMNS */
.about-col {
    padding: 4px 12px 4px 0;
}
.about-col-border {
    border-right: 1px solid #D9D4CB;
    padding-right: 16px;
}
.about-heading {
    font-size: 14px;
    font-weight: 700;
    color: #1A1A1A;
    margin: 0 0 6px 0;
}
.about-text {
    font-size: 13px;
    line-height: 1.55;
    color: #5F5B55;
    margin: 0;
}

/* ALERTS */
.editorial-alert {
    border-radius: 4px;
    padding: 12px 14px;
    font-size: 14px;
    margin: 10px 0;
}
.editorial-error {
    background-color: #FDF3F2;
    border: 1px solid #E5B8B4;
    color: #7F1D1D;
}
.editorial-warn {
    background-color: #FAF4E6;
    border: 1px solid #E2CFA3;
    color: #6B4F10;
}

/* FOOTER */
.editorial-footer {
    border-top: 1px solid #D9D4CB;
    padding-top: 14px;
    margin-top: 32px;
    font-size: 13px;
    color: #5F5B55;
    text-align: left;
}
</style>
"""


@st.cache_resource(show_spinner=False)
def get_cached_summarizer():
    """Load and cache the fine-tuned BART checkpoint across reruns."""
    return load_fine_tuned_summarizer()


def get_sample_article() -> str:
    """Load one article from processed_data/test if available."""
    if PROCESSED_DIR.exists():
        test_ds = load_from_disk(str(PROCESSED_DIR))["test"]
        if len(test_ds) > 0:
            idx = random.randint(0, min(50, len(test_ds) - 1))
            return str(test_ds[idx]["article"])
    return ""


def _friendly_gemini_message(exc: Exception) -> str:
    """Return a clean, user-friendly Gemini error message without secrets."""
    msg = str(exc)
    if "GEMINI_API_KEY" in msg or "missing" in msg.lower():
        return (
            "Gemini API key is not configured. Add GEMINI_API_KEY to your .env "
            "file in the project root to enable headline generation."
        )
    if "429" in msg or "rate" in msg.lower() or "busy" in msg.lower():
        return "Gemini is temporarily busy or rate-limited. Please try again in a moment."
    return "Could not generate headline from Gemini right now. Please try again shortly."


def main() -> None:
    st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)

    # --- Masthead ---
    st.markdown(
        """
        <div class="masthead">
            <div class="masthead-kicker">NEWS SUMMARIZER</div>
            <h1 class="masthead-title">AI-Powered News Summarizer &amp; Headline Generator</h1>
            <p class="masthead-subtitle">
                Transform long news articles into concise summaries and meaningful headlines using AI.
            </p>
            <hr class="rule-thick" />
            <hr class="rule-thin" />
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "article_input" not in st.session_state:
        st.session_state["article_input"] = ""
    if "result" not in st.session_state:
        st.session_state["result"] = None

    # --- Input Section ---
    st.markdown('<div class="section-label section-label-accent">INPUT</div>', unsafe_allow_html=True)

    col_sample, col_clear, _ = st.columns([1.8, 1.0, 4.2])
    if col_sample.button("Load sample article", use_container_width=True):
        sample = get_sample_article()
        if sample:
            st.session_state["article_input"] = sample
            st.session_state["result"] = None
            st.rerun()
        else:
            st.markdown(
                '<div class="editorial-alert editorial-warn">Sample dataset not found in processed_data/test.</div>',
                unsafe_allow_html=True,
            )

    if col_clear.button("Clear", use_container_width=True):
        st.session_state["article_input"] = ""
        st.session_state["result"] = None
        st.rerun()

    article_text = st.text_area(
        "News Article Text",
        key="article_input",
        height=220,
        label_visibility="collapsed",
        placeholder="Paste a news article here (at least 20 words)...",
    )

    stripped_text = article_text.strip()
    live_words = len(stripped_text.split()) if stripped_text else 0
    live_chars = len(article_text)
    st.markdown(
        f'<div class="plain-count">{live_words} words &middot; {live_chars} characters</div>',
        unsafe_allow_html=True,
    )

    if st.button("Generate Summary & Headline", type="primary"):
        if not stripped_text:
            st.markdown(
                '<div class="editorial-alert editorial-error">Please enter a news article before generating.</div>',
                unsafe_allow_html=True,
            )
        elif live_words < 20:
            st.markdown(
                f'<div class="editorial-alert editorial-warn">Your article is too short ({live_words} words). Please paste at least 20 words for a meaningful summary.</div>',
                unsafe_allow_html=True,
            )
        else:
            with st.spinner("Generating summary and headline..."):
                try:
                    get_cached_summarizer()
                    sum_res = summarize_article(article_text)

                    headline = ""
                    headline_error = None
                    try:
                        headline = generate_headline(article_text, sum_res["summary"])
                    except Exception as hl_exc:
                        logger.error("Gemini headline generation failed: %s", hl_exc)
                        headline_error = _friendly_gemini_message(hl_exc)

                    st.session_state["result"] = {
                        "original": stripped_text,
                        "summary": sum_res["summary"],
                        "headline": headline,
                        "headline_error": headline_error,
                        "input_words": sum_res["word_count"],
                        "summary_words": sum_res["summary_words"],
                        "elapsed_sec": sum_res["elapsed_sec"],
                    }
                except Exception as exc:
                    logger.exception("Summarization failed: %s", exc)
                    st.markdown(
                        '<div class="editorial-alert editorial-error">Unable to summarize this article right now. Please verify the input text and model files.</div>',
                        unsafe_allow_html=True,
                    )

    # --- Results Section (Newspaper Story Layout) ---
    result = st.session_state.get("result")
    if result:
        st.markdown(
            '<div class="pipeline-line">Preprocess &rarr; BART summary &rarr; Gemini headline</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-label">HEADLINE</div>', unsafe_allow_html=True)
        if result["headline_error"]:
            safe_err = html.escape(result["headline_error"])
            st.markdown(
                f'<div class="editorial-alert editorial-warn">{safe_err}</div>',
                unsafe_allow_html=True,
            )
        else:
            safe_headline = html.escape(result["headline"])
            st.markdown(f'<h2 class="story-headline">{safe_headline}</h2>', unsafe_allow_html=True)
            with st.expander("Copy Headline"):
                st.code(result["headline"], language=None)

        st.markdown('<div class="section-label">SUMMARY</div>', unsafe_allow_html=True)
        safe_summary = html.escape(result["summary"])
        st.markdown(f'<p class="story-summary">{safe_summary}</p>', unsafe_allow_html=True)
        st.markdown(
            '<div class="story-byline">Summary by fine-tuned BART &ndash; Headline by Google Gemini</div>',
            unsafe_allow_html=True,
        )
        with st.expander("Copy Summary"):
            st.code(result["summary"], language=None, wrap_lines=True)

        in_w = result["input_words"]
        out_w = result["summary_words"]
        ratio_pct = round((out_w / max(1, in_w)) * 100)
        st.markdown(
            f"""
            <div class="metrics-inline">
                Original <strong>{in_w} words</strong>
                <span class="metrics-sep">|</span>
                Summary <strong>{out_w} words</strong>
                <span class="metrics-sep">|</span>
                Compression <strong>{ratio_pct}%</strong>
                <span class="metrics-sep">|</span>
                <strong>{result['elapsed_sec']} s</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("Original Article"):
            st.write(result["original"])

    # --- About Section ---
    st.markdown('<div class="section-label">ABOUT</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="about-col about-col-border">
                <div class="about-heading">NLP Preprocessing</div>
                <p class="about-text">Cleans boilerplate news tags, normalizes whitespace, and chunks long articles.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="about-col about-col-border">
                <div class="about-heading">Transformers (BART)</div>
                <p class="about-text">Uses facebook/bart-base fine-tuned on 40,000 CNN/DailyMail articles (checkpoint-2500) for abstractive summarization.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="about-col">
                <div class="about-heading">LLM (Google Gemini)</div>
                <p class="about-text">Generates a concise, neutral headline grounded in the original article and summary.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- Footer ---
    st.markdown(
        '<div class="editorial-footer">Built with BART + Gemini</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
