"""Centralized configuration and logging for the News Summarizer & Headline Generator."""

import logging
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "cnn_dailymail_full"
PROCESSED_DIR = PROJECT_ROOT / "processed_data"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "summarizer" / "checkpoints" / "checkpoint-2500"
MODEL_DIR = CHECKPOINT_DIR if CHECKPOINT_DIR.exists() else (PROJECT_ROOT / "models" / "summarizer")
ENV_PATH = PROJECT_ROOT / ".env"

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128
CHUNK_TOKEN_LIMIT = 450
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
