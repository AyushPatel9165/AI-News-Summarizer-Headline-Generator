"""
preprocess.py
-------------
1. Finds a .csv dataset in the project folder (or loads `cnn_dailymail_full`
   from disk if no .csv is present — never downloads anything).
2. Checks shape, nulls, and duplicates, and drops only null/duplicate rows.
3. Cleans article text (removes "(CNN) --", "E-mail to a friend",
   "Watch ... »", and extra spaces/newlines).
4. Splits into train / validation / test (80% / 10% / 10%).
5. Tokenizes with the model's tokenizer and saves to `processed_data/`.
"""

import os
import re
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import pandas as pd
import torch
from datasets import Dataset, DatasetDict, concatenate_datasets, load_from_disk
from transformers import AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "processed_data"

MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128
TARGET_ROWS = 50000
RANDOM_SEED = 42


def get_model_name() -> str:
    """Use facebook/bart-base if GPU is available, otherwise t5-small."""
    return "facebook/bart-base" if torch.cuda.is_available() else "t5-small"


def find_csv_file() -> Path | None:
    """Search the project folder for a dataset .csv file (excluding venv)."""
    for csv_path in PROJECT_ROOT.rglob("*.csv"):
        if "venv" not in csv_path.parts:
            return csv_path
    return None


def clean_article_text(text: str) -> str:
    """Clean CNN/DailyMail article noise and extra whitespace."""
    if not isinstance(text, str):
        return ""
    # Remove "(CNN) --" or "(CNN)" prefix
    text = re.sub(r"\(CNN\)\s*--\s*", "", text, flags=re.IGNORECASE)
    # Remove "E-mail to a friend" boilerplate
    text = re.sub(r"E-mail to a friend\.?", "", text, flags=re.IGNORECASE)
    # Remove "Watch ... »" video links
    text = re.sub(r"Watch\s+[^»\n]{0,120}»", "", text, flags=re.IGNORECASE)
    # Collapse extra spaces and newlines
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_highlights_text(text: str) -> str:
    """Clean extra spaces and newlines in reference highlights."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text).strip()


def load_raw_dataframe() -> pd.DataFrame:
    """Load dataset from a local .csv file or local `cnn_dailymail_full` folder."""
    csv_path = find_csv_file()
    if csv_path is not None:
        print(f"Found CSV dataset: {csv_path}")
        df = pd.read_csv(csv_path)
    else:
        disk_path = PROJECT_ROOT / "cnn_dailymail_full"
        if not disk_path.exists():
            raise FileNotFoundError(
                "No .csv file or `cnn_dailymail_full` folder found in project root."
            )
        print(f"No .csv found; loading local dataset from disk: {disk_path}")
        ds_dict = load_from_disk(str(disk_path))
        combined = concatenate_datasets(list(ds_dict.values()))
        df = combined.to_pandas()

    return df


def main() -> None:
    df = load_raw_dataframe()

    # 1. Check shape, nulls, and duplicates
    print(f"\nRaw dataset shape: {df.shape}")
    print("Null values per column:")
    print(df.isnull().sum())

    required_cols = ["article", "highlights"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Expected column '{col}' not found in dataset.")

    # Drop null rows and duplicate articles
    df = df.dropna(subset=required_cols)
    dup_count = df.duplicated(subset=["article"]).sum()
    print(f"Duplicate article rows: {dup_count}")
    df = df.drop_duplicates(subset=["article"]).reset_index(drop=True)
    print(f"Shape after dropping nulls & duplicates: {df.shape}")

    if len(df) < TARGET_ROWS:
        raise ValueError(
            f"Source dataset has only {len(df)} clean rows, which is fewer than {TARGET_ROWS}."
        )

    # Sample exactly 50,000 rows with fixed seed 42
    df = df.sample(n=TARGET_ROWS, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f"Sampled {len(df)} rows (seed={RANDOM_SEED}).")

    # 2. Clean article and highlights text
    print("\nCleaning text...")
    df["article"] = df["article"].apply(clean_article_text)
    df["highlights"] = df["highlights"].apply(clean_highlights_text)
    df = df[(df["article"] != "") & (df["highlights"] != "")].reset_index(drop=True)

    # 3. Split into train / validation / test (80% / 10% / 10%)
    full_ds = Dataset.from_pandas(df[["article", "highlights"]], preserve_index=False)
    split_1 = full_ds.train_test_split(test_size=0.20, seed=42)
    split_2 = split_1["test"].train_test_split(test_size=0.50, seed=42)

    dataset_splits = DatasetDict(
        {
            "train": split_1["train"],
            "validation": split_2["train"],
            "test": split_2["test"],
        }
    )
    print(
        f"Splits -> train: {len(dataset_splits['train'])}, "
        f"validation: {len(dataset_splits['validation'])}, "
        f"test: {len(dataset_splits['test'])}"
    )

    # 4. Tokenize with the model's tokenizer
    model_name = get_model_name()
    print(f"\nTokenizing using {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    is_t5 = "t5" in model_name.lower()

    def tokenize_batch(batch):
        inputs = (
            [f"summarize: {doc}" for doc in batch["article"]]
            if is_t5
            else batch["article"]
        )
        model_inputs = tokenizer(
            inputs,
            max_length=MAX_INPUT_LENGTH,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["highlights"],
            max_length=MAX_TARGET_LENGTH,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized_splits = dataset_splits.map(
        tokenize_batch,
        batched=True,
        desc="Tokenizing splits",
    )

    # 5. Save processed dataset to disk
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tokenized_splits.save_to_disk(str(PROCESSED_DIR))
    print(f"\nSaved tokenized dataset to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
