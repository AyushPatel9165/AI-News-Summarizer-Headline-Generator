# AI-Powered News Summarizer and Headline Generator

## Project Overview
An end-to-end **AI-Powered News Summarizer and Headline Generator** built using:
- **NLP:** Text cleaning, deduplication, 80/10/10 split, and tokenization (`preprocess.py`)
- **Transformers:** Fine-tuned `facebook/bart-base` (or `t5-small` on CPU) for news summarization (`train_summarizer.py`)
- **LLM:** Google Gemini API (`gemini-3.5-flash-lite` via `google-genai`) for short headline generation (`headline.py`)
- **Evaluation:** ROUGE-1, ROUGE-2, and ROUGE-L on the test split (`evaluate.py`)
- **CLI Usage:** Paste a news article or run on test samples to print the generated Summary and Headline (`app.py`, `demo.py`)

---

## Technologies
- **Language:** Python 3.10
- **Deep Learning & Transformers:** PyTorch (CUDA 12.4), Hugging Face `transformers`, `accelerate`, `sentencepiece`
- **Data & NLP:** Hugging Face `datasets`, `pandas`, `scikit-learn`, regex text cleaning
- **LLM API:** `google-genai`, `python-dotenv` (`.env` configuration)
- **Evaluation:** `rouge-score` (ROUGE-1, ROUGE-2, ROUGE-L)

---

## Dataset
Loaded from the local `cnn_dailymail_full/` dataset (no external download during training/evaluation):

| Item | Value |
| :--- | :--- |
| Raw dataset rows | `311,971` (`article`, `highlights`, `id`) |
| Null rows | `0` |
| Duplicate articles dropped | `3,111` (leaving `308,860` unique rows) |
| Sampled subset | `50,000` rows (`random_state=42`) |
| **Train split (80%)** | **`40,000`** |
| **Validation split (10%)** | **`5,000`** |
| **Test split (10%)** | **`5,000`** |

---

## Model and Training
| Parameter | Value |
| :--- | :--- |
| Base model | `facebook/bart-base` |
| Epochs / Steps | `1` epoch (`2,500` steps) |
| Train / Eval batch size | `2` (train) / `4` (eval) |
| Gradient accumulation steps | `8` (effective batch size `16`) |
| Learning rate / Weight decay | `3e-5` / `0.01` |
| Precision | `fp16=True` (NVIDIA GeForce RTX 2050, 4 GB VRAM) |
| Max input / target length | `512` / `128` tokens |
| Checkpoint saving | Every `500` steps (`save_total_limit=2`) |

---

## Headline Generation (LLM)
- Implemented in `headline.py` using the **Google Gemini API** (`google-genai`).
- Model: `gemini-3.5-flash-lite` (configured via `GEMINI_MODEL` in `.env`, with `GEMINI_API_KEY` loaded from `.env` via `python-dotenv`).
- Uses a factual, neutral, non-clickbait prompt (`max 12 words`) and includes retry/backoff handling for transient API/rate-limit errors.

---

## Results
- **Validation loss (`eval_loss`):** `1.999` (from the 40,000-row / 1-epoch `facebook/bart-base` run)

| Metric (5,000 Test Articles) | Score (F1) |
| :--- | :---: |
| ROUGE-1 | pending |
| ROUGE-2 | pending |
| ROUGE-L | pending |

---

## Project Files

- `preprocess.py` — Loads the local dataset (`*.csv` or `cnn_dailymail_full/`), checks shape/nulls/duplicates, cleans text, samples 50,000 rows (`seed=42`), splits 80/10/10, and tokenizes into `processed_data/`.
- `train_summarizer.py` — Fine-tunes `facebook/bart-base` (GPU) or `t5-small` (CPU) and saves to `models/summarizer/`.
- `headline.py` — Generates a one-line headline using the Google Gemini API (`gemini-3.5-flash-lite`).
- `evaluate.py` — Evaluates the fine-tuned summarizer on the 5,000-article test split using ROUGE-1, ROUGE-2, and ROUGE-L.
- `app.py` — Interactive CLI script to paste an article and print its Summary and Headline.
- `demo.py` — CLI demo supporting pasted articles or `--test N` random test samples from `processed_data/test`.
- `requirements.txt` — Python dependencies.
- `.env.example` — Environment variable template (`GEMINI_API_KEY`, `GEMINI_MODEL`).

---

## How to Run (In Order)

Activate the existing virtual environment and configure `.env` (copy `.env.example` to `.env` and add your `GEMINI_API_KEY`):
```powershell
venv\Scripts\activate
```

1. **Preprocess & tokenize the dataset:**
   ```powershell
   python preprocess.py
   ```
2. **Fine-tune the summarizer:**
   ```powershell
   python train_summarizer.py
   ```
3. **Evaluate on the test set (ROUGE-1 / ROUGE-2 / ROUGE-L):**
   ```powershell
   python evaluate.py
   ```
4. **Test headline generation standalone (optional):**
   ```powershell
   python headline.py "Your news article or summary here"
   ```
5. **Run the interactive CLI app or demo:**
   ```powershell
   python app.py
   python demo.py --test 3
   ```

---

## Limitations
- Fine-tuned for `1` epoch on a `50,000`-row sample of CNN/DailyMail due to 4 GB laptop GPU constraints.
- Long articles exceeding `512` tokens are truncated during summarization.
- Headline generation relies on an external Gemini API call and requires an active internet connection and valid `GEMINI_API_KEY`.

## Future Work
- Train for more epochs (`2–3`) or on the full `311,971`-row dataset on higher-VRAM hardware.
- Add sentence-aware chunking for articles longer than `512` tokens.
- Add a lightweight web UI (e.g., Streamlit) on top of the existing pipeline.
