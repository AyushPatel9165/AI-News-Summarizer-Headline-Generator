# AI-Powered News Summarizer & Headline Generator

**Requirement:** Develop an AI-powered News Summarizer and Headline Generator using **Natural Language Processing (NLP)**, **Transformers**, and **Large Language Models (LLMs)**.

---

## Pipeline

```text
Preprocess (NLP) -> Fine-Tuned BART Summary (Transformers) -> Gemini Headline (LLM) -> ROUGE Evaluation
```

1. **Preprocess (`preprocess.py`):** Cleans news boilerplate, removes nulls/duplicates, samples 50,000 articles, splits 80/10/10, and tokenizes text.
2. **Summarizer (`train_summarizer.py`, `summarizer.py`):** Fine-tunes `facebook/bart-base` on the 40,000-article training split (`1` epoch, `eval_loss: 1.999`) and handles long articles via sentence-aware chunking.
3. **Headline Generator (`headline.py`):** Uses the Google Gemini API (`gemini-3.5-flash-lite`) to generate a neutral, factual one-line headline grounded in the article and summary.
4. **Evaluation (`evaluate.py`):** Evaluates the fine-tuned BART summarizer on the 5,000-article test split using `ROUGE-1`, `ROUGE-2`, and `ROUGE-L`.
5. **Interfaces (`app.py`, `demo.py`):** Streamlit web application and CLI demo.

---

## Dataset

- **Source:** CNN/DailyMail (`abisee/cnn_dailymail`, `3.0.0`)
- **Subset Used:** `50,000` cleaned articles (`seed=42`, after dropping `3,111` duplicate articles):
  - **Train:** `40,000` articles (80%)
  - **Validation:** `5,000` articles (10%)
  - **Test:** `5,000` articles (10%)

> **Note:** The raw/processed datasets and the trained model weights (`models/summarizer/`) are **not** included in this repository due to their large file size. Follow the steps below to download, preprocess, and train locally.

---

## Setup Instructions

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Copy `.env.example` to `.env` and add your Google Gemini API key:
   ```powershell
   copy .env.example .env
   ```
   Edit `.env`:
   ```env
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=gemini-3.5-flash-lite
   ```

---

## How to Run

1. **Download the dataset:**
   ```powershell
   python download_dataset.py
   ```

2. **Preprocess & tokenize (50,000-article 80/10/10 split):**
   ```powershell
   python preprocess.py
   ```

3. **Train the BART summarizer:**
   ```powershell
   python train_summarizer.py
   ```

4. **Evaluate on the test split (ROUGE-1 / ROUGE-2 / ROUGE-L):**
   ```powershell
   python evaluate.py
   ```

5. **Run the CLI demo:**
   ```powershell
   python demo.py --test 3
   ```

6. **Run the Streamlit web application:**
   ```powershell
   streamlit run app.py
   ```

---

## ROUGE Results

*Evaluated on the 5,000-article CNN/DailyMail test split (fill in after running `python evaluate.py`):*

| Metric | Score (F1) |
| :--- | :---: |
| ROUGE-1 | *(pending — run `python evaluate.py`)* |
| ROUGE-2 | *(pending — run `python evaluate.py`)* |
| ROUGE-L | *(pending — run `python evaluate.py`)* |
