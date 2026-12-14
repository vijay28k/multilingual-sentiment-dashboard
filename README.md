# Multilingual Sentiment Dashboard

A product-review analytics tool that performs sentiment analysis on **English and romanized Indian languages (Telugu & Tamil)**, breaks reviews down by aspect, and generates a downloadable PDF report.

Most sentiment tools assume clean, monolingual English. Real reviews in India are often code-mixed and typed in Roman script — e.g. *"camera chala bagundi but battery worst"*. This project is built to handle text the way people actually write it.

---

## Features

- **Multilingual sentiment analysis** — handles English plus romanized Telugu and Tamil
- **Hybrid engine** — a fast keyword lexicon handles obvious cases; a fine-tuned **XLM-RoBERTa** transformer takes over for ambiguous input
- **Transliteration** — converts Roman-script Indian-language text back to native script (Telugu / Tamil)
- **Aspect-based analysis** — classifies sentiment per feature: camera, battery, display, performance, design, speaker, heating
- **Batch mode** — upload a CSV or Excel file of reviews and get aggregate results
- **Keyword insights** — TF-IDF extraction surfaces top strengths and top concerns
- **PDF report** — one-click export of the full analysis.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Backend / API | FastAPI, Jinja2 |
| Model | PyTorch, XLM-RoBERTa (`xlm-roberta-base`) |
| NLP / ML | scikit-learn (TF-IDF), indic-transliteration |
| Data | pandas |
| Reporting | ReportLab |
| Alt. UI | Streamlit (`app.py`) |

---

## Project Structure

```
multilingual-sentiment-dashboard/
├── main.py            # FastAPI app (web UI, analysis, PDF export)
├── app.py             # Streamlit version of the dashboard
├── models/            # SelectiveModel definition
├── training/          # Model training code
├── scripts/           # Helper scripts
├── templates/         # Jinja2 HTML templates
├── requirements.txt
└── runtime.txt
```

---

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/vijay28k/multilingual-sentiment-dashboard.git
cd multilingual-sentiment-dashboard

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** The trained model weights (`selective_model.pth`) are required at runtime. Make sure the file is present in the project root before launching.

---

## Usage

**FastAPI web app:**

```bash
uvicorn main:app --reload
```

Then open `http://127.0.0.1:8000` in your browser. Enter a single review or upload a CSV/Excel file, view the per-review sentiment and aspect breakdown, and download the PDF report.

**Streamlit version:**

```bash
streamlit run app.py
```

---

## How It Works

1. **Input** — a single text review or a batch file (CSV/Excel).
2. **Transliteration** — romanized Telugu/Tamil is detected and converted to native script.
3. **Hybrid prediction** — a native-word lexicon resolves clear-cut cases instantly; everything else is passed to the fine-tuned XLM-RoBERTa model.
4. **Aspect tagging** — each review is matched against feature keywords (camera, battery, etc.) and tagged with the detected sentiment.
5. **Aggregation** — TF-IDF surfaces the most prominent strengths and concerns across all reviews.
6. **Report** — results are compiled into a downloadable PDF.

---

## Possible Improvements

- Add more Indian languages (Hindi, Kannada, Malayalam)
- Report model accuracy / F1 on a held-out test set
- Neutral sentiment class (currently binary positive/negative)
- Deploy a live demo

---

## Author

**Vijay Kumar (Tati Vijay Kumar)** — Final-year B.Tech, AI & Data Science
