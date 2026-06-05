Multilingual Sentiment Intelligence System
An AI-powered multilingual sentiment analysis platform that understands customer reviews written in **English, Telugu, Tamil, Hindi**, and even **romanized regional languages typed using English characters**. The system performs sentiment classification, aspect-based analysis, keyword extraction, dashboard visualization, and PDF report generation.

Project Overview
Customer feedback is one of the most valuable sources of business intelligence. However, manually analyzing thousands of multilingual reviews is difficult and time-consuming.

This project automates customer feedback analysis using **Natural Language Processing (NLP)** and **Deep Learning**, enabling businesses to understand customer opinions, identify strengths and weaknesses, and make data-driven decisions.

Key Features

###  Multilingual Sentiment Analysis

* Supports English, Telugu, Tamil, and Hindi reviews
* Handles multilingual customer feedback

###  Romanized Language Understanding

Understands regional languages typed using English characters.

Example:

```text
ee phone chala bagundi
```

Output:

```text
Positive
```

---

### 🤖 Transformer-Based Sentiment Prediction

* Uses XLM-RoBERTa architecture
* Context-aware sentiment analysis
* Positive and Negative classification

---

###  Aspect-Based Sentiment Analysis (ABSA)

Identifies sentiment related to specific product features.

Example:

```text
Battery is poor but camera is excellent
```

Output:

```text
Battery → Negative
Camera → Positive
```

---

### Business Intelligence Generation

Uses TF-IDF keyword extraction to identify:

* Top Strengths
* Top Concerns
* Frequently mentioned features

---

###  Bulk Review Analysis

Supports:

* CSV files
* Excel (.xlsx) files

---

###  Interactive Dashboard

Displays:

* Sentiment distribution
* Review analytics
* Strengths and concerns
* Aspect-level insights

---

###  PDF Report Generation

Generates downloadable sentiment analysis reports.

---

##  System Architecture

```text
User Input
(Text / CSV / XLS)
        ↓
Data Preprocessing
        ↓
Language Detection
        ↓
Transliteration
        ↓
Tokenization
        ↓
XLM-R Transformer
        ↓
Sentiment Prediction
        ↓
Aspect Analysis
        ↓
TF-IDF Extraction
        ↓
Dashboard Visualization
        ↓
PDF Report Generation
```

---

##  Technology Stack

### Backend

* FastAPI
* Uvicorn

### Frontend

* HTML5
* CSS3
* Jinja2 Templates

### AI & NLP

* PyTorch
* Hugging Face Transformers
* XLM-RoBERTa

### Data Processing

* Pandas
* NumPy

### Keyword Extraction

* Scikit-learn (TF-IDF)

### Transliteration

* Indic Transliteration

### Reporting

* ReportLab

### Deployment

* GitHub
* Render

---

##  Project Structure

```text
project/
│
├── main.py
├── selective_model.pth
├── requirements.txt
│
├── models/
│   └── selective_model.py
│
├── templates/
│   └── index.html
│
├── static/
│
└── sentiment_report.pdf
```

---

##  Installation

### Clone Repository

```bash
git clone https://github.com/your-username/multilingual-sentiment-dashboard.git
cd multilingual-sentiment-dashboard
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

##  Run Application

```bash
uvicorn main:app --reload
```

Open browser:

```text
http://127.0.0.1:8000
```

---

##  Sample Inputs

### English

```text
This phone is amazing
```

### Telugu Romanized

```text
ee phone chala bagundi
```

### Hindi Romanized

```text
ye phone bahut accha hai
```

### Mixed Review

```text
Battery is poor but camera is excellent
```

---

##  Expected Outputs

* Sentiment Prediction
* Confidence Score
* Aspect Analysis
* Strengths & Concerns
* Dashboard Analytics
* Downloadable PDF Report

---

##  Future Enhancements

* Sarcasm Detection
* Advanced Aspect-Based Sentiment Analysis
* Real-Time Social Media Monitoring
* Additional Indian Language Support
* Generative AI Review Summarization
* Cloud Scaling and Optimization

---

##  Academic Contribution

This project demonstrates the integration of:

* Deep Learning
* Natural Language Processing
* Transformer Models
* Multilingual AI
* Business Intelligence
* Web Deployment

to solve real-world multilingual customer feedback analysis challenges.

---

##  Author

**Vijay K**
Final Year Project
AI & Data Science

---

##  License

This project is developed for educational and research purposes. Feel free to use and extend it with proper attribution.

 If you found this project useful, consider giving the repository a star!
