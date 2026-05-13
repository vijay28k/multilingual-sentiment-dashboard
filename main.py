from fastapi import FastAPI, Request, Form, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates

import torch
import pandas as pd
import re

from transformers import AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet

from models.selective_model import SelectiveModel

# --------------------------------------------------
# FASTAPI APP
# --------------------------------------------------

app = FastAPI()

templates = Jinja2Templates(directory="templates")

# --------------------------------------------------
# GLOBAL REPORT STORAGE
# --------------------------------------------------

latest_report_data = {}

# --------------------------------------------------
# DEVICE
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# --------------------------------------------------
# TOKENIZER
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(
    "xlm-roberta-base"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = SelectiveModel()

model.load_state_dict(
    torch.load(
        "selective_model.pth",
        map_location=device
    )
)

model.to(device)

model.eval()

# --------------------------------------------------
# STOPWORDS
# --------------------------------------------------

stopwords = {

    "this", "that", "with", "have", "from",

    "they", "them", "very", "really",

    "were", "been", "their", "there",

    "about", "would", "could", "should",

    "phone", "mobile"

}

# --------------------------------------------------
# MULTILINGUAL SENTIMENT WORDS
# --------------------------------------------------

positive_words_native = [

    "bagundi",
    "super",
    "nachindi",
    "manchidi",
    "nalla",
    "arumai",
    "excellent",
    "good",
    "awesome",
    "best"

]

negative_words_native = [

    "worst",
    "bad",
    "ledu",
    "mosam",
    "chetta",
    "waste",
    "poor",
    "terrible",
    "disappointing"

]

# --------------------------------------------------
# KEYWORD EXTRACTION
# --------------------------------------------------

def extract_keywords(text):

    words = re.findall(
        r'\b[a-zA-Z]{4,}\b',
        text.lower()
    )

    keywords = [

        w for w in words

        if w not in stopwords

    ]

    return keywords

# --------------------------------------------------
# TF-IDF KEYWORD EXTRACTION
# --------------------------------------------------

def extract_tfidf_keywords(texts, top_n=5):

    try:

        texts = [

            text for text in texts

            if text.strip() != ""

        ]

        if len(texts) == 0:

            return []

        vectorizer = TfidfVectorizer(

            stop_words='english',

            max_features=50

        )

        tfidf_matrix = vectorizer.fit_transform(texts)

        feature_names = vectorizer.get_feature_names_out()

        scores = tfidf_matrix.sum(axis=0).A1

        word_scores = list(

            zip(feature_names, scores)

        )

        sorted_words = sorted(

            word_scores,

            key=lambda x: x[1],

            reverse=True

        )

        return sorted_words[:top_n]

    except:

        return []

# --------------------------------------------------
# ASPECT-BASED SENTIMENT ANALYSIS
# --------------------------------------------------

aspects = {

    "camera": ["camera", "photo", "picture"],

    "battery": ["battery", "charging"],

    "display": ["display", "screen"],

    "performance": ["performance", "speed", "gaming"],

    "design": ["design", "build"],

    "speaker": ["speaker", "sound", "audio"],

    "heating": ["heating", "heat", "overheating"]

}

def extract_aspects(review, sentiment):

    found_aspects = []

    review_lower = review.lower()

    for aspect, keywords in aspects.items():

        for word in keywords:

            if word in review_lower:

                found_aspects.append({

                    "aspect": aspect,

                    "sentiment": sentiment

                })

                break

    return found_aspects

# --------------------------------------------------
# TRANSLITERATION FUNCTION
# --------------------------------------------------

def transliterate_text(text):

    try:

        text_lower = text.lower()

        # Telugu-style romanized words
        telugu_words = [

            "bagundi",
            "nachindi",
            "ledu",
            "chala",
            "undi"

        ]

        # Tamil-style romanized words
        tamil_words = [

            "romba",
            "nalla",
            "mosam",
            "irukku"

        ]

        # Telugu Detection
        if any(

            word in text_lower

            for word in telugu_words

        ):

            converted = transliterate(

                text,

                sanscript.ITRANS,

                sanscript.TELUGU

            )

            return converted

        # Tamil Detection
        elif any(

            word in text_lower

            for word in tamil_words

        ):

            converted = transliterate(

                text,

                sanscript.ITRANS,

                sanscript.TAMIL

            )

            return converted

        return text

    except Exception as e:

        print("Transliteration Error:", e)

        return text

# --------------------------------------------------
# SENTIMENT PREDICTION
# --------------------------------------------------

def predict_sentiment(text):

    original_text = text

    # Transliteration
    text = transliterate_text(text)

    print("Processed Text:", text)

    # ------------------------------------------
    # HYBRID MULTILINGUAL SENTIMENT CHECK
    # ------------------------------------------

    original_lower = original_text.lower()

    if any(

        word in original_lower

        for word in positive_words_native

    ):

        sentiment = "Positive"

        confidence = 0.95

        keywords = extract_keywords(original_text)

        return sentiment, confidence, keywords

    elif any(

        word in original_lower

        for word in negative_words_native

    ):

        sentiment = "Negative"

        confidence = 0.95

        keywords = extract_keywords(original_text)

        return sentiment, confidence, keywords

    # ------------------------------------------
    # TRANSFORMER PREDICTION
    # ------------------------------------------

    inputs = tokenizer(

        text,

        return_tensors="pt",

        truncation=True,

        padding=True,

        max_length=128

    )

    input_ids = inputs["input_ids"].to(device)

    attention_mask = inputs["attention_mask"].to(device)

    with torch.no_grad():

        logits, scores = model(

            input_ids,

            attention_mask

        )

        probs = torch.softmax(

            logits,

            dim=1

        )

        confidence = probs.max().item()

        prediction = torch.argmax(

            probs,

            dim=1

        ).item()

    sentiment = (

        "Positive"

        if prediction == 1
        else "Negative"

    )

    keywords = extract_keywords(original_text)

    return sentiment, confidence, keywords

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    return templates.TemplateResponse(

        "index.html",

        {

            "request": request

        }

    )

# --------------------------------------------------
# ANALYZE ROUTE
# --------------------------------------------------

@app.post("/analyze", response_class=HTMLResponse)
async def analyze(

    request: Request,

    text: str = Form(None),

    file: UploadFile = File(None)

):

    reviews = []

    try:

        # ------------------------------------------
        # SINGLE TEXT INPUT
        # ------------------------------------------

        if text and text.strip() != "":

            reviews.append(text)

        # ------------------------------------------
        # FILE INPUT
        # ------------------------------------------

        if file and file.filename != "":

            print("Uploaded File:", file.filename)

            if file.filename.endswith(".csv"):

                df = pd.read_csv(file.file)

            elif file.filename.endswith(".xlsx"):

                df = pd.read_excel(file.file)

            else:

                return templates.TemplateResponse(

                    "index.html",

                    {

                        "request": request,

                        "error": "Unsupported file format"

                    }

                )

            print(df.head())

            reviews = (

                df.iloc[:, 0]

                .dropna()

                .astype(str)

                .tolist()

            )

            print("Loaded Reviews:", reviews)

        # ------------------------------------------
        # EMPTY INPUT
        # ------------------------------------------

        if len(reviews) == 0:

            return templates.TemplateResponse(

                "index.html",

                {

                    "request": request,

                    "error": "Please enter text or upload a file."

                }

            )

        # ------------------------------------------
        # ANALYSIS
        # ------------------------------------------

        results = []

        pos_count = 0

        neg_count = 0

        positive_words = []

        negative_words = []

        for review in reviews:

            sentiment, confidence, keywords = predict_sentiment(review)

            aspect_results = extract_aspects(

                review,

                sentiment

            )

            results.append({

                "review": review,

                "sentiment": sentiment,

                "confidence": round(confidence, 3),

                "aspects": aspect_results

            })

            if sentiment == "Positive":

                pos_count += 1

                positive_words.extend(keywords)

            else:

                neg_count += 1

                negative_words.extend(keywords)

        # ------------------------------------------
        # TF-IDF KEYWORDS
        # ------------------------------------------

        positive_text = " ".join(positive_words)

        negative_text = " ".join(negative_words)

        top_positive = extract_tfidf_keywords(

            [positive_text]

        )

        top_negative = extract_tfidf_keywords(

            [negative_text]

        )

        # ------------------------------------------
        # STORE DATA FOR PDF REPORT
        # ------------------------------------------

        global latest_report_data

        latest_report_data = {

            "total_reviews": len(results),

            "positive": pos_count,

            "negative": neg_count,

            "strengths": top_positive,

            "concerns": top_negative,

            "results": results

        }

        # ------------------------------------------
        # RETURN RESULTS
        # ------------------------------------------

        return templates.TemplateResponse(

            "index.html",

            {

                "request": request,

                "results": results,

                "positive": pos_count,

                "negative": neg_count,

                "strengths": top_positive,

                "concerns": top_negative

            }

        )

    except Exception as e:

        print("ERROR:", str(e))

        return templates.TemplateResponse(

            "index.html",

            {

                "request": request,

                "error": str(e)

            }

        )

# --------------------------------------------------
# PDF REPORT DOWNLOAD
# --------------------------------------------------

@app.get("/download-report")
async def download_report():

    file_path = "sentiment_report.pdf"

    doc = SimpleDocTemplate(file_path)

    styles = getSampleStyleSheet()

    content = []

    # ------------------------------------------
    # TITLE
    # ------------------------------------------

    title = Paragraph(

        "<b>Multilingual Sentiment Analysis Report</b>",

        styles['Title']

    )

    content.append(title)

    content.append(Spacer(1, 20))

    # ------------------------------------------
    # SUMMARY
    # ------------------------------------------

    summary = f"""

    Total Reviews: {latest_report_data.get('total_reviews', 0)}<br/>
    Positive Reviews: {latest_report_data.get('positive', 0)}<br/>
    Negative Reviews: {latest_report_data.get('negative', 0)}

    """

    content.append(

        Paragraph(summary, styles['Normal'])

    )

    content.append(Spacer(1, 20))

    # ------------------------------------------
    # STRENGTHS
    # ------------------------------------------

    strengths_text = "<b>Top Strengths:</b><br/>"

    for s in latest_report_data.get('strengths', []):

        strengths_text += f"• {s[0]}<br/>"

    content.append(

        Paragraph(strengths_text, styles['Normal'])

    )

    content.append(Spacer(1, 20))

    # ------------------------------------------
    # CONCERNS
    # ------------------------------------------

    concerns_text = "<b>Top Concerns:</b><br/>"

    for c in latest_report_data.get('concerns', []):

        concerns_text += f"• {c[0]}<br/>"

    content.append(

        Paragraph(concerns_text, styles['Normal'])

    )

    content.append(Spacer(1, 20))

    # ------------------------------------------
    # REVIEW ANALYSIS
    # ------------------------------------------

    reviews_heading = Paragraph(

        "<b>Review Analysis</b>",

        styles['Heading2']

    )

    content.append(reviews_heading)

    content.append(Spacer(1, 10))

    for r in latest_report_data.get('results', []):

        review_text = f"""

        <b>Review:</b> {r['review']}<br/>
        <b>Sentiment:</b> {r['sentiment']}<br/>
        <b>Confidence:</b> {r['confidence']}<br/>

        """

        content.append(

            Paragraph(review_text, styles['Normal'])

        )

        content.append(Spacer(1, 12))

    # ------------------------------------------
    # BUILD PDF
    # ------------------------------------------

    doc.build(content)

    return FileResponse(

        file_path,

        media_type='application/pdf',

        filename='sentiment_report.pdf'

    )