# 🛡️ Toxic Comment Detector — Cyberbullying Detection System

<p align="center">
  <b>An AI-powered NLP system for detecting toxic, abusive, and harmful online comments</b><br/>
  Binary classification · Multi-label toxicity breakdown · Streamlit UI · FastAPI REST
</p>

---

## 📋 Project Overview

The **Toxic Comment Detector** is a production-ready NLP pipeline that analyses online comments and classifies them across **6 toxicity categories** in real time. It ships with two model backends:

| Backend | Technology | Speed | Accuracy |
|---------|-----------|-------|----------|
| **Baseline** | TF-IDF + Logistic Regression | ⚡ Fast (< 50 ms) | Good |
| **Advanced** | `unitary/toxic-bert` (HuggingFace) | 🐢 Slower (~500 ms) | Best |

The project was designed for the [Jigsaw Toxic Comment Classification Challenge](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge) dataset but includes a built-in **synthetic demo dataset** so it runs out of the box — no Kaggle account required.

---

## ✨ Features

- ✅ **Binary classification** — Toxic / Non-Toxic verdict
- 📊 **Toxicity score** — 0–100% with animated gauge chart
- 🏷️ **Multi-label breakdown** — 6 categories with horizontal bar chart
- 🔴 **Toxic word highlighting** — visual in-text flagging
- 💬 **Batch moderation** — analyze up to 100 comments at once
- 🌙 **Dark / Light mode** toggle
- ⚖️ **Adjustable decision threshold** slider
- 🔌 **FastAPI REST endpoint** for programmatic access
- 🚀 **Auto-training** — trains baseline model automatically on first launch

---

## 📂 Project Structure

```
NLP_project/
├── app.py                    # Streamlit frontend (main entry point)
├── api.py                    # FastAPI REST API
├── requirements.txt          # Python dependencies
├── README.md
│
├── model/
│   ├── __init__.py
│   ├── train_model.py        # Training pipeline (TF-IDF + Logistic Regression)
│   ├── predict.py            # Prediction engine (baseline + BERT)
│   ├── tfidf_vectorizer.pkl  # Saved vectorizer (generated after training)
│   └── multilabel_clf.pkl    # Saved classifier (generated after training)
│
├── utils/
│   ├── __init__.py
│   └── preprocess.py         # Text cleaning, tokenization, highlighting
│
└── data/
    ├── generate_demo_data.py # Generates synthetic training data
    ├── demo_train.csv        # Synthetic dataset (auto-generated)
    └── train.csv             # (Optional) Real Jigsaw dataset
```

---

## 🏷️ Toxicity Categories

| # | Label | Description |
|---|-------|-------------|
| 1 | **Toxic** | General abusive language |
| 2 | **Severe Toxic** | Extreme abuse |
| 3 | **Obscene** | Explicit/offensive content |
| 4 | **Threat** | Direct threats of violence |
| 5 | **Insult** | Personal insults and name-calling |
| 6 | **Identity Hate** | Hate speech targeting identity groups |

---

## ⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Language | Python 3.9+ |
| ML | scikit-learn (TF-IDF, Logistic Regression) |
| Deep Learning | HuggingFace Transformers + PyTorch |
| Preprocessing | NLTK |
| Frontend UI | Streamlit |
| REST API | FastAPI + Uvicorn |
| Visualization | Plotly |
| Serialization | Joblib |

---

## 🚀 Quick Start

### 1. Clone / Navigate to the project

```bash
cd "d:\projects all\NLP_project"
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # macOS / Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Train the baseline model manually

The model auto-trains on first inference. To pre-train:

```bash
python model/train_model.py
```

### 5. Launch the Streamlit UI

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

### 6. (Optional) Run the FastAPI server

```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000/docs** for interactive API documentation.

---

## 🗂️ Using the Real Jigsaw Dataset

1. Download `train.csv` from the [Kaggle competition page](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data)
2. Place it at `data/train.csv`
3. Re-run training:
   ```bash
   python model/train_model.py
   ```

The trainer auto-detects and prefers `train.csv` over the demo dataset.

---

## 🔌 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Predict Single Comment
```bash
curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "You are such an idiot!", "model": "baseline"}'
```

**Response:**
```json
{
  "is_toxic": true,
  "verdict": "TOXIC",
  "toxicity_score": 87.34,
  "label_scores": {
    "Toxic": 87.34,
    "Severe Toxic": 12.10,
    "Obscene": 43.56,
    "Threat": 2.50,
    "Insult": 79.20,
    "Identity Hate": 4.80
  },
  "model_used": "baseline"
}
```

### Batch Moderation
```bash
curl -X POST http://localhost:8000/predict/batch \
     -H "Content-Type: application/json" \
     -d '{"comments": ["Great post!", "I hate you so much."], "model": "baseline"}'
```

---

## 🧠 Model Details

### Baseline (TF-IDF + Logistic Regression)

- **Vectorizer**: `TfidfVectorizer` — max 50,000 features, 1–2 n-grams, sublinear TF  
- **Classifier**: `OneVsRestClassifier` wrapping `LogisticRegression` (C=5.0)  
- **Labels**: 6 independent binary classifiers  
- **Training time**: ~10–30 seconds on demo data  

### Advanced (BERT)

- **Model**: [`unitary/toxic-bert`](https://huggingface.co/unitary/toxic-bert)  
- **Framework**: HuggingFace `transformers` pipeline  
- **Downloads automatically** on first use (~400 MB)  

---

## 🌐 Streamlit Cloud Deployment

1. Push your project to a public GitHub repository  
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in  
3. Click **New app** → select your repo → set **Main file path** to `app.py`  
4. Click **Deploy**

> **Note**: The BERT model needs ~400 MB download on first boot. For Streamlit Cloud, use the **Baseline** model to avoid memory limits.

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

<p align="center">Built with ❤️ using Python · scikit-learn · HuggingFace · Streamlit</p>
