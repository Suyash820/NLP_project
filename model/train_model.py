"""
model/train_model.py
--------------------
Trains a multi-label toxicity classifier using TF-IDF features and
Logistic Regression. Saves vectorizer and classifier to disk.

Usage:
    python model/train_model.py
"""

import os
import sys
import warnings
import joblib
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Resolve paths relative to project root
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "multilabel_clf.pkl")

LABEL_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]

# ---------------------------------------------------------------------------
# Ensure project root is on sys.path so utils can be imported
# ---------------------------------------------------------------------------

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.preprocess import full_preprocess, load_nltk_resources


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data() -> pd.DataFrame:
    """
    Load training data. Prefers the real Jigsaw train.csv if present,
    otherwise falls back to the synthetic demo_train.csv.

    Returns:
        DataFrame with 'comment_text' and 6 label columns.

    Raises:
        FileNotFoundError: If neither dataset file is found.
    """
    real_path = os.path.join(DATA_DIR, "train.csv")
    demo_path = os.path.join(DATA_DIR, "demo_train.csv")

    if os.path.exists(real_path):
        print(f"[INFO] Loading real Jigsaw dataset from '{real_path}'")
        df = pd.read_csv(real_path)
    elif os.path.exists(demo_path):
        print(f"[INFO] Loading demo dataset from '{demo_path}'")
        df = pd.read_csv(demo_path)
    else:
        # Generate demo data on-the-fly
        print("[INFO] No dataset found — generating synthetic demo data...")
        sys.path.insert(0, DATA_DIR)
        from generate_demo_data import generate_dataset
        df = generate_dataset(output_path=demo_path)

    # Validate required columns
    required = ["comment_text"] + LABEL_COLUMNS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")

    # Fill any NaN in text
    df["comment_text"] = df["comment_text"].fillna("").astype(str)

    # Fill any NaN in labels with 0
    for col in LABEL_COLUMNS:
        df[col] = df[col].fillna(0).astype(int)

    print(f"[INFO] Dataset loaded: {len(df)} rows")
    return df


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def preprocess_corpus(texts: pd.Series) -> list:
    """Apply full_preprocess to a Series of texts."""
    load_nltk_resources()
    return [full_preprocess(t) for t in texts]


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(df: pd.DataFrame = None, save: bool = True):
    """
    Full training pipeline.

    1. Load data (if not provided)
    2. Preprocess texts
    3. TF-IDF vectorisation
    4. Train OneVsRest Logistic Regression (6 labels)
    5. Evaluate and print F1 scores
    6. Persist vectorizer and classifier to disk

    Args:
        df: Optional pre-loaded DataFrame.
        save: Whether to save model artifacts to disk.

    Returns:
        Tuple of (vectorizer, classifier)
    """
    if df is None:
        df = load_data()

    print("[INFO] Preprocessing text corpus...")
    texts_clean = preprocess_corpus(df["comment_text"])

    labels = df[LABEL_COLUMNS].values  # shape (n_samples, 6)

    # Train / validation split
    X_train, X_val, y_train, y_val = train_test_split(
        texts_clean, labels, test_size=0.15, random_state=42
    )

    print(f"[INFO] Training set: {len(X_train)} | Validation set: {len(X_val)}")

    # TF-IDF Vectorizer
    print("[INFO] Fitting TF-IDF vectorizer...")
    vectorizer = TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        min_df=1,
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_val_tfidf = vectorizer.transform(X_val)

    # Multi-label Logistic Regression
    print("[INFO] Training multi-label classifier...")
    base_lr = LogisticRegression(
        C=5.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
    )
    classifier = OneVsRestClassifier(base_lr, n_jobs=-1)
    classifier.fit(X_train_tfidf, y_train)

    # Evaluation
    y_pred = classifier.predict(X_val_tfidf)
    macro_f1 = f1_score(y_val, y_pred, average="macro", zero_division=0)
    print(f"\n[EVAL] Macro F1 score: {macro_f1:.4f}")
    print("\n[EVAL] Per-label classification report:")
    # Per-label scores
    for i, label in enumerate(LABEL_COLUMNS):
        f1 = f1_score(y_val[:, i], y_pred[:, i], zero_division=0)
        print(f"       {label:<15} F1={f1:.4f}")

    # Save artifacts
    if save:
        joblib.dump(vectorizer, VECTORIZER_PATH)
        joblib.dump(classifier, CLASSIFIER_PATH)
        print(f"\n[INFO] Vectorizer saved → {VECTORIZER_PATH}")
        print(f"[INFO] Classifier saved  → {CLASSIFIER_PATH}")

    return vectorizer, classifier


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train()
    print("\n[INFO] Training complete ✓")
