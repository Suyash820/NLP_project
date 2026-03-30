"""
model/predict.py
----------------
Prediction module for the Toxic Comment Detector.

Provides two backends:
  - baseline : TF-IDF + Logistic Regression (fast, local)
  - bert      : HuggingFace unitary/toxic-bert pipeline (requires internet)

Entry point: predict(text, model="baseline") -> dict
"""

import os
import sys
import warnings
import joblib
import numpy as np
from typing import Dict, Any

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Resolve paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT_ROOT, "model")

VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
CLASSIFIER_PATH = os.path.join(MODEL_DIR, "multilabel_clf.pkl")

LABEL_COLUMNS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
LABEL_DISPLAY = ["Toxic", "Severe Toxic", "Obscene", "Threat", "Insult", "Identity Hate"]

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.preprocess import full_preprocess

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_vectorizer = None
_classifier = None
_bert_pipeline = None


def _ensure_models_trained() -> None:
    """Auto-train baseline model if .pkl files are missing."""
    if not os.path.exists(VECTORIZER_PATH) or not os.path.exists(CLASSIFIER_PATH):
        print("[INFO] Model artifacts not found. Running training pipeline...")
        from model.train_model import train
        train()


def load_baseline_models():
    """
    Lazy-load the TF-IDF vectoriser and multi-label classifier.

    Returns:
        Tuple of (vectorizer, classifier)
    """
    global _vectorizer, _classifier

    if _vectorizer is None or _classifier is None:
        _ensure_models_trained()
        _vectorizer = joblib.load(VECTORIZER_PATH)
        _classifier = joblib.load(CLASSIFIER_PATH)
        print("[INFO] Baseline model loaded.")

    return _vectorizer, _classifier


def load_bert_pipeline():
    """
    Lazy-load the HuggingFace toxic-bert pipeline.

    Returns:
        transformers.Pipeline object
    """
    global _bert_pipeline

    if _bert_pipeline is None:
        try:
            from transformers import pipeline
            print("[INFO] Loading BERT model (unitary/toxic-bert) — this may take a moment...")
            _bert_pipeline = pipeline(
                "text-classification",
                model="unitary/toxic-bert",
                return_all_scores=True,
            )
            print("[INFO] BERT pipeline loaded.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load BERT pipeline: {e}\n"
                "Ensure 'transformers' and 'torch' are installed and you have internet access."
            )

    return _bert_pipeline


# ---------------------------------------------------------------------------
# Prediction helpers
# ---------------------------------------------------------------------------

def _build_result(
    is_toxic: bool,
    toxicity_score: float,
    label_scores: Dict[str, float],
) -> Dict[str, Any]:
    """Assemble a standardised prediction result dictionary."""
    return {
        "is_toxic": is_toxic,
        "verdict": "TOXIC" if is_toxic else "NON-TOXIC",
        "toxicity_score": round(float(toxicity_score) * 100, 2),  # 0–100 %
        "label_scores": {
            display: round(float(score) * 100, 2)
            for display, score in zip(LABEL_DISPLAY, label_scores.values())
        },
    }


def predict_baseline(text: str) -> Dict[str, Any]:
    """
    Run the TF-IDF + Logistic Regression model on input text.

    Args:
        text: Raw user input string.

    Returns:
        Standardised result dict with 'is_toxic', 'verdict',
        'toxicity_score', and 'label_scores'.
    """
    vectorizer, classifier = load_baseline_models()

    # Preprocess
    cleaned = full_preprocess(text)
    if not cleaned.strip():
        # Empty after cleaning → treat as non-toxic
        return _build_result(False, 0.0, {k: 0.0 for k in LABEL_COLUMNS})

    # Vectorise
    X = vectorizer.transform([cleaned])

    # Probabilities per label
    try:
        proba_matrix = classifier.predict_proba(X)  # list of arrays, one per label
    except AttributeError:
        # Fallback for classifiers without predict_proba
        preds = classifier.predict(X)[0]
        proba_matrix = [[np.array([1 - p, p]) for p in preds]]

    # Extract positive-class probability for each label
    label_probs = {}
    for i, label in enumerate(LABEL_COLUMNS):
        estimator = classifier.estimators_[i]
        try:
            prob = estimator.predict_proba(X)[0][1]
        except Exception:
            prob = float(classifier.predict(X)[0][i])
        label_probs[label] = float(prob)

    # Overall toxicity score = max label probability (dominated by 'toxic' label)
    toxicity_score = label_probs.get("toxic", max(label_probs.values()))
    is_toxic = toxicity_score >= 0.5

    return _build_result(is_toxic, toxicity_score, label_probs)


def predict_bert(text: str) -> Dict[str, Any]:
    """
    Run the unitary/toxic-bert HuggingFace pipeline on input text.

    The model returns scores for labels: toxic, severe_toxic, obscene,
    threat, insult, identity_hate.

    Args:
        text: Raw user input string.

    Returns:
        Standardised result dict.
    """
    pipe = load_bert_pipeline()

    # Truncate very long texts (BERT max 512 tokens)
    truncated = text[:1500]

    try:
        results = pipe(truncated)[0]  # list of {label, score} dicts
    except Exception as e:
        raise RuntimeError(f"BERT inference failed: {e}")

    # Map BERT label names to our schema
    bert_label_map = {
        "toxic": "toxic",
        "severe_toxic": "severe_toxic",
        "obscene": "obscene",
        "threat": "threat",
        "insult": "insult",
        "identity_hate": "identity_hate",
    }

    label_probs: Dict[str, float] = {col: 0.0 for col in LABEL_COLUMNS}
    for item in results:
        raw_label = item["label"].lower().replace(" ", "_")
        if raw_label in bert_label_map:
            label_probs[bert_label_map[raw_label]] = float(item["score"])

    toxicity_score = label_probs.get("toxic", max(label_probs.values(), default=0.0))
    is_toxic = toxicity_score >= 0.5

    return _build_result(is_toxic, toxicity_score, label_probs)


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def predict(text: str, model: str = "baseline") -> Dict[str, Any]:
    """
    Unified prediction entry point.

    Args:
        text:  Raw user input text.
        model: "baseline" (TF-IDF + LR) or "bert" (HuggingFace toxic-bert).

    Returns:
        Dict with keys: is_toxic, verdict, toxicity_score, label_scores.

    Raises:
        ValueError: If an unknown model name is provided.
    """
    if not text or not text.strip():
        return _build_result(False, 0.0, {lbl: 0.0 for lbl in LABEL_COLUMNS})

    model = model.lower()
    if model == "baseline":
        return predict_baseline(text)
    elif model == "bert":
        return predict_bert(text)
    else:
        raise ValueError(f"Unknown model '{model}'. Choose 'baseline' or 'bert'.")


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    samples = [
        ("You are such an idiot, I hate you so much!", "baseline"),
        ("I love the weather today, it is beautiful.", "baseline"),
        ("Go die you worthless piece of garbage.", "baseline"),
    ]

    print("\n=== Prediction Smoke Test ===\n")
    for text, m in samples:
        result = predict(text, model=m)
        print(f"Input   : {text}")
        print(f"Verdict : {result['verdict']}  ({result['toxicity_score']}%)")
        print(f"Labels  : {result['label_scores']}")
        print("-" * 60)
