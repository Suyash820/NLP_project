"""
api.py
------
FastAPI REST API for the Toxic Comment Detector.

Provides programmatic access to the same prediction engine powering the
Streamlit UI.

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    GET  /health           — health check
    POST /predict          — single comment prediction
    POST /predict/batch    — batch comment prediction
"""

import os
import sys
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model.predict import predict

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Toxic Comment Detector API",
    description=(
        "AI-powered API for detecting toxic, abusive, and harmful comments. "
        "Supports binary toxicity classification and multi-label category breakdown."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Allow all origins for development; restrict in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        example="You are such an idiot, I hate you!",
        description="Comment text to analyze.",
    )
    model: Optional[str] = Field(
        default="baseline",
        example="baseline",
        description="Model backend: 'baseline' (TF-IDF + LR) or 'bert'.",
    )


class LabelScores(BaseModel):
    Toxic: float
    Severe_Toxic: float = Field(alias="Severe Toxic")
    Obscene: float
    Threat: float
    Insult: float
    Identity_Hate: float = Field(alias="Identity Hate")

    class Config:
        populate_by_name = True


class PredictResponse(BaseModel):
    is_toxic: bool
    verdict: str
    toxicity_score: float
    label_scores: dict
    model_used: str


class BatchRequest(BaseModel):
    comments: List[str] = Field(
        ...,
        min_length=1,
        max_items=100,
        example=["Hello world!", "I hate you so much."],
        description="List of comments to analyze (max 100).",
    )
    model: Optional[str] = Field(default="baseline")


class BatchItem(BaseModel):
    comment: str
    is_toxic: bool
    verdict: str
    toxicity_score: float
    label_scores: dict


class BatchResponse(BaseModel):
    total: int
    toxic_count: int
    safe_count: int
    results: List[BatchItem]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", tags=["Utility"])
def health_check():
    """Returns service health status."""
    return {"status": "ok", "service": "Toxic Comment Detector", "version": "1.0.0"}


@app.get("/", tags=["Utility"])
def root():
    """API root — redirect hint."""
    return {
        "message": "Toxic Comment Detector API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/predict", response_model=PredictResponse, tags=["Prediction"])
def predict_single(request: PredictRequest):
    """
    Analyze a single comment for toxicity.

    Returns binary verdict, toxicity score (0–100%), and category-wise breakdown.
    """
    model = (request.model or "baseline").lower()
    if model not in ("baseline", "bert"):
        raise HTTPException(
            status_code=400,
            detail="Invalid model. Choose 'baseline' or 'bert'.",
        )

    try:
        result = predict(request.text, model=model)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    return PredictResponse(
        is_toxic=result["is_toxic"],
        verdict=result["verdict"],
        toxicity_score=result["toxicity_score"],
        label_scores=result["label_scores"],
        model_used=model,
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["Prediction"])
def predict_batch(request: BatchRequest):
    """
    Analyze a batch of comments (up to 100) in one request.

    Returns a list of individual results plus aggregate counts.
    """
    model = (request.model or "baseline").lower()
    if model not in ("baseline", "bert"):
        raise HTTPException(
            status_code=400,
            detail="Invalid model. Choose 'baseline' or 'bert'.",
        )

    results = []
    errors = []

    for i, comment in enumerate(request.comments):
        try:
            res = predict(comment, model=model)
            results.append(
                BatchItem(
                    comment=comment,
                    is_toxic=res["is_toxic"],
                    verdict=res["verdict"],
                    toxicity_score=res["toxicity_score"],
                    label_scores=res["label_scores"],
                )
            )
        except Exception as e:
            errors.append({"index": i, "comment": comment[:50], "error": str(e)})

    toxic_count = sum(1 for r in results if r.is_toxic)

    return BatchResponse(
        total=len(results),
        toxic_count=toxic_count,
        safe_count=len(results) - toxic_count,
        results=results,
    )
