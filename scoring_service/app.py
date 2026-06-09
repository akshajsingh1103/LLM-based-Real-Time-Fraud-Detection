"""
FastAPI scoring service for fraud detection.

Endpoints:
    GET  /health  — Health check
    POST /score   — Score a single transaction

Usage:
    uvicorn scoring_service.app:app --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from loguru import logger

from scoring_service.predictor import predictor
from scoring_service.schemas import (
    HealthResponse,
    ScoringResponse,
    TransactionInput,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    logger.info("Starting scoring service...")
    try:
        predictor.load()
        logger.info("Model loaded successfully.")
    except FileNotFoundError as e:
        logger.error(f"Model artifacts not found: {e}")
        logger.warning("Service starting without model — /score will return 503")
    yield
    logger.info("Scoring service shutting down.")


app = FastAPI(
    title="Fraud Analysis Copilot — Scoring Service",
    description="Real-time fraud scoring for credit card transactions",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        model_loaded=predictor.is_loaded,
    )


@app.post("/score", response_model=ScoringResponse)
async def score(transaction: TransactionInput):
    """
    Score a single transaction for fraud probability.

    Returns fraud_score, decision (LEGIT/REVIEW/BLOCK), and top contributing features.
    """
    if not predictor.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train a model first: python -m training.train",
        )

    try:
        features = transaction.to_feature_array()
        fraud_score, decision, top_features = predictor.predict(features)

        return ScoringResponse(
            fraud_score=round(fraud_score, 6),
            decision=decision,
            top_features=top_features,
        )
    except Exception as e:
        logger.error(f"Scoring error: {e}")
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")
