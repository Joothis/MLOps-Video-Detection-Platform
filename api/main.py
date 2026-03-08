"""
FastAPI Inference Service
=========================
Production-ready REST API for model predictions with Prometheus metrics,
health checks, and structured request/response models.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest
from starlette.responses import Response

from src.inference.predict import get_model_server

logger = logging.getLogger(__name__)

# ── Prometheus Metrics ──────────────────────────────────────────────────
PREDICTION_COUNT = Counter(
    "prediction_requests_total",
    "Total number of prediction requests",
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction request latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
PREDICTION_ERRORS = Counter(
    "prediction_errors_total",
    "Total number of failed prediction requests",
)


# ── Request / Response Schemas ──────────────────────────────────────────
class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        description="List of input features for prediction",
        min_length=1,
    )

    model_config = {"json_schema_extra": {"examples": [{"features": [0.1, -0.5, 1.2, 0.0, 0.8, -1.1, 0.3, 0.6, -0.2, 0.9]}]}}


class BatchPredictionRequest(BaseModel):
    instances: list[list[float]] = Field(
        ...,
        description="List of feature vectors for batch prediction",
        min_length=1,
    )


class PredictionResponse(BaseModel):
    prediction: float
    model_version: str = "1.0.0"
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    predictions: list[float]
    count: int
    model_version: str = "1.0.0"
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    parameters: int


# ── App Lifecycle ───────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup."""
    logger.info("Starting model server...")
    get_model_server()
    logger.info("Model server ready")
    yield
    logger.info("Shutting down model server")


# ── FastAPI App ─────────────────────────────────────────────────────────
app = FastAPI(
    title="MLOps Inference API",
    description="Production ML model serving with monitoring and health checks",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health_check():
    """Return API and model health status."""
    server = get_model_server()
    status = server.health_check()
    return HealthResponse(
        status="healthy" if status["model_loaded"] else "degraded",
        model_loaded=status["model_loaded"],
        device=status["device"],
        parameters=status["parameters"],
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Run inference on a single input vector."""
    start = time.time()
    PREDICTION_COUNT.inc()

    server = get_model_server()
    if not server.model_loaded:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        prediction = server.predict_single(request.features)
    except Exception as e:
        PREDICTION_ERRORS.inc()
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Prediction failed")

    latency = (time.time() - start) * 1000
    PREDICTION_LATENCY.observe(latency / 1000)

    return PredictionResponse(
        prediction=prediction,
        latency_ms=round(latency, 2),
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(request: BatchPredictionRequest):
    """Run inference on a batch of input vectors."""
    start = time.time()
    PREDICTION_COUNT.inc(len(request.instances))

    server = get_model_server()
    if not server.model_loaded:
        PREDICTION_ERRORS.inc()
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        data = np.array(request.instances, dtype=np.float32)
        predictions = server.predict(data).tolist()
    except Exception as e:
        PREDICTION_ERRORS.inc()
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Batch prediction failed")

    latency = (time.time() - start) * 1000
    PREDICTION_LATENCY.observe(latency / 1000)

    return BatchPredictionResponse(
        predictions=predictions,
        count=len(predictions),
        latency_ms=round(latency, 2),
    )


@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type="text/plain")


@app.get("/")
def root():
    """API root — basic info."""
    return {
        "service": "MLOps Inference API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }
