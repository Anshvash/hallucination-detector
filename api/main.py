# api/main.py
"""
FastAPI app for the LLM Hallucination Detector.

Endpoints:
  GET  /health          → health check
  POST /detect          → single prediction
  POST /batch-detect    → batch predictions (max 100)
"""

import logging
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    DetectRequest, DetectResponse,
    BatchDetectRequest, BatchDetectResponse,
    HealthResponse
)
from src.inference import detector
from src.config import BASE_MODEL

logging.basicConfig(level=logging.INFO, format="%(asctime)s — %(levelname)s — %(message)s")
log = logging.getLogger(__name__)

app = FastAPI(
    title="LLM Hallucination Detector API",
    description="Detects hallucinations in LLM responses using a fine-tuned model.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    log.info("Loading hallucination detection model...")
    detector.load()
    log.info("API ready.")


@app.get("/health", response_model=HealthResponse)
def health():
    return {
        "status":       "healthy" if detector.is_loaded else "degraded",
        "model_loaded": detector.is_loaded,
        "device":       detector.device,
    }


@app.post("/detect", response_model=DetectResponse)
def detect(request: DetectRequest):
    """Detect hallucination in a single LLM response."""
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        result = detector.predict(request.prompt, request.response)
        return {**result, "model_used": BASE_MODEL}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-detect", response_model=BatchDetectResponse)
def batch_detect(request: BatchDetectRequest):
    """Detect hallucinations in a batch of responses (max 100)."""
    if not detector.is_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        items = [{"prompt": i.prompt, "response": i.response} for i in request.items]
        results = detector.predict_batch(items)
        enriched = [{**r, "model_used": BASE_MODEL} for r in results]
        return {
            "results":            enriched,
            "total":              len(enriched),
            "hallucinated_count": sum(1 for r in enriched if r["label"] == "hallucinated"),
            "grounded_count":     sum(1 for r in enriched if r["label"] == "grounded"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
