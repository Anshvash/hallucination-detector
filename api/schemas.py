# api/schemas.py
from pydantic import BaseModel, Field
from typing import Optional


class DetectRequest(BaseModel):
    prompt:   str = Field(..., min_length=5,  description="The original question or prompt")
    response: str = Field(..., min_length=5,  description="The LLM response to evaluate")

    model_config = {"json_schema_extra": {"example": {
        "prompt":   "What year did Einstein win the Nobel Prize?",
        "response": "Einstein won the Nobel Prize in 1923 for his work on relativity."
    }}}


class DetectResponse(BaseModel):
    label:       str   # "hallucinated" or "grounded"
    confidence:  float
    explanation: str
    model_used:  str


class BatchDetectRequest(BaseModel):
    items: list[DetectRequest] = Field(..., min_length=1, max_length=100)


class BatchDetectResponse(BaseModel):
    results:           list[DetectResponse]
    total:             int
    hallucinated_count: int
    grounded_count:    int


class HealthResponse(BaseModel):
    status:       str
    model_loaded: bool
    device:       str
