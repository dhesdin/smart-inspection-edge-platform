"""Response models of the inspection API."""

from typing import Literal

from pydantic import BaseModel


class ModelInfo(BaseModel):
    """A model served by the API."""

    model_name: str
    category: str
    model_run_id: str
    device: str


class HealthResponse(BaseModel):
    """Liveness status and the list of loaded models."""

    status: Literal["ok"]
    models: list[ModelInfo]


class ImageSize(BaseModel):
    """Size of the uploaded image, before any resize."""

    height: int
    width: int


class PredictResponse(BaseModel):
    """Decision for one image, with the score, the threshold and the model that produced it."""

    prediction_id: str
    decision: Literal["normal", "anomaly"]
    anomaly_score: float
    threshold: float
    model_name: str
    model_run_id: str
    category: str
    image: ImageSize
    inference_time_ms: float
    created_at: str
    anomaly_map_png: str | None
