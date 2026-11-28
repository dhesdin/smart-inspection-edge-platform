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


class ModelDetails(BaseModel):
    """Configuration of a served model: its run, its decision threshold and rule, and its device."""

    model_name: str
    category: str
    model_run_id: str
    threshold: float
    decision_rule: str
    device: str


class ModelsResponse(BaseModel):
    """Configuration of every served model."""

    models: list[ModelDetails]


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


class OfflineMetrics(BaseModel):
    """Metrics measured once on the labeled test set by the threshold protocol, read from its report."""

    source: Literal["offline_test_set"]
    report_path: str
    precision: float
    recall: float
    f1: float
    TP: int
    FP: int
    FN: int
    TN: int
    roc_auc: float
    roc_auc_pixel: float
    n_samples: int


class OnlineMetrics(BaseModel):
    """Metrics of the successful /predict calls since the startup (in memory, reset on restart)."""

    n_predictions: int
    n_anomaly: int
    anomaly_rate: float | None
    window_size: int
    latency_window_count: int
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    latency_mean_ms: float | None
    latency_max_ms: float | None
    # 1000 / p50: theoretical throughput of one model whose calls are serialized; an estimate, not a measured rate
    inference_fps_estimate: float | None


class ModelMetrics(BaseModel):
    """Offline and online metrics of one served model."""

    model_name: str
    category: str
    model_run_id: str
    offline: OfflineMetrics
    online: OnlineMetrics


class MetricsResponse(BaseModel):
    """Metrics of every served model."""

    started_at: str
    models: list[ModelMetrics]
