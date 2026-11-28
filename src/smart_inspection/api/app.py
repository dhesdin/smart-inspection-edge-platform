"""Inspection API: loads the deployment artifacts and their reports at startup and serves /health, /models, /predict and /metrics."""

import base64
import datetime
import io
import json
import threading
import time
import uuid
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import APIRouter, FastAPI, File, HTTPException, Query, Request, UploadFile, status
from PIL import Image
from torch import Tensor

from smart_inspection.api.schemas import (
    HealthResponse,
    ImageSize,
    MetricsResponse,
    ModelDetails,
    ModelInfo,
    ModelMetrics,
    ModelsResponse,
    OfflineMetrics,
    OnlineMetrics,
    PredictResponse,
)
from smart_inspection.config.loader import get_root_dir, read_yaml
from smart_inspection.data.dataset import build_image_transform
from smart_inspection.evaluation.threshold import is_anomaly
from smart_inspection.io.artifact import LoadedArtifact, get_preprocessing, load_artifact
from smart_inspection.models.base import AnomalyMethod

# Uploads larger than this are rejected with 413.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB max upload size

# 2.0 the fixed anomaly map scale: white is 2 * threshold, black is 0, values above are clipped.
VMAX_FACTOR = 2.0

# Number of most recent inference times kept per model for the /metrics latency statistics: bounds the memory
# (10 000 floats per model) and makes the percentiles describe the recent behavior, not the whole uptime.
LATENCY_WINDOW = 10_000

# Decision rule applied by /predict (see is_anomaly()), exposed by /models.
DECISION_RULE = "score >= threshold"

router = APIRouter()


@dataclass(frozen=True)
class ModelPaths:
    """Files of one served model: its deployment artifact and the offline report it was evaluated in."""

    artifact: Path
    report: Path


@dataclass
class OnlineCounters:
    """In-memory online metrics of one model; only successful /predict calls are recorded."""

    n_predictions: int = 0
    n_anomaly: int = 0
    # LATENCY_WINDOW is read when the counters are created, so a new app picks up its current value
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=LATENCY_WINDOW))

    def record(self, inference_time_ms: float, anomaly: bool) -> None:
        """Count one successful prediction. The caller holds the model lock."""
        self.n_predictions += 1
        self.n_anomaly += int(anomaly)
        self.latencies_ms.append(inference_time_ms)


@dataclass
class ServedModel:
    """A loaded artifact, its offline metrics, its online counters and the lock that serializes its predict() calls."""

    artifact: LoadedArtifact
    offline: OfflineMetrics
    online: OnlineCounters = field(default_factory=OnlineCounters)
    # the methods store hook features in shared attributes: predict() is not thread-safe
    lock: threading.Lock = field(default_factory=threading.Lock)  # to avoid twice predict() calls in the same time


def load_api_model_paths() -> list[ModelPaths]:
    """
    Read the models listed in configs/api.yaml, with their paths resolved against the project root.
    Returns:
        list[ModelPaths]: The artifact and report files of every model to serve.
    """
    config = read_yaml(config_path="api.yaml")
    root_dir = get_root_dir()
    return [ModelPaths(artifact=root_dir / entry["artifact"], report=root_dir / entry["report"]) for entry in config["models"]]


def _display_path(path: Path) -> str:
    """The path relative to the project root when it is inside it (no absolute host path in responses), else as is."""
    try:
        return path.resolve().relative_to(get_root_dir()).as_posix()
    except ValueError:
        return str(path)


def load_offline_metrics(report_path: Path, artifact: LoadedArtifact) -> OfflineMetrics:
    """
    Read the offline test-set metrics of an artifact from the threshold protocol report it comes from.
    Args:
        report_path (Path): The JSON report of the threshold protocol run.
        artifact (LoadedArtifact): The loaded artifact.
    Returns:
        OfflineMetrics: precision, recall, f1, TP, FP, FN, TN, roc_auc, roc_auc_pixel and n_samples.
    Raises:
        ValueError: If the report does not exist, has no results for the model, comes from another run, or its
            threshold differs from the artifact's (strict equality: both come from the same float). A metric
            missing from the report raises a pydantic ValidationError, which is a ValueError.
    """
    if not report_path.is_file():
        raise ValueError(f"Report {report_path} of model {artifact.model_name!r} does not exist")
    report = json.loads(report_path.read_text())
    results = report.get("results", {})
    if artifact.model_name not in results:
        raise ValueError(f"Report {report_path} has no results for model {artifact.model_name!r}")
    artifact_run_id = artifact.traceability["run_id"]
    if report.get("run_id") != artifact_run_id:
        raise ValueError(f"Report {report_path} run_id {report.get('run_id')!r} differs from the artifact run_id {artifact_run_id!r}")
    model_results = results[artifact.model_name]
    if model_results.get("threshold") != artifact.threshold:
        raise ValueError(
            f"Report {report_path} threshold {model_results.get('threshold')!r} differs from the artifact threshold {artifact.threshold!r}"
        )
    metrics, evaluation = model_results["metrics"], model_results["evaluation"]
    return OfflineMetrics(
        source="offline_test_set",
        report_path=_display_path(report_path),
        **{key: metrics[key] for key in ("precision", "recall", "f1", "TP", "FP", "FN", "TN")},
        **{key: evaluation[key] for key in ("roc_auc", "roc_auc_pixel", "n_samples")},
    )


def load_models(model_paths: list[ModelPaths], device: str) -> dict[tuple[str, str], ServedModel]:
    """
    Load every artifact and its offline metrics, failing fast on the first problem.
    Args:
        model_paths (list[ModelPaths]): The artifact and report files of every model.
        device (str): The map_location passed to load_artifact().
    Returns:
        dict[tuple[str, str], ServedModel]: The models indexed by (model_name, category).
    Raises:
        ValueError: If no model is configured, a (model_name, category) is duplicated, an artifact was
            built with another preprocessing than the current one, its threshold is not positive, or its
            report does not match it (see load_offline_metrics()).
    """
    if not model_paths:
        raise ValueError("No model configured for the API (configs/api.yaml: models)")
    current_preprocessing = get_preprocessing()
    models: dict[tuple[str, str], ServedModel] = {}
    for paths in model_paths:
        path = paths.artifact
        artifact = load_artifact(path, device=device)
        key = (artifact.model_name, artifact.category)
        if key in models:
            raise ValueError(f"Duplicate model {key} in {path}")
        if artifact.preprocessing != current_preprocessing:
            raise ValueError(f"Artifact {path} preprocessing {artifact.preprocessing} differs from the current one {current_preprocessing}")
        if not artifact.threshold > 0:
            # the fixed anomaly map scale [0, VMAX_FACTOR * threshold] needs a positive threshold
            raise ValueError(f"Artifact {path} threshold must be positive, got {artifact.threshold}")
        models[key] = ServedModel(artifact=artifact, offline=load_offline_metrics(paths.report, artifact))
    return models


def decode_image(data: bytes) -> Image.Image:
    """
    Decode an uploaded file as the dataset does: PIL, then convert("RGB").
    Raises:
        HTTPException: 400 if the bytes are not a decodable image.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="The uploaded file is not a decodable image") from err


def timed_predict(method: AnomalyMethod, image: Tensor, device: torch.device) -> tuple[float, Tensor, float]:
    """
    Run method.predict() under torch.inference_mode() and time only that call, synchronizing CUDA around it
    so that the time is not truncated by asynchronous kernels.
    Returns:
        tuple[float, Tensor, float]: The score, the anomaly map on CPU and the inference time in ms.
    """
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        score, anomaly_map = method.predict(image)
    if is_cuda:
        torch.cuda.synchronize(device)
    inference_time_ms = (time.perf_counter() - start) * 1000.0
    return float(score), anomaly_map.detach().cpu(), inference_time_ms


def warm_up_models(models: dict[tuple[str, str], ServedModel], input_size: tuple[int, int]) -> None:
    """
    Run one inference per model on a (3, H, W) zero tensor, so that the first request does not pay for
    CUDA context and kernel initialization. The result is discarded; any error propagates and aborts the startup.
    Args:
        models (dict[tuple[str, str], ServedModel]): The loaded models.
        input_size (tuple[int, int]): The (height, width) of the preprocessed image.
    """
    for served in models.values():
        method = served.artifact.method
        warm_up_image = torch.zeros(3, *input_size)
        with served.lock:
            # same path as /predict: inference_mode and CUDA synchronize around predict()
            timed_predict(method, warm_up_image, torch.device(method.device))


def encode_anomaly_map_png(anomaly_map: Tensor, threshold: float) -> str:
    """
    Encode an anomaly map as a base64 grayscale PNG on the fixed scale [0, VMAX_FACTOR * threshold].
    Args:
        anomaly_map (Tensor): The (H, W) anomaly map, possibly with leading singleton dimensions.
        threshold (float): The positive decision threshold of the model.
    Returns:
        str: The base64-encoded PNG, of size (H, W).
    """
    values = anomaly_map.squeeze().to(torch.float64).numpy()
    if values.ndim != 2:
        raise ValueError(f"Anomaly map must be 2D after squeeze, got shape {tuple(values.shape)}")
    vmax = VMAX_FACTOR * threshold
    pixels = np.round(np.clip(values / vmax, 0.0, 1.0) * 255.0).astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def summarize_online(n_predictions: int, n_anomaly: int, latencies_ms: list[float], window_size: int) -> OnlineMetrics:
    """
    Compute the online metrics from a snapshot of a model's counters, taken under its lock.
    Args:
        n_predictions (int): The number of successful predictions.
        n_anomaly (int): How many of them were decided "anomaly".
        latencies_ms (list[float]): A copy of the latency window.
        window_size (int): The maximum length of the latency window.
    Returns:
        OnlineMetrics: The counts, the anomaly rate and the latency statistics (None when undefined).
        Percentiles use linear interpolation.
    """
    p50 = p95 = mean = maximum = fps = None
    if latencies_ms:
        values = np.asarray(latencies_ms, dtype=np.float64)
        p50 = float(np.percentile(values, 50, method="linear"))
        p95 = float(np.percentile(values, 95, method="linear"))
        mean = float(values.mean())
        maximum = float(values.max())
        fps = 1000.0 / p50 if p50 > 0 else None
    return OnlineMetrics(
        n_predictions=n_predictions,
        n_anomaly=n_anomaly,
        anomaly_rate=n_anomaly / n_predictions if n_predictions > 0 else None,
        window_size=window_size,
        latency_window_count=len(latencies_ms),
        latency_p50_ms=p50,
        latency_p95_ms=p95,
        latency_mean_ms=mean,
        latency_max_ms=maximum,
        inference_fps_estimate=fps,
    )


@router.get("/health")
def health(request: Request) -> HealthResponse:
    """Liveness probe, with the models loaded at startup."""
    models = [
        ModelInfo(
            model_name=served.artifact.model_name,
            category=served.artifact.category,
            model_run_id=str(served.artifact.traceability["run_id"]),
            device=str(served.artifact.method.device),
        )
        for served in request.app.state.models.values()
    ]
    return HealthResponse(status="ok", models=models)


@router.get("/models")
def models(request: Request) -> ModelsResponse:
    """Configuration of every served model, read from the state loaded at startup."""
    return ModelsResponse(
        models=[
            ModelDetails(
                model_name=served.artifact.model_name,
                category=served.artifact.category,
                model_run_id=str(served.artifact.traceability["run_id"]),
                threshold=served.artifact.threshold,
                decision_rule=DECISION_RULE,
                device=str(served.artifact.method.device),
            )
            for served in request.app.state.models.values()
        ]
    )


@router.get("/metrics")
def metrics(request: Request) -> MetricsResponse:
    """Offline test-set metrics and online metrics (since the startup) of every served model."""
    models = []
    for served in request.app.state.models.values():
        online = served.online
        with served.lock:
            # consistent snapshot: no prediction is recorded between reading the counters and copying the window
            snapshot = {"n_predictions": online.n_predictions, "n_anomaly": online.n_anomaly, "latencies_ms": list(online.latencies_ms)}
        models.append(
            ModelMetrics(
                model_name=served.artifact.model_name,
                category=served.artifact.category,
                model_run_id=str(served.artifact.traceability["run_id"]),
                offline=served.offline,
                online=summarize_online(**snapshot, window_size=online.latencies_ms.maxlen),
            )
        )
    return MetricsResponse(started_at=request.app.state.started_at, models=models)


# sync handler: FastAPI runs it in a worker thread, hence the per-model lock around predict()
@router.post("/predict")
def predict(
    request: Request,
    image: Annotated[UploadFile, File(description="Image file to inspect")],
    model_name: Annotated[str, Query()],
    category: Annotated[str, Query()],
    return_map: Annotated[bool, Query()] = False,
) -> PredictResponse:
    """Classify one image as normal or anomalous with the model trained for (model_name, category)."""
    served: ServedModel | None = request.app.state.models.get((model_name, category))
    if served is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No model {model_name!r} for category {category!r}")

    data = image.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=f"The uploaded file exceeds {MAX_UPLOAD_BYTES} bytes")
    pil_image = decode_image(data)
    width, height = pil_image.size
    transform: Callable[[Image.Image], Tensor] = request.app.state.transform
    image_tensor = transform(pil_image)

    artifact = served.artifact
    with served.lock:
        score, anomaly_map, inference_time_ms = timed_predict(artifact.method, image_tensor, torch.device(artifact.method.device))
        anomaly = is_anomaly(score=score, threshold=artifact.threshold)
        served.online.record(inference_time_ms=inference_time_ms, anomaly=anomaly)

    return PredictResponse(
        prediction_id=str(uuid.uuid4()),
        decision="anomaly" if anomaly else "normal",
        anomaly_score=score,
        threshold=artifact.threshold,
        model_name=artifact.model_name,
        model_run_id=str(artifact.traceability["run_id"]),
        category=artifact.category,
        image=ImageSize(height=height, width=width),
        inference_time_ms=inference_time_ms,
        created_at=datetime.datetime.now(datetime.UTC).isoformat(),
        anomaly_map_png=encode_anomaly_map_png(anomaly_map, artifact.threshold) if return_map else None,
    )


def create_app(model_paths: list[ModelPaths] | None = None) -> FastAPI:
    """
    Build the API. The artifacts and reports are loaded in the lifespan, so any loading error aborts the startup.
    The online metrics live in the app state: every new app (or restart) starts from zero.
    Args:
        model_paths (list[ModelPaths] | None): The models to serve; None reads configs/api.yaml.
    Returns:
        FastAPI: The application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        paths = model_paths if model_paths is not None else load_api_model_paths()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        app.state.models = load_models(paths, device=device)
        # same transform as AnomalyDataset; load_models() checked that every artifact uses this preprocessing
        input_size = tuple(get_preprocessing()["resize"])
        app.state.transform = build_image_transform(input_size)
        warm_up_models(app.state.models, input_size=input_size)
        # set once the app is ready to serve: the online metrics count from here (the warm-up is not recorded)
        app.state.started_at = datetime.datetime.now(datetime.UTC).isoformat()
        yield
        app.state.models.clear()

    app = FastAPI(title="Smart Inspection API", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
