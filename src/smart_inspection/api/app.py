"""Inspection API: loads the deployment artifacts at startup and serves /health and /predict."""

import base64
import datetime
import io
import threading
import time
import uuid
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

from smart_inspection.api.schemas import HealthResponse, ImageSize, ModelInfo, PredictResponse
from smart_inspection.config.loader import get_root_dir, read_yaml
from smart_inspection.data.dataset import build_image_transform
from smart_inspection.evaluation.threshold import is_anomaly
from smart_inspection.io.artifact import LoadedArtifact, get_preprocessing, load_artifact
from smart_inspection.models.base import AnomalyMethod

# Uploads larger than this are rejected with 413.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB max upload size

# 2.0 the fixed anomaly map scale: blanc is 2 * threshold, black is 0, values above are clipped.
VMAX_FACTOR = 2.0

router = APIRouter()


@dataclass
class ServedModel:
    """A loaded artifact and the lock that serializes its predict() calls."""

    artifact: LoadedArtifact
    # the methods store hook features in shared attributes: predict() is not thread-safe
    lock: threading.Lock = field(default_factory=threading.Lock)  # to avoid twice predict() calls in the same time


def load_api_artifact_paths() -> list[Path]:
    """
    Read the artifact paths listed in configs/api.yaml, resolved against the project root.
    Returns:
        list[Path]: The artifact files to serve.
    """
    config = read_yaml(config_path="api.yaml")
    root_dir = get_root_dir()
    return [root_dir / relative_path for relative_path in config["artifacts"]]


def load_models(artifact_paths: list[Path], device: str) -> dict[tuple[str, str], ServedModel]:
    """
    Load every artifact, failing fast on the first problem.
    Args:
        artifact_paths (list[Path]): The artifact files.
        device (str): The map_location passed to load_artifact().
    Returns:
        dict[tuple[str, str], ServedModel]: The models indexed by (model_name, category).
    Raises:
        ValueError: If no artifact is configured, a (model_name, category) is duplicated, an artifact was
            built with another preprocessing than the current one, or its threshold is not positive.
    """
    if not artifact_paths:
        raise ValueError("No artifact configured for the API")
    current_preprocessing = get_preprocessing()
    models: dict[tuple[str, str], ServedModel] = {}
    for path in artifact_paths:
        artifact = load_artifact(path, device=device)
        key = (artifact.model_name, artifact.category)
        if key in models:
            raise ValueError(f"Duplicate model {key} in {path}")
        if artifact.preprocessing != current_preprocessing:
            raise ValueError(f"Artifact {path} preprocessing {artifact.preprocessing} differs from the current one {current_preprocessing}")
        if not artifact.threshold > 0:
            # the fixed anomaly map scale [0, VMAX_FACTOR * threshold] needs a positive threshold
            raise ValueError(f"Artifact {path} threshold must be positive, got {artifact.threshold}")
        models[key] = ServedModel(artifact=artifact)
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

    return PredictResponse(
        prediction_id=str(uuid.uuid4()),
        decision="anomaly" if is_anomaly(score=score, threshold=artifact.threshold) else "normal",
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


def create_app(artifact_paths: list[Path] | None = None) -> FastAPI:
    """
    Build the API. The artifacts are loaded in the lifespan, so any loading error aborts the startup.
    Args:
        artifact_paths (list[Path] | None): The artifacts to serve; None reads configs/api.yaml.
    Returns:
        FastAPI: The application.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        paths = artifact_paths if artifact_paths is not None else load_api_artifact_paths()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        app.state.models = load_models(paths, device=device)
        # same transform as AnomalyDataset; load_models() checked that every artifact uses this preprocessing
        input_size = tuple(get_preprocessing()["resize"])
        app.state.transform = build_image_transform(input_size)
        warm_up_models(app.state.models, input_size=input_size)
        yield
        app.state.models.clear()

    app = FastAPI(title="Smart Inspection API", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
