import base64
import datetime
import io
import math
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from smart_inspection.api import app as api_module
from smart_inspection.api.app import MAX_UPLOAD_BYTES, create_app, encode_anomaly_map_png
from smart_inspection.io.artifact import LoadedArtifact, get_preprocessing
from tests.test_evaluate import _FakeMethod

THRESHOLD = 0.5
MAP_HEIGHT, MAP_WIDTH = 16, 24


class _FixedScoreMethod(_FakeMethod):
    """Fake method whose predict() returns a known score and a known anomaly map."""

    def __init__(self, score: float) -> None:
        super().__init__()
        self.score = score
        self.anomaly_map = torch.rand(MAP_HEIGHT, MAP_WIDTH, generator=torch.Generator().manual_seed(0))
        self.device = torch.device("cpu")
        self.input_shapes: list[tuple[int, ...]] = []
        self.inference_mode_flags: list[bool] = []

    def predict(self, image: torch.Tensor) -> tuple[float, torch.Tensor]:
        self.n_predict_calls += 1
        self.input_shapes.append(tuple(image.shape))
        self.inference_mode_flags.append(torch.is_inference_mode_enabled())
        return self.score, self.anomaly_map.clone()


class _FailingWarmUpMethod(_FixedScoreMethod):
    """Fake method whose predict() always fails, so the warm-up inference fails."""

    def predict(self, image: torch.Tensor) -> tuple[float, torch.Tensor]:
        raise RuntimeError("predict failed during warm-up")


def _artifact(model_name: str = "padim", category: str = "cable", score: float = 0.25, preprocessing: dict | None = None) -> LoadedArtifact:
    return LoadedArtifact(
        method=_FixedScoreMethod(score=score),
        model_name=model_name,
        threshold=THRESHOLD,
        category=category,
        preprocessing=preprocessing if preprocessing is not None else get_preprocessing(),
        traceability={"run_id": f"run_{model_name}"},
    )


def _client(monkeypatch, artifacts: list[LoadedArtifact]) -> TestClient:
    """App whose load_artifact() returns the given fake artifacts (no file, no GPU, no download)."""
    artifacts_by_path = {Path(f"artifact_{i}.pt"): artifact for i, artifact in enumerate(artifacts)}
    monkeypatch.setattr(api_module, "load_artifact", lambda path, device: artifacts_by_path[path])
    return TestClient(create_app(artifact_paths=list(artifacts_by_path)))


def _png_bytes(width: int = 40, height: int = 30) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _predict(client: TestClient, model_name: str = "padim", category: str = "cable", content: bytes | None = None, **params):
    files = {"image": ("image.png", content if content is not None else _png_bytes(), "image/png")}
    return client.post("/predict", params={"model_name": model_name, "category": category, **params}, files=files)


def test_health_lists_models(monkeypatch):
    with _client(monkeypatch, [_artifact("padim"), _artifact("stfpm")]) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "models": [
            {"model_name": "padim", "category": "cable", "model_run_id": "run_padim", "device": "cpu"},
            {"model_name": "stfpm", "category": "cable", "model_run_id": "run_stfpm", "device": "cpu"},
        ],
    }


def test_predict_returns_full_schema(monkeypatch):
    with _client(monkeypatch, [_artifact("padim", score=0.25)]) as client:
        response = _predict(client)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "prediction_id",
        "decision",
        "anomaly_score",
        "threshold",
        "model_name",
        "model_run_id",
        "category",
        "image",
        "inference_time_ms",
        "created_at",
        "anomaly_map_png",
    }
    assert uuid.UUID(body["prediction_id"]).version == 4
    assert body["decision"] == "normal"
    assert body["anomaly_score"] == 0.25
    assert body["threshold"] == THRESHOLD
    assert body["model_name"] == "padim"
    assert body["model_run_id"] == "run_padim"
    assert body["category"] == "cable"
    assert body["image"] == {"height": 30, "width": 40}  # received size, before the resize
    assert body["inference_time_ms"] >= 0.0
    assert datetime.datetime.fromisoformat(body["created_at"]).utcoffset() == datetime.timedelta(0)
    assert body["anomaly_map_png"] is None


def test_score_equal_to_threshold_is_anomaly(monkeypatch):
    with _client(monkeypatch, [_artifact(score=THRESHOLD)]) as client:
        assert _predict(client).json()["decision"] == "anomaly"


def test_score_just_below_threshold_is_normal(monkeypatch):
    with _client(monkeypatch, [_artifact(score=math.nextafter(THRESHOLD, -math.inf))]) as client:
        assert _predict(client).json()["decision"] == "normal"


def test_return_map_false_gives_no_map(monkeypatch):
    with _client(monkeypatch, [_artifact()]) as client:
        assert _predict(client, return_map="false").json()["anomaly_map_png"] is None


def test_return_map_true_gives_decodable_png_of_map_size(monkeypatch):
    with _client(monkeypatch, [_artifact()]) as client:
        encoded = _predict(client, return_map="true").json()["anomaly_map_png"]

    with Image.open(io.BytesIO(base64.b64decode(encoded))) as png:
        assert png.format == "PNG"
        assert png.size == (MAP_WIDTH, MAP_HEIGHT)


# Fixed scale [0, 2 * threshold], clipped: no per-image min-max normalization.
def test_anomaly_map_png_uses_fixed_scale():
    anomaly_map = torch.tensor([[0.0, THRESHOLD], [2 * THRESHOLD, 4 * THRESHOLD]])

    with Image.open(io.BytesIO(base64.b64decode(encode_anomaly_map_png(anomaly_map, THRESHOLD)))) as png:
        pixels = np.asarray(png).ravel().tolist()

    assert pixels == [0, 128, 255, 255]


def test_invalid_image_returns_400(monkeypatch):
    with _client(monkeypatch, [_artifact()]) as client:
        assert _predict(client, content=b"not an image").status_code == 400


@pytest.mark.parametrize(("model_name", "category"), [("unknown", "cable"), ("padim", "unknown")])
def test_unknown_model_or_category_returns_404(monkeypatch, model_name, category):
    with _client(monkeypatch, [_artifact("padim", "cable")]) as client:
        assert _predict(client, model_name=model_name, category=category).status_code == 404


def test_too_large_file_returns_413(monkeypatch):
    with _client(monkeypatch, [_artifact()]) as client:
        assert _predict(client, content=b"0" * (MAX_UPLOAD_BYTES + 1)).status_code == 413


def test_duplicate_model_fails_startup(monkeypatch):
    with pytest.raises(ValueError, match="Duplicate"), _client(monkeypatch, [_artifact("padim"), _artifact("padim")]):
        pass


def test_preprocessing_mismatch_fails_startup(monkeypatch):
    other_preprocessing = {**get_preprocessing(), "resize": [128, 128]}
    with pytest.raises(ValueError, match="preprocessing"), _client(monkeypatch, [_artifact(preprocessing=other_preprocessing)]):
        pass


def test_warm_up_calls_predict_once_per_model_before_any_request(monkeypatch):
    artifacts = [_artifact("padim"), _artifact("stfpm")]
    input_size = tuple(get_preprocessing()["resize"])

    with _client(monkeypatch, artifacts):  # startup only, no request sent
        for artifact in artifacts:
            assert artifact.method.n_predict_calls == 1
            assert artifact.method.input_shapes == [(3, *input_size)]


def test_predict_runs_under_inference_mode(monkeypatch):
    artifact = _artifact()
    with _client(monkeypatch, [artifact]) as client:
        assert _predict(client).status_code == 200

    assert artifact.method.inference_mode_flags == [True, True]  # warm-up, then the /predict call


def test_failing_warm_up_fails_startup(monkeypatch):
    artifact = _artifact()
    artifact.method = _FailingWarmUpMethod(score=0.25)

    with pytest.raises(RuntimeError, match="warm-up"), _client(monkeypatch, [artifact]):
        pass
