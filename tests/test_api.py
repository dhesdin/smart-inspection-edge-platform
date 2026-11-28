import base64
import datetime
import io
import json
import math
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from smart_inspection.api import app as api_module
from smart_inspection.api.app import MAX_UPLOAD_BYTES, ModelPaths, create_app, encode_anomaly_map_png
from smart_inspection.io.artifact import LoadedArtifact, get_preprocessing
from tests.test_evaluate import _FakeMethod

THRESHOLD = 0.5
MAP_HEIGHT, MAP_WIDTH = 16, 24
REPORT_METRICS = {"precision": 0.8, "recall": 0.5, "f1": 0.6153846153846154, "TP": 4, "FP": 1, "FN": 4, "TN": 7}
REPORT_EVALUATION = {"roc_auc": 0.9, "roc_auc_pixel": 0.95, "n_samples": 16, "n_normal": 8, "n_anomaly": 8}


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


def _report(artifact: LoadedArtifact) -> dict:
    """Threshold protocol report consistent with the artifact (same run_id, same threshold)."""
    return {
        "run_id": artifact.traceability["run_id"],
        "results": {artifact.model_name: {"threshold": artifact.threshold, "metrics": dict(REPORT_METRICS), "evaluation": dict(REPORT_EVALUATION)}},
    }


def _client(monkeypatch, tmp_path: Path, artifacts: list[LoadedArtifact], reports: list[dict | None] | None = None) -> TestClient:
    """
    App whose load_artifact() returns the given fake artifacts (no file, no GPU, no download), each with a JSON
    report in tmp_path: a matching one by default, else the given one (None: no report file is written).
    """
    reports = reports if reports is not None else [_report(artifact) for artifact in artifacts]
    model_paths, artifacts_by_path = [], {}
    for i, (artifact, report) in enumerate(zip(artifacts, reports, strict=True)):
        paths = ModelPaths(artifact=tmp_path / f"artifact_{i}.pt", report=tmp_path / f"report_{i}.json")
        if report is not None:
            paths.report.write_text(json.dumps(report))
        artifacts_by_path[paths.artifact] = artifact
        model_paths.append(paths)
    monkeypatch.setattr(api_module, "load_artifact", lambda path, device: artifacts_by_path[path])
    return TestClient(create_app(model_paths=model_paths))


def _png_bytes(width: int = 40, height: int = 30) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color=(120, 60, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def _predict(client: TestClient, model_name: str = "padim", category: str = "cable", content: bytes | None = None, **params):
    files = {"image": ("image.png", content if content is not None else _png_bytes(), "image/png")}
    return client.post("/predict", params={"model_name": model_name, "category": category, **params}, files=files)


def test_health_lists_models(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact("padim"), _artifact("stfpm")]) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "models": [
            {"model_name": "padim", "category": "cable", "model_run_id": "run_padim", "device": "cpu"},
            {"model_name": "stfpm", "category": "cable", "model_run_id": "run_stfpm", "device": "cpu"},
        ],
    }


def test_predict_returns_full_schema(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact("padim", score=0.25)]) as client:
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


def test_score_equal_to_threshold_is_anomaly(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact(score=THRESHOLD)]) as client:
        assert _predict(client).json()["decision"] == "anomaly"


def test_score_just_below_threshold_is_normal(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact(score=math.nextafter(THRESHOLD, -math.inf))]) as client:
        assert _predict(client).json()["decision"] == "normal"


def test_return_map_false_gives_no_map(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
        assert _predict(client, return_map="false").json()["anomaly_map_png"] is None


def test_return_map_true_gives_decodable_png_of_map_size(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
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


def test_invalid_image_returns_400(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
        assert _predict(client, content=b"not an image").status_code == 400


@pytest.mark.parametrize(("model_name", "category"), [("unknown", "cable"), ("padim", "unknown")])
def test_unknown_model_or_category_returns_404(monkeypatch, tmp_path, model_name, category):
    with _client(monkeypatch, tmp_path, [_artifact("padim", "cable")]) as client:
        assert _predict(client, model_name=model_name, category=category).status_code == 404


def test_too_large_file_returns_413(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
        assert _predict(client, content=b"0" * (MAX_UPLOAD_BYTES + 1)).status_code == 413


def test_duplicate_model_fails_startup(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="Duplicate"), _client(monkeypatch, tmp_path, [_artifact("padim"), _artifact("padim")]):
        pass


def test_preprocessing_mismatch_fails_startup(monkeypatch, tmp_path):
    other_preprocessing = {**get_preprocessing(), "resize": [128, 128]}
    with pytest.raises(ValueError, match="preprocessing"), _client(monkeypatch, tmp_path, [_artifact(preprocessing=other_preprocessing)]):
        pass


def test_warm_up_calls_predict_once_per_model_before_any_request(monkeypatch, tmp_path):
    artifacts = [_artifact("padim"), _artifact("stfpm")]
    input_size = tuple(get_preprocessing()["resize"])

    with _client(monkeypatch, tmp_path, artifacts):  # startup only, no request sent
        for artifact in artifacts:
            assert artifact.method.n_predict_calls == 1
            assert artifact.method.input_shapes == [(3, *input_size)]


def test_predict_runs_under_inference_mode(monkeypatch, tmp_path):
    artifact = _artifact()
    with _client(monkeypatch, tmp_path, [artifact]) as client:
        assert _predict(client).status_code == 200

    assert artifact.method.inference_mode_flags == [True, True]  # warm-up, then the /predict call


def test_failing_warm_up_fails_startup(monkeypatch, tmp_path):
    artifact = _artifact()
    artifact.method = _FailingWarmUpMethod(score=0.25)

    with pytest.raises(RuntimeError, match="warm-up"), _client(monkeypatch, tmp_path, [artifact]):
        pass


# ---------------- /metrics ---------------- #


def _inject_inference_times(monkeypatch, times_ms: list[float]) -> None:
    """Replace the measured inference time of the next /predict calls by the given values."""
    real_timed_predict = api_module.timed_predict
    times = iter(times_ms)

    def fake_timed_predict(method, image, device):
        score, anomaly_map, _ = real_timed_predict(method, image, device)
        return score, anomaly_map, next(times)

    monkeypatch.setattr(api_module, "timed_predict", fake_timed_predict)


def _online(client: TestClient, model_name: str = "padim") -> dict:
    models = client.get("/metrics").json()["models"]
    return next(model["online"] for model in models if model["model_name"] == model_name)


def _report_without_model(artifact: LoadedArtifact) -> dict:
    report = _report(artifact)
    report["results"] = {"other_model": report["results"][artifact.model_name]}
    return report


def _report_other_run_id(artifact: LoadedArtifact) -> dict:
    return {**_report(artifact), "run_id": "another_run"}


def _report_other_threshold(artifact: LoadedArtifact) -> dict:
    report = _report(artifact)
    report["results"][artifact.model_name]["threshold"] = math.nextafter(artifact.threshold, math.inf)  # strict, no tolerance
    return report


@pytest.mark.parametrize(
    ("make_report", "match"),
    [
        (lambda artifact: None, "does not exist"),
        (_report_without_model, "no results for model"),
        (_report_other_run_id, "run_id"),
        (_report_other_threshold, "threshold"),
    ],
)
def test_report_mismatch_fails_startup(monkeypatch, tmp_path, make_report, match):
    artifact = _artifact()
    with pytest.raises(ValueError, match=match), _client(monkeypatch, tmp_path, [artifact], reports=[make_report(artifact)]):
        pass


def test_metrics_right_after_startup(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact("padim")]) as client:
        body = client.get("/metrics").json()

    assert datetime.datetime.fromisoformat(body["started_at"]).utcoffset() == datetime.timedelta(0)
    [model] = body["models"]
    assert (model["model_name"], model["category"], model["model_run_id"]) == ("padim", "cable", "run_padim")
    assert model["offline"] == {
        "source": "offline_test_set",
        "report_path": str(tmp_path / "report_0.json"),
        **REPORT_METRICS,
        **{key: REPORT_EVALUATION[key] for key in ("roc_auc", "roc_auc_pixel", "n_samples")},
    }
    # the warm-up inference ran (see test_warm_up_*) but is not counted
    assert model["online"] == {
        "n_predictions": 0,
        "n_anomaly": 0,
        "anomaly_rate": None,
        "window_size": api_module.LATENCY_WINDOW,
        "latency_window_count": 0,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "latency_mean_ms": None,
        "latency_max_ms": None,
        "inference_fps_estimate": None,
    }


def test_metrics_count_predictions_per_model(monkeypatch, tmp_path):
    padim, stfpm = _artifact("padim"), _artifact("stfpm")
    with _client(monkeypatch, tmp_path, [padim, stfpm]) as client:
        for score in (0.75, 0.25, THRESHOLD, 0.1):  # 2 anomalies out of 4 (score >= threshold)
            padim.method.score = score
            assert _predict(client, model_name="padim").status_code == 200
        stfpm.method.score = 0.9
        assert _predict(client, model_name="stfpm").status_code == 200

        padim_online, stfpm_online = _online(client, "padim"), _online(client, "stfpm")

    assert (padim_online["n_predictions"], padim_online["n_anomaly"], padim_online["anomaly_rate"]) == (4, 2, 0.5)
    assert (stfpm_online["n_predictions"], stfpm_online["n_anomaly"], stfpm_online["anomaly_rate"]) == (1, 1, 1.0)


def test_metrics_latency_statistics(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
        _inject_inference_times(monkeypatch, [10.0, 40.0, 20.0, 30.0])
        for _ in range(4):
            assert _predict(client).status_code == 200
        online = _online(client)

    assert online["latency_window_count"] == 4
    assert online["latency_p50_ms"] == pytest.approx(25.0)
    assert online["latency_p95_ms"] == pytest.approx(38.5)  # linear: 30 + 0.85 * (40 - 30)
    assert online["latency_mean_ms"] == pytest.approx(25.0)
    assert online["latency_max_ms"] == pytest.approx(40.0)
    assert online["inference_fps_estimate"] == pytest.approx(1000.0 / 25.0)


def test_metrics_latency_window_keeps_only_last_values(monkeypatch, tmp_path):
    monkeypatch.setattr(api_module, "LATENCY_WINDOW", 3)
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
        _inject_inference_times(monkeypatch, [100.0, 200.0, 1.0, 2.0, 3.0])
        for _ in range(5):
            assert _predict(client).status_code == 200
        online = _online(client)

    assert online["n_predictions"] == 5  # the counters are not windowed
    assert (online["window_size"], online["latency_window_count"]) == (3, 3)
    assert online["latency_max_ms"] == pytest.approx(3.0)
    assert online["latency_mean_ms"] == pytest.approx(2.0)


def test_failed_requests_are_not_counted(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path, [_artifact()]) as client:
        assert _predict(client, model_name="unknown").status_code == 404
        assert _predict(client, content=b"not an image").status_code == 400
        assert _predict(client, content=b"0" * (MAX_UPLOAD_BYTES + 1)).status_code == 413
        online = _online(client)

    assert (online["n_predictions"], online["n_anomaly"], online["latency_window_count"]) == (0, 0, 0)


def test_new_app_starts_from_zero(monkeypatch, tmp_path):
    artifact = _artifact()
    with _client(monkeypatch, tmp_path, [artifact]) as client:
        assert _predict(client).status_code == 200
        assert _online(client)["n_predictions"] == 1

    with _client(monkeypatch, tmp_path, [artifact]) as client:
        online = _online(client)

    assert (online["n_predictions"], online["latency_window_count"]) == (0, 0)


# ---------------- /models ---------------- #


def test_models_returns_full_schema_one_entry_per_artifact(monkeypatch, tmp_path):
    padim, stfpm = _artifact("padim"), _artifact("stfpm")
    stfpm.threshold = 0.0123456789
    with _client(monkeypatch, tmp_path, [padim, stfpm]) as client:
        response = client.get("/models")

    assert response.status_code == 200
    assert response.json() == {
        "models": [
            {
                "model_name": "padim",
                "category": "cable",
                "model_run_id": "run_padim",
                "threshold": padim.threshold,
                "decision_rule": "score >= threshold",
                "device": "cpu",
            },
            {
                "model_name": "stfpm",
                "category": "cable",
                "model_run_id": "run_stfpm",
                "threshold": stfpm.threshold,
                "decision_rule": "score >= threshold",
                "device": "cpu",
            },
        ]
    }


def test_models_does_not_touch_metrics_counters(monkeypatch, tmp_path):
    artifact = _artifact()
    with _client(monkeypatch, tmp_path, [artifact]) as client:
        for _ in range(3):
            assert client.get("/models").status_code == 200
        online = _online(client)

    assert (online["n_predictions"], online["latency_window_count"]) == (0, 0)
    assert artifact.method.n_predict_calls == 1  # the warm-up only
