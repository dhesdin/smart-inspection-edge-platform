import base64
import io
import json
import subprocess
import sys

import httpx
import numpy as np
import pytest
from PIL import Image

from smart_inspection.dashboard import client

PREDICTION = {
    "prediction_id": "0b7a1f8e-0000-4000-8000-000000000000",
    "decision": "anomaly",
    "anomaly_score": 0.75,
    "threshold": 0.5,
    "model_name": "padim",
    "model_run_id": "run_padim",
    "category": "cable",
    "image": {"height": 30, "width": 40},
    "inference_time_ms": 12.5,
    "created_at": "2026-11-28T10:11:12.000000+00:00",
    "anomaly_map_png": None,
}


def _http(handler) -> httpx.Client:
    return client.make_client(base_url="http://api.test", transport=httpx.MockTransport(handler))


def _png_base64(pixels: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _image(width: int = 40, height: int = 30) -> Image.Image:
    pixels = (np.random.default_rng(0).random((height, width, 3)) * 255).astype(np.uint8)
    return Image.fromarray(pixels)


# ---------------- HTTP client ---------------- #


def test_get_endpoints_return_json_on_success():
    bodies = {
        "/health": {"status": "ok", "models": []},
        "/models": {"models": [{"model_name": "padim"}]},
        "/metrics": {"started_at": "t", "models": []},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        return httpx.Response(200, json=bodies[request.url.path])

    with _http(handler) as http:
        assert client.get_health(http) == bodies["/health"]
        assert client.get_models(http) == [{"model_name": "padim"}]
        assert client.get_metrics(http) == bodies["/metrics"]


def test_predict_sends_multipart_image_and_asks_for_the_map():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["method"], seen["path"], seen["params"] = request.method, request.url.path, dict(request.url.params)
        seen["body"] = request.read()
        seen["content_type"] = request.headers["content-type"]
        return httpx.Response(200, json=PREDICTION)

    with _http(handler) as http:
        result = client.predict(http, image_bytes=b"PNGDATA", filename="a.png", content_type="image/png", model_name="padim", category="cable")

    assert result == PREDICTION
    assert (seen["method"], seen["path"]) == ("POST", "/predict")
    assert seen["params"] == {"model_name": "padim", "category": "cable", "return_map": "true"}
    assert seen["content_type"].startswith("multipart/form-data")
    assert b'name="image"; filename="a.png"' in seen["body"]
    assert b"PNGDATA" in seen["body"]


def test_unreachable_api_raises_api_unreachable_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with _http(handler) as http, pytest.raises(client.ApiUnreachableError, match="unreachable"):
        client.get_health(http)


def test_timeout_raises_api_unreachable_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with _http(handler) as http, pytest.raises(client.ApiUnreachableError):
        client.get_metrics(http)


@pytest.mark.parametrize(
    ("status_code", "body", "expected_detail"),
    [
        (404, {"detail": "No model 'x' for category 'cable'"}, "No model 'x' for category 'cable'"),
        (400, {"detail": "The uploaded file is not a decodable image"}, "The uploaded file is not a decodable image"),
        (500, "Internal Server Error", "Internal Server Error"),
        (503, None, "Service Unavailable"),
    ],
)
def test_http_error_raises_api_http_error_with_detail(status_code, body, expected_detail):
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, dict):
            return httpx.Response(status_code, json=body)
        return httpx.Response(status_code, text=body or "")

    with _http(handler) as http, pytest.raises(client.ApiHTTPError) as excinfo:
        client.predict(http, image_bytes=b"x", filename="a.png", content_type="image/png", model_name="x", category="cable")

    assert excinfo.value.status_code == status_code
    assert excinfo.value.detail == expected_detail
    assert str(status_code) in str(excinfo.value)


def test_api_url_comes_from_environment(monkeypatch):
    monkeypatch.delenv(client.API_URL_ENV, raising=False)
    assert client.get_api_url() == "http://127.0.0.1:8000"

    monkeypatch.setenv(client.API_URL_ENV, "http://api:8000/")
    assert client.get_api_url() == "http://api:8000"
    with client.make_client() as http:
        assert str(http.base_url) == "http://api:8000"


# ---------------- overlay ---------------- #


def test_overlay_has_the_size_of_the_image():
    image = _image(width=40, height=30)
    anomaly_map = client.decode_anomaly_map(_png_base64(np.full((16, 24), 200, dtype=np.uint8)))

    overlay = client.overlay_anomaly_map(image, anomaly_map)

    assert overlay.size == image.size == (40, 30)
    assert overlay.mode == "RGB"


def test_zero_map_leaves_the_image_unchanged():
    image = _image()
    anomaly_map = client.decode_anomaly_map(_png_base64(np.zeros((16, 24), dtype=np.uint8)))

    overlay = client.overlay_anomaly_map(image, anomaly_map)

    assert np.array_equal(np.asarray(overlay), np.asarray(image))


# A map that is uniformly low must stay low: no per-image min-max stretching of the API's fixed scale.
def test_overlay_does_not_renormalize_the_map():
    image = Image.new("RGB", (8, 8), color=(0, 0, 0))
    low = client.overlay_anomaly_map(image, Image.new("L", (8, 8), color=10))
    high = client.overlay_anomaly_map(image, Image.new("L", (8, 8), color=255))

    assert np.asarray(low).max() < np.asarray(high).max()  # a min-max stretch would make both identical
    assert np.asarray(low).max() <= client.OVERLAY_MAX_ALPHA * 10 + 1  # opacity 0.6 * 10/255 over black, at most 255 per channel


def test_invalid_map_or_image_raises_value_error():
    with pytest.raises(ValueError, match="base64 PNG"):
        client.decode_anomaly_map("not base64 !")
    with pytest.raises(ValueError, match="decodable image"):
        client.open_image(b"not an image")


# ---------------- session history ---------------- #


def test_history_keeps_most_recent_first_and_is_bounded():
    history = []
    for i in range(client.HISTORY_MAX_ENTRIES + 5):
        history = client.add_to_history(history, {"i": i})

    assert len(history) == client.HISTORY_MAX_ENTRIES
    assert history[0] == {"i": client.HISTORY_MAX_ENTRIES + 4}


def test_history_entry_from_prediction():
    assert client.make_history_entry(PREDICTION, "000.png") == {
        "time (UTC)": "10:11:12",
        "model": "padim / cable",
        "file": "000.png",
        "decision": "anomaly",
        "score": 0.75,
        "T": 0.5,
        "latency (ms)": 12.5,
        "prediction_id": PREDICTION["prediction_id"],
    }


# ---------------- isolation ---------------- #


# The dashboard is a pure HTTP client: importing it must not load torch nor the model, API or io code.
def test_dashboard_does_not_import_torch_nor_model_code():
    forbidden = ["torch", "torchvision", "smart_inspection.models", "smart_inspection.api", "smart_inspection.io"]
    code = (
        "import json, sys\n"
        "import smart_inspection.dashboard.client, smart_inspection.dashboard.report, smart_inspection.dashboard.app\n"
        f"print(json.dumps([name for name in {forbidden!r} if name in sys.modules]))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120)

    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
