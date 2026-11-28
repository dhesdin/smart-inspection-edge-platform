"""
HTTP client of the inspection API and image helpers of the dashboard, usable without Streamlit.
Only httpx, numpy, Pillow and matplotlib colormaps are imported: never torch nor the model, API or io modules.
"""

import base64
import binascii
import datetime
import io
import os
from typing import Any

import httpx
import numpy as np
from matplotlib import colormaps
from PIL import Image

API_URL_ENV = "SIP_API_URL"
DEFAULT_API_URL = "http://127.0.0.1:8000"

# connect quickly fails when the API is down; read covers the slowest call (a CPU inference for /predict)
REQUEST_TIMEOUT = httpx.Timeout(10.0, connect=3.0)
PREDICT_TIMEOUT = httpx.Timeout(60.0, connect=3.0)

# The API anomaly map PNG is on the fixed scale [0, 2T] (pixel 128 = threshold T): its values are used as they are.
OVERLAY_COLORMAP = "jet"
# Opacity of the overlay for a map pixel at 255; it scales linearly down to 0 (fully transparent) at pixel 0.
OVERLAY_MAX_ALPHA = 0.6

HISTORY_MAX_ENTRIES = 100


class ApiError(Exception):
    """An API call failed; the message is meant to be displayed as is."""


class ApiUnreachableError(ApiError):
    """The API could not be reached (connection refused, DNS error, timeout...)."""


class ApiHTTPError(ApiError):
    """The API answered with an HTTP error status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"API error {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


def model_label(model_name: str, category: str) -> str:
    """The display name of a model, also the key of its session data: "<model_name> / <category>"."""
    return f"{model_name} / {category}"


def get_api_url() -> str:
    """The API base URL: $SIP_API_URL, else http://127.0.0.1:8000."""
    return os.environ.get(API_URL_ENV, DEFAULT_API_URL).rstrip("/")


def make_client(base_url: str | None = None, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """
    Build the HTTP client of the API.
    Args:
        base_url (str | None): The API base URL; None reads get_api_url().
        transport (httpx.BaseTransport | None): A custom transport (tests use httpx.MockTransport).
    Returns:
        httpx.Client: The client, with explicit timeouts.
    """
    return httpx.Client(base_url=base_url if base_url is not None else get_api_url(), timeout=REQUEST_TIMEOUT, transport=transport)


def _error_detail(response: httpx.Response) -> str:
    """The "detail" field of a FastAPI error body, else the raw text (truncated)."""
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return str(detail) if detail is not None else (response.text[:200] or response.reason_phrase)


def _request(client: httpx.Client, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
    """
    Send a request and return its JSON body.
    Raises:
        ApiUnreachableError: If the request did not get a response.
        ApiHTTPError: If the status is 4xx or 5xx.
        ApiError: If the body is not a JSON object.
    """
    try:
        response = client.request(method, path, **kwargs)
    except httpx.RequestError as err:
        raise ApiUnreachableError(f"API unreachable at {client.base_url} ({type(err).__name__})") from err
    if response.is_error:
        raise ApiHTTPError(response.status_code, _error_detail(response))
    try:
        body = response.json()
    except ValueError as err:
        raise ApiError(f"Invalid JSON response from {path}") from err
    if not isinstance(body, dict):
        raise ApiError(f"Unexpected response from {path}: {type(body).__name__}")
    return body


def get_health(client: httpx.Client) -> dict[str, Any]:
    """GET /health."""
    return _request(client, "GET", "/health")


def get_models(client: httpx.Client) -> list[dict[str, Any]]:
    """GET /models: the served models with their threshold, decision rule and device."""
    return _request(client, "GET", "/models")["models"]


def get_metrics(client: httpx.Client) -> dict[str, Any]:
    """GET /metrics: started_at and the offline and online metrics of every model."""
    return _request(client, "GET", "/metrics")


def find_model_metrics(metrics: dict[str, Any], model_name: str, category: str) -> dict[str, Any] | None:
    """The entry of a /metrics response for one model, or None if the API does not serve it."""
    return next((entry for entry in metrics["models"] if (entry["model_name"], entry["category"]) == (model_name, category)), None)


def predict(client: httpx.Client, image_bytes: bytes, filename: str, content_type: str, model_name: str, category: str) -> dict[str, Any]:
    """
    POST /predict with the image as the multipart field "image", always asking for the anomaly map.
    Returns:
        dict[str, Any]: The prediction, with "anomaly_map_png" set.
    """
    return _request(
        client,
        "POST",
        "/predict",
        params={"model_name": model_name, "category": category, "return_map": "true"},
        files={"image": (filename, image_bytes, content_type)},
        timeout=PREDICT_TIMEOUT,
    )


def open_image(data: bytes) -> Image.Image:
    """
    Decode an uploaded image as the API does (PIL, then convert("RGB")), so that its size is the one the API receives.
    Raises:
        ValueError: If the bytes are not a decodable image.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as err:
        raise ValueError("The file is not a decodable image") from err


def decode_anomaly_map(encoded_png: str) -> Image.Image:
    """
    Decode the base64 grayscale PNG returned by /predict.
    Raises:
        ValueError: If the string is not a base64 PNG.
    """
    try:
        with Image.open(io.BytesIO(base64.b64decode(encoded_png, validate=True))) as anomaly_map:
            return anomaly_map.convert("L")
    except (binascii.Error, OSError) as err:
        raise ValueError("The anomaly map is not a base64 PNG") from err


def overlay_anomaly_map(image: Image.Image, anomaly_map: Image.Image, max_alpha: float = OVERLAY_MAX_ALPHA) -> Image.Image:
    """
    Resize the anomaly map to the image size and blend it in color over the image.
    The map is NOT renormalized per image: its pixels already are on the API's fixed scale [0, 2T] (128 = T),
    so the same color means the same score in every image. The opacity is proportional to the pixel value:
    a pixel at 0 leaves the image unchanged.
    Args:
        image (Image.Image): The inspected image.
        anomaly_map (Image.Image): The grayscale map from decode_anomaly_map().
        max_alpha (float): The opacity of a map pixel at 255.
    Returns:
        Image.Image: An RGB image of the size of `image`.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    resized = anomaly_map.convert("L").resize(image.size, resample=Image.Resampling.BILINEAR)
    values = np.asarray(resized, dtype=np.float64) / 255.0
    colors = colormaps[OVERLAY_COLORMAP](values)[..., :3] * 255.0
    alpha = (values * max_alpha)[..., np.newaxis]
    blended = rgb * (1.0 - alpha) + colors * alpha
    return Image.fromarray(np.round(blended).astype(np.uint8))


def make_history_entry(prediction: dict[str, Any], filename: str) -> dict[str, Any]:
    """One row of the session history, built from a /predict response and the uploaded file name."""
    created_at = datetime.datetime.fromisoformat(prediction["created_at"])
    return {
        "time (UTC)": created_at.astimezone(datetime.UTC).strftime("%H:%M:%S"),
        "model": model_label(prediction["model_name"], prediction["category"]),
        "file": filename,
        "decision": prediction["decision"],
        "score": prediction["anomaly_score"],
        "T": prediction["threshold"],
        "latency (ms)": prediction["inference_time_ms"],
        "prediction_id": prediction["prediction_id"],
    }


def add_to_history(history: list[dict[str, Any]], entry: dict[str, Any], max_entries: int = HISTORY_MAX_ENTRIES) -> list[dict[str, Any]]:
    """Return the history with `entry` first (most recent on top), keeping at most `max_entries` rows."""
    return [entry, *history][:max_entries]
