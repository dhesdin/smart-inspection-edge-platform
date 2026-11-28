import datetime
import io
import random

import numpy as np
import pytest
from PIL import Image

from smart_inspection.dashboard import client, report

MODEL = {
    "model_name": "padim",
    "category": "cable",
    "model_run_id": "run_padim",
    "threshold": 0.5,
    "decision_rule": "score >= threshold",
    "device": "cpu",
}
MODEL_METRICS = {
    "offline": {
        "source": "offline_test_set",
        "report_path": "outputs/reports/results.json",
        "precision": 0.8,
        "recall": 0.5,
        "f1": 0.6153846153846154,
        "TP": 4,
        "FP": 1,
        "FN": 4,
        "TN": 7,
        "roc_auc": 0.9,
        "roc_auc_pixel": 0.95,
        "n_samples": 16,
    },
    "online": {
        "n_predictions": 3,
        "n_anomaly": 1,
        "anomaly_rate": 1 / 3,
        "window_size": 10_000,
        "latency_window_count": 3,
        "latency_p50_ms": 3.2,
        "latency_p95_ms": 4.0,
        "latency_mean_ms": 3.3,
        "latency_max_ms": 4.1,
        "inference_fps_estimate": 312.5,
    },
}

# Size cap of a report: 20 thumbnails of at most 384 px in JPEG quality 85 weigh at most ~60 KB each even for pure
# noise (the worst case for JPEG, used below), i.e. ~1.25 MB, plus ~10 KB of text for a 100-row table.
# 2 MB keeps a margin while staying small enough to be mailed or archived per session.
MAX_REPORT_BYTES = 2 * 1024 * 1024


def _entry(model_name: str = "padim", decision: str = "normal", latency_ms: float = 10.0, index: int = 0) -> dict:
    prediction = {
        "prediction_id": f"{index:08d}-0000-4000-8000-000000000000",
        "decision": decision,
        "anomaly_score": 0.75 if decision == "anomaly" else 0.25,
        "threshold": 0.5,
        "model_name": model_name,
        "category": "cable",
        "inference_time_ms": latency_ms,
        "created_at": "2026-11-28T10:11:12+00:00",
    }
    return client.make_history_entry(prediction, f"img_{index:03d}.png")


def _noise_thumbnail(score: float, seed: int = 0) -> dict:
    """Thumbnail of a 1024 x 1024 noise overlay: the largest JPEG a thumbnail can be."""
    pixels = (np.random.default_rng(seed).random((1024, 1024, 3)) * 255).astype(np.uint8)
    prediction = {"anomaly_score": score, "prediction_id": f"id_{seed}"}
    return report.make_anomaly_thumbnail(prediction, f"noise_{seed}.png", Image.fromarray(pixels))


def _build(history: list[dict], thumbnails: list[dict]) -> bytes:
    return report.build_session_report(
        generated_at=datetime.datetime(2026, 11, 28, 12, 0, 0, tzinfo=datetime.UTC),
        session_started_at="2026-11-28T10:11:12+00:00",
        api_url="http://127.0.0.1:8000",
        model=MODEL,
        model_metrics=MODEL_METRICS,
        metrics_started_at="2026-11-28T09:00:00+00:00",
        history=history,
        thumbnails={"padim / cable": thumbnails},
    )


# ---------------- session statistics ---------------- #


def test_session_stats_on_known_values():
    predictions = [
        _entry(decision="anomaly", latency_ms=10.0),
        _entry(decision="normal", latency_ms=40.0),
        _entry(decision="anomaly", latency_ms=20.0),
        _entry(decision="normal", latency_ms=30.0),
    ]

    stats = report.session_stats(predictions)

    assert (stats["n"], stats["n_anomaly"], stats["n_normal"], stats["anomaly_rate"]) == (4, 2, 2, 0.5)
    assert stats["latency_p50_ms"] == pytest.approx(25.0)
    assert stats["latency_p95_ms"] == pytest.approx(38.5)  # linear: 30 + 0.85 * (40 - 30)
    assert stats["latency_max_ms"] == pytest.approx(40.0)


def test_session_stats_on_empty_list():
    assert report.session_stats([]) == {
        "n": 0,
        "n_anomaly": 0,
        "n_normal": 0,
        "anomaly_rate": None,
        "latency_p50_ms": None,
        "latency_p95_ms": None,
        "latency_max_ms": None,
    }


def test_predictions_of_another_model_are_not_counted():
    history = [
        _entry("padim", "anomaly", 10.0, index=0),
        _entry("stfpm", "anomaly", 500.0, index=1),
        _entry("stfpm", "anomaly", 600.0, index=2),
        _entry("padim", "normal", 20.0, index=3),
    ]

    predictions = report.predictions_for_model(history, "padim", "cable")
    stats = report.session_stats(predictions)

    assert [entry["prediction_id"] for entry in predictions] == [history[0]["prediction_id"], history[3]["prediction_id"]]
    assert (stats["n"], stats["n_anomaly"], stats["anomaly_rate"]) == (2, 1, 0.5)
    assert stats["latency_max_ms"] == pytest.approx(20.0)


# ---------------- anomaly thumbnails ---------------- #


def test_thumbnail_is_a_jpeg_with_longest_side_at_most_384():
    overlay = Image.new("RGB", (1024, 512), color=(200, 30, 30))

    thumbnail = report.make_anomaly_thumbnail({"anomaly_score": 0.9, "prediction_id": "id"}, "a.png", overlay)

    with Image.open(io.BytesIO(thumbnail["jpeg"])) as image:
        assert image.format == "JPEG"
        assert image.size == (384, 192)
    assert overlay.size == (1024, 512)  # the displayed overlay is left untouched
    assert (thumbnail["score"], thumbnail["filename"], thumbnail["prediction_id"]) == (0.9, "a.png", "id")


def test_only_the_20_highest_scores_are_kept_per_model():
    scores = list(range(25))
    random.Random(0).shuffle(scores)
    thumbnails = {"stfpm / cable": [{"score": 99.0}]}
    for score in scores:
        thumbnails = report.add_anomaly_thumbnail(thumbnails, "padim / cable", {"score": float(score)})

    assert [item["score"] for item in thumbnails["padim / cable"]] == [float(score) for score in range(24, 4, -1)]
    assert thumbnails["stfpm / cable"] == [{"score": 99.0}]  # another model is not affected


# ---------------- PDF ---------------- #


def test_report_without_thumbnail_is_a_pdf():
    pdf = _build([_entry(index=0), _entry("stfpm", index=1)], thumbnails=[])

    assert isinstance(pdf, bytes)
    assert pdf.startswith(b"%PDF")
    assert len(pdf) < MAX_REPORT_BYTES


def test_report_with_20_worst_case_thumbnails_stays_under_the_size_cap():
    history = [_entry(decision="anomaly", index=i) for i in range(client.HISTORY_MAX_ENTRIES)]
    thumbnails = [_noise_thumbnail(score=float(i), seed=i) for i in range(report.MAX_THUMBNAILS_PER_MODEL)]

    pdf = _build(history, thumbnails)

    assert pdf.startswith(b"%PDF")
    assert len(pdf) < MAX_REPORT_BYTES


def test_report_accepts_non_latin1_file_names():
    entry = _entry(index=0)
    entry["file"] = "défaut_✓_中.png"

    assert _build([entry], thumbnails=[]).startswith(b"%PDF")


def test_report_file_name():
    generated_at = datetime.datetime(2026, 11, 28, 12, 3, 4, tzinfo=datetime.UTC)

    assert report.report_file_name("padim", "cable", generated_at) == "session_report_padim_cable_20261128_120304.pdf"
