"""
Session report of the dashboard: anomaly thumbnails, session statistics and the PDF report, usable without Streamlit.
Session values come only from the dashboard's own session history, never from /metrics.
Only fpdf2, numpy and Pillow are imported (plus client.py helpers): never torch nor the model, API or io modules.
"""

import datetime
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
from fpdf import FPDF
from fpdf.enums import WrapMode, XPos, YPos
from PIL import Image

from smart_inspection.dashboard.client import model_label

THUMBNAIL_MAX_SIDE = 384  # px, longest side of a kept anomaly overlay
THUMBNAIL_JPEG_QUALITY = 85
MAX_THUMBNAILS_PER_MODEL = 20  # the highest scores are kept

FONT = "Helvetica"  # PDF core font: no font file to embed, latin-1 text only (see _text())
THUMBNAILS_PER_ROW = 3
MISSING = "n/a"

PREDICTION_COLUMNS = ("time (UTC)", "file", "decision", "score", "T", "latency (ms)", "prediction_id")
PREDICTION_COL_WIDTHS = (14, 38, 15, 18, 18, 17, 60)  # relative widths, the table spans the page width


# ---------------- session data ---------------- #


def make_anomaly_thumbnail(prediction: dict[str, Any], filename: str, overlay: Image.Image) -> dict[str, Any]:
    """
    Keep a small JPEG copy of the overlay already displayed (no recomputation, no renormalization).
    Args:
        prediction (dict[str, Any]): The /predict response.
        filename (str): The uploaded file name.
        overlay (Image.Image): The overlay returned by client.overlay_anomaly_map().
    Returns:
        dict[str, Any]: {"score", "filename", "prediction_id", "jpeg"}, with a longest side of at most THUMBNAIL_MAX_SIDE.
    """
    thumbnail = overlay.convert("RGB")  # convert() returns a copy: the displayed overlay is not modified
    thumbnail.thumbnail((THUMBNAIL_MAX_SIDE, THUMBNAIL_MAX_SIDE))  # keeps the aspect ratio, never enlarges
    buffer = io.BytesIO()
    thumbnail.save(buffer, format="JPEG", quality=THUMBNAIL_JPEG_QUALITY)
    return {"score": prediction["anomaly_score"], "filename": filename, "prediction_id": prediction["prediction_id"], "jpeg": buffer.getvalue()}


def add_anomaly_thumbnail(
    thumbnails: dict[str, list[dict[str, Any]]], label: str, thumbnail: dict[str, Any], max_per_model: int = MAX_THUMBNAILS_PER_MODEL
) -> dict[str, list[dict[str, Any]]]:
    """Return the thumbnails with `thumbnail` added for the model `label`, keeping its `max_per_model` highest scores."""
    kept = sorted([*thumbnails.get(label, []), thumbnail], key=lambda item: item["score"], reverse=True)[:max_per_model]
    return {**thumbnails, label: kept}


def predictions_for_model(history: list[dict[str, Any]], model_name: str, category: str) -> list[dict[str, Any]]:
    """The session history entries of one model, in history order (most recent first)."""
    label = model_label(model_name, category)
    return [entry for entry in history if entry["model"] == label]


def session_stats(predictions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """
    Statistics of session history entries (see client.make_history_entry()), never of /metrics.
    Percentiles use linear interpolation, as the API does.
    Returns:
        dict[str, Any]: n, n_anomaly, n_normal, anomaly_rate and latency p50/p95/max in ms (None when undefined).
    """
    n = len(predictions)
    n_anomaly = sum(entry["decision"] == "anomaly" for entry in predictions)
    latencies = np.asarray([entry["latency (ms)"] for entry in predictions], dtype=np.float64)
    return {
        "n": n,
        "n_anomaly": n_anomaly,
        "n_normal": n - n_anomaly,
        "anomaly_rate": n_anomaly / n if n > 0 else None,
        "latency_p50_ms": float(np.percentile(latencies, 50, method="linear")) if n > 0 else None,
        "latency_p95_ms": float(np.percentile(latencies, 95, method="linear")) if n > 0 else None,
        "latency_max_ms": float(latencies.max()) if n > 0 else None,
    }


def report_file_name(model_name: str, category: str, generated_at: datetime.datetime) -> str:
    """session_report_<model_name>_<category>_<UTC YYYYMMDD_HHMMSS>.pdf"""
    return f"session_report_{model_name}_{category}_{generated_at.astimezone(datetime.UTC):%Y%m%d_%H%M%S}.pdf"


# ---------------- PDF ---------------- #


def _text(value: Any) -> str:
    """Make a value printable with the PDF core font: None as n/a, floats with 6 significant digits, latin-1 only."""
    if value is None:
        text = MISSING
    elif isinstance(value, float):
        text = f"{value:.6g}"
    else:
        text = str(value)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _fit(pdf: FPDF, text: str, width: float) -> str:
    """Truncate the text with "..." so that it fits in `width` at the current font."""
    if pdf.get_string_width(text) <= width:
        return text
    while text and pdf.get_string_width(text + "...") > width:
        text = text[:-1]
    return text + "..."


def _heading(pdf: FPDF, text: str) -> None:
    pdf.ln(4)
    pdf.set_font(FONT, style="B", size=12)
    pdf.cell(0, 8, _text(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font(FONT, size=9)


def _note(pdf: FPDF, text: str) -> None:
    pdf.set_font(FONT, style="I", size=8)
    pdf.multi_cell(0, 5, _text(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font(FONT, size=9)


def _key_values(pdf: FPDF, rows: list[tuple[str, Any]]) -> None:
    with pdf.table(col_widths=(55, 135), first_row_as_headings=False, text_align="LEFT", line_height=5, wrapmode=WrapMode.CHAR) as table:
        for label, value in rows:
            row = table.row()
            row.cell(_text(label))
            row.cell(_text(value))


def _predictions_table(pdf: FPDF, predictions: list[dict[str, Any]]) -> None:
    pdf.set_font(FONT, size=7)
    with pdf.table(col_widths=PREDICTION_COL_WIDTHS, text_align="LEFT", line_height=4, wrapmode=WrapMode.CHAR) as table:
        heading = table.row()
        for column in PREDICTION_COLUMNS:
            heading.cell(column)
        for entry in predictions:
            row = table.row()
            for column in PREDICTION_COLUMNS:
                row.cell(_text(entry[column]))
    pdf.set_font(FONT, size=9)


def _thumbnail_grid(pdf: FPDF, thumbnails: list[dict[str, Any]]) -> None:
    """Thumbnails in rows of THUMBNAILS_PER_ROW, each with its file name, score and prediction_id below it."""
    gap, line_height = 5.0, 4.0
    width = (pdf.epw - gap * (THUMBNAILS_PER_ROW - 1)) / THUMBNAILS_PER_ROW
    pdf.set_font(FONT, size=7)
    for start in range(0, len(thumbnails), THUMBNAILS_PER_ROW):
        row = thumbnails[start : start + THUMBNAILS_PER_ROW]
        heights = []
        for thumbnail in row:
            with Image.open(io.BytesIO(thumbnail["jpeg"])) as image:
                heights.append(width * image.height / image.width)
        row_height = max(heights) + 1 + 3 * line_height + gap
        if pdf.will_page_break(row_height):
            pdf.add_page()
        top = pdf.get_y()
        for column, (thumbnail, height) in enumerate(zip(row, heights, strict=True)):
            x = pdf.l_margin + column * (width + gap)
            pdf.image(io.BytesIO(thumbnail["jpeg"]), x=x, y=top, w=width, h=height)
            captions = (thumbnail["filename"], f"score: {_text(thumbnail['score'])}", thumbnail["prediction_id"])
            for line, caption in enumerate(captions):
                pdf.set_xy(x, top + height + 1 + line * line_height)
                pdf.cell(width, line_height, _fit(pdf, _text(caption), width))
        pdf.set_xy(pdf.l_margin, top + row_height)
    pdf.set_font(FONT, size=9)


def build_session_report(
    *,
    generated_at: datetime.datetime,
    session_started_at: str | None,
    api_url: str,
    model: dict[str, Any],
    model_metrics: dict[str, Any],
    metrics_started_at: str,
    history: list[dict[str, Any]],
    thumbnails: dict[str, list[dict[str, Any]]],
) -> bytes:
    """
    Build the PDF report of the inspection session for one model.
    Args:
        generated_at (datetime.datetime): The generation time (timezone-aware).
        session_started_at (str | None): The time of the first inspection of the session (ISO 8601 UTC).
        api_url (str): The API base URL.
        model (dict[str, Any]): The model entry of /models.
        model_metrics (dict[str, Any]): The model entry of /metrics ("offline" and "online").
        metrics_started_at (str): The "started_at" of /metrics.
        history (list[dict[str, Any]]): The whole session history; only the entries of `model` are reported.
        thumbnails (dict[str, list[dict[str, Any]]]): The kept anomaly thumbnails by model label.
    Returns:
        bytes: The PDF document.
    """
    label = model_label(model["model_name"], model["category"])
    predictions = predictions_for_model(history, model["model_name"], model["category"])
    stats = session_stats(predictions)
    model_thumbnails = thumbnails.get(label, [])[:MAX_THUMBNAILS_PER_MODEL]
    offline, online = model_metrics["offline"], model_metrics["online"]
    generated_at_utc = generated_at.astimezone(datetime.UTC)

    pdf = FPDF(orientation="portrait", unit="mm", format="A4")
    pdf.set_title(_text(f"Inspection session report - {label}"))
    pdf.set_creation_date(generated_at_utc)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font(FONT, style="B", size=16)
    pdf.cell(0, 10, "Inspection session report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    _heading(pdf, "1. Context")
    _key_values(
        pdf,
        [
            ("generated at (UTC)", generated_at_utc.isoformat(timespec="seconds")),
            ("session start (first inspection, UTC)", session_started_at),
            ("API URL", api_url),
            ("model_name", model["model_name"]),
            ("category", model["category"]),
            ("model_run_id", model["model_run_id"]),
            ("threshold T", repr(model["threshold"])),
            ("decision_rule", model["decision_rule"]),
            ("device", model["device"]),
        ],
    )

    _heading(pdf, "2. Offline reference")
    _note(pdf, "Measured on the offline test set, not on this session.")
    _key_values(
        pdf,
        [
            ("precision", offline["precision"]),
            ("recall", offline["recall"]),
            ("f1", offline["f1"]),
            ("TP / FP / FN / TN", f"{offline['TP']} / {offline['FP']} / {offline['FN']} / {offline['TN']}"),
            ("AUROC image", offline["roc_auc"]),
            ("AUROC pixel", offline["roc_auc_pixel"]),
            ("source", offline["source"]),
            ("report_path", offline["report_path"]),
            ("n_samples", offline["n_samples"]),
        ],
    )

    _heading(pdf, "3. Session")
    _note(pdf, f"Selected model only: {label}. Source: the dashboard session history (at most its 100 most recent entries, all models).")
    _note(pdf, "No ground truth: model decisions, not their correctness.")
    _key_values(
        pdf,
        [
            ("n predictions", stats["n"]),
            ("n anomaly", stats["n_anomaly"]),
            ("n normal", stats["n_normal"]),
            ("anomaly rate", stats["anomaly_rate"]),
            ("latency p50 (ms)", stats["latency_p50_ms"]),
            ("latency p95 (ms)", stats["latency_p95_ms"]),
            ("latency max (ms)", stats["latency_max_ms"]),
        ],
    )
    pdf.ln(3)
    _predictions_table(pdf, predictions)

    _heading(pdf, "4. Anomalies")
    _note(
        pdf,
        f"Overlays as displayed in the dashboard (fixed scale [0, 2T], no renormalization); "
        f"at most {MAX_THUMBNAILS_PER_MODEL}, highest scores. Kept: {len(model_thumbnails)}.",
    )
    _thumbnail_grid(pdf, model_thumbnails)

    _heading(pdf, "Appendix: API online metrics")
    _note(pdf, "Since API startup (may include other sessions).")
    _key_values(
        pdf,
        [
            ("started_at", metrics_started_at),
            ("n_predictions", online["n_predictions"]),
            ("n_anomaly", online["n_anomaly"]),
            ("anomaly_rate", online["anomaly_rate"]),
            ("latency p50 (ms)", online["latency_p50_ms"]),
            ("latency p95 (ms)", online["latency_p95_ms"]),
            ("latency mean (ms)", online["latency_mean_ms"]),
            ("latency max (ms)", online["latency_max_ms"]),
            ("FPS estimate (1000 / p50)", online["inference_fps_estimate"]),
            ("latency window", f"{online['latency_window_count']} / {online['window_size']}"),
        ],
    )
    return bytes(pdf.output())
