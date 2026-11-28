"""
Streamlit interface of the inspection dashboard: layout only, every API call and image computation is in client.py.
Run with `make dashboard` (streamlit run on this file); importing it has no side effect.
"""

import datetime
from typing import Any

import httpx
import streamlit as st

from smart_inspection.dashboard import client, report

MISSING = "n/a"


def _fmt(value: Any, digits: int = 4) -> str:
    """Display a value: None as n/a, floats with `digits` significant digits."""
    if value is None:
        return MISSING
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def _model_label(model: dict[str, Any]) -> str:
    return client.model_label(model["model_name"], model["category"])


def render_sidebar(http: httpx.Client) -> dict[str, Any] | None:
    """API status and model selection; returns the selected model of /models, or None if there is none."""
    with st.sidebar:
        st.header("API")
        st.caption(str(http.base_url))
        try:
            health = client.get_health(http)
        except client.ApiError as err:
            st.error(str(err))
            return None
        st.success(f"Reachable, status: {health['status']}")

        st.header("Model")
        try:
            models = client.get_models(http)
        except client.ApiError as err:
            st.error(str(err))
            return None
        if not models:
            st.warning("No model served by the API")
            return None
        labels = [_model_label(model) for model in models]
        model = models[labels.index(st.selectbox("model_name / category", labels))]
        st.markdown(f"**model_run_id**: `{model['model_run_id']}`")
        st.markdown(f"**threshold T**: `{model['threshold']}`")
        st.markdown(f"**decision rule**: `{model['decision_rule']}`")
        st.markdown(f"**device**: `{model['device']}`")
        return model


def render_inspection(http: httpx.Client, model: dict[str, Any]) -> None:
    """Upload, inspection and result of the last inspected image."""
    st.header("Inspection")
    uploaded = st.file_uploader("Image", type=["png", "jpg", "jpeg"])
    if uploaded is None:
        return
    data = uploaded.getvalue()
    try:
        image = client.open_image(data)
    except ValueError as err:
        st.error(str(err))
        return
    st.image(image, caption=f"{uploaded.name} ({image.width}x{image.height})", width=320)

    if st.button("Inspect", type="primary"):
        try:
            prediction = client.predict(
                http,
                image_bytes=data,
                filename=uploaded.name,
                content_type=uploaded.type or "application/octet-stream",
                model_name=model["model_name"],
                category=model["category"],
            )
            overlay = client.overlay_anomaly_map(image, client.decode_anomaly_map(prediction["anomaly_map_png"]))
        except (client.ApiError, ValueError) as err:
            st.error(str(err))
            return
        st.session_state["last_result"] = {"file_id": uploaded.file_id, "prediction": prediction, "image": image, "overlay": overlay}
        st.session_state["history"] = client.add_to_history(st.session_state.get("history", []), client.make_history_entry(prediction, uploaded.name))
        st.session_state.setdefault("session_started_at", prediction["created_at"])  # first inspection of the session
        if prediction["decision"] == "anomaly":
            st.session_state["thumbnails"] = report.add_anomaly_thumbnail(
                st.session_state.get("thumbnails", {}), _model_label(prediction), report.make_anomaly_thumbnail(prediction, uploaded.name, overlay)
            )

    result = st.session_state.get("last_result")
    if result is None or result["file_id"] != uploaded.file_id:
        return
    prediction = result["prediction"]
    if prediction["decision"] == "anomaly":
        st.error("Decision: ANOMALY")
    else:
        st.success("Decision: NORMAL")
    score_col, threshold_col, time_col = st.columns(3)
    score_col.metric("anomaly_score", _fmt(prediction["anomaly_score"], 6))
    threshold_col.metric("threshold T", _fmt(prediction["threshold"], 6))
    time_col.metric("inference time (ms)", _fmt(prediction["inference_time_ms"]))
    st.caption(f"model: {_model_label(prediction)} | prediction_id: {prediction['prediction_id']}")
    original_col, overlay_col = st.columns(2)
    original_col.image(result["image"], caption="Original", width="stretch")
    overlay_col.image(result["overlay"], caption="Anomaly map overlay (fixed scale [0, 2T])", width="stretch")


def render_history() -> None:
    """Predictions made from this browser session, most recent first."""
    st.header("History of this session")
    history = st.session_state.get("history", [])
    st.caption(f"{len(history)} / {client.HISTORY_MAX_ENTRIES} entries, most recent first")
    if history:
        st.dataframe(history, hide_index=True)


def render_report(http: httpx.Client, model: dict[str, Any]) -> None:
    """PDF report of this session for the selected model: generated on demand (fresh /models and /metrics), then downloaded."""
    history = st.session_state.get("history", [])
    has_predictions = bool(report.predictions_for_model(history, model["model_name"], model["category"]))
    # a generated report is only offered while it is up to date: same model, no prediction since
    report_key = (_model_label(model), history[0]["prediction_id"] if history else None)
    if st.button("Generate PDF report of this session", disabled=not has_predictions):
        try:
            current_model = next((m for m in client.get_models(http) if _model_label(m) == _model_label(model)), None)
            metrics = client.get_metrics(http)
        except client.ApiError as err:
            st.error(str(err))
            return
        model_metrics = client.find_model_metrics(metrics, model["model_name"], model["category"])
        if current_model is None or model_metrics is None:
            st.error(f"{_model_label(model)} is no longer served by the API")
            return
        generated_at = datetime.datetime.now(datetime.UTC)
        pdf = report.build_session_report(
            generated_at=generated_at,
            session_started_at=st.session_state.get("session_started_at"),
            api_url=str(http.base_url),
            model=current_model,
            model_metrics=model_metrics,
            metrics_started_at=metrics["started_at"],
            history=history,
            thumbnails=st.session_state.get("thumbnails", {}),
        )
        file_name = report.report_file_name(model["model_name"], model["category"], generated_at)
        st.session_state["report"] = {"key": report_key, "data": pdf, "file_name": file_name}

    generated = st.session_state.get("report")
    if has_predictions and generated is not None and generated["key"] == report_key:
        st.download_button(f"Download {generated['file_name']}", data=generated["data"], file_name=generated["file_name"], mime="application/pdf")


def render_metrics(http: httpx.Client, model: dict[str, Any]) -> None:
    """Offline and online metrics of the selected model, from /metrics."""
    st.header("Metrics")
    st.button("Refresh metrics")  # any click reruns the script, which fetches /metrics again
    try:
        metrics = client.get_metrics(http)
    except client.ApiError as err:
        st.error(str(err))
        return
    entry = client.find_model_metrics(metrics, model["model_name"], model["category"])
    if entry is None:
        st.warning(f"No metrics for {_model_label(model)}")
        return

    offline, online = entry["offline"], entry["online"]
    st.subheader("Offline (test set)")
    st.caption(f"source: {offline['source']} | report: {offline['report_path']} | n_samples: {offline['n_samples']}")
    cols = st.columns(5)
    for col, (label, key) in zip(
        cols,
        [("precision", "precision"), ("recall", "recall"), ("f1", "f1"), ("AUROC image", "roc_auc"), ("AUROC pixel", "roc_auc_pixel")],
        strict=True,
    ):
        col.metric(label, _fmt(offline[key]))
    cols = st.columns(4)
    for col, key in zip(cols, ["TP", "FP", "FN", "TN"], strict=True):
        col.metric(key, _fmt(offline[key]))

    st.subheader("Online (since API startup)")
    st.caption(
        f"started_at: {metrics['started_at']} | latency window: {online['latency_window_count']} / {online['window_size']} "
        "| FPS estimate = 1000 / p50"
    )
    cols = st.columns(3)
    cols[0].metric("n_predictions", _fmt(online["n_predictions"]))
    cols[1].metric("anomaly_rate", _fmt(online["anomaly_rate"]))
    cols[2].metric("FPS estimate", _fmt(online["inference_fps_estimate"]))
    cols = st.columns(4)
    for col, key in zip(cols, ["p50", "p95", "mean", "max"], strict=True):
        col.metric(f"latency {key} (ms)", _fmt(online[f"latency_{key}_ms"]))


def main() -> None:
    st.set_page_config(page_title="Smart Inspection", layout="wide")
    st.title("Smart Inspection")
    with client.make_client() as http:
        model = render_sidebar(http)
        if model is None:
            st.error(f"No model available from the API at {http.base_url}: see the sidebar.")
            return
        render_inspection(http, model)
        render_history()
        render_report(http, model)
        render_metrics(http, model)


if __name__ == "__main__":
    main()
