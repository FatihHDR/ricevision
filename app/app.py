"""RiceVision BD Flask application."""
from __future__ import annotations

import csv
import json
import logging
import os
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flask import Flask, jsonify, render_template, request, send_from_directory  # noqa: E402
from werkzeug.exceptions import RequestEntityTooLarge  # noqa: E402

from utils import (  # noqa: E402
    LOW_CONFIDENCE_THRESHOLD,
    SUPPORTED_SELECTIONS,
    InvalidImageError,
    ModelRegistry,
    get_sample_files,
    load_sample_image,
    load_uploaded_image,
)
from src.config import (  # noqa: E402
    FIGURES_DIR,
    MODEL_LABELS,
    MODEL_NAMES,
    MODELS_DIR,
    REPORTS_DIR,
    SAMPLES_DIR,
)
from src.hub import ensure_models_from_hub  # noqa: E402

logging.basicConfig(level=logging.INFO)
app = Flask(__name__, template_folder=str(APP_DIR / "templates"), static_folder=str(APP_DIR / "static"))
app.config["MAX_CONTENT_LENGTH"] = 9 * 1024 * 1024
app.config["JSON_SORT_KEYS"] = False

ensure_models_from_hub(MODELS_DIR)

registry = ModelRegistry()
if os.environ.get("RICEVISION_SKIP_PRELOAD", "0") != "1":
    registry.preload()

MODEL_DISPLAY = {"mobilenetv2": "MobileNetV2", "resnet50": "ResNet50", "ensemble": "Ensemble"}


def api_only_enabled() -> bool:
    return os.environ.get("RICEVISION_API_ONLY", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


API_INFO = {
    "service": "RiceVision BD API",
    "endpoints": {
        "health": "GET /api/health",
        "samples": "GET /api/samples",
        "predict": "POST /api/predict (multipart: model, image|sample)",
        "compare": "GET /api/compare",
        "sample_files": "GET /samples/<filename>",
        "figures": "GET /figures/<filename>",
    },
}

METRIC_TABLE_COLUMNS = [
    ("model", "Model"),
    ("accuracy", "Test accuracy"),
    ("macro_precision", "Macro precision"),
    ("macro_recall", "Macro recall"),
    ("macro_f1", "Macro F1"),
    ("weighted_f1", "Weighted F1"),
    ("params", "Parameters"),
    ("size_mb", "Model size"),
    ("train_time", "Training time"),
    ("latency_ms", "CPU latency / image"),
]

EXPERIMENT_TABLE_COLUMNS = [
    ("model", "Model"),
    ("experiment", "Experiment"),
    ("value", "Setting"),
    ("val_accuracy", "Val accuracy"),
    ("train_fraction", "Train data"),
    ("epochs", "Epochs"),
]

FIGURE_SPECS = [
    ("model_comparison.png", "Model comparison", "Test accuracy, macro F1, model size and CPU inference latency."),
    ("training_curves_mobilenetv2.png", "MobileNetV2 training curves", "Head training followed by fine-tuning of the last layers."),
    ("training_curves_resnet50.png", "ResNet50 training curves", "Head training followed by fine-tuning of the last layers."),
    ("confusion_matrix_mobilenetv2.png", "MobileNetV2 confusion matrix", "Row-normalized test-set confusion matrix across 38 varieties."),
    ("confusion_matrix_resnet50.png", "ResNet50 confusion matrix", "Row-normalized test-set confusion matrix across 38 varieties."),
    ("confusion_matrix_ensemble.png", "Ensemble confusion matrix", "Softmax-averaged MobileNetV2 + ResNet50 predictions."),
    ("per_class_f1_mobilenetv2.png", "MobileNetV2 per-class F1", "Easiest and hardest varieties for MobileNetV2."),
    ("per_class_f1_resnet50.png", "ResNet50 per-class F1", "Easiest and hardest varieties for ResNet50."),
    ("gradcam_examples_mobilenetv2.png", "MobileNetV2 Grad-CAM examples", "Correct and incorrect test predictions with heatmap overlays."),
    ("gradcam_examples_resnet50.png", "ResNet50 Grad-CAM examples", "Correct and incorrect test predictions with heatmap overlays."),
]


def _fmt_percent(value: str) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return value or "—"


def _fmt_seconds(value: str) -> str:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return value or "—"
    minutes, secs = divmod(int(round(seconds)), 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def _fmt_float(value: str, digits: int = 1, suffix: str = "") -> str:
    try:
        return f"{float(value):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return value or "—"


def _fmt_int(value: str) -> str:
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return value or "—"


def load_metrics_rows() -> list[dict]:
    path = REPORTS_DIR / "metrics.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))
    rows = []
    for raw in raw_rows:
        key = raw.get("model", "")
        rows.append(
            {
                "model": MODEL_DISPLAY.get(key, key),
                "accuracy": _fmt_percent(raw.get("test_accuracy", "")),
                "macro_precision": _fmt_percent(raw.get("macro_precision", "")),
                "macro_recall": _fmt_percent(raw.get("macro_recall", "")),
                "macro_f1": _fmt_percent(raw.get("macro_f1", "")),
                "weighted_f1": _fmt_percent(raw.get("weighted_f1", "")),
                "params": _fmt_int(raw.get("params", "")),
                "size_mb": _fmt_float(raw.get("model_size_mb", ""), 1, " MB"),
                "train_time": _fmt_seconds(raw.get("training_time_sec", "")),
                "latency_ms": _fmt_float(raw.get("inference_ms", ""), 0, " ms"),
            }
        )
    return rows


def load_experiment_rows() -> list[dict]:
    path = REPORTS_DIR / "experiments.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as fh:
        raw_rows = list(csv.DictReader(fh))
    rows = []
    for raw in raw_rows:
        key = raw.get("model", "")
        rows.append(
            {
                "model": MODEL_DISPLAY.get(key, key),
                "experiment": raw.get("experiment", ""),
                "value": raw.get("value", ""),
                "val_accuracy": _fmt_percent(raw.get("val_accuracy", "")),
                "train_fraction": raw.get("train_fraction", ""),
                "epochs": raw.get("epochs", ""),
            }
        )
    return rows


def load_figures() -> list[dict]:
    figures = []
    for filename, title, description in FIGURE_SPECS:
        if (FIGURES_DIR / filename).exists():
            figures.append(
                {
                    "filename": filename,
                    "url": f"/figures/{filename}",
                    "title": title,
                    "description": description,
                }
            )
    return figures


def load_findings() -> dict:
    path = REPORTS_DIR / "findings.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


@app.route("/")
def index():
    if api_only_enabled():
        return jsonify(ok=True, **API_INFO)
    model_choices = [
        {"id": m, "label": MODEL_LABELS[m]} for m in (*MODEL_NAMES, "ensemble")
    ]
    return render_template(
        "index.html",
        samples=get_sample_files(),
        models=model_choices,
        low_confidence_threshold=LOW_CONFIDENCE_THRESHOLD,
        client_config={
            "models": model_choices,
            "lowConfidenceThreshold": LOW_CONFIDENCE_THRESHOLD,
        },
        active_page="identify",
    )


@app.route("/compare")
def compare():
    if api_only_enabled():
        return (
            jsonify(
                ok=False,
                error="This server is API-only. Open the RiceVision frontend app instead.",
                endpoints=API_INFO["endpoints"],
            ),
            404,
        )
    return render_template(
        "compare.html",
        metric_columns=METRIC_TABLE_COLUMNS,
        metric_rows=load_metrics_rows(),
        experiment_columns=EXPERIMENT_TABLE_COLUMNS,
        experiment_rows=load_experiment_rows(),
        figures=load_figures(),
        findings=load_findings(),
        active_page="compare",
    )


@app.route("/api")
def api_index():
    return jsonify(ok=True, **API_INFO)


@app.route("/api/samples")
def api_samples():
    return jsonify(ok=True, samples=get_sample_files())


@app.route("/api/compare")
def api_compare():
    return jsonify(
        ok=True,
        metric_columns=[
            {"key": key, "label": label} for key, label in METRIC_TABLE_COLUMNS
        ],
        metrics=load_metrics_rows(),
        experiment_columns=[
            {"key": key, "label": label} for key, label in EXPERIMENT_TABLE_COLUMNS
        ],
        experiments=load_experiment_rows(),
        figures=load_figures(),
        findings=load_findings(),
    )


@app.after_request
def add_cors_headers(response):
    if request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = os.environ.get(
            "RICEVISION_CORS_ORIGIN", "*"
        )
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        response.headers["Access-Control-Max-Age"] = "600"
        if os.environ.get("RICEVISION_CORS_ORIGIN"):
            response.headers.add("Vary", "Origin")
    return response


@app.route("/api/health")
def api_health():
    return jsonify(
        ok=True,
        models=registry.status(),
        loaded_models=registry.loaded_models,
        class_count=len(registry.class_names),
        metrics_ready=(REPORTS_DIR / "metrics.csv").exists(),
    )


@app.route("/samples/<path:filename>")
def sample_file(filename: str):
    return send_from_directory(SAMPLES_DIR, filename)


@app.route("/figures/<path:filename>")
def figure_file(filename: str):
    return send_from_directory(FIGURES_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    selected = (request.form.get("model") or "mobilenetv2").strip().lower()
    if selected not in SUPPORTED_SELECTIONS:
        return (
            jsonify(
                ok=False,
                error="Please choose MobileNetV2, ResNet50, or Ensemble.",
            ),
            400,
        )
    try:
        sample_id = (request.form.get("sample") or "").strip()
        if sample_id:
            image = load_sample_image(sample_id)
        else:
            file_storage = request.files.get("image")
            if file_storage is None:
                return (
                    jsonify(
                        ok=False,
                        error="No image selected. Choose a file or a sample image.",
                    ),
                    400,
                )
            image = load_uploaded_image(file_storage)
    except InvalidImageError as exc:
        return jsonify(ok=False, error=str(exc)), 422

    try:
        payload = registry.analyze(image, selected)
    except FileNotFoundError:
        label = MODEL_LABELS.get(selected, selected)
        return (
            jsonify(
                ok=False,
                error=f"The {label} model is not available yet. Train and export it first.",
            ),
            503,
        )
    except ValueError as exc:
        return jsonify(ok=False, error=str(exc)), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return (
            jsonify(
                ok=False,
                error="Something went wrong while analyzing that image. Please try again.",
            ),
            500,
        )
    return jsonify(payload)


@app.errorhandler(RequestEntityTooLarge)
def handle_too_large(_error):
    message = "That image is too large. Please upload an image under 8 MB."
    if request.path.startswith("/api/"):
        return jsonify(ok=False, error=message), 413
    return render_template("error.html", message=message, active_page=""), 413


@app.errorhandler(404)
def handle_not_found(_error):
    if request.path.startswith("/api/"):
        return jsonify(ok=False, error="Not found."), 404
    return (
        render_template(
            "error.html", message="We couldn't find that page.", active_page=""
        ),
        404,
    )


@app.errorhandler(500)
def handle_server_error(_error):
    if request.path.startswith("/api/"):
        return jsonify(ok=False, error="Something went wrong. Please try again."), 500
    return (
        render_template(
            "error.html", message="Something went wrong. Please try again.", active_page=""
        ),
        500,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
