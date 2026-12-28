"""Inference helpers and model registry for the RiceVision BD web app."""
from __future__ import annotations

import base64
import io
import json
import os
import sys
import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for _p in (str(ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import tensorflow as tf  # noqa: E402

from src.config import (  # noqa: E402
    IMAGE_SIZE,
    MODELS_DIR,
    MODEL_LABELS,
    MODEL_NAMES,
    SAMPLES_DIR,
    get_class_names,
)
from src.gradcam import GradCAM, overlay_gradcam  # noqa: E402
from src.models import (  # noqa: E402
    count_params,
    load_model,
    model_image_size,
    model_path,
)
from src.preprocess import (  # noqa: E402
    preprocess_pil_image as _src_preprocess_pil_image,
)

MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
LOW_CONFIDENCE_THRESHOLD = float(
    os.environ.get("RICEVISION_LOW_CONFIDENCE_THRESHOLD", "0.60")
)
SUPPORTED_SELECTIONS = ("mobilenetv2", "resnet50", "ensemble")
LOW_CONFIDENCE_WARNING = (
    "Low confidence — the model could not confidently match this photo to one of "
    "the 38 Bangladeshi rice varieties. The image may be unrelated (not a rice "
    "grain) or the photo is blurry/poorly lit. Try a sharp, well-lit close-up "
    "of a single rice grain."
)


class InvalidImageError(ValueError):
    """Raised when uploaded input is missing, unreadable or unsupported."""


def load_image_bytes(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImageError("The image file is empty. Please choose another image.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise InvalidImageError("That image is too large. Please upload an image under 8 MB.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        if image.width < 16 or image.height < 16:
            raise InvalidImageError("That image is too small to analyze. Please use a larger photo.")
        return image
    except InvalidImageError:
        raise
    except Exception as exc:  # corrupt, truncated, decompression bomb, etc.
        raise InvalidImageError(
            "We couldn't read that image. Please try another JPG or PNG file."
        ) from exc


def load_uploaded_image(file_storage) -> Image.Image:
    filename = (file_storage.filename or "").strip()
    if not filename:
        raise InvalidImageError("No image selected. Choose a file or a sample image.")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidImageError("Unsupported file type. Please upload a JPG or PNG image.")
    return load_image_bytes(file_storage.read())


def preprocess_pil_image(
    image: Image.Image, model_name: str, image_size: int = IMAGE_SIZE
) -> tf.Tensor:
    """Match the training pipeline exactly: RGB uint8 -> bilinear resize -> preprocess."""
    return _src_preprocess_pil_image(image, model_name, image_size)


def build_prediction_payload(probabilities: np.ndarray, class_names: list[str]) -> dict:
    order = np.argsort(probabilities)[::-1]
    top5 = [
        {
            "label": class_names[int(i)],
            "probability": float(probabilities[int(i)]),
            "class_index": int(i),
        }
        for i in order[:5]
    ]
    top1 = top5[0]
    low_confidence = bool(top1["probability"] < LOW_CONFIDENCE_THRESHOLD)
    return {
        "top1": top1,
        "top5": top5,
        "low_confidence": low_confidence,
        "warning": LOW_CONFIDENCE_WARNING if low_confidence else None,
    }


def resize_for_web(image: Image.Image, max_size: int = 1024) -> Image.Image:
    if max(image.size) <= max_size:
        return image
    image = image.copy()
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    return image


def pil_to_data_url(image: Image.Image, quality: int = 86) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class ModelRegistry:
    """Loads each trained model once and keeps Grad-CAM explainers alongside."""

    def __init__(self, models_dir: Path = MODELS_DIR, class_names: list[str] | None = None):
        self.models_dir = Path(models_dir)
        self.class_names = class_names or get_class_names()
        self._models: dict[str, tf.keras.Model] = {}
        self._gradcams: dict[str, GradCAM] = {}
        self.load_errors: dict[str, str] = {}
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()

    def get_model(self, model_name: str):
        if model_name not in self._models:
            with self._lock:
                if model_name not in self._models:
                    if model_name not in MODEL_NAMES:
                        raise ValueError(f"Unknown model: {model_name}")
                    try:
                        model = load_model(model_name, self.models_dir)
                        self._gradcams[model_name] = GradCAM(model, model_name)
                        self._models[model_name] = model
                        self.load_errors.pop(model_name, None)
                    except Exception as exc:
                        self.load_errors[model_name] = str(exc)
                        raise
        return self._models[model_name]

    def get_gradcam(self, model_name: str) -> GradCAM:
        self.get_model(model_name)
        return self._gradcams[model_name]

    def preload(self, names: tuple[str, ...] = MODEL_NAMES) -> None:
        for name in names:
            try:
                self.get_model(name)
            except Exception:
                pass

    @property
    def loaded_models(self) -> list[str]:
        return sorted(self._models.keys())

    def status(self) -> dict:
        return {
            name: {
                "loaded": name in self._models,
                "available": model_path(name, self.models_dir).exists(),
                "error": self.load_errors.get(name),
            }
            for name in MODEL_NAMES
        }

    def analyze(self, image: Image.Image, selected_model: str) -> dict:
        selected_model = (selected_model or "mobilenetv2").lower()
        if selected_model not in SUPPORTED_SELECTIONS:
            raise ValueError(
                "Please choose MobileNetV2, ResNet50, or Ensemble."
            )
        if not self.class_names:
            raise ValueError("Class names are missing. Run the training notebooks first.")

        with self._inference_lock:
            probabilities: dict[str, np.ndarray] = {}
            preprocessed: dict[str, tf.Tensor] = {}
            for model_name in MODEL_NAMES:
                try:
                    model = self.get_model(model_name)
                except Exception:
                    if model_name == selected_model:
                        raise
                    continue
                batch = preprocess_pil_image(
                    image, model_name, image_size=model_image_size(model)
                )
                preprocessed[model_name] = batch
                probabilities[model_name] = model(batch, training=False).numpy()[0]

            if selected_model in MODEL_NAMES and selected_model not in probabilities:
                raise FileNotFoundError(f"Model {selected_model} is unavailable")
            if selected_model == "ensemble" and len(probabilities) < len(MODEL_NAMES):
                raise FileNotFoundError(
                    "Ensemble needs both MobileNetV2 and ResNet50 models"
                )
            if len(probabilities) == len(MODEL_NAMES):
                probabilities["ensemble"] = (
                    probabilities["mobilenetv2"] + probabilities["resnet50"]
                ) / 2.0

            results = {}
            for key in (*MODEL_NAMES, "ensemble"):
                if key not in probabilities:
                    continue
                payload = build_prediction_payload(probabilities[key], self.class_names)
                payload["model"] = key
                payload["label"] = MODEL_LABELS[key]
                results[key] = payload

            gradcams: dict[str, str] = {}
            for model_name in probabilities:
                if model_name == "ensemble":
                    continue
                explainer = self.get_gradcam(model_name)
                target_index = results[model_name]["top1"]["class_index"]
                heatmap, _ = explainer.compute(
                    preprocessed[model_name], class_index=target_index
                )
                overlay = overlay_gradcam(image, heatmap, alpha=0.42)
                gradcams[model_name] = pil_to_data_url(resize_for_web(overlay))

        return {
            "ok": True,
            "selected_model": selected_model,
            "selected_label": MODEL_LABELS[selected_model],
            "low_confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
            "results": results,
            "gradcam": gradcams,
            "image": {"width": image.width, "height": image.height},
        }


def get_sample_files() -> list[dict]:
    """List built-in sample images and their known class labels."""
    samples_json = SAMPLES_DIR / "samples.json"
    if samples_json.exists():
        try:
            entries = json.loads(samples_json.read_text())
        except json.JSONDecodeError:
            entries = []
        out = []
        for entry in entries:
            name = str(entry.get("file", ""))
            if (SAMPLES_DIR / name).is_file():
                out.append(
                    {
                        "id": name,
                        "url": f"/samples/{name}",
                        "class_name": entry.get("class_name", ""),
                    }
                )
        return out
    images = sorted(
        p.name
        for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if SAMPLES_DIR.exists() else []
    return [
        {"id": name, "url": f"/samples/{name}", "class_name": ""} for name in images
    ]


def load_sample_image(sample_id: str) -> Image.Image:
    allowed = {item["id"] for item in get_sample_files()}
    if sample_id not in allowed:
        raise InvalidImageError("That sample image was not found. Please pick another sample.")
    path = SAMPLES_DIR / sample_id
    return load_image_bytes(path.read_bytes())


def load_helper_module_name() -> str:
    return "ricevision"


_ = count_params  # re-exported helper kept for metrics scripts
