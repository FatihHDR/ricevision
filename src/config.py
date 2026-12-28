"""RiceVision BD shared configuration.

Central paths and constants used by notebooks, training modules and the app.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("RICEVISION_DATA_DIR", str(ROOT / "data")))
ORIGINAL_DIR = DATA_DIR / "Original"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = Path(os.environ.get("RICEVISION_MODELS_DIR", str(ROOT / "models")))
REPORTS_DIR = Path(os.environ.get("RICEVISION_REPORTS_DIR", str(ROOT / "reports")))
FIGURES_DIR = REPORTS_DIR / "figures"
SAMPLES_DIR = ROOT / "app" / "samples"

SEED = 42
NUM_CLASSES = 38
IMAGE_SIZE = 224
BATCH_SIZE = 32
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

MODEL_NAMES = ("mobilenetv2", "resnet50")
MODEL_LABELS = {"mobilenetv2": "MobileNetV2", "resnet50": "ResNet50", "ensemble": "Ensemble"}

CLASS_NAMES_FILE = MODELS_DIR / "class_names.json"


def get_class_names() -> list[str]:
    """Return the 38 class names in label-index order."""
    if CLASS_NAMES_FILE.exists():
        return json.loads(CLASS_NAMES_FILE.read_text())
    if not ORIGINAL_DIR.exists():
        return []
    return sorted(p.name for p in ORIGINAL_DIR.iterdir() if p.is_dir())


def save_class_names(class_names: list[str]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CLASS_NAMES_FILE.write_text(json.dumps(list(class_names), indent=2))


def ensure_dirs() -> None:
    for d in (DATA_DIR, CACHE_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR, SAMPLES_DIR):
        d.mkdir(parents=True, exist_ok=True)
