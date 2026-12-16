"""Model-specific preprocessing and training augmentation.

Both the notebooks/training pipeline and the Flask app call these helpers so
training and inference see exactly the same input pipeline.
"""
from __future__ import annotations

import tensorflow as tf
from tensorflow import keras

from .config import SEED


def preprocess_tensor(model_name: str, images: tf.Tensor) -> tf.Tensor:
    """Apply the ImageNet preprocessing expected by the given backbone.

    ``images`` is a float32 tensor in RGB order with values in [0, 255].
    """
    if model_name == "mobilenetv2":
        return keras.applications.mobilenet_v2.preprocess_input(images)
    if model_name == "resnet50":
        return keras.applications.resnet50.preprocess_input(images)
    raise ValueError(f"Unknown model: {model_name}")


def build_augmentation(seed: int = SEED) -> keras.Sequential:
    """Light on-the-fly augmentation (training only).

    Applied on the raw [0, 255] RGB image before model preprocessing.
    Horizontal flip, small rotation, zoom and brightness jitter only; no
    vertical flip or shear so grain orientation is largely preserved.
    """
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal", seed=seed),
            keras.layers.RandomRotation(0.05, fill_mode="reflect", seed=seed),
            keras.layers.RandomZoom(0.1, fill_mode="reflect", seed=seed),
            keras.layers.RandomBrightness(0.1, value_range=(0, 255), seed=seed),
        ],
        name="augmentation",
    )
