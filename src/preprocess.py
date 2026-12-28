"""Model-specific preprocessing and training augmentation.

Both the notebooks/training pipeline and the Flask app call these helpers so
training and inference see exactly the same input pipeline.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .config import IMAGE_SIZE, SEED


def preprocess_pil_image(
    image, model_name: str, image_size: int = IMAGE_SIZE
) -> tf.Tensor:
    """Match the training pipeline exactly: RGB uint8 -> bilinear resize -> preprocess."""
    array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    tensor = tf.convert_to_tensor(array)
    resized = tf.image.resize(
        tensor, [image_size, image_size], method=tf.image.ResizeMethod.BILINEAR
    )
    resized = tf.cast(tf.cast(resized, tf.uint8), tf.float32)
    preprocessed = preprocess_tensor(model_name, resized)
    return tf.expand_dims(preprocessed, axis=0)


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
    """Light-to-moderate on-the-fly augmentation (training only).

    Applied on the raw [0, 255] RGB image before model preprocessing.
    Horizontal flip, small rotation/zoom/translation and mild brightness and
    contrast jitter; no vertical flip or shear so grain orientation is largely
    preserved. Keeping the jitter moderate protects fine-grained colour/texture
    cues while still reducing overfitting on 350 training images per class.
    """
    return keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal", seed=seed),
            keras.layers.RandomRotation(0.08, fill_mode="reflect", seed=seed),
            keras.layers.RandomZoom(0.1, fill_mode="reflect", seed=seed),
            keras.layers.RandomTranslation(
                0.08, 0.08, fill_mode="reflect", seed=seed
            ),
            keras.layers.RandomBrightness(0.08, value_range=(0, 255), seed=seed),
            keras.layers.RandomContrast(0.1, seed=seed),
        ],
        name="augmentation",
    )
