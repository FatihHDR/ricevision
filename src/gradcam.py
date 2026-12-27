"""Grad-CAM explainability for MobileNetV2 and ResNet50 backbones."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .models import LAST_CONV_LAYER, get_base_model


class GradCAM:
    """Compute Grad-CAM heatmaps from the last convolutional layer."""

    def __init__(self, model: keras.Model, model_name: str):
        self.model = model
        self.model_name = model_name
        base = get_base_model(model)
        last_conv = base.get_layer(LAST_CONV_LAYER[model_name])
        self._conv_model = keras.Model(
            inputs=base.inputs, outputs=[last_conv.output, base.output]
        )
        self._gap = model.get_layer("global_avg_pool")
        self._dense = model.get_layer("predictions")

    def compute(
        self, preprocessed_batch: tf.Tensor, class_index: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (heatmap HxW in [0, 1], softmax probabilities)."""
        with tf.GradientTape() as tape:
            conv_outputs, base_outputs = self._conv_model(
                preprocessed_batch, training=False
            )
            pooled_outputs = self._gap(base_outputs)
            probabilities = self._dense(pooled_outputs)
            if class_index is None:
                class_index = int(tf.argmax(probabilities[0]))
            target_score = probabilities[:, class_index]

        gradients = tape.gradient(target_score, conv_outputs)
        if gradients is None:
            raise RuntimeError("Grad-CAM gradients are unavailable")

        pooled_gradients = tf.reduce_mean(gradients, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_outputs[0] * pooled_gradients, axis=-1)
        heatmap = tf.nn.relu(heatmap)
        heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap))
        return heatmap.numpy().astype(np.float32), probabilities.numpy()[0]


def colorize_heatmap(heatmap: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a heatmap to ``size`` (height, width) and colorize with jet."""
    import matplotlib

    resized = tf.image.resize(heatmap[..., None], size).numpy()[..., 0]
    resized = np.clip(resized, 0.0, 1.0)
    rgb = matplotlib.colormaps["jet"](resized)[..., :3]
    return (rgb * 255).astype(np.uint8)


def overlay_gradcam(image, heatmap: np.ndarray, alpha: float = 0.4):
    """Overlay a Grad-CAM heatmap on a PIL image and return a PIL RGB image."""
    from PIL import Image

    image = image.convert("RGB")
    width, height = image.size
    colored = colorize_heatmap(heatmap, (height, width)).astype(np.float32)
    base = np.asarray(image, dtype=np.float32)
    blended = (1.0 - alpha) * base + alpha * colored
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))
