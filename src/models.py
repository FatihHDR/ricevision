"""Model construction, fine-tuning helpers and loading utilities."""
from __future__ import annotations

from pathlib import Path

from tensorflow import keras

from .config import IMAGE_SIZE, MODELS_DIR, NUM_CLASSES

LAST_CONV_LAYER = {
    "mobilenetv2": "out_relu",
    "resnet50": "conv5_block3_out",
}


def build_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    image_size: int = IMAGE_SIZE,
    dropout: float = 0.3,
    weights: str | None = "imagenet",
) -> keras.Model:
    """Build a transfer-learning classifier with a frozen ImageNet backbone."""
    shape = (image_size, image_size, 3)
    if model_name == "mobilenetv2":
        base = keras.applications.MobileNetV2(
            input_shape=shape, include_top=False, weights=weights
        )
    elif model_name == "resnet50":
        base = keras.applications.ResNet50(
            input_shape=shape, include_top=False, weights=weights
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    base.trainable = False
    inputs = keras.Input(shape=shape, name="input_image")
    x = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(
        num_classes, activation="softmax", dtype="float32", name="predictions"
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=f"ricevision_{model_name}")


def get_base_model(model: keras.Model) -> keras.Model:
    """Return the nested pretrained backbone inside a RiceVision model."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("No nested backbone model found")


def unfreeze_last_layers(model: keras.Model, num_layers: int) -> None:
    """Unfreeze the last ``num_layers`` of the backbone for fine-tuning.

    BatchNormalization layers stay frozen to keep running statistics stable.
    """
    base = get_base_model(model)
    base.trainable = True
    cutoff = max(0, len(base.layers) - num_layers)
    for i, layer in enumerate(base.layers):
        if i < cutoff:
            layer.trainable = False
        else:
            layer.trainable = not isinstance(layer, keras.layers.BatchNormalization)


def model_path(model_name: str, models_dir: Path = MODELS_DIR) -> Path:
    return Path(models_dir) / f"{model_name}.keras"


def load_model(model_name: str, models_dir: Path = MODELS_DIR) -> keras.Model:
    path = model_path(model_name, models_dir)
    if not path.exists():
        raise FileNotFoundError(f"Trained model not found: {path}")
    return keras.models.load_model(path, compile=False)


def model_size_mb(path: Path) -> float:
    return Path(path).stat().st_size / (1024 * 1024)


def count_params(model: keras.Model) -> int:
    return int(model.count_params())
