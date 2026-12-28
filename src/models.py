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
    base_training: bool = False,
) -> keras.Model:
    """Build a transfer-learning classifier with a frozen ImageNet backbone.

    ``base_training=False`` (stage 1) keeps BatchNorm in inference mode with
    ImageNet statistics. ``base_training=True`` (stage 2) lets BatchNorm update
    its running statistics so the backbone can adapt to the microscopy domain.
    """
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
    x = base(inputs, training=base_training)
    x = keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(
        num_classes, activation="softmax", dtype="float32", name="predictions"
    )(x)
    return keras.Model(inputs=inputs, outputs=outputs, name=f"ricevision_{model_name}")


def model_image_size(model: keras.Model) -> int:
    """Read the expected square input size from a model's input shape."""
    shape = model.input_shape
    if isinstance(shape, list):
        shape = shape[0]
    if len(shape) >= 3 and shape[1]:
        return int(shape[1])
    return IMAGE_SIZE


def get_base_model(model: keras.Model) -> keras.Model:
    """Return the nested pretrained backbone inside a RiceVision model."""
    for layer in model.layers:
        if isinstance(layer, keras.Model):
            return layer
    raise ValueError("No nested backbone model found")


def unfreeze_last_layers(
    model: keras.Model, num_layers: int, train_bn: bool = False
) -> None:
    """Unfreeze the last ``num_layers`` of the backbone for fine-tuning.

    BatchNorm layers stay frozen by default to keep statistics stable; pass
    ``train_bn=True`` for a full fine-tune where BatchNorm may adapt.
    """
    base = get_base_model(model)
    base.trainable = True
    cutoff = max(0, len(base.layers) - num_layers)
    for i, layer in enumerate(base.layers):
        if i < cutoff:
            layer.trainable = False
        else:
            layer.trainable = train_bn or not isinstance(
                layer, keras.layers.BatchNormalization
            )


def unfreeze_all_layers(model: keras.Model, train_bn: bool = True) -> None:
    """Unfreeze the whole backbone (including BatchNorm) for full fine-tuning."""
    base = get_base_model(model)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = train_bn or not isinstance(
            layer, keras.layers.BatchNormalization
        )


def rebuild_for_finetune(
    model: keras.Model,
    model_name: str,
    *,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.3,
) -> keras.Model:
    """Clone a trained head-stage model with the backbone in training mode.

    The functional graph bakes ``training=True`` into the backbone call so
    BatchNorm running statistics can adapt to the rice-microscopy domain during
    fine-tuning. Weights (including head and optimizer-independent tensors) are
    copied exactly from the stage-1 model.
    """
    image_size = model_image_size(model)
    fine_model = build_model(
        model_name,
        num_classes=num_classes,
        image_size=image_size,
        dropout=dropout,
        weights=None,
        base_training=True,
    )
    fine_model.set_weights(model.get_weights())
    return fine_model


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
