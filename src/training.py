"""Training loop helpers with callbacks and experiment summaries."""
from __future__ import annotations

import json
import time
from pathlib import Path

import tensorflow as tf
from tensorflow import keras


class SmoothedSparseCategoricalCrossentropy(keras.losses.Loss):
    """Sparse categorical cross-entropy with Keras-3 compatible label smoothing.

    ``keras.losses.SparseCategoricalCrossentropy`` does not expose a
    ``label_smoothing`` argument in Keras 3, so smoothing is applied to the
    one-hot target inside the loss. Accepts integer labels with shape
    ``(batch,)`` or ``(batch, 1)``.
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        name: str = "smoothed_sparse_categorical_crossentropy",
    ):
        super().__init__(name=name)
        self.label_smoothing = float(label_smoothing)

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, (-1,)), tf.int32)
        y_pred = tf.cast(y_pred, tf.float32)
        num_classes = tf.shape(y_pred)[-1]
        target = tf.one_hot(y_true, depth=num_classes)
        if self.label_smoothing > 0.0:
            target = target * (1.0 - self.label_smoothing) + self.label_smoothing / tf.cast(
                num_classes, tf.float32
            )
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0)
        return -tf.reduce_sum(target * tf.math.log(y_pred), axis=-1)

    def get_config(self):
        config = super().get_config()
        config["label_smoothing"] = self.label_smoothing
        return config


def compile_model(
    model: keras.Model, learning_rate: float, label_smoothing: float = 0.05
) -> None:
    loss = (
        SmoothedSparseCategoricalCrossentropy(label_smoothing=label_smoothing)
        if label_smoothing > 0.0
        else keras.losses.SparseCategoricalCrossentropy()
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


def make_callbacks(
    checkpoint_dir: Path,
    run_name: str,
    *,
    patience: int = 3,
    reduce_patience: int = 2,
    min_lr: float = 1e-6,
    save_latest: bool = True,
    csv_log_path: Path | None = None,
):
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"{run_name}_best.keras"
    latest_path = checkpoint_dir / f"{run_name}_latest.keras"

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            str(best_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=0,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.3,
            patience=reduce_patience,
            min_lr=min_lr,
            verbose=1,
        ),
    ]
    if save_latest:
        callbacks.insert(
            1,
            keras.callbacks.ModelCheckpoint(
                str(latest_path), save_best_only=False, verbose=0
            ),
        )
    if csv_log_path is not None:
        csv_log_path = Path(csv_log_path)
        csv_log_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.insert(0, keras.callbacks.CSVLogger(str(csv_log_path), append=False))
    return callbacks, best_path


def fit_stage(
    model: keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    *,
    epochs: int,
    learning_rate: float,
    checkpoint_dir: Path,
    run_name: str,
    patience: int = 3,
    reduce_patience: int = 2,
    min_lr: float = 1e-6,
    save_latest: bool = True,
    csv_log_path: Path | None = None,
    label_smoothing: float = 0.05,
    verbose: int = 2,
) -> tuple[dict[str, list[float]], float]:
    """Compile, fit with callbacks and restore the best validation weights."""
    compile_model(model, learning_rate, label_smoothing=label_smoothing)
    callbacks, best_path = make_callbacks(
        checkpoint_dir,
        run_name,
        patience=patience,
        reduce_patience=reduce_patience,
        min_lr=min_lr,
        save_latest=save_latest,
        csv_log_path=csv_log_path,
    )
    start = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
    )
    elapsed = time.perf_counter() - start
    if best_path.exists():
        model.load_weights(str(best_path))
    return history.history, elapsed


def evaluate_accuracy(model: keras.Model, val_ds: tf.data.Dataset) -> tuple[float, float]:
    loss, accuracy = model.evaluate(val_ds, verbose=0)
    return float(loss), float(accuracy)


def save_json(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=float))


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())
