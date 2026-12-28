"""Small hyperparameter tuning experiments for the training notebooks.

Runs short trials on a stratified fraction of the training split so Colab
free-tier time stays reasonable, then records every trial in
``reports/experiments.csv`` for the model comparison page.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .config import BATCH_SIZE, IMAGE_SIZE, SEED
from .data import make_dataset, stratified_subset
from .models import build_model, unfreeze_last_layers
from .training import compile_model

EXPERIMENT_COLUMNS = [
    "model",
    "experiment",
    "value",
    "val_accuracy",
    "train_fraction",
    "epochs",
    "notes",
]


def _fit_quick(model, train_ds, val_ds, epochs: int, learning_rate: float) -> float:
    compile_model(model, learning_rate)
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs, verbose=0
    )
    return float(max(history.history.get("val_accuracy", [0.0])))


def _trial(
    model_name: str,
    train_ds,
    val_ds,
    *,
    head_epochs: int,
    head_lr: float,
    dropout: float,
    unfreeze_layers: int | None = None,
    ft_epochs: int = 0,
    ft_lr: float = 1e-5,
    seed: int = SEED,
) -> tuple[float, float, int]:
    tf.keras.utils.set_random_seed(seed)
    model = build_model(model_name, dropout=dropout, image_size=IMAGE_SIZE)
    start = time.perf_counter()
    best_val = _fit_quick(model, train_ds, val_ds, head_epochs, head_lr)
    if unfreeze_layers is not None and ft_epochs > 0:
        unfreeze_last_layers(model, unfreeze_layers, train_bn=True)
        best_val = max(best_val, _fit_quick(model, train_ds, val_ds, ft_epochs, ft_lr))
    elapsed = time.perf_counter() - start
    trainable = int(sum(int(tf.size(w)) for w in model.trainable_weights))
    del model
    keras.backend.clear_session()
    gc.collect()
    return best_val, elapsed, trainable


def run_tuning(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    reports_dir: Path,
    *,
    fraction: float = 0.25,
    epochs: int = 2,
    ft_epochs: int = 2,
    seed: int = SEED,
    learning_rates: tuple[float, ...] = (1e-3, 3e-3, 1e-2),
    dropouts: tuple[float, ...] = (0.2, 0.3, 0.4),
    unfreeze_options: tuple[int, ...] = (30, 2000),
    base_lr: float = 3e-3,
    base_dropout: float = 0.3,
) -> pd.DataFrame:
    """Run learning-rate, dropout and unfrozen-layer trials and log them."""
    reports_dir = Path(reports_dir)
    subset = stratified_subset(train_df, fraction, seed=seed)
    train_ds = make_dataset(
        subset,
        model_name,
        split=f"tune_{model_name}_train",
        training=True,
        augment=True,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=seed,
    )
    val_ds = make_dataset(
        val_df,
        model_name,
        split="val",
        training=False,
        augment=False,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        seed=seed,
    )

    rows: list[dict] = []

    def record(experiment: str, value: str, best_val: float, used_epochs: int, notes: str):
        rows.append(
            {
                "model": model_name,
                "experiment": experiment,
                "value": value,
                "val_accuracy": round(best_val, 4),
                "train_fraction": fraction,
                "epochs": used_epochs,
                "notes": notes,
            }
        )
        print(
            f"[{model_name}] {experiment}={value} -> val_accuracy={best_val:.4f} "
            f"({notes})"
        )

    for lr in learning_rates:
        best_val, _, _ = _trial(
            model_name,
            train_ds,
            val_ds,
            head_epochs=epochs,
            head_lr=lr,
            dropout=base_dropout,
            seed=seed,
        )
        record("learning_rate", f"{lr:.0e}", best_val, epochs, "head training only")

    for dropout in dropouts:
        best_val, _, _ = _trial(
            model_name,
            train_ds,
            val_ds,
            head_epochs=epochs,
            head_lr=base_lr,
            dropout=dropout,
            seed=seed,
        )
        record("dropout", f"{dropout:.1f}", best_val, epochs, "head training only")

    for layers in unfreeze_options:
        best_val, _, _ = _trial(
            model_name,
            train_ds,
            val_ds,
            head_epochs=epochs,
            head_lr=base_lr,
            dropout=base_dropout,
            unfreeze_layers=layers,
            ft_epochs=ft_epochs,
            seed=seed,
        )
        record(
            "unfrozen_layers",
            str(layers),
            best_val,
            epochs + ft_epochs,
            f"head {epochs} epochs + fine-tune last {layers} layers {ft_epochs} epochs",
        )

    df = pd.DataFrame(rows, columns=EXPERIMENT_COLUMNS)
    path = reports_dir / "experiments.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = pd.read_csv(path)
        if "model" in existing.columns:
            existing = existing[existing["model"].astype(str) != model_name]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(path, index=False)
    return pd.DataFrame(rows, columns=EXPERIMENT_COLUMNS)
