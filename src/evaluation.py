"""Evaluation metrics, confusion analysis and report figures."""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def predict_probabilities(model, dataset) -> np.ndarray:
    return np.asarray(model.predict(dataset, verbose=0))


def label_probabilities(probabilities: np.ndarray, class_names: list[str], top_k: int = 5):
    """Turn probability rows into top-k prediction dicts."""
    results = []
    for row in probabilities:
        order = np.argsort(row)[::-1][:top_k]
        results.append(
            [
                {"label": class_names[i], "probability": float(row[i]), "class_index": int(i)}
                for i in order
            ]
        )
    return results


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> tuple[dict, list[dict]]:
    n_classes = len(class_names)
    labels = list(range(n_classes))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    metrics = {
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
    }
    per_class = [
        {
            "class": class_names[i],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(n_classes)
    ]
    return metrics, per_class


def top_confused_pairs(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], n: int = 10
) -> list[dict]:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    np.fill_diagonal(cm, 0)
    flat = np.dstack(np.unravel_index(np.argsort(cm.ravel())[::-1], cm.shape))[0]
    pairs = []
    for true_idx, pred_idx in flat:
        count = int(cm[true_idx, pred_idx])
        if count == 0:
            break
        pairs.append(
            {
                "true_class": class_names[true_idx],
                "predicted_class": class_names[pred_idx],
                "count": count,
            }
        )
        if len(pairs) >= n:
            break
    return pairs


def latency_ms(model, model_name: str, image_size: int, runs: int = 30) -> float:
    """Median single-image forward latency in milliseconds."""
    import tensorflow as tf
    from .preprocess import preprocess_tensor

    x = tf.random.uniform((1, image_size, image_size, 3), seed=0)
    x = preprocess_tensor(model_name, x)
    for _ in range(5):
        model(x, training=False)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x, training=False).numpy()
        timings.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(timings))


def plot_training_curves(
    head_history: dict,
    ft_history: dict | None,
    model_label: str,
    save_path: Path,
    fine_tune_start: int | None = None,
) -> None:
    def combine(key: str):
        values = list(head_history.get(key, []))
        if ft_history:
            values += list(ft_history.get(key, []))
        return values

    train_acc = combine("accuracy")
    val_acc = combine("val_accuracy")
    train_loss = combine("loss")
    val_loss = combine("val_loss")
    epochs = np.arange(1, len(train_acc) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_acc, "o-", label="Train accuracy")
    axes[0].plot(epochs, val_acc, "s-", label="Validation accuracy")
    axes[0].set_title(f"{model_label}: accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_loss, "o-", label="Train loss")
    axes[1].plot(epochs, val_loss, "s-", label="Validation loss")
    axes[1].set_title(f"{model_label}: loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    if fine_tune_start is not None and ft_history:
        for ax in axes:
            ax.axvline(
                fine_tune_start + 0.5, color="gray", linestyle="--", label="Fine-tuning starts"
            )
        axes[0].legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    save_path: Path,
    model_label: str,
) -> np.ndarray:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_normalized = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(
        cm_normalized,
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=class_names,
        yticklabels=class_names,
        square=True,
        cbar_kws={"label": "Row-normalized rate"},
        ax=ax,
    )
    ax.set_title(f"{model_label}: normalized confusion matrix (test set)")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return cm


def plot_per_class_f1(per_class: list[dict], model_label: str, save_path: Path) -> None:
    df = pd.DataFrame(per_class).sort_values("f1")
    fig, ax = plt.subplots(figsize=(9, 11))
    colors = sns.color_palette("YlGn", len(df))
    ax.barh(df["class"], df["f1"], color=colors)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 score")
    ax.set_title(f"{model_label}: per-class F1 on test set (lowest to highest)")
    for i, v in enumerate(df["f1"]):
        ax.text(min(v + 0.01, 1.01), i, f"{v:.2f}", va="center", fontsize=7)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(metrics_df: pd.DataFrame, save_path: Path) -> None:
    models = metrics_df["model"].tolist()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(len(models))
    width = 0.36

    axes[0].bar(x - width / 2, metrics_df["test_accuracy"], width, label="Accuracy")
    axes[0].bar(x + width / 2, metrics_df["macro_f1"], width, label="Macro F1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Test accuracy and macro F1")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x, metrics_df["model_size_mb"], color="#3b7a57")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models)
    axes[1].set_title("Model size (MB, .keras)")
    axes[1].set_ylabel("MB")
    axes[1].grid(axis="y", alpha=0.3)

    axes[2].bar(x, metrics_df["inference_ms"], color="#c9973a")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(models)
    axes[2].set_title("CPU inference latency (ms/image)")
    axes[2].set_ylabel("ms")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_gradcam_examples(
    examples: list[dict],
    model_label: str,
    save_path: Path,
    columns: int = 2,
) -> None:
    """Plot a grid of examples: original vs Grad-CAM overlay.

    Each example dict: image (PIL), overlay (PIL), title (str), correct (bool).
    """
    if not examples:
        return
    rows = int(np.ceil(len(examples) / columns))
    fig, axes = plt.subplots(rows, columns * 2, figsize=(columns * 7, rows * 3.4))
    axes = np.atleast_2d(axes)
    for idx, example in enumerate(examples):
        r = idx // columns
        c = (idx % columns) * 2
        axes[r, c].imshow(example["image"])
        axes[r, c].set_title(f"{example['title']}\nOriginal", fontsize=9)
        axes[r, c].axis("off")
        axes[r, c + 1].imshow(example["overlay"])
        axes[r, c + 1].set_title(
            "Correct prediction" if example["correct"] else "Incorrect prediction",
            fontsize=9,
            color="#1b6b3a" if example["correct"] else "#b3261e",
        )
        axes[r, c + 1].axis("off")
    for idx in range(len(examples), rows * columns):
        r = idx // columns
        c = (idx % columns) * 2
        axes[r, c].axis("off")
        axes[r, c + 1].axis("off")
    fig.suptitle(f"{model_label}: Grad-CAM examples (test set)", fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
