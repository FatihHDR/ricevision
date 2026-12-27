#!/usr/bin/env python3
"""Rebuild the README results block from synced reports (metrics/findings/figures).

Useful after training on a remote Colab runtime when reports were synced to
Hugging Face Hub: pull them first with ``scripts/pull_hf_artifacts.py`` and then
run this script to refresh the README without re-running the notebooks.

    python scripts/update_readme_results.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_LABELS = {"mobilenetv2": "MobileNetV2", "resnet50": "ResNet50", "ensemble": "Ensemble"}
START_MARKER = "<!-- RESULTS:START -->"
END_MARKER = "<!-- RESULTS:END -->"


def pct(value) -> str:
    return f"{float(value) * 100:.2f}%"


def seconds(value) -> str:
    total = int(round(float(value)))
    minutes, secs = divmod(total, 60)
    return f"{minutes}m {secs:02d}s" if minutes else f"{secs}s"


def load_reports(reports_dir: Path) -> tuple[list[dict], dict, dict]:
    metrics_path = reports_dir / "metrics.csv"
    findings_path = reports_dir / "findings.json"
    ensemble_path = reports_dir / "ensemble_metrics.json"
    for path in (metrics_path, findings_path, ensemble_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run notebook 04 or pull reports from HF Hub first."
            )

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    rows = []
    for raw in raw_rows:
        rows.append(
            {
                "model": raw["model"],
                "test_accuracy": float(raw["test_accuracy"]),
                "macro_precision": float(raw["macro_precision"]),
                "macro_recall": float(raw["macro_recall"]),
                "macro_f1": float(raw["macro_f1"]),
                "weighted_f1": float(raw["weighted_f1"]),
                "params": int(float(raw["params"])),
                "model_size_mb": float(raw["model_size_mb"]),
                "training_time_sec": float(raw["training_time_sec"]),
                "inference_ms": float(raw["inference_ms"]),
            }
        )
    ensemble_metrics = json.loads(ensemble_path.read_text(encoding="utf-8"))
    findings = json.loads(findings_path.read_text(encoding="utf-8"))
    return rows, ensemble_metrics, findings


def results_markdown(rows: list[dict], ensemble_metrics: dict, findings: dict) -> str:
    by_model = {row["model"]: row for row in rows}
    row_m = by_model["mobilenetv2"]
    row_r = by_model["resnet50"]
    best_key = "mobilenetv2" if row_m["test_accuracy"] >= row_r["test_accuracy"] else "resnet50"
    best_label = MODEL_LABELS[best_key]

    lines = [
        "| Model | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Parameters | Size | Training time | CPU latency / image |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {MODEL_LABELS.get(row['model'], row['model'])} | {pct(row['test_accuracy'])} | "
            f"{pct(row['macro_precision'])} | {pct(row['macro_recall'])} | {pct(row['macro_f1'])} | "
            f"{pct(row['weighted_f1'])} | {row['params']:,} | {row['model_size_mb']:.1f} MB | "
            f"{seconds(row['training_time_sec'])} | {row['inference_ms']:.0f} ms |"
        )
    lines.append(
        f"| Ensemble (softmax average) | {pct(ensemble_metrics['test_accuracy'])} | "
        f"{pct(ensemble_metrics['macro_precision'])} | {pct(ensemble_metrics['macro_recall'])} | "
        f"{pct(ensemble_metrics['macro_f1'])} | {pct(ensemble_metrics['weighted_f1'])} | — | — | — | — |"
    )
    lines += ["", f"**Key findings:** {findings['headline']}", ""]
    lines += [f"- {bullet}" for bullet in findings["bullets"]]

    acc_gap = abs(row_m["test_accuracy"] - row_r["test_accuracy"])
    ens_gain = ensemble_metrics["test_accuracy"] - max(
        row_m["test_accuracy"], row_r["test_accuracy"]
    )
    faster_model = (
        "MobileNetV2"
        if row_m["inference_ms"] <= row_r["inference_ms"]
        else "ResNet50"
    )
    speed_ratio = max(row_m["inference_ms"], row_r["inference_ms"]) / max(
        min(row_m["inference_ms"], row_r["inference_ms"]), 0.01
    )
    lines += [
        "",
        "**Hardest varieties (lowest mean F1 across both models):** "
        + ", ".join(
            f"{item['class']} (MobileNetV2 {item['mobilenetv2_f1']}, ResNet50 {item['resnet50_f1']})"
            for item in findings["hardest_classes"]
        )
        + ".",
        "",
        "### Written analysis",
        "",
        (
            f"{best_label} achieved the higher test accuracy of the two single models by "
            f"{acc_gap * 100:.2f} percentage points "
            f"({pct(max(row_m['test_accuracy'], row_r['test_accuracy']))} vs "
            f"{pct(min(row_m['test_accuracy'], row_r['test_accuracy']))}). The softmax-averaged "
            f"ensemble {'improved' if ens_gain > 0 else 'did not improve'} on the best single model by "
            f"{abs(ens_gain) * 100:.2f} percentage points ({pct(ensemble_metrics['test_accuracy'])})."
        ),
        "",
        (
            f"{faster_model} was faster on CPU ({speed_ratio:.1f}x difference in median latency), and "
            f"the two models differ substantially in size ({row_m['model_size_mb']:.1f} MB vs "
            f"{row_r['model_size_mb']:.1f} MB), which matters for free CPU hosting. A heavier backbone "
            "can fit finer grain-texture cues, but it also overfits more easily on 350 training images "
            "per class and costs more memory and latency."
        ),
        "",
        (
            "The hardest varieties were "
            + ", ".join(item["class"] for item in findings["hardest_classes"])
            + " (lowest mean F1). These classes likely share similar grain colour, shape or texture; "
            "per-class recall and Grad-CAM examples below show where the models look and what could "
            "improve next (more consistent backgrounds, stronger fine-tuning or higher input resolution)."
        ),
        "",
        "**Most confused variety pairs (test set, top 5 per model):**",
        "",
    ]
    for model_label in ("MobileNetV2", "ResNet50"):
        pairs = findings.get("top_confused", {}).get(model_label, [])[:5]
        if pairs:
            lines.append(
                f"- **{model_label}:** "
                + "; ".join(
                    f"{pair['true_class']} → {pair['predicted_class']} ({pair['count']})"
                    for pair in pairs
                )
            )
    lines += [
        "",
        "### Training curves",
        "",
        "![MobileNetV2 training curves](reports/figures/training_curves_mobilenetv2.png)",
        "",
        "![ResNet50 training curves](reports/figures/training_curves_resnet50.png)",
        "",
        "### Confusion matrices (row-normalized, 38 classes)",
        "",
        "![MobileNetV2 confusion matrix](reports/figures/confusion_matrix_mobilenetv2.png)",
        "",
        "![ResNet50 confusion matrix](reports/figures/confusion_matrix_resnet50.png)",
        "",
        "![Ensemble confusion matrix](reports/figures/confusion_matrix_ensemble.png)",
        "",
        "### Per-class F1 and model comparison",
        "",
        "![MobileNetV2 per-class F1](reports/figures/per_class_f1_mobilenetv2.png)",
        "",
        "![ResNet50 per-class F1](reports/figures/per_class_f1_resnet50.png)",
        "",
        "![Model comparison](reports/figures/model_comparison.png)",
        "",
        "### Grad-CAM examples (correct and incorrect test predictions)",
        "",
        "![MobileNetV2 Grad-CAM examples](reports/figures/gradcam_examples_mobilenetv2.png)",
        "",
        "![ResNet50 Grad-CAM examples](reports/figures/gradcam_examples_resnet50.png)",
    ]
    return "\n".join(lines)


def main() -> int:
    readme_path = ROOT / "README.md"
    if not readme_path.exists():
        print("README.md not found", file=sys.stderr)
        return 1
    try:
        rows, ensemble_metrics, findings = load_reports(ROOT / "reports")
    except Exception as exc:
        print(f"Could not build results block: {exc}", file=sys.stderr)
        return 1

    text = readme_path.read_text(encoding="utf-8")
    if START_MARKER not in text or END_MARKER not in text:
        print("README result markers not found", file=sys.stderr)
        return 1
    before = text[: text.index(START_MARKER)]
    after = text[text.index(END_MARKER) + len(END_MARKER):]
    block = (
        START_MARKER
        + "\n"
        + results_markdown(rows, ensemble_metrics, findings)
        + "\n"
        + END_MARKER
    )
    readme_path.write_text(before + block + after, encoding="utf-8")
    print("Updated README results block from reports/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
