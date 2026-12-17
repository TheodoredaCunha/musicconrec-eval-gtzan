"""Standalone reporting helpers: plots, history, metrics and confusion matrix."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def save_results(output_dir, history, test, metadata, offset, num_classes):
    task_name = "Genre"
    class_ids = np.arange(offset, offset + num_classes)
    names = metadata.get("class_names", [str(i) for i in class_ids])
    if len(names) != num_classes:
        raise ValueError("class_names must match num_classes")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, metric, title, ylabel in (
        (axes[0], "loss", "Cross-entropy loss", "Loss"),
        (axes[1], "accuracy", f"{task_name} classification accuracy", "Accuracy (%)"),
    ):
        scale = 100 if metric == "accuracy" else 1
        ax.plot(epochs, [row[f"train_{metric}"] * scale for row in history], label="Train")
        ax.plot(epochs, [row[f"valid_{metric}"] * scale for row in history], label="Validation")
        ax.axvline(metadata["best_epoch"], color="gray", linestyle="--", alpha=0.7,
                   label="Best checkpoint")
        ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
        if metric == "accuracy":
            ax.set_ylim(0, 100)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(fig)

    y_true = np.asarray(test["labels"]) + offset
    y_pred = np.asarray(test["predictions"]) + offset
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)
    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/predicted", *names])
        writer.writerows([[name, *row] for name, row in zip(names, matrix)])

    fig, ax = plt.subplots(figsize=(10, 9), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", interpolation="nearest")
    ticks = np.unique(np.r_[np.arange(0, num_classes, max(1, num_classes // 12)), num_classes - 1])
    ax.set_xticks(ticks, [names[i] for i in ticks], rotation=45, ha="right")
    ax.set_yticks(ticks, [names[i] for i in ticks])
    ax.set(title="Test confusion matrix (sample counts)",
           xlabel=f"Predicted {task_name.lower()}", ylabel=f"True {task_name.lower()}")
    cutoff = matrix.max() / 2
    for row in range(num_classes):
        for col in range(num_classes):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center",
                    color="white" if matrix[row, col] > cutoff else "black", fontsize=9)
    fig.colorbar(image, ax=ax, label="Number of tracks")
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    # Fixed ten-genre macro average across every experiment.
    report_ids = class_ids
    report_names = [names[int(i) - offset] for i in report_ids]
    macro_scope = "all configured genres"
    report = classification_report(y_true, y_pred, labels=report_ids,
                                   target_names=report_names, zero_division=0)
    stats = classification_report(y_true, y_pred, labels=report_ids,
                                  target_names=report_names, zero_division=0, output_dict=True)
    metrics = {
        **metadata,
        "macro_average_scope": macro_scope,
        "test_loss": float(test["loss"]),
        "test_accuracy": float(test["accuracy"]),
        "test_macro_precision": float(stats["macro avg"]["precision"]),
        "test_macro_recall": float(stats["macro avg"]["recall"]),
        "test_macro_f1": float(stats["macro avg"]["f1-score"]),
        "test_weighted_f1": float(stats["weighted avg"]["f1-score"]),
        "test_samples": len(y_true),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    text = (
        f"Task: {task_name}\n"
        f"Probe mode: {metadata['feature_mode']}\n"
        f"Input dimension: {metadata['input_dim']}\n"
        f"Best epoch: {metadata['best_epoch']}\n"
        f"Best validation accuracy: {metadata['best_valid_accuracy']:.2%}\n"
        f"Test accuracy: {test['accuracy']:.2%}\n"
        f"Test loss: {test['loss']:.6f}\n"
        f"Test macro F1: {metrics['test_macro_f1']:.6f}\n"
        f"Test weighted F1: {metrics['test_weighted_f1']:.6f}\n"
        f"Test samples: {len(y_true)}\n\n"
        f"Classification report ({task_name}; macro average over {macro_scope}):\n"
        f"{report}\n\nRun details:\n{json.dumps(metadata, indent=2)}\n"
    )
    (output_dir / "metrics.txt").write_text(text, encoding="utf-8")
    return metrics
