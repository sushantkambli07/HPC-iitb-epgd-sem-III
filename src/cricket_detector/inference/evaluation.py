"""Metrics and diagnostic plots (Sem-1 notebook 06 ``CricketModelTester``).

All plots are written to files with the non-interactive Agg backend, so the
pipeline runs headless (servers, CI, cluster nodes).
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize  # noqa: E402

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: dict[int, str],
    y_proba: np.ndarray | None = None,
    proba_classes: np.ndarray | None = None,
) -> dict[str, Any]:
    """Accuracy, weighted/macro F1, per-class P/R/F1, confusion matrix, ROC-AUC."""
    labels = sorted(class_names)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    metrics: dict[str, Any] = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": {
            class_names[label]: {
                "precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)
            }
            for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
        "classification_report": classification_report(
            y_true, y_pred, labels=labels,
            target_names=[class_names[k] for k in labels], zero_division=0,
        ),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            classes = proba_classes if proba_classes is not None else np.arange(y_proba.shape[1])
            metrics["roc_auc_weighted_ovr"] = float(
                roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted",
                              labels=list(classes))
            )
        except ValueError as exc:
            logger.warning("ROC-AUC not computed: %s", exc)
    return metrics


def misclassification_pairs(y_true: np.ndarray, y_pred: np.ndarray, top_n: int = 10) -> list[dict]:
    """Most frequent (true, predicted) confusion pairs."""
    mask = y_true != y_pred
    total = int(mask.sum())
    pairs = Counter(zip(y_true[mask].tolist(), y_pred[mask].tolist(), strict=True))
    return [
        {"true": int(t), "pred": int(p), "count": c, "share_of_errors": c / total if total else 0.0}
        for (t, p), c in pairs.most_common(top_n)
    ]


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrices(cm: np.ndarray, names: list[str], out_dir: Path) -> list[Path]:
    cm = np.asarray(cm)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
    paths = []
    for data, fmt, cmap, title, file in (
        (cm_norm, ".2%", "Blues", "Confusion Matrix (Normalized)", "confusion_matrix.png"),
        (cm, "d", "Greens", "Confusion Matrix (Counts)", "confusion_matrix_counts.png"),
    ):
        fig, ax = plt.subplots(figsize=(8, 6.5))
        sns.heatmap(data, annot=True, fmt=fmt, cmap=cmap, xticklabels=names, yticklabels=names, ax=ax)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        paths.append(_save(fig, out_dir / file))
    return paths


def plot_roc_curves(
    y_true: np.ndarray, y_proba: np.ndarray, classes: np.ndarray, names: dict[int, str], path: Path
) -> Path | None:
    y_bin = label_binarize(y_true, classes=list(classes))
    if y_bin.shape[1] != y_proba.shape[1]:
        return None
    fig, ax = plt.subplots(figsize=(8, 6.5))
    for idx, cls in enumerate(classes):
        if y_bin[:, idx].min() == y_bin[:, idx].max():
            continue  # class absent - ROC undefined
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_proba[:, idx])
        ax.plot(fpr, tpr, lw=2, label=f"{names.get(int(cls), cls)} (AUC = {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random classifier")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="False positive rate", ylabel="True positive rate")
    ax.set_title("ROC Curves (one-vs-rest)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    return _save(fig, path)


def plot_distributions(y_true: np.ndarray, y_pred: np.ndarray, names: dict[int, str], path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, values, title, colour in (
        (axes[0], y_true, "True label distribution", "#64B5F6"),
        (axes[1], y_pred, "Predicted label distribution", "#E57373"),
    ):
        counts = pd.Series(values).value_counts().sort_index()
        labels = [names.get(int(k), str(k)) for k in counts.index]
        ax.bar(labels, counts.values, color=colour, edgecolor="black")
        for i, v in enumerate(counts.values):
            ax.text(i, v, str(v), ha="center", va="bottom", fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def plot_per_class(metrics: dict[str, Any], path: Path) -> Path:
    per_class = metrics["per_class"]
    names = list(per_class)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, key, colour in zip(axes, ("precision", "recall", "f1"),
                               ("#64B5F6", "#E57373", "#81C784"), strict=True):
        values = [per_class[n][key] for n in names]
        ax.bar(names, values, color=colour, edgecolor="black")
        for i, v in enumerate(values):
            ax.text(i, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_title(f"{key.capitalize()} by class", fontweight="bold")
        ax.grid(axis="y", alpha=0.3)
    return _save(fig, path)


def per_class_table(metrics: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"class": name, **values} for name, values in metrics["per_class"].items()]
    )
