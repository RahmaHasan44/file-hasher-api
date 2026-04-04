"""
Evaluation utilities – metrics, classification report, confusion matrix, plots.
"""

import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Return a dict of standard classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics


def print_metrics(metrics: dict, title: str = ""):
    """Pretty-print a metrics dict."""
    if title:
        print(f"\n{'='*50}")
        print(f"  {title}")
        print(f"{'='*50}")
    for k, v in metrics.items():
        print(f"  {k:<12}: {v:.4f}")
    print()


def print_classification_report(y_true, y_pred, title: str = ""):
    """Print sklearn classification report."""
    if title:
        print(f"\n--- {title} ---")
    print(classification_report(y_true, y_pred, target_names=["Benign", "Malware"]))


def plot_confusion_matrix(y_true, y_pred, title: str = "", save_path: str | None = None):
    """Plot and optionally save a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    classes = ["Benign", "Malware"]
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title or "Confusion Matrix",
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[PLOT] Confusion matrix saved -> {save_path}")
    plt.close(fig)


def plot_roc_curve(y_true, y_proba, title: str = "", save_path: str | None = None):
    """Plot and optionally save an ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=title or "ROC Curve",
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[PLOT] ROC curve saved -> {save_path}")
    plt.close(fig)


def plot_feature_importance(
    importance_df: pd.DataFrame, title: str = "", save_path: str | None = None
):
    """Plot a horizontal bar chart of feature importances."""
    df = importance_df.sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8, max(4, len(df) * 0.4)))
    ax.barh(df["feature"], df["importance"], color="steelblue")
    ax.set_xlabel("Importance")
    ax.set_title(title or "Feature Importance")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
        print(f"[PLOT] Feature importance saved -> {save_path}")
    plt.close(fig)
