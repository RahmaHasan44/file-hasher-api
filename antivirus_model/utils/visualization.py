"""
Visualization Utilities
========================
Functions for plotting model evaluation results, feature importance,
confusion matrices, and ROC curves.
"""

import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_curve


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    title: str = "Feature Importance",
    output_path: Optional[str] = None,
) -> None:
    """Plot horizontal bar chart of feature importances."""
    sorted_idx = np.argsort(importances)
    sorted_importances = importances[sorted_idx]
    sorted_names = [feature_names[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(6, len(feature_names) * 0.4)))
    ax.barh(range(len(sorted_importances)), sorted_importances, align="center")
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names)
    ax.set_xlabel("Importance Score")
    ax.set_title(title)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved to: {output_path}")
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    output_path: Optional[str] = None,
) -> None:
    """Plot confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["Clean", "Malware"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(title)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved to: {output_path}")
    plt.close()


def plot_roc_curves(
    y_true: np.ndarray,
    probas_dict: Dict[str, np.ndarray],
    title: str = "ROC Curves - Layer Comparison",
    output_path: Optional[str] = None,
) -> None:
    """
    Plot ROC curves for multiple models on the same figure.

    Args:
        y_true: True labels
        probas_dict: Dict mapping model name to predicted probabilities
        title: Plot title
        output_path: Optional path to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

    for i, (name, proba) in enumerate(probas_dict.items()):
        fpr, tpr, _ = roc_curve(y_true, proba)
        color = colors[i % len(colors)]
        ax.plot(fpr, tpr, color=color, linewidth=2, label=name)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved to: {output_path}")
    plt.close()


def plot_metrics_comparison(
    results: Dict[str, Dict[str, float]],
    title: str = "Layer Performance Comparison",
    output_path: Optional[str] = None,
) -> None:
    """
    Plot grouped bar chart comparing metrics across layers.

    Args:
        results: Dict mapping layer name to metrics dict
        title: Plot title
        output_path: Optional path to save the plot
    """
    metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    layer_names = list(results.keys())

    x = np.arange(len(metrics))
    width = 0.8 / len(layer_names)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#2196F3", "#FF5722", "#4CAF50"]

    for i, layer_name in enumerate(layer_names):
        values = [results[layer_name].get(m, 0) for m in metrics]
        offset = (i - len(layer_names) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=layer_name, color=colors[i % 3])

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xlabel("Metrics", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in metrics])
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"  Plot saved to: {output_path}")
    plt.close()


def generate_all_plots(
    model,
    X_test_static: np.ndarray,
    X_test_advanced: np.ndarray,
    y_test: np.ndarray,
    static_feature_names: List[str],
    advanced_feature_names: List[str],
    results: Dict[str, Dict[str, float]],
    output_dir: str = "output/plots",
) -> None:
    """
    Generate all evaluation plots and save to output directory.

    Args:
        model: Trained TwoLayerAntivirusModel
        X_test_static: Static test features
        X_test_advanced: Advanced test features
        y_test: Test labels
        static_feature_names: Names of static features
        advanced_feature_names: Names of advanced features
        results: Evaluation results dict
        output_dir: Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n[INFO] Generating plots to {output_dir}...")

    # 1. Feature importance for static layer
    static_importance = model.static_layer.get_feature_importance()
    plot_feature_importance(
        static_importance,
        static_feature_names,
        title="Static Layer - Feature Importance",
        output_path=os.path.join(output_dir, "static_feature_importance.png"),
    )

    # 2. Feature importance for advanced layer
    advanced_importance = model.advanced_layer.get_feature_importance()
    plot_feature_importance(
        advanced_importance,
        advanced_feature_names,
        title="Advanced Layer - Feature Importance",
        output_path=os.path.join(output_dir, "advanced_feature_importance.png"),
    )

    # 3. Confusion matrices
    static_pred = model.static_layer.predict(X_test_static)
    plot_confusion_matrix(
        y_test, static_pred,
        title="Static Layer - Confusion Matrix",
        output_path=os.path.join(output_dir, "static_confusion_matrix.png"),
    )

    advanced_pred = model.advanced_layer.predict(X_test_advanced)
    plot_confusion_matrix(
        y_test, advanced_pred,
        title="Advanced Layer - Confusion Matrix",
        output_path=os.path.join(output_dir, "advanced_confusion_matrix.png"),
    )

    ensemble_pred = model.predict(X_test_static, X_test_advanced)
    plot_confusion_matrix(
        y_test, ensemble_pred,
        title="Ensemble (Combined) - Confusion Matrix",
        output_path=os.path.join(output_dir, "ensemble_confusion_matrix.png"),
    )

    # 4. ROC curves comparison
    static_proba = model.static_layer.predict_proba(X_test_static)
    advanced_proba = model.advanced_layer.predict_proba(X_test_advanced)
    ensemble_proba = model.predict_proba(X_test_static, X_test_advanced)

    plot_roc_curves(
        y_test,
        {
            f"Static Layer (AUC={results['static']['roc_auc']:.3f})": static_proba,
            f"Advanced Layer (AUC={results['advanced']['roc_auc']:.3f})": advanced_proba,
            f"Ensemble (AUC={results['ensemble']['roc_auc']:.3f})": ensemble_proba,
        },
        title="ROC Curves - Layer Comparison",
        output_path=os.path.join(output_dir, "roc_curves_comparison.png"),
    )

    # 5. Metrics comparison bar chart
    plot_metrics_comparison(
        results,
        title="Layer Performance Comparison",
        output_path=os.path.join(output_dir, "metrics_comparison.png"),
    )

    print("[INFO] All plots generated successfully!")
