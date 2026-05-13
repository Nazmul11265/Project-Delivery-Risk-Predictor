"""
Evaluation utilities for the Project Delivery Risk Predictor.

Generates and optionally saves:
- Classification report
- Confusion matrix plot
- Feature importance (logistic regression coefficients)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)
from sklearn.linear_model import LogisticRegression

RISK_LABELS = ["Low Risk", "Medium Risk", "High Risk"]
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")


def print_report(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'='*55}")
    print("  Model Evaluation Report")
    print(f"{'='*55}")
    print(f"  Overall Accuracy : {acc:.4f} ({acc*100:.2f}%)")
    print(f"{'='*55}")
    print(classification_report(y_true, y_pred, target_names=RISK_LABELS))


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save: bool = True,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=RISK_LABELS)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title("Confusion Matrix — Project Delivery Risk Predictor", pad=14)
    plt.tight_layout()
    if save:
        _ensure_plots_dir()
        path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        fig.savefig(path, dpi=120)
        print(f"Confusion matrix saved → {os.path.abspath(path)}")
    plt.show()


def plot_feature_importance(
    model: LogisticRegression,
    feature_names: list,
    save: bool = True,
) -> None:
    """
    Plot mean absolute coefficient magnitude across all classes as a
    proxy for feature importance in logistic regression.
    """
    coefs = np.abs(model.coef_).mean(axis=0)
    sorted_idx = np.argsort(coefs)[::-1]
    sorted_names = [feature_names[i] for i in sorted_idx]
    sorted_coefs = coefs[sorted_idx]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = sns.color_palette("viridis", len(sorted_names))
    ax.barh(sorted_names[::-1], sorted_coefs[::-1], color=colors[::-1])
    ax.set_xlabel("Mean |Coefficient|")
    ax.set_title("Feature Importance (Logistic Regression Coefficients)")
    plt.tight_layout()
    if save:
        _ensure_plots_dir()
        path = os.path.join(PLOTS_DIR, "feature_importance.png")
        fig.savefig(path, dpi=120)
        print(f"Feature importance plot saved → {os.path.abspath(path)}")
    plt.show()


def plot_risk_distribution(y: np.ndarray, title: str = "Risk Level Distribution",
                           save: bool = True) -> None:
    unique, counts = np.unique(y, return_counts=True)
    labels = [RISK_LABELS[i] for i in unique]
    colors = ["#4CAF50", "#FF9800", "#F44336"]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, counts, color=[colors[i] for i in unique], edgecolor="white")
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5,
            str(count),
            ha="center", va="bottom", fontsize=11,
        )
    ax.set_title(title)
    ax.set_ylabel("Number of Tasks")
    plt.tight_layout()
    if save:
        _ensure_plots_dir()
        path = os.path.join(PLOTS_DIR, "risk_distribution.png")
        fig.savefig(path, dpi=120)
        print(f"Risk distribution plot saved → {os.path.abspath(path)}")
    plt.show()


def _ensure_plots_dir() -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
