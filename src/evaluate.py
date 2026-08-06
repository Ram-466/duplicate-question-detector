"""Evaluation utilities: metrics table + confusion matrix plot."""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


def print_metrics(name: str, metrics: dict) -> None:
    print(f"\n{name}")
    print("-" * len(name))
    for key, value in metrics.items():
        print(f"{key:>10}: {value:.4f}")


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, title: str, out_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Not Duplicate", "Duplicate"],
        yticklabels=["Not Duplicate", "Duplicate"],
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
