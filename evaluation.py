"""
evaluation.py
-------------
Computes all evaluation metrics specified in the project brief and
generates publication-quality plots:
  - Accuracy, Precision, Recall, F1-score
  - AUC-ROC with curve
  - Confusion matrix
  - Feature importance (Random Forest)
  - Model comparison bar chart
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
)
from typing import Dict

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


# ── Per-model evaluation ──────────────────────────────────────────────────────

def evaluate_model(
    name: str,
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Return a dict of metrics for a single fitted model."""
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy":  accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall":    recall_score(y_test, y_pred, zero_division=0),
        "F1-Score":  f1_score(y_test, y_pred, zero_division=0),
        "AUC-ROC":   roc_auc_score(y_test, y_proba),
    }

    print(f"\n{'─'*55}")
    print(f"  {name}")
    print(f"{'─'*55}")
    for k, v in metrics.items():
        bar = "█" * int(v * 30)
        print(f"  {k:<12} {v:.4f}  {bar}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Low Risk','High Risk'])}")

    return metrics


def evaluate_all_models(
    trained_models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Evaluate all models and return a summary DataFrame."""
    print("\n── Model Evaluation ───────────────────────────────────────────────")
    results = {}
    for name, gs in trained_models.items():
        results[name] = evaluate_model(name, gs.best_estimator_, X_test, y_test)

    df = pd.DataFrame(results).T
    df.index.name = "Model"
    return df


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_roc_curves(
    trained_models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str = f"{PLOTS_DIR}/roc_curves.png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = ["#2196F3", "#FF5722", "#4CAF50"]
    for (name, gs), color in zip(trained_models.items(), colors):
        y_proba = gs.best_estimator_.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax.plot(fpr, tpr, label=f"{name}  (AUC={auc:.3f})", color=color, lw=2)

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves – Disease Risk Prediction", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  📊 Saved: {save_path}")


def plot_confusion_matrices(
    trained_models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_path: str = f"{PLOTS_DIR}/confusion_matrices.png",
) -> None:
    n = len(trained_models)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]

    for ax, (name, gs) in zip(axes, trained_models.items()):
        y_pred = gs.best_estimator_.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Low Risk", "High Risk"],
            yticklabels=["Low Risk", "High Risk"],
        )
        ax.set_title(name, fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  📊 Saved: {save_path}")


def plot_metrics_comparison(
    results_df: pd.DataFrame,
    save_path: str = f"{PLOTS_DIR}/metrics_comparison.png",
) -> None:
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC-ROC"]
    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#2196F3", "#FF5722", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(11, 6))
    for i, (model_name, row) in enumerate(results_df.iterrows()):
        ax.bar(
            x + i * width,
            [row[m] for m in metrics],
            width,
            label=model_name,
            color=colors[i],
            alpha=0.85,
        )

    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.axhline(y=0.85, color="red", linestyle="--", alpha=0.6, label="Target (0.85)")
    ax.legend(fontsize=10)

    # Value labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  📊 Saved: {save_path}")


def plot_feature_importance(
    trained_models: dict,
    feature_names: list,
    top_n: int = 15,
    save_path: str = f"{PLOTS_DIR}/feature_importance.png",
) -> None:
    """Plot feature importance from the Random Forest model."""
    if "Random Forest" not in trained_models:
        return

    rf = trained_models["Random Forest"].best_estimator_
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, top_n))[::-1]
    ax.barh(
        range(top_n),
        importances[indices][::-1],
        color=colors,
        edgecolor="white",
    )
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices[::-1]], fontsize=10)
    ax.set_xlabel("Importance Score", fontsize=12)
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  📊 Saved: {save_path}")


def generate_all_plots(
    trained_models: dict,
    results_df: pd.DataFrame,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list,
) -> None:
    print("\n── Generating Plots ───────────────────────────────────────────────")
    plot_roc_curves(trained_models, X_test, y_test)
    plot_confusion_matrices(trained_models, X_test, y_test)
    plot_metrics_comparison(results_df)
    plot_feature_importance(trained_models, feature_names)
    print("── Plots complete ─────────────────────────────────────────────────\n")
