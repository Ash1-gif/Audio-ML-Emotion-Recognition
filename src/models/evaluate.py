"""
Model evaluation and benchmarking utilities.

Covers:
  - Accuracy, F1, precision, recall
  - Per-class breakdown
  - Confusion matrix generation and plotting
  - Noise robustness benchmarking (SNR sweep)
  - Cross-dataset transfer evaluation
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ─────────────── Core metrics ───────────────

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None,
) -> Dict:
    """
    Compute a comprehensive set of classification metrics.

    Args:
        y_true: Ground-truth label array.
        y_pred: Predicted label array.
        y_proba: Predicted probability matrix (N, n_classes).
        class_names: Optional list of class names for the report.

    Returns:
        Dict with scalar metrics and a full per-class report.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }

    if y_proba is not None:
        try:
            n_classes = y_proba.shape[1]
            auc = roc_auc_score(
                y_true, y_proba,
                multi_class="ovr", average="macro",
                labels=list(range(n_classes)),
            )
            metrics["auc_macro"] = auc
        except Exception:
            pass

    # Per-class report as nested dict
    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    metrics["per_class"] = report

    return metrics


def print_metrics(metrics: Dict, title: str = "Evaluation Results") -> None:
    """Pretty-print scalar metrics to the logger."""
    sep = "─" * 50
    logger.info(sep)
    logger.info(title)
    logger.info(sep)
    scalar_keys = ["accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro", "auc_macro"]
    for k in scalar_keys:
        if k in metrics:
            logger.info(f"  {k:25s}: {metrics[k]:.4f}")
    logger.info(sep)


# ─────────────── Confusion matrix ───────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_path: Optional[str] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix",
    figsize: tuple = (10, 8),
) -> plt.Figure:
    """
    Plot and optionally save a confusion matrix heatmap.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        class_names: Display names for each class.
        output_path: Save path (PNG). If None, figure is not saved.
        normalize: If True, show row-normalised percentages.

    Returns:
        Matplotlib Figure object.
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm_display = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fmt = ".2f"
        vmax = 1.0
    else:
        cm_display = cm
        fmt = "d"
        vmax = cm.max()

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0,
        vmax=vmax,
        ax=ax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted", fontsize=13, labelpad=10)
    ax.set_ylabel("True", fontsize=13, labelpad=10)
    ax.set_title(title, fontsize=14, pad=15)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {output_path}")

    return fig


# ─────────────── Training curve plot ───────────────

def plot_training_history(
    history: Dict[str, List[float]],
    output_path: Optional[str] = None,
    figsize: tuple = (12, 5),
) -> plt.Figure:
    """
    Plot training and validation loss / F1 curves side-by-side.
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train", color="steelblue")
    axes[0].plot(epochs, history["val_loss"], label="Val", color="coral")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training / Validation Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # F1
    if "val_f1" in history:
        if "train_acc" in history:
            axes[1].plot(epochs, history["train_acc"], label="Train Acc", color="steelblue")
        axes[1].plot(epochs, history["val_acc"], label="Val Acc", color="coral")
        axes[1].plot(epochs, history["val_f1"], label="Val F1 (macro)", color="seagreen", linestyle="--")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Score")
        axes[1].set_title("Accuracy / F1")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Training history saved to {output_path}")
    return fig


# ─────────────── Noise robustness ───────────────

def evaluate_noise_robustness(
    model,
    predict_fn,
    waveforms: List[np.ndarray],
    labels: np.ndarray,
    sr: int = 16000,
    snr_levels: List[float] = (20, 10, 5, 0, -5),
    noise_type: str = "white",
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Evaluate model accuracy under increasing noise levels.

    Args:
        model: The model to evaluate.
        predict_fn: Callable(model, waveforms) → label array.
        waveforms: List of clean waveforms.
        labels: Ground-truth labels.
        sr: Sample rate.
        snr_levels: List of SNR values (dB) to test.
        noise_type: 'white' or 'pink'.
        output_path: Optional path to save results CSV.

    Returns:
        DataFrame with columns [snr_db, accuracy, f1_macro].
    """
    from src.data.preprocessing import add_white_noise, add_pink_noise

    noise_fn = add_white_noise if noise_type == "white" else add_pink_noise
    rows = []

    # Baseline (no noise)
    clean_preds = predict_fn(model, waveforms)
    rows.append({
        "snr_db": "clean",
        "accuracy": accuracy_score(labels, clean_preds),
        "f1_macro": f1_score(labels, clean_preds, average="macro", zero_division=0),
    })

    for snr in snr_levels:
        noisy = [noise_fn(w, snr_db=snr) for w in waveforms]
        preds = predict_fn(model, noisy)
        rows.append({
            "snr_db": snr,
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
        })
        logger.info(f"SNR={snr:+.0f}dB  acc={rows[-1]['accuracy']:.4f}  f1={rows[-1]['f1_macro']:.4f}")

    df = pd.DataFrame(rows)
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info(f"Noise robustness results saved to {output_path}")

    return df


def plot_noise_robustness(
    results_df: pd.DataFrame,
    output_path: Optional[str] = None,
    figsize: tuple = (9, 5),
) -> plt.Figure:
    """Plot F1 vs SNR curve."""
    numeric_rows = results_df[results_df["snr_db"] != "clean"].copy()
    numeric_rows["snr_db"] = numeric_rows["snr_db"].astype(float)
    numeric_rows = numeric_rows.sort_values("snr_db", ascending=False)

    clean_f1 = results_df[results_df["snr_db"] == "clean"]["f1_macro"].values[0]

    fig, ax = plt.subplots(figsize=figsize)
    ax.plot(numeric_rows["snr_db"], numeric_rows["f1_macro"], "o-", color="steelblue", label="Noisy")
    ax.axhline(clean_f1, linestyle="--", color="seagreen", label=f"Clean F1={clean_f1:.3f}")
    ax.set_xlabel("SNR (dB)", fontsize=12)
    ax.set_ylabel("Macro F1", fontsize=12)
    ax.set_title("Noise Robustness — F1 vs SNR", fontsize=13)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Robustness plot saved to {output_path}")
    return fig


# ─────────────── Cross-experiment comparison ───────────────

def compare_experiments(
    results: Dict[str, Dict],
    output_path: Optional[str] = None,
    figsize: tuple = (10, 6),
) -> plt.Figure:
    """
    Bar chart comparing metrics across experiments.

    Args:
        results: Dict mapping experiment_name → metrics dict.
        output_path: Save path.

    Returns:
        Matplotlib Figure.
    """
    names = list(results.keys())
    accuracy = [results[n]["accuracy"] for n in names]
    f1_macro = [results[n]["f1_macro"] for n in names]
    f1_weighted = [results[n]["f1_weighted"] for n in names]

    x = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=figsize)

    ax.bar(x - width, accuracy, width, label="Accuracy", color="steelblue", alpha=0.85)
    ax.bar(x, f1_macro, width, label="F1 Macro", color="coral", alpha=0.85)
    ax.bar(x + width, f1_weighted, width, label="F1 Weighted", color="seagreen", alpha=0.85)

    ax.set_xlabel("Experiment", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Comparison plot saved to {output_path}")
    return fig