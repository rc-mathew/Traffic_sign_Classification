"""Evaluation helpers and plots."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def evaluate(model, X, y, class_names) -> dict:
    probs = model.predict(X, batch_size=256, verbose=0)
    pred = probs.argmax(1)
    top5 = np.mean([yt in np.argsort(p)[-5:] for p, yt in zip(probs, y)])
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "top5_accuracy": float(top5),
        "report": classification_report(
            y, pred, labels=range(len(class_names)), target_names=class_names, output_dict=True, zero_division=0
        ),
        "_pred": pred,
    }


def plot_confusion(y, pred, class_names, path=None):
    cm = confusion_matrix(y, pred, labels=range(len(class_names)), normalize="true")
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.3), max(5, n * 0.28)))
    sns.heatmap(cm, ax=ax, cmap="Blues", xticklabels=class_names, yticklabels=class_names, cbar=True)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalised confusion matrix (test set)")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig


def plot_history(history, path=None):
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(h["loss"], label="train")
    axes[0].plot(h["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[1].plot(h["accuracy"], label="train")
    axes[1].plot(h["val_accuracy"], label="val")
    axes[1].set_title("Accuracy")
    for a in axes:
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig
