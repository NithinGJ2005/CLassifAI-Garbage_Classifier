"""Comprehensive classification metrics, confusion analysis, source breakdown, and latency benchmarks."""

from __future__ import annotations

import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from src.data.preprocessing import DEFAULT_CLASS_NAMES


def compute_confusion_matrix_np(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int = 6):
    """Compute raw (num_classes, num_classes) confusion matrix using NumPy (no sklearn required)."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def compute_classification_metrics(
    y_true: Sequence[int],
    y_probs,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    external_loss: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute overall and per-class evaluation metrics from ground truth labels and softmax probs."""
    probs = np.asarray(y_probs, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[1] != len(class_names):
        raise ValueError(f"Expected probs shape (N, {len(class_names)}), got {probs.shape}")
    if len(targets) != len(probs):
        raise ValueError("y_true and y_probs must have the same length")

    preds = np.argmax(probs, axis=1)
    n = len(targets)
    num_classes = len(class_names)

    cm = compute_confusion_matrix_np(targets, preds, num_classes=num_classes)
    overall_acc = float(np.sum(targets == preds) / max(1, n))

    # Multi-class log loss
    eps = 1e-7
    probs_clip = np.clip(probs, eps, 1.0 - eps)
    probs_clip = probs_clip / np.sum(probs_clip, axis=1, keepdims=True)
    log_loss_val = float(-np.mean(np.log(probs_clip[np.arange(n), targets]))) if n > 0 else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    precs, recs, f1s, supports = [], [], [], []

    for i, cname in enumerate(class_names):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        sup = int(np.sum(cm[i, :]))

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        precs.append(p)
        recs.append(r)
        f1s.append(f1)
        supports.append(sup)

        per_class[cname] = {
            "precision": float(p),
            "recall": float(r),
            "f1_score": float(f1),
            "support": sup,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    total_sup = sum(supports) or 1
    macro_p = float(np.mean(precs))
    macro_r = float(np.mean(recs))
    macro_f1 = float(np.mean(f1s))
    bal_acc = macro_r
    weighted_p = float(sum(p * s for p, s in zip(precs, supports)) / total_sup)
    weighted_r = float(sum(r * s for r, s in zip(recs, supports)) / total_sup)
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_sup)

    # Row-normalized confusion matrix
    row_sums = np.sum(cm, axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), np.where(row_sums == 0, 1, row_sums))

    return {
        "num_samples": n,
        "overall_accuracy": overall_acc,
        "balanced_accuracy": bal_acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "log_loss": log_loss_val,
        "test_loss": float(external_loss) if external_loss is not None else log_loss_val,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "normalized_confusion_matrix": cm_norm.tolist(),
    }


def extract_top_confusions(
    confusion_matrix,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Return the top-K off-diagonal confusion pairs sorted by error count."""
    cm = np.asarray(confusion_matrix, dtype=np.int64)
    pairs = []
    for i in range(len(class_names)):
        row_total = int(np.sum(cm[i, :]))
        for j in range(len(class_names)):
            if i == j:
                continue
            cnt = int(cm[i, j])
            if cnt > 0:
                pairs.append(
                    {
                        "true_class": class_names[i],
                        "predicted_class": class_names[j],
                        "count": cnt,
                        "pct_of_true_class": round(cnt / max(1, row_total) * 100.0, 2),
                    }
                )
    pairs.sort(key=lambda d: d["count"], reverse=True)
    return pairs[:top_k]


def evaluate_by_source(
    y_true: Sequence[int],
    y_probs,
    sources: Sequence[str],
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> List[Dict[str, Any]]:
    """Compute accuracy and macro-F1 breakdown grouped by source_dataset metadata."""
    probs = np.asarray(y_probs, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    preds = np.argmax(probs, axis=1)

    groups = defaultdict(list)
    for idx, src in enumerate(sources):
        groups[str(src)].append(idx)

    rows = []
    for src, idxs in sorted(groups.items()):
        t_sub = targets[idxs]
        p_sub = preds[idxs]
        acc = float(np.mean(t_sub == p_sub))
        # Macro F1 over classes present in this source
        present = sorted(set(t_sub.tolist()))
        f1s = []
        for c in present:
            tp = int(np.sum((t_sub == c) & (p_sub == c)))
            fp = int(np.sum((t_sub != c) & (p_sub == c)))
            fn = int(np.sum((t_sub == c) & (p_sub != c)))
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1s.append((2 * p * r / (p + r)) if (p + r) > 0 else 0.0)
        rows.append(
            {
                "source_dataset": src,
                "count": len(idxs),
                "accuracy": round(acc, 4),
                "macro_f1_present_classes": round(float(np.mean(f1s)), 4) if f1s else 0.0,
                "classes_present": len(present),
            }
        )
    return rows


def benchmark_inference_latency(
    model,
    sample_batch,
    model_path: Optional[str | Path] = None,
    n_warmup: int = 5,
    n_runs: int = 30,
) -> Dict[str, Any]:
    """Measure single-image and batch inference latency (mean, median, P95) and model size."""
    single = sample_batch[:1]
    for _ in range(n_warmup):
        _ = model(single, training=False)

    single_times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = model(single, training=False)
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_times_ms = []
    bs = int(sample_batch.shape[0])
    if bs > 1:
        for _ in range(max(1, n_warmup // 2)):
            _ = model(sample_batch, training=False)
        for _ in range(max(5, n_runs // 2)):
            t0 = time.perf_counter()
            _ = model(sample_batch, training=False)
            batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = (
        round(os.path.getsize(model_path) / (1024 * 1024), 2)
        if (model_path is not None and Path(model_path).exists())
        else None
    )

    return {
        "single_image_mean_ms": round(float(np.mean(single_times_ms)), 3),
        "single_image_median_ms": round(float(np.median(single_times_ms)), 3),
        "single_image_p95_ms": round(float(np.percentile(single_times_ms, 95)), 3),
        "batch_size": bs,
        "batch_mean_ms_per_image": round(float(np.mean(batch_times_ms) / bs), 3) if batch_times_ms else None,
        "model_file_size_mb": size_mb,
    }


def plot_confusion_matrices(
    cm,
    cm_norm,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    raw_save_path: Optional[str | Path] = None,
    norm_save_path: Optional[str | Path] = None,
):
    """Save separate raw and normalized confusion matrix heatmaps."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm_arr = np.asarray(cm)
    cmn_arr = np.asarray(cm_norm)

    if raw_save_path is not None:
        fig, ax = plt.subplots(figsize=(7.5, 6))
        sns.heatmap(cm_arr, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title("Confusion Matrix (Raw Counts)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.tight_layout()
        plt.savefig(raw_save_path, dpi=200)
        plt.close(fig)

    if norm_save_path is not None:
        fig, ax = plt.subplots(figsize=(7.5, 6))
        sns.heatmap(cmn_arr, annot=True, fmt=".1%", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title("Confusion Matrix (Normalized Recall)", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        plt.tight_layout()
        plt.savefig(norm_save_path, dpi=200)
        plt.close(fig)
