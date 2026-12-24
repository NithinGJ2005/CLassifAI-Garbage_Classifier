"""Confidence calibration (ECE, Brier, reliability diagram, temperature scaling) and rejection curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def _normalize_probs(probs):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    return p / np.sum(p, axis=1, keepdims=True)


def compute_brier_score(y_true: Sequence[int], y_probs) -> float:
    """Multi-class Brier score (lower is better; 0.0 is perfect)."""
    probs = _normalize_probs(y_probs)
    targets = np.asarray(y_true, dtype=np.int64)
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), targets] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_ece_and_bins(
    y_true: Sequence[int],
    y_probs,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE), MCE, and reliability diagram bin statistics."""
    probs = _normalize_probs(y_probs)
    targets = np.asarray(y_true, dtype=np.int64)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    mce = 0.0
    n = len(targets)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confs >= lo) & (confs <= hi)
        else:
            mask = (confs >= lo) & (confs < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confs[mask]))
            avg_acc = float(np.mean(correct[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / max(1, n)) * gap
            mce = max(mce, gap)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
            gap = 0.0

        bins.append(
            {
                "bin_low": round(float(lo), 2),
                "bin_high": round(float(hi), 2),
                "count": cnt,
                "avg_confidence": round(avg_conf, 4),
                "avg_accuracy": round(avg_acc, 4),
                "calibration_gap": round(gap, 4),
            }
        )

    return {
        "ece": round(float(ece), 5),
        "mce": round(float(mce), 5),
        "brier_score": round(compute_brier_score(targets, probs), 5),
        "n_bins": n_bins,
        "bins": bins,
    }


def apply_temperature_scaling(y_probs, temperature: float):
    """Apply temperature scaling to softmax probabilities via log-probabilities."""
    probs = _normalize_probs(y_probs)
    temp = max(1e-3, float(temperature))
    scaled_logits = np.log(probs) / temp
    scaled_logits -= np.max(scaled_logits, axis=1, keepdims=True)
    exp_vals = np.exp(scaled_logits)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def fit_temperature_scaling(
    val_true: Sequence[int],
    val_probs,
    temp_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Fit scalar temperature T STRICTLY on validation data by minimizing NLL.

    Never pass the official test set to this function!
    """
    probs = _normalize_probs(val_probs)
    targets = np.asarray(val_true, dtype=np.int64)
    n = len(targets)

    grid = temp_grid if temp_grid is not None else np.linspace(0.5, 3.0, 51)
    best_t = 1.0
    best_nll = float("inf")

    for t in grid:
        scaled = apply_temperature_scaling(probs, float(t))
        nll = float(-np.mean(np.log(np.clip(scaled[np.arange(n), targets], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    before = compute_ece_and_bins(targets, probs)
    after_probs = apply_temperature_scaling(probs, best_t)
    after = compute_ece_and_bins(targets, after_probs)

    return {
        "optimal_temperature": round(best_t, 4),
        "nll_after": round(best_nll, 5),
        "val_ece_before": before["ece"],
        "val_ece_after": after["ece"],
        "val_brier_before": before["brier_score"],
        "val_brier_after": after["brier_score"],
    }


def evaluate_rejection_thresholds(
    y_true: Sequence[int],
    y_probs,
    thresholds: Optional[Sequence[float]] = None,
    ood_probs=None,
) -> List[Dict[str, Any]]:
    """Evaluate confidence-based rejection across thresholds (using validation data!).

    Reports accepted prediction accuracy, rejection rate, false rejection rate (FRR),
    and optional false acceptance rate (FAR) on out-of-distribution (OOD) images.
    """
    probs = _normalize_probs(y_probs)
    targets = np.asarray(y_true, dtype=np.int64)
    confs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = preds == targets

    grid = thresholds if thresholds is not None else [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    ood_confs = np.max(_normalize_probs(ood_probs), axis=1) if ood_probs is not None else None

    rows = []
    for thr in grid:
        accepted = confs >= thr
        n_acc = int(np.sum(accepted))
        n_total = len(targets)
        acc_on_accepted = float(np.mean(correct[accepted])) if n_acc > 0 else 0.0
        rejection_rate = 1.0 - (n_acc / max(1, n_total))
        # False Rejection Rate: fraction of *correct* in-distribution predictions rejected
        n_correct_total = int(np.sum(correct))
        frr = float(np.sum(correct & (~accepted)) / max(1, n_correct_total))
        row = {
            "threshold": round(float(thr), 2),
            "accepted_count": n_acc,
            "rejection_rate": round(rejection_rate, 4),
            "accepted_accuracy": round(acc_on_accepted, 4),
            "false_rejection_rate": round(frr, 4),
        }
        if ood_confs is not None and len(ood_confs) > 0:
            row["ood_false_acceptance_rate"] = round(float(np.mean(ood_confs >= thr)), 4)
        rows.append(row)
    return rows


def plot_reliability_diagram(
    before_stats: Dict[str, Any],
    after_stats: Optional[Dict[str, Any]] = None,
    save_path: Optional[str | Path] = None,
):
    """Plot reliability diagram comparing predicted confidence vs empirical accuracy."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")

    xs = [b["avg_confidence"] for b in before_stats["bins"] if b["count"] > 0]
    ys = [b["avg_accuracy"] for b in before_stats["bins"] if b["count"] > 0]
    ax.plot(xs, ys, marker="o", linewidth=2, color="#2563eb", label=f"Uncalibrated (ECE={before_stats['ece']:.4f})")

    if after_stats is not None:
        xs2 = [b["avg_confidence"] for b in after_stats["bins"] if b["count"] > 0]
        ys2 = [b["avg_accuracy"] for b in after_stats["bins"] if b["count"] > 0]
        ax.plot(xs2, ys2, marker="s", linewidth=2, color="#16a34a", label=f"Temp-Scaled (ECE={after_stats['ece']:.4f})")

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Reliability Diagram", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    return fig
