"""Bias-variance diagnostics, training curve analysis, and misclassification reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from src.data.preprocessing import DEFAULT_CLASS_NAMES


def analyze_training_history(history: Dict[str, Sequence[float]]) -> Dict[str, Any]:
    """Diagnose underfitting, overfitting, dead epochs, and generalization gap.

    Automatically detects the legacy Keras 3 generator-exhaustion bug where epochs
    record loss=0.0 and accuracy=0.0.
    """
    loss = [float(x) for x in history.get("loss", [])]
    val_loss = [float(x) for x in history.get("val_loss", [])]
    acc = [float(x) for x in history.get("accuracy", [])]
    val_acc = [float(x) for x in history.get("val_accuracy", [])]
    val_f1 = [float(x) for x in history.get("val_macro_f1", [])]

    n = min(len(loss), len(val_loss), len(acc), len(val_acc))
    if n == 0:
        return {"error": "Empty training history"}

    dead_epochs = [i + 1 for i in range(n) if loss[i] == 0.0 and acc[i] == 0.0]
    valid_idxs = [i for i in range(n) if (i + 1) not in dead_epochs]

    if not valid_idxs:
        return {"error": "All epochs appear empty/dead", "dead_epochs": dead_epochs}

    best_loss_idx = min(valid_idxs, key=lambda i: val_loss[i])
    best_acc_idx = max(valid_idxs, key=lambda i: val_acc[i])
    best_f1_idx = max(valid_idxs, key=lambda i: val_f1[i]) if len(val_f1) >= n else None

    # Detect overfitting onset: first valid epoch after min val_loss where val_loss rises > 3%
    overfit_onset = None
    min_vl = val_loss[best_loss_idx]
    for i in valid_idxs:
        if i > best_loss_idx and val_loss[i] > min_vl * 1.03:
            overfit_onset = i + 1
            break

    last_idx = valid_idxs[-1]
    final_acc_gap = acc[last_idx] - val_acc[last_idx]
    final_loss_gap = val_loss[last_idx] - loss[last_idx]
    best_acc_gap = acc[best_loss_idx] - val_acc[best_loss_idx]

    # Interpretive bias-variance diagnosis (never relies on a single arbitrary threshold alone)
    if dead_epochs:
        diagnosis_prefix = f"WARNING: Detected {len(dead_epochs)} dead/zero-batch epochs ({dead_epochs}). "
    else:
        diagnosis_prefix = ""

    if final_acc_gap > 0.08 and final_loss_gap > 0.15:
        regime = "likely_overfitting_high_variance"
        explanation = (
            "Training accuracy substantially exceeds validation accuracy while validation loss "
            "diverges upward relative to training loss. Consider stronger regularization, "
            "more diverse augmentation, lower fine-tuning LR, or earlier stopping."
        )
    elif val_acc[best_acc_idx] < 0.80 and final_acc_gap < 0.03:
        regime = "likely_underfitting_high_bias"
        explanation = (
            "Both training and validation performance remain relatively low with a small gap. "
            "Consider fixing pipeline bottlenecks, relaxing excessive regularization, or unfreezing "
            "more upper backbone layers with a controlled learning rate."
        )
    elif final_acc_gap <= 0.01:
        regime = "mild_underfitting_or_strong_regularization"
        explanation = (
            "Validation performance matches or exceeds training performance (common when Dropout "
            "and augmentation are active during training). Additional capacity or fine-tuning "
            "epochs may yield gains without severe overfitting."
        )
    else:
        regime = "balanced_generalization"
        explanation = (
            "Training and validation metrics track closely with a modest generalization gap."
        )

    return {
        "total_logged_epochs": n,
        "valid_epochs": len(valid_idxs),
        "dead_epochs": dead_epochs,
        "best_val_loss_epoch": best_loss_idx + 1,
        "best_val_loss": round(val_loss[best_loss_idx], 5),
        "best_val_acc_epoch": best_acc_idx + 1,
        "best_val_acc": round(val_acc[best_acc_idx], 5),
        "best_val_macro_f1_epoch": (best_f1_idx + 1) if best_f1_idx is not None else None,
        "best_val_macro_f1": round(val_f1[best_f1_idx], 5) if best_f1_idx is not None else None,
        "overfit_onset_epoch": overfit_onset,
        "final_train_acc": round(acc[last_idx], 5),
        "final_val_acc": round(val_acc[last_idx], 5),
        "final_acc_gap_train_minus_val": round(final_acc_gap, 5),
        "final_loss_gap_val_minus_train": round(final_loss_gap, 5),
        "acc_gap_at_best_val_loss": round(best_acc_gap, 5),
        "diagnosis": regime,
        "interpretation": diagnosis_prefix + explanation,
    }


def build_misclassification_report(
    y_true: Sequence[int],
    y_probs,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    sources: Optional[Sequence[str]] = None,
    high_conf_threshold: float = 0.70,
) -> List[Dict[str, Any]]:
    """Build detailed CSV-ready report covering errors and low-confidence correct predictions."""
    probs = np.asarray(y_probs, dtype=np.float64)
    targets = np.asarray(y_true, dtype=np.int64)
    rows: List[Dict[str, Any]] = []

    for i in range(len(targets)):
        t = int(targets[i])
        p_vec = probs[i]
        top3_idx = np.argsort(p_vec)[::-1][:3]
        p = int(top3_idx[0])
        conf = float(p_vec[p])
        is_correct = p == t

        if is_correct and conf >= high_conf_threshold:
            category = "high_conf_correct"
        elif is_correct and conf < high_conf_threshold:
            category = "low_conf_correct"
        elif (not is_correct) and conf >= high_conf_threshold:
            category = "high_conf_error"
        else:
            category = "low_conf_error"

        rows.append(
            {
                "index": i,
                "category": category,
                "true_class": class_names[t],
                "predicted_class": class_names[p],
                "correct": is_correct,
                "confidence": round(conf, 4),
                "top1": f"{class_names[top3_idx[0]]}:{p_vec[top3_idx[0]]:.3f}",
                "top2": f"{class_names[top3_idx[1]]}:{p_vec[top3_idx[1]]:.3f}",
                "top3": f"{class_names[top3_idx[2]]}:{p_vec[top3_idx[2]]:.3f}",
                "margin_top1_minus_top2": round(float(p_vec[top3_idx[0]] - p_vec[top3_idx[1]]), 4),
                "source_dataset": str(sources[i]) if sources is not None else "unknown",
            }
        )

    return rows


def plot_training_curves(
    history: Dict[str, Sequence[float]],
    phase1_epochs: Optional[int] = None,
    save_path: Optional[str | Path] = None,
):
    """Plot Loss, Accuracy, Validation Macro-F1 (if present), and Learning Rate progression."""
    import matplotlib.pyplot as plt

    has_f1 = "val_macro_f1" in history and len(history["val_macro_f1"]) > 0
    has_lr = "lr" in history and len(history["lr"]) > 0
    n_cols = 2 + (1 if (has_f1 or has_lr) else 0)

    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.8))
    if n_cols == 2:
        ax_loss, ax_acc = axes
        ax_extra = None
    else:
        ax_loss, ax_acc, ax_extra = axes

    epochs = range(1, len(history["loss"]) + 1)

    ax_loss.plot(epochs, history["loss"], label="Train Loss", color="#2563eb", linewidth=2)
    ax_loss.plot(epochs, history["val_loss"], label="Val Loss", color="#dc2626", linewidth=2)
    if phase1_epochs:
        ax_loss.axvline(x=phase1_epochs + 0.5, color="gray", linestyle="--", label="Fine-Tuning Start")
    ax_loss.set_title("Loss vs Epoch", fontsize=12, fontweight="bold")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, history["accuracy"], label="Train Acc", color="#2563eb", linewidth=2)
    ax_acc.plot(epochs, history["val_accuracy"], label="Val Acc", color="#16a34a", linewidth=2)
    if phase1_epochs:
        ax_acc.axvline(x=phase1_epochs + 0.5, color="gray", linestyle="--", label="Fine-Tuning Start")
    ax_acc.set_title("Accuracy vs Epoch", fontsize=12, fontweight="bold")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    if ax_extra is not None:
        if has_f1:
            ax_extra.plot(epochs, history["val_macro_f1"], label="Val Macro-F1", color="#7c3aed", linewidth=2)
            ax_extra.set_ylabel("Macro-F1")
            ax_extra.set_title("Val Macro-F1 & LR", fontsize=12, fontweight="bold")
        if has_lr:
            ax_lr = ax_extra.twinx() if has_f1 else ax_extra
            ax_lr.plot(epochs, history["lr"], label="LR", color="#ea580c", linestyle=":", linewidth=1.8)
            ax_lr.set_yscale("log")
            ax_lr.set_ylabel("Learning Rate (log)")
            if not has_f1:
                ax_extra.set_title("Learning Rate Schedule", fontsize=12, fontweight="bold")
        ax_extra.set_xlabel("Epoch")
        ax_extra.grid(True, alpha=0.3)
        ax_extra.legend(loc="upper left")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    return fig


def save_misclassification_contact_sheet(
    pil_images: Sequence,
    error_rows: Sequence[Dict[str, Any]],
    save_path: str | Path,
    max_items: int = 16,
    cols: int = 4,
):
    """Save a contact sheet of representative misclassified images with metadata annotations."""
    import matplotlib.pyplot as plt

    errors = [r for r in error_rows if not r.get("correct", True)]
    errors.sort(key=lambda r: r.get("confidence", 0.0), reverse=True)
    selected = errors[:max_items]
    if not selected:
        return None

    rows = int(np.ceil(len(selected) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.6 * rows))
    axes_flat = np.asarray(axes).reshape(-1)

    for ax in axes_flat:
        ax.axis("off")

    for k, rec in enumerate(selected):
        ax = axes_flat[k]
        idx = int(rec["index"])
        if 0 <= idx < len(pil_images):
            ax.imshow(pil_images[idx])
        ax.set_title(
            f"True: {rec['true_class']} | Pred: {rec['predicted_class']}\n"
            f"Conf: {rec['confidence']*100:.1f}% ({rec['source_dataset']})",
            fontsize=8.5,
            color="#b91c1c",
            fontweight="bold",
        )
        ax.axis("off")

    plt.suptitle("Top High-Confidence Misclassified Samples", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return fig
