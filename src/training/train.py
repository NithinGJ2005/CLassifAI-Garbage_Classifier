"""Reusable two-phase MobileNetV2 trainer with per-epoch macro-F1 & LR logging."""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.data.augmentation import build_tf_augmentation_fn
from src.data.dataset_loader import compute_steps, create_tf_dataset_from_hf
from src.data.preprocessing import DEFAULT_CLASS_NAMES, DEFAULT_IMAGE_SIZE
from src.training.experiment_manager import ExperimentRecord
from src.training.model_builder import (
    build_loss,
    build_mobilenetv2_classifier,
    build_optimizer,
    compute_class_weights_dict,
    configure_fine_tuning,
)


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, and TensorFlow."""
    import tensorflow as tf

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _extract_lr(optimizer) -> float:
    """Safely extract the current scalar learning rate from a Keras optimizer."""
    import tensorflow as tf

    lr = optimizer.learning_rate
    if callable(lr):
        try:
            return float(lr(optimizer.iterations).numpy())
        except Exception:
            return 0.0
    if hasattr(lr, "numpy"):
        return float(lr.numpy())
    return float(lr)


def create_val_macro_f1_callback(val_ds, val_steps: int, one_hot: bool = False):
    """Keras callback that computes validation Macro-F1, balanced accuracy, and LR each epoch."""
    import tensorflow as tf
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support

    class ValidationMacroF1Callback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs if logs is not None else {}
            y_true, y_pred = [], []
            for x_b, y_b in val_ds.take(val_steps):
                probs = self.model(x_b, training=False).numpy()
                y_pred.extend(np.argmax(probs, axis=1))
                y_np = y_b.numpy()
                if one_hot or y_np.ndim == 2:
                    y_true.extend(np.argmax(y_np, axis=1))
                else:
                    y_true.extend(y_np)

            macro_f1 = float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2])
            bal_acc = float(balanced_accuracy_score(y_true, y_pred))
            logs["val_macro_f1"] = macro_f1
            logs["val_balanced_accuracy"] = bal_acc
            logs["lr"] = _extract_lr(self.model.optimizer)

    return ValidationMacroF1Callback()


def run_two_phase_experiment(
    hf_dataset_dict,
    experiment_id: str,
    description: str = "",
    output_dir: str | Path = "colab_artifacts",
    seed: int = 42,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
    augmentation_preset: str = "moderate",
    dropout_rate: float = 0.5,
    l2_reg: float = 0.0,
    unfreeze_last_n: int = 30,
    freeze_bn: bool = True,
    optimizer_name: str = "adam",
    lr_phase1: float = 1e-3,
    lr_phase2: float = 1e-5,
    scheduler: str = "reduce_on_plateau",
    loss_type: str = "sparse_ce",
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    use_class_weights: bool = False,
    epochs_phase1: int = 20,
    epochs_phase2: int = 15,
    patience_p1: int = 4,
    patience_p2: int = 4,
    class_names: List[str] = DEFAULT_CLASS_NAMES,
) -> Dict[str, Any]:
    """Execute a complete reproducible Phase 1 + Phase 2 MobileNetV2 experiment.

    Never touches the official test split. Returns the winning model (Phase 1 vs Phase 2
    selected on validation Macro-F1 / loss), stitched history dict, and ExperimentRecord.
    """
    import tensorflow as tf
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
    from tensorflow.keras import callbacks

    set_global_seed(seed)
    tf.keras.backend.clear_session()

    out_dir = Path(output_dir) / "experiments" / experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)

    use_one_hot = loss_type == "categorical_ce_smooth"
    num_classes = len(class_names)

    aug_fn = build_tf_augmentation_fn(preset=augmentation_preset, seed=seed) if augmentation_preset != "none" else None

    train_ds = create_tf_dataset_from_hf(
        hf_dataset_dict["train"],
        batch_size=batch_size,
        image_size=image_size,
        is_training=True,
        augmentation_fn=aug_fn,
        seed=seed,
        repeat=True,  # CRITICAL FIX: prevents Keras 3 dead-even-epoch exhaustion bug
        one_hot_num_classes=num_classes if use_one_hot else None,
    )
    val_ds = create_tf_dataset_from_hf(
        hf_dataset_dict["validation"],
        batch_size=batch_size,
        image_size=image_size,
        is_training=False,
        seed=seed,
        repeat=False,
        one_hot_num_classes=num_classes if use_one_hot else None,
    )

    train_steps = compute_steps(len(hf_dataset_dict["train"]), batch_size)
    val_steps = compute_steps(len(hf_dataset_dict["validation"]), batch_size)

    class_weights = (
        compute_class_weights_dict(hf_dataset_dict["train"]["label"], num_classes=num_classes)
        if (use_class_weights and not use_one_hot)
        else None
    )

    t_start = time.time()

    # -------------------- Phase 1: Frozen Backbone --------------------
    model, base_model = build_mobilenetv2_classifier(
        input_shape=(image_size[0], image_size[1], 3),
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
    )
    loss_fn = build_loss(loss_type=loss_type, label_smoothing=label_smoothing, focal_gamma=focal_gamma)
    opt_p1 = build_optimizer(
        learning_rate=lr_phase1,
        optimizer_name=optimizer_name,
        weight_decay=l2_reg,
        cosine_decay_steps=epochs_phase1 * train_steps if scheduler == "cosine_decay" else None,
    )
    model.compile(optimizer=opt_p1, loss=loss_fn, metrics=["accuracy"])

    p1_ckpt = str(out_dir / "phase1_best.keras")
    p1_cbs = [
        create_val_macro_f1_callback(val_ds, val_steps, one_hot=use_one_hot),
        callbacks.EarlyStopping(monitor="val_loss", patience=patience_p1, restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(filepath=p1_ckpt, monitor="val_loss", save_best_only=True, verbose=0),
    ]
    if scheduler == "reduce_on_plateau":
        p1_cbs.append(callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-6, verbose=1))

    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_phase1,
        steps_per_epoch=train_steps,
        validation_steps=val_steps,
        callbacks=p1_cbs,
        class_weight=class_weights,
        verbose=1,
    )

    # Evaluate Phase 1 best on validation
    p1_val_loss, p1_val_acc = model.evaluate(val_ds, steps=val_steps, verbose=0)
    p1_y_true, p1_y_pred = [], []
    for x_b, y_b in val_ds.take(val_steps):
        p = model.predict(x_b, verbose=0)
        p1_y_pred.extend(np.argmax(p, axis=1))
        y_np = y_b.numpy()
        p1_y_true.extend(np.argmax(y_np, axis=1) if y_np.ndim == 2 else y_np)
    p1_val_f1 = float(precision_recall_fscore_support(p1_y_true, p1_y_pred, average="macro", zero_division=0)[2])

    # -------------------- Phase 2: Fine-Tuning --------------------
    ft_info = configure_fine_tuning(base_model, unfreeze_last_n=unfreeze_last_n, freeze_batch_norm=freeze_bn)
    trainable_params = int(sum(np.prod(w.shape) for w in model.trainable_weights))

    h2 = None
    p2_val_loss, p2_val_acc, p2_val_f1 = p1_val_loss, p1_val_acc, p1_val_f1
    p2_ckpt = str(out_dir / "phase2_best.keras")

    if unfreeze_last_n > 0 and epochs_phase2 > 0:
        opt_p2 = build_optimizer(
            learning_rate=lr_phase2,
            optimizer_name=optimizer_name,
            weight_decay=l2_reg,
            cosine_decay_steps=epochs_phase2 * train_steps if scheduler == "cosine_decay" else None,
        )
        model.compile(optimizer=opt_p2, loss=loss_fn, metrics=["accuracy"])
        p2_cbs = [
            create_val_macro_f1_callback(val_ds, val_steps, one_hot=use_one_hot),
            callbacks.EarlyStopping(monitor="val_loss", patience=patience_p2, restore_best_weights=True, verbose=1),
            callbacks.ModelCheckpoint(filepath=p2_ckpt, monitor="val_loss", save_best_only=True, verbose=0),
        ]
        if scheduler == "reduce_on_plateau":
            p2_cbs.append(callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1))

        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_phase2,
            steps_per_epoch=train_steps,
            validation_steps=val_steps,
            callbacks=p2_cbs,
            class_weight=class_weights,
            verbose=1,
        )
        p2_val_loss, p2_val_acc = model.evaluate(val_ds, steps=val_steps, verbose=0)
        p2_y_true, p2_y_pred = [], []
        for x_b, y_b in val_ds.take(val_steps):
            p = model.predict(x_b, verbose=0)
            p2_y_pred.extend(np.argmax(p, axis=1))
            y_np = y_b.numpy()
            p2_y_true.extend(np.argmax(y_np, axis=1) if y_np.ndim == 2 else y_np)
        p2_val_f1 = float(precision_recall_fscore_support(p2_y_true, p2_y_pred, average="macro", zero_division=0)[2])

    elapsed = time.time() - t_start

    # Select winning phase strictly on validation
    if h2 is not None and p2_val_f1 >= p1_val_f1 and p2_val_loss <= p1_val_loss * 1.05:
        selected_phase = "phase2"
        best_model = tf.keras.models.load_model(p2_ckpt, compile=False) if Path(p2_ckpt).exists() else model
        best_y_true, best_y_pred = p2_y_true, p2_y_pred
        best_loss, best_acc, best_f1 = float(p2_val_loss), float(p2_val_acc), float(p2_val_f1)
        last_train_acc = float(h2.history["accuracy"][-1])
        last_train_loss = float(h2.history["loss"][-1])
    else:
        selected_phase = "phase1"
        best_model = tf.keras.models.load_model(p1_ckpt, compile=False) if Path(p1_ckpt).exists() else model
        best_y_true, best_y_pred = p1_y_true, p1_y_pred
        best_loss, best_acc, best_f1 = float(p1_val_loss), float(p1_val_acc), float(p1_val_f1)
        last_train_acc = float(h1.history["accuracy"][-1])
        last_train_loss = float(h1.history["loss"][-1])

    best_bal_acc = float(balanced_accuracy_score(best_y_true, best_y_pred))
    _, rec_per_cls, _, _ = precision_recall_fscore_support(best_y_true, best_y_pred, average=None, zero_division=0)
    per_cls_recall = {class_names[i]: round(float(rec_per_cls[i]), 4) for i in range(num_classes)}

    # Stitch history
    def _merge_key(k):
        v1 = [float(x) for x in h1.history.get(k, [])]
        v2 = [float(x) for x in (h2.history.get(k, []) if h2 else [])]
        return v1 + v2

    stitched_history = {
        "loss": _merge_key("loss"),
        "val_loss": _merge_key("val_loss"),
        "accuracy": _merge_key("accuracy"),
        "val_accuracy": _merge_key("val_accuracy"),
        "val_macro_f1": _merge_key("val_macro_f1"),
        "val_balanced_accuracy": _merge_key("val_balanced_accuracy"),
        "lr": _merge_key("lr"),
        "phase1_epochs": len(h1.history.get("loss", [])),
    }

    best_model_path = out_dir / "best_model.keras"
    best_model.save(str(best_model_path))

    record = ExperimentRecord(
        experiment_id=experiment_id,
        description=description,
        seed=seed,
        train_count=len(hf_dataset_dict["train"]),
        val_count=len(hf_dataset_dict["validation"]),
        image_size=f"{image_size[0]}x{image_size[1]}",
        augmentation_preset=augmentation_preset,
        unfreeze_last_n=unfreeze_last_n,
        freeze_bn=freeze_bn,
        trainable_params=trainable_params,
        optimizer=optimizer_name,
        lr_phase1=lr_phase1,
        lr_phase2=lr_phase2,
        scheduler=scheduler,
        batch_size=batch_size,
        dropout_rate=dropout_rate,
        l2_reg=l2_reg,
        loss_type=loss_type,
        label_smoothing=label_smoothing,
        use_class_weights=use_class_weights,
        epochs_phase1_run=len(h1.history.get("loss", [])),
        epochs_phase2_run=len(h2.history.get("loss", [])) if h2 else 0,
        best_val_loss=best_loss,
        best_val_accuracy=best_acc,
        best_val_macro_f1=best_f1,
        best_val_balanced_accuracy=best_bal_acc,
        min_class_val_recall=min(per_cls_recall.values()),
        train_val_acc_gap=last_train_acc - best_acc,
        train_val_loss_gap=last_train_loss - best_loss,
        training_time_sec=elapsed,
        per_class_val_recall=per_cls_recall,
        notes=f"selected={selected_phase}; ft_info={ft_info}",
    )

    return {
        "model": best_model,
        "model_path": str(best_model_path),
        "record": record,
        "history": stitched_history,
        "selected_phase": selected_phase,
        "fine_tune_info": ft_info,
    }


def aggregate_multiseed_metrics(records: List[ExperimentRecord]) -> Dict[str, Any]:
    """Compute mean and std of validation metrics across repeated random seeds."""
    if not records:
        return {}
    f1s = [r.best_val_macro_f1 for r in records]
    accs = [r.best_val_balanced_accuracy for r in records]
    losses = [r.best_val_loss for r in records]
    return {
        "n_seeds": len(records),
        "seeds": [r.seed for r in records],
        "val_macro_f1_mean": float(np.mean(f1s)),
        "val_macro_f1_std": float(np.std(f1s)),
        "val_balanced_acc_mean": float(np.mean(accs)),
        "val_balanced_acc_std": float(np.std(accs)),
        "val_loss_mean": float(np.mean(losses)),
        "val_loss_std": float(np.std(losses)),
    }
