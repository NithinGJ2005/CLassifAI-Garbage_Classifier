"""MobileNetV2 model builder preserving the ClassifAI classifier-head architecture.

Architecture (strictly preserved):
    MobileNetV2 (ImageNet pretrained, include_top=False)
    -> GlobalAveragePooling2D
    -> Dense(256, activation="relu", optional L2 regularization)
    -> Dropout(rate)
    -> Dense(6, activation="softmax")
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple


def build_sparse_focal_loss(gamma: float = 2.0, alpha: float = 1.0):
    """Sparse multi-class focal loss to down-weight easy examples and focus on hard ones."""
    import tensorflow as tf

    def focal_loss(y_true, y_pred):
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clip = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        num_classes = tf.shape(y_pred_clip)[-1]
        y_one_hot = tf.one_hot(y_true_int, depth=num_classes)
        pt = tf.reduce_sum(y_one_hot * y_pred_clip, axis=-1)
        loss = -alpha * tf.pow(1.0 - pt, gamma) * tf.math.log(pt)
        return tf.reduce_mean(loss)

    focal_loss.__name__ = f"sparse_focal_loss_g{gamma}"
    return focal_loss


def build_loss(
    loss_type: str = "sparse_ce",
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
):
    """Build Keras loss function.

    Args:
        loss_type: One of 'sparse_ce', 'categorical_ce_smooth', 'sparse_focal'.
            Note: 'categorical_ce_smooth' requires one-hot encoded labels in tf.data.
        label_smoothing: Smoothing factor for 'categorical_ce_smooth' (e.g., 0.05 or 0.1).
        focal_gamma: Focusing parameter for 'sparse_focal'.
    """
    import tensorflow as tf

    if loss_type == "sparse_ce":
        return tf.keras.losses.SparseCategoricalCrossentropy()
    if loss_type == "categorical_ce_smooth":
        return tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    if loss_type == "sparse_focal":
        return build_sparse_focal_loss(gamma=focal_gamma)
    raise ValueError(f"Unsupported loss_type '{loss_type}'")


def build_optimizer(
    learning_rate: float = 1e-3,
    optimizer_name: str = "adam",
    weight_decay: float = 0.0,
    cosine_decay_steps: Optional[int] = None,
    min_lr_alpha: float = 0.01,
):
    """Build Keras optimizer with optional CosineDecay schedule."""
    from tensorflow.keras import optimizers

    lr = learning_rate
    if cosine_decay_steps is not None and cosine_decay_steps > 0:
        lr = optimizers.schedules.CosineDecay(
            initial_learning_rate=learning_rate,
            decay_steps=cosine_decay_steps,
            alpha=min_lr_alpha,
        )

    opt_lower = optimizer_name.lower()
    if opt_lower == "adam":
        return optimizers.Adam(learning_rate=lr)
    if opt_lower == "adamw":
        return optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer_name '{optimizer_name}'")


def build_mobilenetv2_classifier(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 6,
    dropout_rate: float = 0.5,
    l2_reg: float = 0.0,
    dense_units: int = 256,
    weights: Optional[str] = "imagenet",
):
    """Construct the ClassifAI MobileNetV2 classifier with frozen backbone (Phase 1)."""
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers
    from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2

    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    kernel_reg = regularizers.l2(l2_reg) if l2_reg > 0 else None

    inputs = tf.keras.Input(shape=input_shape, name="input_image")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D(name="global_average_pooling2d")(x)
    x = layers.Dense(
        dense_units,
        activation="relu",
        kernel_regularizer=kernel_reg,
        name=f"dense_{dense_units}",
    )(x)
    x = layers.Dropout(dropout_rate, name=f"dropout_{dropout_rate}")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_probabilities")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="ClassifAI_MobileNetV2")
    return model, base_model


def configure_fine_tuning(
    base_model,
    unfreeze_last_n: int = 30,
    freeze_batch_norm: bool = True,
) -> Dict[str, int]:
    """Unfreeze the last N layers of MobileNetV2 while optionally keeping BN layers frozen."""
    from tensorflow.keras import layers

    total_layers = len(base_model.layers)
    unfreeze_last_n = max(0, min(unfreeze_last_n, total_layers))
    fine_tune_at = total_layers - unfreeze_last_n

    base_model.trainable = unfreeze_last_n > 0

    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False
    for layer in base_model.layers[fine_tune_at:]:
        layer.trainable = True

    bn_frozen = 0
    if freeze_batch_norm:
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
                bn_frozen += 1

    trainable_layers = sum(1 for layer in base_model.layers if layer.trainable)
    return {
        "total_base_layers": total_layers,
        "fine_tune_start_layer": fine_tune_at,
        "trainable_base_layers": trainable_layers,
        "frozen_bn_layers": bn_frozen,
    }


def compute_class_weights_dict(labels, num_classes: int = 6) -> Dict[int, float]:
    """Compute balanced inverse-frequency class weights from integer training labels."""
    import numpy as np

    arr = np.asarray(labels, dtype=np.int32)
    total = len(arr)
    counts = np.bincount(arr, minlength=num_classes)
    weights = {}
    for i in range(num_classes):
        weights[i] = float(total / (num_classes * counts[i])) if counts[i] > 0 else 1.0
    return weights
