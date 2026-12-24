"""Controlled data augmentation presets for ClassifAI.

IMPORTANT:
- All augmentations MUST operate on float32 images in [0, 255] space BEFORE calling
  MobileNetV2 preprocess_input([-1, 1]), NOT after.
- Keras RandomRotation(factor) specifies a fraction of 360 degrees.
  For example: 0.042 * 360 = +/-15.1 degrees (whereas 0.08 * 360 = +/-28.8 degrees).
- Vertical flips are intentionally excluded because most waste images have a natural
  gravity/camera orientation.
"""

from __future__ import annotations

from typing import Dict, Any

AUGMENTATION_PRESETS: Dict[str, Dict[str, Any]] = {
    "none": {
        "description": "No augmentation (deterministic pass-through).",
        "horizontal_flip": False,
        "rotation_factor": 0.0,
        "zoom_factor": 0.0,
        "translation_factor": 0.0,
        "contrast_factor": 0.0,
        "brightness_factor": 0.0,
        "saturation_delta": 0.0,
        "gaussian_noise_std": 0.0,
        "random_erasing_prob": 0.0,
    },
    "baseline": {
        "description": (
            "Matches legacy notebook augmentation factors, fixed to run in [0, 255] space. "
            "Note: rotation_factor=0.08 equals +/-28.8 degrees."
        ),
        "horizontal_flip": True,
        "rotation_factor": 0.08,
        "zoom_factor": 0.10,
        "translation_factor": 0.05,
        "contrast_factor": 0.10,
        "brightness_factor": 0.0,
        "saturation_delta": 0.0,
        "gaussian_noise_std": 0.0,
        "random_erasing_prob": 0.0,
    },
    "moderate": {
        "description": (
            "Realistic moderate augmentation in [0, 255] space: +/-15 deg rotation, "
            "mild zoom/translation/contrast/brightness to preserve material textures."
        ),
        "horizontal_flip": True,
        "rotation_factor": 0.042,  # ~ +/-15 degrees
        "zoom_factor": 0.10,
        "translation_factor": 0.06,
        "contrast_factor": 0.12,
        "brightness_factor": 0.10,
        "saturation_delta": 0.0,
        "gaussian_noise_std": 0.0,
        "random_erasing_prob": 0.0,
    },
    "diverse": {
        "description": (
            "Diverse but realistic augmentation for reflection/lighting/occlusion invariance "
            "(adds mild saturation jitter, slight Gaussian noise, and light random erasing)."
        ),
        "horizontal_flip": True,
        "rotation_factor": 0.055,  # ~ +/-20 degrees
        "zoom_factor": 0.14,
        "translation_factor": 0.08,
        "contrast_factor": 0.15,
        "brightness_factor": 0.15,
        "saturation_delta": 0.15,
        "gaussian_noise_std": 3.0,  # On [0, 255] scale (~1.2% noise)
        "random_erasing_prob": 0.15,
    },
}

# Optional per-class guidance (used only when justified by audit/validation results)
CLASS_AUGMENTATION_NOTES: Dict[str, str] = {
    "plastic": "Moderate lighting/contrast jitter helps handle reflections and transparency.",
    "paper": "Avoid heavy blur or excessive zoom; preserve print, fold, and fiber texture.",
    "glass": "Keep color jitter mild so clear/tinted glass remains distinguishable from plastic.",
    "metal": "Moderate brightness/contrast handles metallic specular highlights.",
    "cardboard": "Keep color/contrast realistic to separate brown cardboard from kraft paper.",
    "trash": "Diverse realistic crops/lighting reflect heterogeneous mixed waste.",
}


def rotation_factor_to_degrees(factor: float) -> float:
    """Convert Keras RandomRotation factor (fraction of 360 deg) to max degrees."""
    return round(float(factor) * 360.0, 2)


def get_augmentation_config(preset: str = "moderate") -> Dict[str, Any]:
    """Return a copy of the named augmentation preset configuration."""
    if preset not in AUGMENTATION_PRESETS:
        raise ValueError(
            f"Unknown augmentation preset '{preset}'. "
            f"Available: {sorted(AUGMENTATION_PRESETS.keys())}"
        )
    return dict(AUGMENTATION_PRESETS[preset])


def build_keras_augmentation_layer(preset: str = "moderate", seed: int = 42):
    """Build a Keras Sequential augmentation pipeline expecting float32 input in [0, 255]."""
    import tensorflow as tf
    from tensorflow.keras import layers

    cfg = get_augmentation_config(preset)
    aug_layers = []

    if cfg["horizontal_flip"]:
        aug_layers.append(layers.RandomFlip("horizontal", seed=seed))
    if cfg["rotation_factor"] > 0:
        aug_layers.append(
            layers.RandomRotation(
                cfg["rotation_factor"],
                fill_mode="nearest",
                seed=seed,
            )
        )
    if cfg["zoom_factor"] > 0:
        aug_layers.append(
            layers.RandomZoom(
                cfg["zoom_factor"],
                fill_mode="nearest",
                seed=seed,
            )
        )
    if cfg["translation_factor"] > 0:
        aug_layers.append(
            layers.RandomTranslation(
                cfg["translation_factor"],
                cfg["translation_factor"],
                fill_mode="nearest",
                seed=seed,
            )
        )
    if cfg["contrast_factor"] > 0:
        aug_layers.append(layers.RandomContrast(cfg["contrast_factor"], seed=seed))
    if cfg["brightness_factor"] > 0:
        aug_layers.append(
            layers.RandomBrightness(
                cfg["brightness_factor"],
                value_range=(0.0, 255.0),
                seed=seed,
            )
        )

    return tf.keras.Sequential(aug_layers, name=f"aug_{preset}")


def build_tf_augmentation_fn(preset: str = "moderate", seed: int = 42):
    """Return a callable (images_0_255, labels) -> (augmented_0_255, labels) for tf.data.

    Includes optional saturation jitter, mild Gaussian noise, and light random erasing
    for the 'diverse' preset. Output is clipped strictly to [0, 255].
    """
    import tensorflow as tf

    cfg = get_augmentation_config(preset)
    keras_aug = build_keras_augmentation_layer(preset=preset, seed=seed)

    @tf.function
    def apply_aug(images, labels):
        x = tf.cast(images, tf.float32)
        if len(keras_aug.layers) > 0:
            x = keras_aug(x, training=True)

        if cfg["saturation_delta"] > 0:
            low = max(0.0, 1.0 - cfg["saturation_delta"])
            high = 1.0 + cfg["saturation_delta"]
            x = tf.image.random_saturation(x, lower=low, upper=high)

        if cfg["gaussian_noise_std"] > 0:
            noise = tf.random.normal(
                shape=tf.shape(x),
                mean=0.0,
                stddev=cfg["gaussian_noise_std"],
                dtype=tf.float32,
            )
            x = x + noise

        if cfg["random_erasing_prob"] > 0:
            batch_size = tf.shape(x)[0]
            h = tf.shape(x)[1]
            w = tf.shape(x)[2]
            erase_h = tf.cast(tf.cast(h, tf.float32) * 0.12, tf.int32)
            erase_w = tf.cast(tf.cast(w, tf.float32) * 0.12, tf.int32)
            top = tf.random.uniform([], 0, tf.maximum(1, h - erase_h), dtype=tf.int32)
            left = tf.random.uniform([], 0, tf.maximum(1, w - erase_w), dtype=tf.int32)
            mask_val = tf.reduce_mean(x, axis=[1, 2], keepdims=True)
            grid_y = tf.reshape(tf.range(h), [1, h, 1, 1])
            grid_x = tf.reshape(tf.range(w), [1, 1, w, 1])
            in_box = (grid_y >= top) & (grid_y < top + erase_h) & (grid_x >= left) & (grid_x < left + erase_w)
            apply_mask = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0) < cfg["random_erasing_prob"]
            final_mask = tf.cast(in_box & apply_mask, tf.float32)
            x = x * (1.0 - final_mask) + mask_val * final_mask

        x = tf.clip_by_value(x, 0.0, 255.0)
        return x, labels

    return apply_aug


def plot_augmentation_grid(pil_images_by_class: Dict[str, Any], preset: str = "moderate", save_path=None):
    """Visualize original vs augmented samples across all classes for manual inspection."""
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image

    aug_fn = build_tf_augmentation_fn(preset=preset, seed=42)
    class_names = list(pil_images_by_class.keys())
    n_classes = len(class_names)
    n_variants = 4

    fig, axes = plt.subplots(n_classes, n_variants + 1, figsize=(3 * (n_variants + 1), 2.8 * n_classes))
    if n_classes == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, cls_name in enumerate(class_names):
        img = pil_images_by_class[cls_name].convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
        axes[r, 0].imshow(arr.astype(np.uint8))
        axes[r, 0].set_title(f"{cls_name.upper()} (Original)", fontsize=9, fontweight="bold")
        axes[r, 0].axis("off")

        batch = np.repeat(np.expand_dims(arr, axis=0), n_variants, axis=0)
        dummy_labels = np.zeros(n_variants, dtype=np.int32)
        aug_batch, _ = aug_fn(batch, dummy_labels)
        aug_np = aug_batch.numpy()

        for c in range(n_variants):
            axes[r, c + 1].imshow(np.clip(aug_np[c], 0, 255).astype(np.uint8))
            axes[r, c + 1].set_title(f"Aug #{c+1}", fontsize=9)
            axes[r, c + 1].axis("off")

    plt.suptitle(f"Augmentation Preview: preset='{preset}' ([0, 255] space BEFORE MobileNetV2 preprocess_input)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=180, bbox_inches="tight")
    return fig
