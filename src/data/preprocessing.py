"""Canonical image preprocessing and class taxonomy definitions for ClassifAI.

Single source of truth shared across training, evaluation, Colab notebook, and app.py.
Guarantees RGB conversion, deterministic resizing, and single-pass MobileNetV2 normalization
from [0, 255] -> [-1.0, 1.0].
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

DEFAULT_CLASS_NAMES: List[str] = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
]

DEFAULT_IMAGE_SIZE: Tuple[int, int] = (224, 224)
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def preprocess_mobilenet_v2(arr):
    """Exact numerical equivalent of tf.keras.applications.mobilenet_v2.preprocess_input.

    Maps float pixel values from [0.0, 255.0] to [-1.0, 1.0].
    Must be called exactly once per image.
    """
    if np is not None:
        arr = np.asarray(arr, dtype=np.float32)
    return (arr / 127.5) - 1.0


def load_class_names(
    class_names_path: Optional[Union[str, Path]] = None,
) -> List[str]:
    """Load the immutable 6-class taxonomy from JSON, falling back to DEFAULT_CLASS_NAMES."""
    if class_names_path is not None:
        p = Path(class_names_path)
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    names = json.load(f)
                if isinstance(names, list) and len(names) == 6:
                    normalized = [str(n).lower().strip() for n in names]
                    if len(set(normalized)) == 6:
                        return normalized
            except Exception:
                pass
    return list(DEFAULT_CLASS_NAMES)


def validate_image_array(arr, expected_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE) -> None:
    """Validate that a preprocessed tensor has expected shape, dtype range, and no NaN/Inf."""
    if np is None:
        raise ImportError("numpy is required for validate_image_array")
    if arr.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D array, got shape {arr.shape}")
    h, w, c = arr.shape[-3:]
    if (h, w) != expected_size or c != 3:
        raise ValueError(
            f"Expected spatial shape {expected_size} with 3 channels, got ({h}, {w}, {c})"
        )
    if not np.isfinite(arr).all():
        raise ValueError("Preprocessed image contains NaN or Inf values")
    if float(arr.min()) < -1.001 or float(arr.max()) > 1.001:
        raise ValueError(
            f"Preprocessed MobileNetV2 array out of [-1, 1] range: "
            f"[{float(arr.min()):.4f}, {float(arr.max()):.4f}]. "
            "Check for double normalization or missing preprocess_input."
        )


def prepare_pil_image(
    pil_image,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    add_batch_dim: bool = True,
    apply_normalization: bool = True,
):
    """Convert a PIL image to RGB, resize deterministically, and optionally normalize to [-1, 1].

    Args:
        pil_image: Input PIL.Image instance (any mode: RGB, RGBA, L, CMYK, P, etc.).
        image_size: Target (width, height) tuple.
        add_batch_dim: If True, returns shape (1, H, W, 3); otherwise (H, W, 3).
        apply_normalization: If True, scales [0, 255] -> [-1, 1] exactly once.
            Set to False when passing images into a pipeline that applies augmentation
            in [0, 255] space prior to calling preprocess_mobilenet_v2.
    """
    if np is None:
        raise ImportError("numpy is required for prepare_pil_image")
    from PIL import Image

    if pil_image.mode != "RGB":
        rgb_img = pil_image.convert("RGB")
    else:
        rgb_img = pil_image

    target_w, target_h = image_size
    if rgb_img.size != (target_w, target_h):
        rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.BILINEAR)

    arr = np.asarray(rgb_img, dtype=np.float32)
    if apply_normalization:
        arr = preprocess_mobilenet_v2(arr)
        validate_image_array(arr, expected_size=(target_h, target_w))

    if add_batch_dim:
        arr = np.expand_dims(arr, axis=0)
    return arr
