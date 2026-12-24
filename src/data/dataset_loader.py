"""Memory-safe tf.data pipeline for TrashBusters/combined and external evaluation folders.

CRITICAL FIX over legacy notebook:
- Training generators loop indefinitely (repeat=True) with explicit steps_per_epoch.
  This fixes the Keras 3 generator-exhaustion bug that caused every even epoch
  in the legacy training_history.csv to record loss=0.0, accuracy=0.0.
- Augmentation is applied in [0, 255] float32 space BEFORE MobileNetV2 preprocess_input.
- Validation and test datasets are strictly deterministic (no shuffling, no augmentation).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from src.data.preprocessing import (
    DEFAULT_CLASS_NAMES,
    DEFAULT_IMAGE_SIZE,
    SUPPORTED_IMAGE_EXTENSIONS,
    preprocess_mobilenet_v2,
)


def compute_steps(num_samples: int, batch_size: int) -> int:
    """Return ceiling number of batches per epoch."""
    if num_samples <= 0 or batch_size <= 0:
        raise ValueError(f"Invalid num_samples={num_samples} or batch_size={batch_size}")
    return int(math.ceil(num_samples / batch_size))


def create_tf_dataset_from_hf(
    hf_split,
    batch_size: int = 32,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    is_training: bool = False,
    augmentation_fn: Optional[Callable] = None,
    seed: int = 42,
    repeat: Optional[bool] = None,
    allowed_indices: Optional[Sequence[int]] = None,
    one_hot_num_classes: Optional[int] = None,
):
    """Create a memory-safe, Arrow-sliced tf.data.Dataset from a Hugging Face split.

    Args:
        hf_split: Hugging Face Dataset split with 'image' and 'label' columns.
        batch_size: Mini-batch size.
        image_size: (height, width) target tuple for model input.
        is_training: If True, shuffles indices every epoch and applies augmentation_fn.
        augmentation_fn: Optional callable (x_0_255, y) -> (x_aug_0_255, y).
        seed: Reproducible RNG seed for epoch shuffling.
        repeat: If None, defaults to True when is_training else False.
            Always keep repeat=True for Keras model.fit() with steps_per_epoch!
        allowed_indices: Optional subset of integer indices (e.g., for group-aware splits
            or excluding confirmed duplicate/corrupt rows).
        one_hot_num_classes: If set (e.g. 6), converts integer labels to one-hot vectors
            (required for CategoricalCrossentropy with label_smoothing).
    """
    import tensorflow as tf
    from PIL import Image

    if repeat is None:
        repeat = is_training

    base_indices = (
        np.asarray(allowed_indices, dtype=np.int64)
        if allowed_indices is not None
        else np.arange(len(hf_split), dtype=np.int64)
    )
    num_samples = len(base_indices)
    target_h, target_w = image_size

    def batch_generator():
        rng = np.random.default_rng(seed)
        while True:
            indices = base_indices.copy()
            if is_training:
                rng.shuffle(indices)

            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                batch_idx = indices[start_idx:end_idx].tolist()
                batch_data = hf_split[batch_idx]

                img_list = []
                lbl_list = []
                for img, lbl in zip(batch_data["image"], batch_data["label"]):
                    if img is None:
                        continue
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                    if img.size != (target_w, target_h):
                        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
                    img_list.append(np.asarray(img, dtype=np.float32))
                    lbl_list.append(int(lbl))

                if not img_list:
                    continue

                x_arr = np.stack(img_list, axis=0)  # [0, 255] float32
                y_arr = np.asarray(lbl_list, dtype=np.int32)
                yield x_arr, y_arr

            if not repeat:
                break

    output_signature = (
        tf.TensorSpec(shape=(None, target_h, target_w, 3), dtype=tf.float32),
        tf.TensorSpec(shape=(None,), dtype=tf.int32),
    )

    ds = tf.data.Dataset.from_generator(batch_generator, output_signature=output_signature)

    # IMPORTANT: Apply augmentation in [0, 255] space BEFORE MobileNetV2 preprocess_input!
    if is_training and augmentation_fn is not None:
        ds = ds.map(augmentation_fn, num_parallel_calls=tf.data.AUTOTUNE)

    # Apply MobileNetV2 normalization [-1, 1] strictly ONCE
    ds = ds.map(
        lambda x, y: (tf.cast(x, tf.float32) / 127.5 - 1.0, y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    if one_hot_num_classes is not None:
        ds = ds.map(
            lambda x, y: (x, tf.one_hot(y, depth=one_hot_num_classes)),
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def load_directory_images(
    root_dir: str | Path,
    class_names: Optional[List[str]] = None,
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
) -> Tuple[list, list, list]:
    """Load an external real-world challenge or OOD evaluation directory.

    For labeled challenge datasets: expects subfolders matching class_names
    (e.g., challenge/cardboard/*.jpg, challenge/plastic/*.png, ...).
    For unlabeled OOD datasets: if no subfolders match class_names, loads all images
    with label=-1.

    Returns:
        (file_paths, labels, pil_images)
    """
    from PIL import Image

    root = Path(root_dir)
    if not root.exists():
        return [], [], []

    names = [n.lower().strip() for n in (class_names or DEFAULT_CLASS_NAMES)]
    name_to_idx = {n: i for i, n in enumerate(names)}

    paths, labels, images = [], [], []
    sub_matches = [d for d in root.iterdir() if d.is_dir() and d.name.lower().strip() in name_to_idx]

    if sub_matches:
        for d in sorted(sub_matches, key=lambda p: name_to_idx[p.name.lower().strip()]):
            cls_idx = name_to_idx[d.name.lower().strip()]
            for fp in sorted(d.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                    try:
                        img = Image.open(fp).convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
                        paths.append(str(fp))
                        labels.append(cls_idx)
                        images.append(img)
                    except Exception:
                        continue
    else:
        for fp in sorted(root.rglob("*")):
            if fp.is_file() and fp.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                try:
                    img = Image.open(fp).convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
                    paths.append(str(fp))
                    labels.append(-1)
                    images.append(img)
                except Exception:
                    continue

    return paths, labels, images


def prepare_batch_from_pil(pil_images: Sequence, image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE):
    """Convert a sequence of PIL images to a normalized (N, H, W, 3) float32 array in [-1, 1]."""
    from PIL import Image

    target_h, target_w = image_size
    batch = []
    for img in pil_images:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
        if rgb.size != (target_w, target_h):
            rgb = rgb.resize((target_w, target_h), Image.Resampling.BILINEAR)
        batch.append(np.asarray(rgb, dtype=np.float32))
    return preprocess_mobilenet_v2(np.stack(batch, axis=0))
