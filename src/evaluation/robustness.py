"""Controlled test-time robustness perturbations for evaluating real-world resilience."""

from __future__ import annotations

import io
from typing import Any, Callable, Dict, List, Sequence

import numpy as np

from src.data.preprocessing import DEFAULT_CLASS_NAMES, DEFAULT_IMAGE_SIZE, preprocess_mobilenet_v2
from src.evaluation.metrics import compute_classification_metrics


def _perturb_brightness(img, factor: float):
    from PIL import ImageEnhance
    return ImageEnhance.Brightness(img).enhance(factor)


def _perturb_contrast(img, factor: float):
    from PIL import ImageEnhance
    return ImageEnhance.Contrast(img).enhance(factor)


def _perturb_blur(img, radius: float = 1.5):
    from PIL import ImageFilter
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _perturb_jpeg(img, quality: int = 30):
    from PIL import Image
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _perturb_resolution(img, down_size: int = 96):
    from PIL import Image
    w, h = img.size
    return img.resize((down_size, down_size), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)


def _perturb_rotation(img, angle: float = 15.0):
    return img.rotate(angle, resample=2)


def _perturb_noise(img, std: float = 10.0, seed: int = 42):
    from PIL import Image
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    noisy = np.clip(arr + rng.normal(0.0, std, size=arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def _perturb_occlusion(img, frac: float = 0.25):
    from PIL import Image
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    h, w, _ = arr.shape
    oh, ow = int(h * frac), int(w * frac)
    cy, cx = h // 2, w // 2
    arr[cy - oh // 2 : cy + oh // 2, cx - ow // 2 : cx + ow // 2] = int(np.mean(arr))
    return Image.fromarray(arr)


def get_default_perturbations() -> Dict[str, Callable]:
    """Return realistic environmental perturbations for robustness testing."""
    return {
        "clean": lambda im: im,
        "low_brightness_0.65": lambda im: _perturb_brightness(im, 0.65),
        "high_brightness_1.35": lambda im: _perturb_brightness(im, 1.35),
        "low_contrast_0.70": lambda im: _perturb_contrast(im, 0.70),
        "high_contrast_1.35": lambda im: _perturb_contrast(im, 1.35),
        "mild_blur_r1.5": lambda im: _perturb_blur(im, 1.5),
        "jpeg_q30": lambda im: _perturb_jpeg(im, 30),
        "low_res_96px": lambda im: _perturb_resolution(im, 96),
        "rotation_15deg": lambda im: _perturb_rotation(im, 15.0),
        "mild_noise_std10": lambda im: _perturb_noise(im, 10.0),
        "center_occlusion_25pct": lambda im: _perturb_occlusion(im, 0.25),
    }


def evaluate_robustness(
    model,
    pil_images: Sequence,
    y_true: Sequence[int],
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    image_size=DEFAULT_IMAGE_SIZE,
    batch_size: int = 32,
) -> List[Dict[str, Any]]:
    """Run all default perturbations and report accuracy / macro-F1 delta vs clean baseline."""
    from PIL import Image

    perturbations = get_default_perturbations()
    results: List[Dict[str, Any]] = []
    clean_acc = None
    clean_f1 = None

    for name, fn in perturbations.items():
        all_probs = []
        for start in range(0, len(pil_images), batch_size):
            chunk = pil_images[start : start + batch_size]
            batch_arr = []
            for img in chunk:
                p_img = fn(img.convert("RGB")).resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
                batch_arr.append(np.asarray(p_img, dtype=np.float32))
            x = preprocess_mobilenet_v2(np.stack(batch_arr, axis=0))
            all_probs.append(model.predict(x, verbose=0))

        probs = np.vstack(all_probs)
        m = compute_classification_metrics(y_true, probs, class_names=class_names)
        if name == "clean":
            clean_acc = m["overall_accuracy"]
            clean_f1 = m["macro_f1"]

        results.append(
            {
                "perturbation": name,
                "accuracy": round(m["overall_accuracy"], 4),
                "accuracy_delta": round(m["overall_accuracy"] - (clean_acc or 0.0), 4),
                "macro_f1": round(m["macro_f1"], 4),
                "macro_f1_delta": round(m["macro_f1"] - (clean_f1 or 0.0), 4),
                "log_loss": round(m["log_loss"], 4),
            }
        )

    return results
