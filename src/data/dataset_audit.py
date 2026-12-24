"""Comprehensive dataset quality, duplicate detection, source bias, and label audit utilities.

Designed to scan ALL records across train, validation, and test splits — never restricted
to the first few hundred examples. Never deletes or modifies official test images.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from src.data.preprocessing import DEFAULT_CLASS_NAMES


# ---------------------------------------------------------------------------
# Pure-Python / NumPy Hashing (SHA-256, dHash, pHash)
# ---------------------------------------------------------------------------

def compute_sha256_bytes(data: bytes) -> str:
    """Compute exact SHA-256 digest of raw image bytes or canonical pixel buffer."""
    return hashlib.sha256(data).hexdigest()


def compute_image_sha256(pil_image) -> str:
    """Compute deterministic SHA-256 hash of canonical RGB pixel content + size."""
    rgb = pil_image.convert("RGB")
    header = f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii")
    return hashlib.sha256(header + rgb.tobytes()).hexdigest()


def compute_dhash(pil_image, hash_size: int = 8) -> int:
    """Compute perceptual difference hash (dHash) as a 64-bit integer (default hash_size=8)."""
    from PIL import Image

    gray = pil_image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(gray.getdata())
    w = hash_size + 1
    bits = 0
    for row in range(hash_size):
        row_start = row * w
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return bits


def compute_phash(pil_image, hash_size: int = 8, highfreq_factor: int = 4) -> int:
    """Compute DCT-based perceptual hash (pHash) as a 64-bit integer."""
    from PIL import Image

    if np is None:
        return compute_dhash(pil_image, hash_size=hash_size)

    img_size = hash_size * highfreq_factor
    gray = pil_image.convert("L").resize((img_size, img_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32)

    # 2D DCT-II via separable matrix multiplication (fast for 32x32, zero scipy dependency)
    n = img_size
    k = np.arange(n, dtype=np.float32)[:, None]
    i = np.arange(n, dtype=np.float32)[None, :]
    dct_mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    dct = dct_mat @ pixels @ dct_mat.T

    dct_low = dct[:hash_size, :hash_size].flatten()
    # Exclude DC component when computing median
    med = float(np.median(dct_low[1:]))
    bits = 0
    for val in dct_low:
        bits = (bits << 1) | (1 if val > med else 0)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    """Bitwise Hamming distance between two integer hashes."""
    return (h1 ^ h2).bit_count()


def hash_to_hex(h: int, width: int = 16) -> str:
    """Format an integer hash as zero-padded hex string."""
    return f"{h:0{width}x}"


# ---------------------------------------------------------------------------
# Class Distribution & Imbalance Metrics
# ---------------------------------------------------------------------------

def compute_class_distribution(
    labels_by_split: Dict[str, Sequence[int]],
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
) -> Dict[str, Any]:
    """Compute class counts, percentages, and imbalance ratio per split."""
    rows: List[Dict[str, Any]] = []
    ratios: Dict[str, float] = {}

    for split_name, labels in labels_by_split.items():
        total = len(labels)
        counts = Counter(int(lbl) for lbl in labels)
        valid_counts = [counts.get(i, 0) for i in range(len(class_names))]
        min_c = min(valid_counts) if valid_counts else 0
        max_c = max(valid_counts) if valid_counts else 0
        ratios[split_name] = round(max_c / min_c, 4) if min_c > 0 else float("inf")

        for cls_idx, cls_name in enumerate(class_names):
            c = counts.get(cls_idx, 0)
            pct = (c / total * 100.0) if total > 0 else 0.0
            rows.append(
                {
                    "split": split_name,
                    "class_id": cls_idx,
                    "class_name": cls_name,
                    "count": c,
                    "percentage": round(pct, 4),
                }
            )

    return {"rows": rows, "imbalance_ratio_by_split": ratios}


# ---------------------------------------------------------------------------
# Full-Split Image Integrity Audit
# ---------------------------------------------------------------------------

def _laplacian_variance(gray_arr) -> float:
    """Estimate image sharpness via variance of discrete 2D Laplacian."""
    if gray_arr.shape[0] < 3 or gray_arr.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * gray_arr[1:-1, 1:-1]
        + gray_arr[:-2, 1:-1]
        + gray_arr[2:, 1:-1]
        + gray_arr[1:-1, :-2]
        + gray_arr[1:-1, 2:]
    )
    return float(np.var(lap))


def inspect_single_image(
    img,
    split: str,
    index: int,
    label: Any,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    min_dim: int = 32,
    max_aspect_ratio: float = 4.0,
    dark_threshold: float = 15.0,
    bright_threshold: float = 245.0,
    blur_threshold: float = 20.0,
    compute_hashes: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Inspect a single dataset record and return (metadata_row, flagged_issue_rows)."""
    issues: List[Dict[str, Any]] = []
    num_classes = len(class_names)

    valid_label = isinstance(label, (int, np.integer) if np is not None else int) and 0 <= int(label) < num_classes
    cls_name = class_names[int(label)] if valid_label else "INVALID"

    if not valid_label:
        issues.append(
            {
                "split": split,
                "index": index,
                "class_name": cls_name,
                "reason": f"invalid_or_missing_label ({label})",
                "recommended_action": "manual_review_or_exclude",
            }
        )

    meta: Dict[str, Any] = {
        "split": split,
        "index": index,
        "label": int(label) if valid_label else -1,
        "class_name": cls_name,
        "mode": None,
        "width": None,
        "height": None,
        "aspect_ratio": None,
        "mean_brightness": None,
        "std_brightness": None,
        "blur_score": None,
        "sha256": None,
        "phash": None,
        "dhash": None,
    }

    if img is None:
        issues.append(
            {
                "split": split,
                "index": index,
                "class_name": cls_name,
                "reason": "missing_or_corrupt_image",
                "recommended_action": "exclude_defective",
            }
        )
        return meta, issues

    try:
        mode = img.mode
        w, h = img.size
        meta["mode"] = mode
        meta["width"] = w
        meta["height"] = h
        aspect = max(w, h) / max(1, min(w, h))
        meta["aspect_ratio"] = round(float(aspect), 3)

        if mode != "RGB":
            issues.append(
                {
                    "split": split,
                    "index": index,
                    "class_name": cls_name,
                    "reason": f"non_rgb_mode ({mode})",
                    "recommended_action": "convert_to_rgb_in_pipeline",
                }
            )
        if min(w, h) < min_dim:
            issues.append(
                {
                    "split": split,
                    "index": index,
                    "class_name": cls_name,
                    "reason": f"tiny_image ({w}x{h})",
                    "recommended_action": "manual_review",
                }
            )
        if aspect > max_aspect_ratio:
            issues.append(
                {
                    "split": split,
                    "index": index,
                    "class_name": cls_name,
                    "reason": f"extreme_aspect_ratio ({aspect:.2f})",
                    "recommended_action": "manual_review",
                }
            )

        if np is not None:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            mean_b = float(np.mean(gray))
            std_b = float(np.std(gray))
            blur = _laplacian_variance(gray)
            meta["mean_brightness"] = round(mean_b, 2)
            meta["std_brightness"] = round(std_b, 2)
            meta["blur_score"] = round(blur, 2)

            if mean_b < dark_threshold:
                issues.append(
                    {
                        "split": split,
                        "index": index,
                        "class_name": cls_name,
                        "reason": f"very_dark (mean={mean_b:.1f})",
                        "recommended_action": "manual_review_keep_if_valid",
                    }
                )
            elif mean_b > bright_threshold:
                issues.append(
                    {
                        "split": split,
                        "index": index,
                        "class_name": cls_name,
                        "reason": f"overexposed (mean={mean_b:.1f})",
                        "recommended_action": "manual_review_keep_if_valid",
                    }
                )
            if std_b < 5.0:
                issues.append(
                    {
                        "split": split,
                        "index": index,
                        "class_name": cls_name,
                        "reason": f"near_constant_image (std={std_b:.1f})",
                        "recommended_action": "manual_review_possible_blank",
                    }
                )
            if blur < blur_threshold:
                issues.append(
                    {
                        "split": split,
                        "index": index,
                        "class_name": cls_name,
                        "reason": f"possible_blur (laplacian_var={blur:.1f})",
                        "recommended_action": "manual_review_keep_if_realistic",
                    }
                )

        if compute_hashes:
            meta["sha256"] = compute_image_sha256(img)
            meta["phash"] = hash_to_hex(compute_phash(img))
            meta["dhash"] = hash_to_hex(compute_dhash(img))

    except Exception as exc:
        issues.append(
            {
                "split": split,
                "index": index,
                "class_name": cls_name,
                "reason": f"unreadable_image ({type(exc).__name__}: {exc})",
                "recommended_action": "exclude_defective",
            }
        )

    return meta, issues


def audit_hf_dataset(
    hf_dataset_dict,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    splits: Sequence[str] = ("train", "validation", "test"),
    compute_hashes: bool = True,
    max_samples_per_split: Optional[int] = None,
) -> Dict[str, Any]:
    """Run a complete integrity audit across ALL splits and ALL records.

    Args:
        hf_dataset_dict: Hugging Face DatasetDict with train/validation/test.
        max_samples_per_split: Optional cap for smoke testing only (None = FULL scan).
    """
    all_meta: List[Dict[str, Any]] = []
    all_flags: List[Dict[str, Any]] = []
    labels_by_split: Dict[str, List[int]] = {}
    source_counts: List[Dict[str, Any]] = []
    context_counts: List[Dict[str, Any]] = []
    summary_by_split: Dict[str, Dict[str, Any]] = {}

    for split_name in splits:
        if split_name not in hf_dataset_dict:
            continue
        ds = hf_dataset_dict[split_name]
        n = len(ds) if max_samples_per_split is None else min(len(ds), max_samples_per_split)
        split_labels = []
        mode_counter: Counter = Counter()
        reason_counter: Counter = Counter()
        src_cls_counter: Counter = Counter()
        ctx_cls_counter: Counter = Counter()
        has_src = "source_dataset" in ds.column_names
        has_ctx = "image_context" in ds.column_names

        for i in range(n):
            item = ds[i]
            img = item.get("image")
            lbl = item.get("label")
            meta, flags = inspect_single_image(
                img=img,
                split=split_name,
                index=i,
                label=lbl,
                class_names=class_names,
                compute_hashes=compute_hashes,
            )
            if has_src:
                src = str(item.get("source_dataset", "unknown"))
                meta["source_dataset"] = src
                src_cls_counter[(src, meta["class_name"])] += 1
            if has_ctx:
                ctx = str(item.get("image_context", "unknown"))
                meta["image_context"] = ctx
                ctx_cls_counter[(ctx, meta["class_name"])] += 1

            all_meta.append(meta)
            all_flags.extend(flags)
            if meta["label"] >= 0:
                split_labels.append(meta["label"])
            if meta["mode"]:
                mode_counter[meta["mode"]] += 1
            for f in flags:
                reason_key = f["reason"].split(" (")[0]
                reason_counter[reason_key] += 1

        labels_by_split[split_name] = split_labels
        for (src, cls_name), cnt in sorted(src_cls_counter.items()):
            source_counts.append(
                {"split": split_name, "source_dataset": src, "class_name": cls_name, "count": cnt}
            )
        for (ctx, cls_name), cnt in sorted(ctx_cls_counter.items()):
            context_counts.append(
                {"split": split_name, "image_context": ctx, "class_name": cls_name, "count": cnt}
            )

        summary_by_split[split_name] = {
            "scanned_images": n,
            "total_images": len(ds),
            "color_modes": dict(mode_counter),
            "flag_counts": dict(reason_counter),
        }

    dist = compute_class_distribution(labels_by_split, class_names=class_names)

    return {
        "summary_by_split": summary_by_split,
        "class_distribution": dist["rows"],
        "imbalance_ratio_by_split": dist["imbalance_ratio_by_split"],
        "source_distribution": source_counts,
        "context_distribution": context_counts,
        "flagged_images": all_flags,
        "metadata_records": all_meta,
    }


# ---------------------------------------------------------------------------
# Exact Duplicate & Near-Duplicate Detection
# ---------------------------------------------------------------------------

def detect_exact_duplicates(metadata_records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group records sharing an identical SHA-256 hash (within or across splits)."""
    by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in metadata_records:
        h = rec.get("sha256")
        if h:
            by_hash[h].append(rec)

    dup_rows: List[Dict[str, Any]] = []
    group_id = 0
    for sha, recs in by_hash.items():
        if len(recs) < 2:
            continue
        group_id += 1
        splits_in_group = sorted({r["split"] for r in recs})
        classes_in_group = sorted({r["class_name"] for r in recs})
        cross_split = len(splits_in_group) > 1
        label_conflict = len(classes_in_group) > 1
        for r in recs:
            dup_rows.append(
                {
                    "group_id": f"exact_{group_id}",
                    "sha256": sha,
                    "split": r["split"],
                    "index": r["index"],
                    "class_name": r["class_name"],
                    "group_size": len(recs),
                    "splits_involved": "|".join(splits_in_group),
                    "cross_split_leakage": cross_split,
                    "label_conflict": label_conflict,
                }
            )
    return dup_rows


def detect_near_duplicates(
    metadata_records: Sequence[Dict[str, Any]],
    hash_field: str = "phash",
    max_hamming_distance: int = 6,
    max_pairs: int = 50000,
) -> List[Dict[str, Any]]:
    """Detect perceptual near-duplicates using multi-index prefix bucketing.

    Using 4x16-bit prefix buckets reduces pairwise comparisons dramatically on ~30k images
    while staying 100% pure Python with zero extra dependencies.
    """
    valid = []
    for rec in metadata_records:
        hx = rec.get(hash_field)
        if not hx:
            continue
        try:
            valid.append((int(hx, 16), rec))
        except ValueError:
            continue

    # Split 64-bit hash into 4 16-bit chunks (exact match on >=1 chunk is guaranteed if dist <= 3;
    # for dist <= 6 we use 8 8-bit chunks so pigeonhole guarantees >= 2 matching chunks).
    n_chunks = 8 if max_hamming_distance <= 7 else 4
    bits_per_chunk = 64 // n_chunks
    mask = (1 << bits_per_chunk) - 1

    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, (h_val, _) in enumerate(valid):
        for c in range(n_chunks):
            chunk = (h_val >> (c * bits_per_chunk)) & mask
            buckets[(c, chunk)].append(idx)

    seen_pairs = set()
    rows: List[Dict[str, Any]] = []

    for bucket_items in buckets.values():
        if len(bucket_items) < 2 or len(bucket_items) > 2000:
            # Skip ultra-dense buckets (e.g., blank white images) to avoid O(n^2) explosion
            continue
        for a_pos in range(len(bucket_items)):
            i = bucket_items[a_pos]
            hi, ri = valid[i]
            for b_pos in range(a_pos + 1, len(bucket_items)):
                j = bucket_items[b_pos]
                pair = (i, j) if i < j else (j, i)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
                hj, rj = valid[j]
                dist = hamming_distance(hi, hj)
                if 0 <= dist <= max_hamming_distance:
                    # Skip exact same SHA-256 (already reported in exact duplicate report)
                    if ri.get("sha256") and ri.get("sha256") == rj.get("sha256"):
                        continue
                    similarity = round(1.0 - (dist / 64.0), 4)
                    rows.append(
                        {
                            "hash_type": hash_field,
                            "hamming_distance": dist,
                            "similarity": similarity,
                            "split_a": ri["split"],
                            "index_a": ri["index"],
                            "class_a": ri["class_name"],
                            "split_b": rj["split"],
                            "index_b": rj["index"],
                            "class_b": rj["class_name"],
                            "cross_split": ri["split"] != rj["split"],
                            "label_conflict": ri["class_name"] != rj["class_name"],
                        }
                    )
                    if len(rows) >= max_pairs:
                        return rows
    return rows


# ---------------------------------------------------------------------------
# Label-Quality Human Review Table
# ---------------------------------------------------------------------------

def build_suspicious_label_report(
    true_labels: Sequence[int],
    pred_probs,
    split_name: str,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    sources: Optional[Sequence[str]] = None,
    high_conf_threshold: float = 0.75,
    max_rows: int = 500,
) -> List[Dict[str, Any]]:
    """Flag high-confidence model disagreements for human label review.

    NOTE: Model predictions are NEVER treated as ground truth! Every flagged row
    includes an empty 'human_review_status' column for manual verification with allowed
    values: correct | suspected_wrong_label | ambiguous | mixed_material | unusable.
    """
    probs = np.asarray(pred_probs, dtype=np.float32)
    y_true = np.asarray(true_labels, dtype=np.int32)
    rows: List[Dict[str, Any]] = []

    for i in range(len(y_true)):
        t = int(y_true[i])
        p_vec = probs[i]
        p_idx = int(np.argmax(p_vec))
        p_conf = float(p_vec[p_idx])
        t_conf = float(p_vec[t])
        if p_idx != t and p_conf >= high_conf_threshold:
            rows.append(
                {
                    "split": split_name,
                    "index": i,
                    "current_label": class_names[t],
                    "model_predicted_label": class_names[p_idx],
                    "model_confidence": round(p_conf, 4),
                    "current_label_prob": round(t_conf, 4),
                    "confidence_gap": round(p_conf - t_conf, 4),
                    "source_dataset": sources[i] if sources is not None else "unknown",
                    "human_review_status": "",
                    "notes": "Review manually: correct | suspected_wrong_label | ambiguous | mixed_material | unusable",
                }
            )

    rows.sort(key=lambda r: r["confidence_gap"], reverse=True)
    return rows[:max_rows]


def save_csv(rows: Sequence[Dict[str, Any]], path: str | Path) -> None:
    """Write a list of dicts to CSV, creating parent directories if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(data: Any, path: str | Path) -> None:
    """Write JSON artifact cleanly."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
