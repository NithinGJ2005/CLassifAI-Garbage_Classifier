"""CLI script: Generate human-review CSV for suspected label errors using model disagreement.

Never modifies labels automatically or treats model predictions as ground truth.

Usage:
    python scripts/inspect_labels.py --model artifacts/models/garbage_classifier.keras --split validation --output-dir artifacts/audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_audit import build_suspicious_label_report, save_csv
from src.data.dataset_loader import compute_steps, create_tf_dataset_from_hf
from src.data.preprocessing import DEFAULT_CLASS_NAMES, DEFAULT_IMAGE_SIZE


def parse_args():
    parser = argparse.ArgumentParser(description="Flag high-confidence model disagreements for human label review.")
    parser.add_argument("--model", required=True, help="Path to trained .keras or .h5 model.")
    parser.add_argument("--dataset", default="TrashBusters/combined", help="Hugging Face dataset ID.")
    parser.add_argument("--split", default="validation", choices=["train", "validation"], help="Split to inspect (never use test for tuning).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--conf-threshold", type=float, default=0.75)
    parser.add_argument("--output-dir", default="artifacts/audit")
    return parser.parse_args()


def main():
    args = parse_args()
    import tensorflow as tf
    from datasets import load_dataset

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.dataset)[args.split]
    tf_ds = create_tf_dataset_from_hf(ds, batch_size=args.batch_size, image_size=DEFAULT_IMAGE_SIZE, is_training=False)
    steps = compute_steps(len(ds), args.batch_size)

    model = tf.keras.models.load_model(args.model, compile=False)
    probs_list, labels_list = [], []
    for x_b, y_b in tf_ds.take(steps):
        probs_list.append(model.predict(x_b, verbose=0))
        labels_list.extend(y_b.numpy().tolist())

    probs = np.vstack(probs_list)
    sources = list(ds["source_dataset"]) if "source_dataset" in ds.column_names else None
    rows = build_suspicious_label_report(
        true_labels=labels_list,
        pred_probs=probs,
        split_name=args.split,
        class_names=DEFAULT_CLASS_NAMES,
        sources=sources,
        high_conf_threshold=args.conf_threshold,
    )
    save_csv(rows, out / "suspicious_labels.csv")
    print(f"Flagged {len(rows)} suspicious examples for manual human review -> {out / 'suspicious_labels.csv'}")


if __name__ == "__main__":
    main()
