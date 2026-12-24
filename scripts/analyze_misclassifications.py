"""CLI script: Generate detailed misclassification CSV and visual contact sheet.

Usage:
    python scripts/analyze_misclassifications.py --model artifacts/models/garbage_classifier.keras --split test --output-dir artifacts/eval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_audit import save_csv
from src.data.dataset_loader import compute_steps, create_tf_dataset_from_hf
from src.data.preprocessing import DEFAULT_CLASS_NAMES, DEFAULT_IMAGE_SIZE
from src.evaluation.error_analysis import (
    build_misclassification_report,
    save_misclassification_contact_sheet,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze model misclassifications and export contact sheet.")
    parser.add_argument("--model", required=True, help="Path to .keras or .h5 model.")
    parser.add_argument("--dataset", default="TrashBusters/combined")
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", default="artifacts/eval")
    return parser.parse_args()


def main():
    args = parse_args()
    import tensorflow as tf
    from datasets import load_dataset

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    img_size = (args.image_size, args.image_size)

    model = tf.keras.models.load_model(args.model, compile=False)
    ds = load_dataset(args.dataset)[args.split]
    tf_ds = create_tf_dataset_from_hf(ds, batch_size=args.batch_size, image_size=img_size, is_training=False)
    steps = compute_steps(len(ds), args.batch_size)

    probs_list, y_true = [], []
    for x_b, y_b in tf_ds.take(steps):
        probs_list.append(model.predict(x_b, verbose=0))
        y_true.extend(y_b.numpy().tolist())

    probs = np.vstack(probs_list)
    sources = list(ds["source_dataset"]) if "source_dataset" in ds.column_names else None
    rows = build_misclassification_report(y_true, probs, DEFAULT_CLASS_NAMES, sources=sources)
    save_csv(rows, out / "misclassified_samples.csv")

    pil_images = [ds[i]["image"] for i in range(len(ds))]
    save_misclassification_contact_sheet(pil_images, rows, out / "misclassification_contact_sheet.png")
    print(f"Misclassification report saved to: {out}")


if __name__ == "__main__":
    main()
