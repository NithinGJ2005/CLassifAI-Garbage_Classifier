"""CLI script: Evaluate a trained ClassifAI model on validation/test/challenge splits.

Usage:
    python scripts/evaluate_model.py --model artifacts/models/garbage_classifier.keras --split test --output-dir artifacts/eval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_audit import save_csv, save_json
from src.data.dataset_loader import (
    compute_steps,
    create_tf_dataset_from_hf,
    load_directory_images,
    prepare_batch_from_pil,
)
from src.data.preprocessing import DEFAULT_CLASS_NAMES, DEFAULT_IMAGE_SIZE
from src.evaluation.calibration import (
    compute_ece_and_bins,
    evaluate_rejection_thresholds,
    plot_reliability_diagram,
)
from src.evaluation.metrics import (
    benchmark_inference_latency,
    compute_classification_metrics,
    evaluate_by_source,
    extract_top_confusions,
    plot_confusion_matrices,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ClassifAI model and export full metric artifacts.")
    parser.add_argument("--model", required=True, help="Path to .keras or .h5 model.")
    parser.add_argument("--dataset", default="TrashBusters/combined", help="HF dataset ID.")
    parser.add_argument("--split", default="test", choices=["validation", "test"], help="Official split to evaluate.")
    parser.add_argument("--challenge-dir", default=None, help="Optional external labeled challenge image directory.")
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
    sample_batch = None
    for x_b, y_b in tf_ds.take(steps):
        if sample_batch is None:
            sample_batch = x_b
        probs_list.append(model.predict(x_b, verbose=0))
        y_true.extend(y_b.numpy().tolist())

    probs = np.vstack(probs_list)
    metrics = compute_classification_metrics(y_true, probs, class_names=DEFAULT_CLASS_NAMES)
    metrics["top_confusions"] = extract_top_confusions(metrics["confusion_matrix"], DEFAULT_CLASS_NAMES)
    if sample_batch is not None:
        metrics["latency"] = benchmark_inference_latency(model, sample_batch, model_path=args.model)

    save_json(metrics, out / f"{args.split}_metrics.json")
    plot_confusion_matrices(
        metrics["confusion_matrix"],
        metrics["normalized_confusion_matrix"],
        class_names=DEFAULT_CLASS_NAMES,
        raw_save_path=out / "confusion_matrix.png",
        norm_save_path=out / "normalized_confusion_matrix.png",
    )

    if "source_dataset" in ds.column_names:
        src_rows = evaluate_by_source(y_true, probs, list(ds["source_dataset"]), DEFAULT_CLASS_NAMES)
        save_csv(src_rows, out / "source_wise_evaluation.csv")

    cal = compute_ece_and_bins(y_true, probs)
    rej = evaluate_rejection_thresholds(y_true, probs)
    save_json({"split": args.split, "calibration": cal, "rejection_curve": rej}, out / "calibration_report.json")
    plot_reliability_diagram(cal, save_path=out / "reliability_diagram.png")

    if args.challenge_dir:
        _, ch_labels, ch_imgs = load_directory_images(args.challenge_dir, DEFAULT_CLASS_NAMES, img_size)
        valid_pairs = [(im, lb) for im, lb in zip(ch_imgs, ch_labels) if lb >= 0]
        if valid_pairs:
            x_ch = prepare_batch_from_pil([p[0] for p in valid_pairs], img_size)
            y_ch = [p[1] for p in valid_pairs]
            ch_probs = model.predict(x_ch, batch_size=args.batch_size, verbose=0)
            ch_metrics = compute_classification_metrics(y_ch, ch_probs, DEFAULT_CLASS_NAMES)
            save_json(ch_metrics, out / "external_challenge_metrics.json")

    print(f"Evaluation complete! Results saved to: {out}")


if __name__ == "__main__":
    main()
