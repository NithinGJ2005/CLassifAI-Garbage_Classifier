"""CLI script: Complete dataset integrity, class distribution, source bias, and quality audit.

Usage:
    python scripts/audit_dataset.py --dataset TrashBusters/combined --output-dir artifacts/audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_audit import audit_hf_dataset, save_csv, save_json
from src.data.preprocessing import DEFAULT_CLASS_NAMES


def parse_args():
    parser = argparse.ArgumentParser(description="Run full dataset quality audit on all splits.")
    parser.add_argument("--dataset", default="TrashBusters/combined", help="Hugging Face dataset ID.")
    parser.add_argument("--output-dir", default="artifacts/audit", help="Directory for audit artifacts.")
    parser.add_argument("--no-hashes", action="store_true", help="Skip SHA-256/pHash/dHash calculation.")
    parser.add_argument("--max-per-split", type=int, default=None, help="Optional cap for smoke testing only.")
    return parser.parse_args()


def main():
    args = parse_args()
    from datasets import load_dataset

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset: {args.dataset}")
    ds = load_dataset(args.dataset)
    result = audit_hf_dataset(
        ds,
        class_names=DEFAULT_CLASS_NAMES,
        compute_hashes=not args.no_hashes,
        max_samples_per_split=args.max_per_split,
    )

    save_csv(result["class_distribution"], out / "class_distribution.csv")
    save_csv(result["source_distribution"], out / "source_distribution.csv")
    save_csv(result["context_distribution"], out / "context_distribution.csv")
    save_csv(result["flagged_images"], out / "flagged_images.csv")
    save_json(
        {
            "dataset": args.dataset,
            "summary_by_split": result["summary_by_split"],
            "imbalance_ratio_by_split": result["imbalance_ratio_by_split"],
            "total_flagged_events": len(result["flagged_images"]),
        },
        out / "dataset_quality_report.json",
    )
    if not args.no_hashes:
        save_csv(result["metadata_records"], out / "image_hashes_metadata.csv")

    print(f"Audit complete! Artifacts saved to: {out}")


if __name__ == "__main__":
    main()
