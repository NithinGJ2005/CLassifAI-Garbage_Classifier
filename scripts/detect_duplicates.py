"""CLI script: Exact (SHA-256) and perceptual (pHash/dHash) duplicate detection across splits.

Usage:
    python scripts/detect_duplicates.py --metadata-csv artifacts/audit/image_hashes_metadata.csv --output-dir artifacts/audit
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.dataset_audit import (
    detect_exact_duplicates,
    detect_near_duplicates,
    save_csv,
    save_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Detect exact and near-duplicate images across splits.")
    parser.add_argument("--metadata-csv", required=True, help="Path to image_hashes_metadata.csv from audit_dataset.py.")
    parser.add_argument("--output-dir", default="artifacts/audit", help="Output directory.")
    parser.add_argument("--phash-threshold", type=int, default=6, help="Max Hamming distance for pHash near-duplicates.")
    parser.add_argument("--dhash-threshold", type=int, default=6, help="Max Hamming distance for dHash near-duplicates.")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(args.metadata_csv, "r", encoding="utf-8") as f:
        records = list(csv.DictReader(f))

    exact_dups = detect_exact_duplicates(records)
    near_phash = detect_near_duplicates(records, hash_field="phash", max_hamming_distance=args.phash_threshold)
    near_dhash = detect_near_duplicates(records, hash_field="dhash", max_hamming_distance=args.dhash_threshold)
    near_all = near_phash + near_dhash

    save_csv(exact_dups, out / "duplicate_report.csv")
    save_csv(near_all, out / "near_duplicate_report.csv")
    save_json(
        {
            "exact_duplicate_rows": len(exact_dups),
            "exact_cross_split_rows": sum(1 for r in exact_dups if r["cross_split_leakage"]),
            "near_duplicate_phash_pairs": len(near_phash),
            "near_duplicate_dhash_pairs": len(near_dhash),
            "phash_threshold": args.phash_threshold,
            "dhash_threshold": args.dhash_threshold,
        },
        out / "duplicate_summary.json",
    )
    print(f"Duplicate detection complete! Saved to {out}")


if __name__ == "__main__":
    main()
