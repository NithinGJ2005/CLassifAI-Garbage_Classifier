"""Unit tests for dataset quality audit, hashing, duplicate detection, and augmentation presets."""

import unittest

from src.data.augmentation import (
    AUGMENTATION_PRESETS,
    get_augmentation_config,
    rotation_factor_to_degrees,
)
from src.data.dataset_audit import (
    compute_class_distribution,
    compute_sha256_bytes,
    detect_exact_duplicates,
    detect_near_duplicates,
    hamming_distance,
    hash_to_hex,
)
from src.data.dataset_loader import compute_steps
from src.data.preprocessing import DEFAULT_CLASS_NAMES, load_class_names


class TestDatasetAuditAndHelpers(unittest.TestCase):

    def test_rotation_factor_to_degrees(self):
        self.assertAlmostEqual(rotation_factor_to_degrees(0.08), 28.8, places=1)
        self.assertAlmostEqual(rotation_factor_to_degrees(0.042), 15.12, places=1)

    def test_augmentation_presets_valid(self):
        for name in ("none", "baseline", "moderate", "diverse"):
            cfg = get_augmentation_config(name)
            self.assertIn("rotation_factor", cfg)
            self.assertIn("brightness_factor", cfg)
        self.assertIn("moderate", AUGMENTATION_PRESETS)

    def test_compute_steps_ceiling(self):
        self.assertEqual(compute_steps(20894, 32), 653)
        self.assertEqual(compute_steps(64, 32), 2)
        with self.assertRaises(ValueError):
            compute_steps(0, 32)

    def test_default_class_names_order(self):
        self.assertEqual(
            load_class_names("non_existent_path.json"),
            ["cardboard", "glass", "metal", "paper", "plastic", "trash"],
        )
        self.assertEqual(len(DEFAULT_CLASS_NAMES), 6)

    def test_sha256_and_hamming(self):
        h1 = compute_sha256_bytes(b"classifai-sample")
        h2 = compute_sha256_bytes(b"classifai-sample")
        h3 = compute_sha256_bytes(b"classifai-other")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertEqual(hamming_distance(0b1010, 0b1001), 2)
        self.assertEqual(hash_to_hex(0x00FF, width=4), "00ff")

    def test_class_distribution_and_imbalance_ratio(self):
        labels = {
            "train": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            "validation": [0, 1, 1, 2, 3, 4, 5],
        }
        res = compute_class_distribution(labels, DEFAULT_CLASS_NAMES)
        self.assertAlmostEqual(res["imbalance_ratio_by_split"]["train"], 1.0, places=3)
        self.assertAlmostEqual(res["imbalance_ratio_by_split"]["validation"], 2.0, places=3)
        self.assertEqual(len(res["rows"]), 12)

    def test_detect_exact_duplicates_cross_split(self):
        records = [
            {"split": "train", "index": 0, "class_name": "plastic", "sha256": "aaa"},
            {"split": "test", "index": 5, "class_name": "plastic", "sha256": "aaa"},
            {"split": "train", "index": 1, "class_name": "paper", "sha256": "bbb"},
        ]
        dups = detect_exact_duplicates(records)
        self.assertEqual(len(dups), 2)
        self.assertTrue(all(d["cross_split_leakage"] for d in dups))
        self.assertTrue(all(not d["label_conflict"] for d in dups))

    def test_detect_near_duplicates_phash(self):
        h_base = 0x123456789ABCDEF0
        h_near = h_base ^ 0b11  # Hamming distance 2
        h_far = h_base ^ 0xFFFFFFFF00000000
        records = [
            {"split": "train", "index": 0, "class_name": "plastic", "sha256": "s1", "phash": hash_to_hex(h_base)},
            {"split": "val", "index": 3, "class_name": "glass", "sha256": "s2", "phash": hash_to_hex(h_near)},
            {"split": "train", "index": 9, "class_name": "paper", "sha256": "s3", "phash": hash_to_hex(h_far)},
        ]
        near = detect_near_duplicates(records, hash_field="phash", max_hamming_distance=6)
        self.assertEqual(len(near), 1)
        self.assertEqual(near[0]["hamming_distance"], 2)
        self.assertTrue(near[0]["cross_split"])
        self.assertTrue(near[0]["label_conflict"])


if __name__ == "__main__":
    unittest.main()
