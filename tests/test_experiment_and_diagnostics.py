"""Unit tests for experiment selection, bias-variance analysis, and notebook v2 completeness."""

import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation.error_analysis import analyze_training_history
from src.training.experiment_manager import ExperimentRecord, ExperimentTracker


class TestExperimentAndDiagnostics(unittest.TestCase):

    def test_bias_variance_detects_dead_epochs(self):
        history = {
            "loss": [0.97, 0.0, 0.78, 0.0, 0.55, 0.0],
            "val_loss": [0.65, 0.65, 0.56, 0.56, 0.49, 0.49],
            "accuracy": [0.64, 0.0, 0.72, 0.0, 0.80, 0.0],
            "val_accuracy": [0.77, 0.77, 0.80, 0.80, 0.83, 0.83],
        }
        report = analyze_training_history(history)
        self.assertEqual(report["dead_epochs"], [2, 4, 6])
        self.assertEqual(report["valid_epochs"], 3)
        self.assertEqual(report["best_val_loss_epoch"], 5)
        self.assertIn("WARNING", report["interpretation"])

    def test_bias_variance_detects_overfitting(self):
        history = {
            "loss": [0.80, 0.50, 0.30, 0.15, 0.08],
            "val_loss": [0.70, 0.55, 0.52, 0.65, 0.82],
            "accuracy": [0.70, 0.82, 0.89, 0.95, 0.98],
            "val_accuracy": [0.72, 0.81, 0.82, 0.80, 0.78],
        }
        report = analyze_training_history(history)
        self.assertEqual(report["diagnosis"], "likely_overfitting_high_variance")
        self.assertEqual(report["overfit_onset_epoch"], 4)

    def test_experiment_tracker_saves_and_selects_best(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracker = ExperimentTracker(tmp)
            tracker.log(
                ExperimentRecord(
                    experiment_id="exp_a",
                    description="baseline",
                    best_val_macro_f1=0.830,
                    best_val_balanced_accuracy=0.831,
                    min_class_val_recall=0.740,
                    best_val_loss=0.490,
                    train_val_acc_gap=0.04,
                )
            )
            tracker.log(
                ExperimentRecord(
                    experiment_id="exp_b",
                    description="improved",
                    best_val_macro_f1=0.855,
                    best_val_balanced_accuracy=0.856,
                    min_class_val_recall=0.790,
                    best_val_loss=0.440,
                    train_val_acc_gap=0.03,
                )
            )
            best = tracker.select_best_experiment()
            self.assertEqual(best.experiment_id, "exp_b")
            self.assertTrue((Path(tmp) / "experiment_results.csv").exists())
            self.assertTrue((Path(tmp) / "experiment_configurations.json").exists())

    def test_notebook_v2_sections_valid(self):
        nb_path = Path("notebooks/ClassifAI_MobileNetV2_Colab.ipynb")
        self.assertTrue(nb_path.exists())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        all_code = "\n".join(
            "".join(c.get("source", [])) for c in data["cells"] if c.get("cell_type") == "code"
        )
        for token in (
            "TrashBusters/combined",
            "audit_hf_dataset",
            "detect_exact_duplicates",
            "detect_near_duplicates",
            "build_suspicious_label_report",
            "repeat=True",
            "ExperimentTracker",
            "analyze_training_history",
            "fit_temperature_scaling",
            "evaluate_robustness",
            "build_misclassification_report",
            "model_metadata.json",
            "garbage_classifier.keras",
            "classifai_trained_artifacts",
        ):
            self.assertIn(token, all_code, f"Missing expected notebook symbol: {token}")


if __name__ == "__main__":
    unittest.main()
