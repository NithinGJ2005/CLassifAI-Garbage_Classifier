"""Reproducible experiment tracking, comparison tables, and validation-only model selection."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentRecord:
    experiment_id: str
    description: str
    seed: int = 42
    dataset_version: str = "TrashBusters/combined"
    train_count: int = 0
    val_count: int = 0
    image_size: str = "224x224"
    augmentation_preset: str = "moderate"
    unfreeze_last_n: int = 30
    freeze_bn: bool = True
    trainable_params: int = 0
    optimizer: str = "adam"
    lr_phase1: float = 1e-3
    lr_phase2: float = 1e-5
    scheduler: str = "reduce_on_plateau"
    batch_size: int = 32
    dropout_rate: float = 0.5
    l2_reg: float = 0.0
    loss_type: str = "sparse_ce"
    label_smoothing: float = 0.0
    use_class_weights: bool = False
    epochs_phase1_run: int = 0
    epochs_phase2_run: int = 0
    best_val_loss: float = float("inf")
    best_val_accuracy: float = 0.0
    best_val_macro_f1: float = 0.0
    best_val_balanced_accuracy: float = 0.0
    min_class_val_recall: float = 0.0
    train_val_acc_gap: float = 0.0
    train_val_loss_gap: float = 0.0
    training_time_sec: float = 0.0
    per_class_val_recall: Dict[str, float] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    notes: str = ""


class ExperimentTracker:
    """Tracks training experiments strictly on validation metrics and exports CSV/JSON."""

    def __init__(self, output_dir: str | Path = "colab_artifacts"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.records: List[ExperimentRecord] = []

    def log(self, record: ExperimentRecord) -> None:
        self.records.append(record)
        self.save()

    def save(self) -> None:
        csv_path = self.output_dir / "experiment_results.csv"
        json_path = self.output_dir / "experiment_configurations.json"

        rows = []
        for r in self.records:
            d = asdict(r)
            d["per_class_val_recall"] = json.dumps(d["per_class_val_recall"])
            rows.append(d)

        if rows:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in self.records], f, indent=2)

    def select_best_experiment(self) -> Optional[ExperimentRecord]:
        """Select the best candidate STRICTLY from validation performance.

        Ranking priority:
            1. Higher validation macro-F1 (primary)
            2. Higher validation balanced accuracy
            3. Higher worst-class validation recall
            4. Lower validation loss
            5. Smaller absolute train-val accuracy gap (generalization preference)
        """
        if not self.records:
            return None
        return max(
            self.records,
            key=lambda r: (
                round(r.best_val_macro_f1, 4),
                round(r.best_val_balanced_accuracy, 4),
                round(r.min_class_val_recall, 4),
                -round(r.best_val_loss, 4),
                -round(abs(r.train_val_acc_gap), 4),
            ),
        )

    def summary_rows(self) -> List[Dict[str, Any]]:
        """Return compact dicts suitable for displaying a comparison table."""
        return [
            {
                "exp_id": r.experiment_id,
                "aug": r.augmentation_preset,
                "unfreeze": r.unfreeze_last_n,
                "lr_p2": r.lr_phase2,
                "dropout": r.dropout_rate,
                "loss": r.loss_type,
                "val_f1": round(r.best_val_macro_f1, 4),
                "val_bal_acc": round(r.best_val_balanced_accuracy, 4),
                "val_loss": round(r.best_val_loss, 4),
                "min_cls_rec": round(r.min_class_val_recall, 4),
                "acc_gap": round(r.train_val_acc_gap, 4),
                "time_min": round(r.training_time_sec / 60.0, 2),
            }
            for r in self.records
        ]
