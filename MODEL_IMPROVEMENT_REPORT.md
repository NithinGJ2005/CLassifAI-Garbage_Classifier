# ClassifAI Model Improvement Report

**Status:** Implementation & pipeline overhaul complete. **Awaiting manual execution in Google Colab (T4 GPU).**  
**Important:** No accuracy improvement is claimed here — baseline metrics remain the only verified training result until you execute the updated Colab notebook and review the exported artifacts.

---

## 1. Baseline Reference (Verified)

Source: `artifacts/models/test_metrics.json` & `artifacts/models/classification_report.csv` (4,478 held-out test images)

| Metric | Baseline Value |
| :--- | :---: |
| Test Accuracy | 82.67% |
| Balanced Accuracy | 82.70% |
| Macro Precision | 0.8267 |
| Macro Recall | 0.8270 |
| Macro F1 | 0.8264 |
| Weighted F1 | 0.8262 |
| Test Loss | 0.5003 |

| Class | Baseline Recall | Support | Primary Confusions |
| :--- | :---: | :---: | :--- |
| Cardboard | 88.60% | 728 | → Paper (47) |
| Glass | 85.07% | 750 | → Metal (60), → Plastic (34) |
| Metal | 87.60% | 750 | → Glass (24), → Paper (24), → Plastic (23) |
| Paper | **78.40%** | 750 | → Cardboard (62), → Plastic (46) |
| Plastic | **73.60%** | 750 | → Glass (50), → Metal (47), → Paper (45), → Trash (42) |
| Trash | 82.93% | 750 | → Plastic (38), → Paper (32) |

---

## 2. Critical Bugs Fixed

1. **Dead Even Epochs in Training Loop (`src/data/dataset_loader.py`):**  
   The legacy notebook passed a non-repeating `tf.data.Dataset.from_generator` to `model.fit(..., steps_per_epoch=...)`. Every even epoch (2, 4, 6, ..., 24) in `training_history.csv` logged `loss=0.0, accuracy=0.0`, halving training and stopping Phase 2 fine-tuning after only 2 actual epochs. Fixed with `repeat=True` and explicit `steps_per_epoch`.
2. **Augmentation Ordering (`src/data/augmentation.py` & `src/data/dataset_loader.py`):**  
   Augmentation now runs strictly in `[0, 255]` float32 space **before** `mobilenet_v2.preprocess_input` (`[-1, 1]`).
3. **Accurate Rotation Factor Mapping:**  
   `RandomRotation(0.08)` in Keras equals `±28.8°`, not `±15°`. The new `"moderate"` preset uses `rotation_factor=0.042` (`±15.1°`).

---

## 3. New Modular Architecture

| Module | Purpose |
| :--- | :--- |
| `src/data/preprocessing.py` | Single source of truth for RGB conversion, resizing, class taxonomy, and single-pass MobileNetV2 normalization |
| `src/data/augmentation.py` | Controlled presets (`none`, `baseline`, `moderate`, `diverse`) + visual grid preview |
| `src/data/dataset_loader.py` | Repeating memory-safe `tf.data` pipeline + external challenge/OOD folder loader |
| `src/data/dataset_audit.py` | Full-split integrity scan, SHA-256/pHash/dHash duplicate detection, source/context bias, suspicious label CSV |
| `src/training/model_builder.py` | Preserved MobileNetV2 + GAP + Dense(256) + Dropout + Softmax(6), L2 reg, Cosine/Plateau LR, CE/Label-Smoothing/Focal Loss |
| `src/training/experiment_manager.py` | Validation-only experiment tracker & selection rubric (`experiment_results.csv`, `experiment_configurations.json`) |
| `src/training/train.py` | Two-phase runner with per-epoch `val_macro_f1` & LR logging + multi-seed aggregation |
| `src/evaluation/metrics.py` | Overall/per-class metrics, FP/FN, confusion matrices, top confused pairs, source breakdown, latency (mean/median/P95) |
| `src/evaluation/calibration.py` | ECE, MCE, Brier score, reliability diagram, validation-only temperature scaling, rejection curves |
| `src/evaluation/robustness.py` | Controlled brightness, contrast, blur, JPEG, resolution, rotation, noise, and occlusion tests |
| `src/evaluation/error_analysis.py` | Bias-variance diagnostics (dead-epoch detector, gap analysis), misclassification CSV & contact sheet |

CLI scripts: `scripts/audit_dataset.py`, `scripts/detect_duplicates.py`, `scripts/inspect_labels.py`, `scripts/evaluate_model.py`, `scripts/analyze_misclassifications.py`.

---

## 4. Planned Staged Experiments (To Execute in Colab)

| Experiment ID | Key Change | Hypothesis |
| :--- | :--- | :--- |
| `exp01_fixed_baseline_aug_base` | Bug-fixed generator + `[0, 255]` baseline aug | Establishes true bug-free baseline |
| `exp02_moderate_aug_top30` | Realistic `±15°` + brightness/contrast | Better reflection & lighting invariance for Plastic |
| `exp03_diverse_aug_top30` | Saturation jitter + mild noise + light erasing | Tests whether stronger diversity reduces cross-source errors |
| `exp04_moderate_aug_top50_lr5e5` | Unfreeze top 50 layers, `lr=5e-5` cosine, dropout 0.4, L2 `1e-4` | Directly addresses baseline mild underfitting |
| `exp05_moderate_aug_top40_smooth` | Label smoothing `0.05`, top 40, `lr=3e-5` cosine | Improves calibration on noisy multi-source boundaries |
| `exp06_moderate_aug_top40_focal` | Sparse focal loss `γ=1.5`, top 40, `lr=3e-5` cosine | Concentrates gradient on hard Plastic/Paper samples |

---

## 5. Next Steps for User

1. Push these updated files (or upload `src/`) to Google Colab with a **T4 GPU**.
2. Execute `notebooks/ClassifAI_MobileNetV2_Colab.ipynb` top-to-bottom.
3. Manually inspect:
   - `dataset_quality_report.json` & `flagged_images.csv`
   - `duplicate_report.csv` & `near_duplicate_report.csv`
   - `suspicious_labels.csv`
   - `experiment_results.csv` & `bias_variance_report.json`
   - `test_metrics.json`, `source_wise_evaluation.csv`, `robustness_report.csv`, `calibration_report.json`
4. Only replace `artifacts/models/garbage_classifier.keras` if the new model outperforms the 82.67% / 0.8264 baseline on validation and final held-out testing without harming other classes.
