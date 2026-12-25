# ClassifAI Technical Audit Report

**Audit Date:** 2026-12-24  
**Repository:** `NithinGJ2005/CLassifAI-Garbage_Classifier`  
**Primary Dataset:** [`TrashBusters/combined`](https://huggingface.co/datasets/TrashBusters/combined) (20,894 train / 4,477 validation / 4,478 test)  
**Baseline Model:** MobileNetV2 (ImageNet weights, Phase 2 Fine-Tuned Top 30 Layers)  
**Status:** Audit complete, fixes implemented, **V2 Kaggle training completed & integrated (`exp05_moderate_aug_top40_smooth`)**.  
- **Previous V1 Official Test:** `82.67%` accuracy / `0.8264` Macro-F1  
- **New V2 Official Test (n=4,478):** **`90.80%`** accuracy / **`0.9079`** Macro-F1 (`+8.13 pp`)  
- **New V2 Deduplicated Unseen Test (n=3,278):** **`87.74%`** accuracy / **`0.8797`** Macro-F1  
- **Confirmed Cross-Split Leakage (Full 29,849-Image Audit):** `1,143 / 4,477` (`25.5%`) validation and `1,200 / 4,478` (`26.8%`) test images are exact SHA-256 duplicates of training images. See [MODEL_IMPROVEMENT_REPORT.md](MODEL_IMPROVEMENT_REPORT.md) for full V2 results.

---

## Executive Summary

The existing ClassifAI repository has a clean Streamlit application, correct class taxonomy ordering, proper single-pass MobileNetV2 normalization in `app.py`, and solid held-out test reporting. However, auditing the training notebook (`notebooks/ClassifAI_MobileNetV2_Colab.ipynb`) and saved training artifacts (`artifacts/models/training_history.csv`, `training_curves.png`, `confusion_matrix.png`) revealed **three critical pipeline defects** that directly suppressed baseline performance and masked the true model behavior:

1. **Critical Bug — Generator Exhaustion Skipped Every Even Epoch:**  
   In `training_history.csv`, **every even epoch (2, 4, 6, ..., 24) recorded `loss = 0.0`, `accuracy = 0.0`, and identical `val_loss`/`val_accuracy` to the prior odd epoch.** Because `tf.data.Dataset.from_generator(...)` was passed to `model.fit(..., steps_per_epoch=...)` without `.repeat()`, Keras exhausted the generator on odd epochs and received zero batches on even epochs. Worse, `EarlyStopping(patience=3)` counted those dead even epochs, **terminating Phase 2 fine-tuning after only 2 actual training epochs** (epochs 21 and 23).
2. **Augmentation Applied After `preprocess_input`:**  
   In Step 3.2 of the notebook, `preprocess_input` scaled images to `[-1, 1]` **before** applying `data_augmentation`. Keras contrast/brightness/geometric layers expect `[0, 255]` (or `[0, 1]` with explicit `value_range`), causing distorted fill values (0 becomes mid-gray in `[-1, 1]`) and inconsistent intensity augmentation.
3. **Documentation vs. Code Mismatch on Rotation Range:**  
   `TRAINING_IN_COLAB.md` claimed `RandomRotation(0.08)` corresponds to `±15°`. In Keras, `RandomRotation(factor)` uses a fraction of **360°**, so `0.08 × 360° = ±28.8°` (nearly double the intended range!).

---

## Baseline Metrics (Verified from `artifacts/models/test_metrics.json`)

| Metric | Baseline Value |
| :--- | :---: |
| Test Accuracy | 82.67% |
| Balanced Accuracy | 82.70% |
| Macro Precision | 0.8267 |
| Macro Recall | 0.8270 |
| Macro F1-Score | 0.8264 |
| Weighted F1-Score | 0.8262 |
| Test Loss | 0.5003 |
| Average Inference Latency | 6.84 ms / image |

### Per-Class Baseline Recall & Actual Confusion Patterns (from `confusion_matrix.png`)

| Class | Precision | Recall | F1-Score | Support | Biggest Off-Diagonal Confusions (Test Counts) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Cardboard** | 86.11% | **88.60%** | 0.8734 | 728 | → Paper: **47** (6.5%), → Trash: 17 (2.3%) |
| **Glass** | 86.68% | **85.07%** | 0.8587 | 750 | → Metal: **60** (8.0%), → Plastic: **34** (4.5%) |
| **Metal** | 80.51% | **87.60%** | 0.8391 | 750 | → Glass: 24 (3.2%), → Paper: 24 (3.2%), → Plastic: 23 (3.1%) |
| **Paper** | 79.35% | **78.40%** | 0.7887 | 750 | → Cardboard: **62** (8.3%), → Plastic: **46** (6.1%), → Trash: 27 (3.6%) |
| **Plastic** | 78.86% | **73.60%** | 0.7614 | 750 | → Glass: **50** (6.7%), → Metal: **47** (6.3%), → Paper: **45** (6.0%), → Trash: **42** (5.6%) |
| **Trash** | 84.51% | **82.93%** | 0.8371 | 750 | → Plastic: **38** (5.1%), → Paper: **32** (4.3%), → Metal: 22 (2.9%), → Cardboard: 21 (2.8%) |

**Key Diagnostic Insight:**  
- **Plastic (73.60% recall)** is NOT only confused with Trash — its errors are spread almost uniformly across **Glass (50), Metal (47), Paper (45), and Trash (42)**. This strongly indicates specular reflection, transparency, printed packaging, and insufficiently fine-tuned upper backbone features.
- **Paper ↔ Cardboard** is the single largest symmetric error pair (**62 + 47 = 109 misclassified images**).
- **Glass → Metal (60 errors)** is the second largest single-direction confusion (likely reflective surfaces / bottles / cans).

---

## 1. What Is Already Implemented Correctly

- Strict immutable 6-class taxonomy: `["cardboard", "glass", "metal", "paper", "plastic", "trash"]`.
- Single-pass MobileNetV2 preprocessing (`RGB` → `224×224` → `[-1, 1]`) in `app.py` with no double normalization.
- Two-phase transfer learning structure (frozen backbone → fine-tuning upper layers with BatchNormalization kept frozen).
- Held-out test split kept separate from training and validation in the evaluation script.
- Model resolution hierarchy (`garbage_classifier.keras` → `garbage_classifier.h5` fallback → clean missing-model warning).
- Streamlit UI dark mode, carbon-footprint awareness, SDG badges, and interactive low-confidence slider.
- Basic unit tests covering preprocessing, class mapping, model resolution, and notebook JSON validity.

---

## 2. What Is Missing

- **Full-dataset integrity audit** (baseline only checked the first 1,000 samples per split, missing ~95% of train and ~78% of val/test).
- **Robust duplicate & near-duplicate detection** (only MD5 on 32×32 grayscale over 3,000 train vs 1,000 val/test; no SHA-256, pHash, dHash, similarity thresholds, or grouping).
- **Source & context bias analysis** (`source_dataset` × class distribution, `image_context` distribution, group-aware split check).
- **Label-quality audit** (human-review CSV, contact sheet, model-disagreement flagging).
- **Bias-variance diagnostics** (automated dead-epoch check, generalization gap for loss/acc/macro-F1, LR history logging, overfitting onset detection).
- **Reproducible experiment management** (`experiment_results.csv`, `experiment_configurations.json`, staged ablation comparisons, multi-seed support).
- **Advanced evaluation** (calibration ECE/Brier/reliability diagram, temperature scaling, controlled robustness perturbations, OOD/unknown-image rejection analysis, external real-world challenge benchmark).
- **Complete artifact export** (`model_metadata.json`, `normalized_confusion_matrix.png`, `misclassified_samples.csv`, `misclassification_contact_sheet.png`, `calibration_report.json`, `robustness_report.csv`, `source_wise_evaluation.csv`).

---

## 3. Root Causes of Current Accuracy Limitations

1. **Broken training loop (every even epoch empty)** — halved effective training and prematurely aborted Phase 2 fine-tuning after only 2 real updates.
2. **Post-preprocessing augmentation** — distorted pixel-space augmentations applied after scaling to `[-1, 1]`.
3. **Excessive rotation (`±28.8°` instead of `±15°`)** — `RandomRotation(0.08)` creates unnecessary geometric distortion relative to the documented intent.
4. **No validation-calibrated fine-tuning depth or LR search** — only Top 30 layers at `1e-5` for 2 real epochs were tested.
5. **No label smoothing / regularization ablation** — hard one-hot targets on noisy web-scraped multi-source datasets can produce overconfident errors on ambiguous Plastic/Paper/Trash boundaries.
6. **No per-epoch validation macro-F1 or LR tracking** — early stopping monitored only `val_loss` without observing class-balanced F1.

---

## 4. Causes of Poor Performance on Plastic & Paper

- **Class imbalance is NOT the cause:** The dataset is nearly perfectly balanced (Cardboard test support 728 vs. 750 for all other classes; imbalance ratio ≈ 1.03).
- **Plastic (73.60% recall):** Visually overlaps with transparent Glass (50 errors), shiny/reflective Metal (47 errors), printed Paper packaging (45 errors), and mixed Trash (42 errors). Needs well-trained upper convolutional texture/reflection features, realistic brightness/contrast/color augmentation, and label-noise inspection.
- **Paper (78.40% recall):** Strongly confused with Cardboard (62 errors) due to brown/kraft paper, folded cartons, and similar flat cellulose textures. Needs proper texture-preserving augmentation and optionally checking whether higher resolution (e.g., 256×256) helps resolve surface grain.

---

## 5. Underfitting vs. Overfitting Diagnosis (Actual Odd Epochs Only)

Ignoring the broken zero-loss even epochs in `training_history.csv`:

| Phase | Real Epoch | Train Loss | Val Loss | Train Acc | Val Acc | Acc Gap (Train − Val) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Phase 1 | 1 | 0.9791 | 0.6493 | 64.17% | 76.93% | −12.76% |
| Phase 1 | 5 | 0.7257 | 0.5354 | 73.73% | 80.88% | −7.15% |
| Phase 1 | 13 | 0.5506 | 0.4871 | 80.72% | 83.05% | −2.33% |
| Phase 1 | 19 | 0.5059 | 0.4915 | 82.14% | 82.82% | −0.68% |
| Phase 2 | 21 (FT #1) | 0.5155 | **0.4736** | 81.43% | **83.92%** | −2.49% |
| Phase 2 | 23 (FT #2) | 0.4795 | 0.4948 | 83.08% | 83.34% | −0.26% |

**Diagnosis: Mild Underfitting (High Bias, Not High Variance).**  
- Validation accuracy was still equal to or slightly higher than training accuracy (Dropout 0.5 + augmentation active during training).
- No large positive train−val gap developed.
- Phase 2 fine-tuning improved validation accuracy from 82.82% → 83.92% on its **very first real epoch** before being cut short by the dead-epoch bug.

---

## 6. Potential Dataset Quality Problems to Verify in Colab

Because full image scanning requires downloading `TrashBusters/combined` in Colab, the following **must** be executed and reviewed before finalizing training:

- Full integrity scan of all 29,849 images (corrupt/unreadable, tiny dimensions, extreme aspect ratios, grayscale/RGBA/CMYK, dark/overexposed, blurry).
- Exact SHA-256 and perceptual pHash/dHash duplicate detection across **all** `train ↔ val`, `train ↔ test`, and `val ↔ test` pairs.
- `source_dataset` and `image_context` distribution per class (detecting background/source shortcut risk).
- Suspicious label human-review CSV focusing on Plastic↔Glass/Metal/Trash and Paper↔Cardboard boundaries.

---

## 7. Prioritized Changes by Expected Impact

| Priority | Change | Expected Impact | Risk |
| :---: | :--- | :--- | :---: |
| **P0** | Fix `from_generator` `.repeat()` bug so every epoch trains cleanly and Phase 2 runs properly | **Very High** (unlocks full training & fine-tuning) | None (pure bug fix) |
| **P0** | Move augmentation BEFORE `preprocess_input` in `[0, 255]` space; fix `RandomRotation` documentation & factor | **High** (eliminates distorted pixel/fill augmentation) | Low |
| **P1** | Staged Phase 2 fine-tuning depth (20 / 30 / 50 layers), LR (`1e-4`, `1e-5`, `5e-6`), and Cosine/Plateau scheduler experiments | **High** (targets underfitting on Plastic & Paper) | Low |
| **P1** | Full-dataset audit (all 29,849 images), SHA-256/pHash/dHash duplicate detection, source-wise & label-quality audit | **High** (trustworthy evaluation & leakage control) | Low |
| **P1** | Controlled augmentation & regularization ablations (Dropout, L2 weight decay, Label Smoothing, Focal Loss) | **Medium–High** (improves calibration & Plastic/Paper F1) | Low |
| **P2** | Bias-variance diagnostics, macro-F1 epoch logging, experiment tracker, multi-seed stability check | **Medium** (prevents overfitting & improves rigor) | None |
| **P2** | Confidence calibration (ECE, Brier, temperature scaling), robustness suite, OOD rejection & external challenge pipeline | **Medium** (improves real-world reliability) | None |
| **P3** | Optional higher input resolution (e.g., 256×256) benchmark | **Low–Medium** (may help Paper vs Cardboard grain) | Medium (VRAM/latency) |
