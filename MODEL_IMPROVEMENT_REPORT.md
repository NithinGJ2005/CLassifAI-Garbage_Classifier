# ClassifAI V2 Model Improvement Report

**Status:** **Completed, Verified & Integrated** as the default ClassifAI model (`exp05_moderate_aug_top40_smooth`).  
**Training Environment:** Kaggle GPU (fast RAM-cached `uint8` pipeline with GPU-side augmentation wrapper exporting clean `core_model`).  
**Dataset:** [`TrashBusters/combined`](https://huggingface.co/datasets/TrashBusters/combined) (20,894 train / 4,477 validation / 4,478 official test; **3,278 strictly deduplicated unseen test images**).

---

## 1. Executive Summary — Official vs. Strictly Deduplicated Results

Our full SHA-256 audit discovered **1,200 / 4,478 (26.8%) exact train↔test duplicate images** (and **1,143 / 4,477, 25.5% train↔val duplicates**) in `TrashBusters/combined`. Both benchmarks are reported strictly separately below:

| Metric | Legacy V1 Baseline (Official, n=4,478) | **V2 Official Test (n=4,478)** | **V2 vs V1 Delta** | **V2 Deduplicated Unseen (n=3,278)** |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 82.67% | **90.80%** | **+8.13 pp** | **87.74%** |
| **Balanced Accuracy** | 82.70% | **90.82%** | **+8.12 pp** | **88.19%** |
| **Macro Precision** | 0.8267 | **0.9077** | **+0.0810** | **0.8778** |
| **Macro Recall** | 0.8270 | **0.9082** | **+0.0812** | **0.8819** |
| **Macro F1-Score** | 0.8264 | **0.9079** | **+0.0815** | **0.8797** |
| **Weighted F1-Score** | 0.8262 | **0.9077** | **+0.0815** | **0.8771** |
| **Log Loss** | 0.5003 | **0.2978** | **−40.5%** | **0.3757** |
| **Test ECE (uncalibrated / T=0.8)** | — | **0.0319 / 0.0091** | — | — |
| **Model File Size** | ~24.5 MB (old `.keras`) | **10.43 MB** | **−57%** | **10.43 MB** |
| **Batch / Single Latency** | 6.84 ms/img | **5.60 ms (batch 32) / 144.79 ms (single eager)** | — | — |

### Per-Class Recall Improvements

| Class | V1 Official Recall | **V2 Official Recall** | **Gain** | V2 Official F1 | **V2 Dedup Unseen Recall** | Dedup Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardboard** | 88.60% | **95.19%** | **+6.59 pp** | 0.9371 | 91.46% | 410 |
| **Glass** | 85.07% | **94.40%** | **+9.33 pp** | 0.9427 | 90.32% | 403 |
| **Metal** | 87.60% | **94.00%** | **+6.40 pp** | 0.9319 | 92.32% | 547 |
| **Paper** | 78.40% | **85.87%** | **+7.47 pp** | 0.8720 | 83.06% | 614 |
| **Plastic** | 73.60% | **85.87%** | **+12.27 pp** | 0.8627 | 83.65% | 636 |
| **Trash** | 82.93% | **89.60%** | **+6.67 pp** | 0.9008 | 88.32% | 668 |

**Major Confusion Reductions (Official Test):**
- **Glass → Metal:** `60 (8.0%)` → **`11 (1.5%)`**
- **Paper → Cardboard:** `62 (8.3%)` → **`34 (4.5%)`**
- **Plastic → Glass / Metal / Paper / Trash:** `50 / 47 / 45 / 42` → **`23 / 17 / 32 / 25`**

---

## 2. Winning Model Architecture & Configuration (`exp05_moderate_aug_top40_smooth`)

- **Architecture:** `MobileNetV2` (ImageNet pretrained, `224 × 224 × 3`, `10.43 MB`) → `GlobalAveragePooling2D` → `Dense(256, relu, L2=1e-4)` → `Dropout(0.4)` → `Dense(6, softmax)`
- **Phase 1 (Frozen Backbone):** 20 epochs, Adam `lr=1e-3`, CosineDecay
- **Phase 2 (Fine-Tuning):** 15 epochs, top **40 layers unfrozen** (26 trainable backbone layers; **all 52 BatchNormalization layers frozen**), `1,992,838` trainable parameters, Adam `lr=3e-5`, CosineDecay
- **Loss Function:** Categorical Cross-Entropy with **Label Smoothing `0.05`**
- **Augmentation (`moderate`, `[0, 255]` GPU space):** Horizontal flip, rotation `±15.1°` (`0.042`), zoom `±10%`, translation `±6%`, contrast `±12%`, brightness `±10%`
- **Production Confidence Threshold:** **`65.0%`** (`94.82%` accepted accuracy, `8.95%` flagged uncertain, FRR `4.92%`; auto-rule suggested `40.0%`, overridden to `65.0%` for safer real-world warnings)

---

## 3. All 6 Controlled Experiments (Validation Metrics Only — Test Set Untouched)

| Experiment ID | Aug | FT Layers | LR P2 | Dropout / L2 | Loss | Val Loss | Val Acc | Val Macro-F1 | Min Class Rec | Train−Val Gap | Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp01_fixed_baseline_aug_base` | baseline | 30 | `1e-5` | 0.5 / 0 | sparse CE | 0.3557 | 88.92% | 0.8891 | 82.53% | +4.38 pp | 32.2 min |
| `exp02_moderate_aug_top30` | moderate | 30 | `1e-5` | 0.5 / 0 | sparse CE | 0.3550 | 89.41% | 0.8944 | 84.40% | +5.39 pp | 30.4 min |
| `exp03_diverse_aug_top30` | diverse | 30 | `1e-5` | 0.5 / 0 | sparse CE | 0.4020 | 87.11% | 0.8714 | 81.60% | +5.74 pp | 40.7 min |
| `exp04_moderate_aug_top50_lr5e5` | moderate | 50 | `5e-5` | 0.4 / `1e-4` | sparse CE | 0.3784 | 90.75% | 0.9074 | 84.00% | +7.53 pp | 31.0 min |
| **`exp05_moderate_aug_top40_smooth`** | **moderate** | **40** | **`3e-5`** | **0.4 / `1e-4`** | **smooth 0.05** | **0.5446** | **91.13%** | **0.9111** | **84.13%** | **+7.68 pp** | **39.7 min** |
| `exp06_moderate_aug_top40_focal` | moderate | 40 | `3e-5` | 0.4 / `1e-4` | focal γ=1.5 | 0.2475 | 90.53% | 0.9053 | 84.80% | +7.77 pp | 39.9 min |

*Key finding:* **`exp03` (diverse aug)** performed **worse** than `moderate` (`-2.30 pp` Macro-F1), showing that saturation jitter, Gaussian noise, and random erasing degraded fine material cues (glass/paper).

---

## 4. Source-Wise Performance & Controlled Robustness

### Source-Wise Official Test Breakdown
| `source_dataset` | Images | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: |
| `trashnet` | 269 | 94.05% | 0.8921 |
| `garbage_dataset` | 808 | 92.95% | 0.9191 |
| `household_garbage` | 1,608 | 90.36% | 0.9020 |
| `tricascade` | 1,793 | 89.74% | 0.8869 |

### Robustness Evaluation (n=500 Sampled Test Images)
| Perturbation | Accuracy | Delta vs Clean | Macro-F1 |
| :--- | :---: | :---: | :---: |
| `clean` | 92.00% | 0.00 pp | 0.9209 |
| `low_contrast_0.70` | 92.20% | +0.20 pp | 0.9228 |
| `low_brightness_0.65` | 91.40% | −0.60 pp | 0.9134 |
| `high_contrast_1.35` | 90.80% | −1.20 pp | 0.9082 |
| `jpeg_q30` | 90.60% | −1.40 pp | 0.9067 |
| `rotation_15deg` | 89.40% | −2.60 pp | 0.8967 |
| `low_res_96px` | 89.20% | −2.80 pp | 0.8914 |
| `mild_blur_r1.5` | 88.60% | −3.40 pp | 0.8862 |
| `center_occlusion_25pct` | 86.80% | −5.20 pp | 0.8691 |
| `mild_noise_std10` | 86.60% | −5.40 pp | 0.8687 |
| **`high_brightness_1.35`** | **85.20%** | **−6.80 pp** | **0.8548** |

---

## 5. Known Limitations & Recommended Next Steps

1. **Train−Val Gap (`+7.68 pp`):** `exp05` reached `98.81%` train accuracy vs `91.13%` val accuracy (zero dead epochs, smooth val loss decrease through epoch 34). Mild variance remains — multi-seed verification and group-aware splitting are recommended for future iterations.
2. **Dataset Cross-Split Leakage:** `TrashBusters/combined` contains 1,200 exact train↔test overlaps (26.8%). Always report **both** official and deduplicated unseen metrics.
3. **High-Brightness Sensitivity (`−6.80 pp`):** Overexposed images show the largest robustness drop.
4. **Hardest Class Pairs:** Paper↔Cardboard (`34` Paper→Cardboard) and Plastic↔Paper/Trash remain the primary residual errors.
5. **External Real-World Challenge Set:** Still recommended as a separate out-of-distribution benchmark alongside OOD non-waste rejection testing.
