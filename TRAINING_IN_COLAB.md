# 🚀 Training ClassifAI v2 in Google Colab (T4 GPU)

This guide explains how to run the improved, bug-fixed **ClassifAI v2 MobileNetV2** pipeline in Google Colab.

> **Important:** The legacy notebook had a generator-exhaustion bug that skipped every even epoch (`loss=0.0, accuracy=0.0`). ClassifAI v2 fixes this with `repeat=True`, moves augmentation before `preprocess_input`, and adds full 29,849-image auditing, controlled experiments, bias-variance diagnostics, calibration, and robustness testing.

---

## 1. Prerequisites

- Google Colab with **T4 GPU** (`Runtime` → `Change runtime type` → `T4 GPU`).
- Access to the repository's `src/` folder (either by cloning your pushed GitHub repo in Cell 1.3 or uploading `src/` to `/content/src`).
- Optional:
  - `external_challenge/<class_name>/*.jpg` — labeled real-world photos outside TrashBusters for separate challenge benchmarking.
  - `ood_images/*` — non-waste images (animals, people, cars, etc.) for out-of-distribution rejection evaluation.

---

## 2. Notebook Sections (20 Complete Steps)

1. Environment & GPU verification
2. Dataset loading & full taxonomy verification (`TrashBusters/combined`)
3. Complete integrity audit of **all** 29,849 images across `train`, `validation`, and `test`
4. Class, `source_dataset`, and `image_context` visualizations
5. Exact (`SHA-256`) and perceptual (`pHash`, `dHash`) duplicate detection
6. Manual label-quality review workflow (`suspicious_labels.csv`)
7. Fixed `tf.data` pipeline sanity verification (`[-1, 1]` single-pass check)
8. Visual augmentation inspection across all 6 classes
9. Bug-fixed baseline reproduction (`exp01_fixed_baseline_aug_base`)
10. Staged controlled improvement experiments (`exp02`–`exp06` + optional multi-seed check)
11. Bias-variance diagnostics & **validation-only** model selection
12. Validation calibration, temperature scaling, and label-review CSV generation
13. **Single final evaluation** on the untouched official `test` split
14. Separate external real-world challenge set evaluation
15. Controlled robustness evaluation & OOD rejection test
16. Misclassification CSV & visual contact sheet
17. Test calibration verification & reliability diagram
18. Safe export (`garbage_classifier.keras`, `class_names.json`, `model_metadata.json`, `evaluation_summary.md`)
19. Side-by-side comparison vs. legacy baseline (82.67% / 0.8264 Macro-F1)
20. Zip packaging download (`classifai_trained_artifacts.zip`) & optional Google Drive backup

---

## 3. Integrating an Approved Model into Streamlit

Do **not** overwrite the deployed model until you have reviewed the exported reports and verified improvements.

1. Unzip `classifai_trained_artifacts.zip`.
2. Back up the existing `artifacts/models/garbage_classifier.keras` (keep `garbage_classifier.h5` as legacy fallback).
3. Copy the approved files into `artifacts/models/`:
   - `garbage_classifier.keras`
   - `class_names.json`
   - `model_metadata.json` (automatically configures `app.py` input size & calibrated warning threshold)
   - `test_metrics.json`
4. Run unit tests:
   ```bash
   python -m unittest discover tests
   ```
5. Launch Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## 4. Rollback

If you ever need to roll back:
- Restore your backed-up `garbage_classifier.keras`, or rename it so `app.py` automatically falls back to `garbage_classifier.h5`.
