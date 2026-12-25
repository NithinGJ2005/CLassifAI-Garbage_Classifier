# ♻️ClassifAI: Smart Waste Classification System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://garbageclassifier-ai.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![Tests](https://img.shields.io/badge/Tests-Unit%20Suite%20Included-brightgreen.svg)](#running-unit-tests)
[![Accuracy](https://img.shields.io/badge/Official%20Test%20Accuracy-90.80%25-success.svg)](#model-architecture--held-out-benchmark-results)
[![Deduplicated](https://img.shields.io/badge/Dedup%20Unseen%20Accuracy-87.74%25-blue.svg)](#model-architecture--held-out-benchmark-results)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **"Turning Trash into Data for a Greener Planet."**

---

## Overview

**ClassifAI** is a deep-learning-powered web application engineered to automate waste segregation, promote circular economy practices, and raise climate awareness. Built with **Streamlit** and **TensorFlow / Keras**, ClassifAI identifies waste materials from uploaded images and provides actionable, data-backed insights on:

* **Material Classification:** Automatically identifies 6 primary waste streams (**Cardboard**, **Glass**, **Metal**, **Paper**, **Plastic**, **Trash**).
* **Environmental Impact:** Delivers instant **Carbon Footprint** estimates (comparing virgin material extraction vs. recycled processing in $\text{kg CO}_2\text{/kg}$).
* **Sustainability Integration:** Maps classified items to relevant **United Nations Sustainable Development Goals (SDGs)** (SDG 6, 7, 12, 13, 14, 15).
* **Uncertainty Awareness:** Built-in low-confidence detection with an interactive sensitivity slider to flag ambiguous or mixed items for manual verification.

---

## Key Features

* **Real-Time Material Detection:** Upload JPG, JPEG, or PNG images to receive instant predictions.
* **MobileNetV2 Architecture:** Employs an ImageNet-pretrained MobileNetV2 backbone fine-tuned on the harmonized `TrashBusters/combined` dataset (29,849 images).
* **Model Resolution Hierarchy:** Automatically prioritizes modern `.keras` weights (`garbage_classifier.keras`) with a seamless fallback to legacy `.h5` models (`garbage_classifier.h5`).
* **Low-Confidence Warning System:** User-adjustable threshold slider (40%–90%, default 65%) that flags borderline classifications to prevent contamination in recycling streams.
* **In-App Evaluation Dashboard:** Real-time sidebar expander displaying official test accuracy (**90.80%**), strictly deduplicated unseen accuracy (**87.74%**), Macro F1-score (**0.9079**), and batch inference latency (**5.60 ms/image**).
* **Eco & Climate Insights:** Calculates potential CO₂ reductions achieved through recycling each classified material.
* **SDG Visual Mapping:** Visual badges displaying alignment with United Nations Sustainable Development Goals.
* **Modern High-Contrast UI:** Full dark mode with a responsive three-column layout, custom cards, and styled file uploader.

---

## Interface Preview

| **Upload & Classify Interface** | **Results & Eco-Insights** |
|:-------------------------------:|:--------------------------:|
| ![Upload Screen](assets/Screenshot%202026-01-31%20183621.png) | ![Results Screen](assets/Screenshot%202026-01-31%20183720.png) |

---

## Model Architecture & Held-Out Benchmark Results

The production V2 model (**`exp05_moderate_aug_top40_smooth`**) is built on **MobileNetV2** (ImageNet pretrained, `224 × 224 × 3`, **`10.43 MB`** file size) trained on [`TrashBusters/combined`](https://huggingface.co/datasets/TrashBusters/combined) using a bug-fixed two-phase transfer learning pipeline:
1. **Phase 1 (Feature Extraction, 20 epochs):** MobileNetV2 backbone frozen; trained `GAP → Dense(256, relu, L2=1e-4) → Dropout(0.4) → Dense(6, softmax)` with Adam (`lr=1e-3`), CosineDecay, and **Label Smoothing (`0.05`)**.
2. **Phase 2 (Fine-Tuning, 15 epochs):** Unfroze the top **40 layers** with all **52 BatchNormalization layers kept frozen** using Adam (`lr=3e-5`), CosineDecay, and realistic moderate augmentation (`±15.1°` rotation, horizontal flip, zoom `±10%`, translation `±6%`, contrast `±12%`, brightness `±10%` applied in `[0, 255]` space before MobileNetV2 normalization).

> **Data Leakage Transparency:** Our full-dataset SHA-256 audit discovered that **1,200 / 4,478 (26.8%)** official test images (and **1,143 / 4,477, 25.5%** validation images) are exact resized pixel duplicates of training images in `TrashBusters/combined`. Below we report **both** the official test split (for direct comparison against the legacy **82.67%** baseline) **and** a strictly deduplicated unseen subset (**3,278 images** with zero exact train↔test overlap).

### Overall Benchmark Comparison

| Metric | Legacy V1 Baseline (Official, n=4,478) | **ClassifAI V2 (Official, n=4,478)** | **V2 vs V1 Delta** | **ClassifAI V2 (Deduplicated Unseen, n=3,278)** |
| :--- | :---: | :---: | :---: | :---: |
| **Test Accuracy** | 82.67% | **90.80%** | **+8.13 pp** | **87.74%** |
| **Balanced Accuracy** | 82.70% | **90.82%** | **+8.12 pp** | **88.19%** |
| **Macro Precision** | 0.8267 | **0.9077** | **+0.0810** | **0.8778** |
| **Macro Recall** | 0.8270 | **0.9082** | **+0.0812** | **0.8819** |
| **Macro F1-Score** | 0.8264 | **0.9079** | **+0.0815** | **0.8797** |
| **Weighted F1-Score** | 0.8262 | **0.9077** | **+0.0815** | **0.8771** |
| **Log Loss** | 0.5003 | **0.2978** | **−40.5%** | **0.3757** |
| **Test ECE (uncalibrated / T=0.8)** | — | **0.0319 / 0.0091** | — | — |
| **Model File Size** | ~24.5 MB (old `.keras`) | **10.43 MB** | **−57%** | **10.43 MB** |
| **Inference Latency** | 6.84 ms/image | **5.60 ms/img (batch 32) / 144.79 ms (single eager)** | — | — |

### Per-Class Recall & F1 Breakdown

| Waste Class | V1 Recall (Official) | **V2 Recall (Official)** | **Recall Gain** | V2 F1 (Official) | **V2 Recall (Dedup Unseen)** | Dedup Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cardboard** | 88.60% | **95.19%** | **+6.59 pp** | 0.9371 | 91.46% | 410 |
| **Glass** | 85.07% | **94.40%** | **+9.33 pp** | 0.9427 | 90.32% | 403 |
| **Metal** | 87.60% | **94.00%** | **+6.40 pp** | 0.9319 | 92.32% | 547 |
| **Paper** | 78.40% | **85.87%** | **+7.47 pp** | 0.8720 | 83.06% | 614 |
| **Plastic** | 73.60% | **85.87%** | **+12.27 pp** | 0.8627 | 83.65% | 636 |
| **Trash (General)** | 82.93% | **89.60%** | **+6.67 pp** | 0.9008 | 88.32% | 668 |

### Robustness & Known Limitations
- **Controlled Robustness (n=500 test images, clean=92.00%):** Low contrast (`92.2%`), low brightness (`91.4%`), high contrast (`90.8%`), JPEG q=30 (`90.6%`), rotation 15° (`89.4%`), low res 96px (`89.2%`), mild blur (`88.6%`). Largest sensitivities: **high brightness ×1.35 (`85.2%`, −6.8 pp)**, mild noise std=10 (`86.6%`, −5.4 pp), and center occlusion 25% (`86.8%`, −5.2 pp).
- **Source Consistency (Official Test):** `trashnet` **94.05%**, `garbage_dataset` **92.95%**, `household_garbage` **90.36%**, `tricascade` **89.74%**.
- **Default Confidence Threshold:** Set to **65%** (`94.82%` accepted accuracy, `8.95%` flagged uncertain, FRR `4.92%`).
- **Known Limitations:** Paper↔Cardboard and Plastic↔Paper/Trash remain the hardest boundaries; `exp05` shows a `+7.68 pp` train−val accuracy gap (`98.81%` train vs `91.13%` val) indicating mild variance; an external real-world photo challenge set has not yet been collected.

Evaluation plots ([Confusion Matrix](artifacts/models/confusion_matrix.png), [Normalized Confusion Matrix](artifacts/models/normalized_confusion_matrix.png), [Training Curves](artifacts/models/training_curves.png), [Reliability Diagram](artifacts/models/reliability_diagram.png), and [Class Distribution](artifacts/models/class_distribution.png)) and full CSV/JSON reports are saved in `artifacts/models/`.

---

## Tech Stack

| Domain | Technology | Description |
| :--- | :--- | :--- |
| **Frontend UI** | [Streamlit](https://streamlit.io/) | High-performance reactive web application framework |
| **Deep Learning** | [TensorFlow](https://www.tensorflow.org/) / [Keras](https://keras.io/) | Model architecture, inference engine, and training pipeline |
| **Computer Vision** | [Pillow (PIL)](https://python-pillow.org/) & [NumPy](https://numpy.org/) | Preprocessing, color-space management, and tensor transformations |
| **Dataset & Hub** | [Hugging Face Datasets](https://huggingface.co/datasets/TrashBusters/combined) | Streaming 29.8k multi-source harmonized waste images |
| **Evaluation** | [Scikit-Learn](https://scikit-learn.org/) & [Matplotlib](https://matplotlib.org/) | Confusion matrices, classification reports, and training curves |
| **Testing** | Python `unittest` | Automated test suite validating data pipelines and model resolution |

---

## Installation & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/NithinGJ2005/CLassifAI-Garbage_Classifier.git
cd CLassifAI-Garbage_Classifier
```

### 2. Create and Activate a Virtual Environment
```bash
# Windows (Command Prompt / PowerShell)
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch the Application
```bash
streamlit run app.py
```
The application will launch in your default browser at `http://localhost:8501`.

---

## Usage Guide

1. **Launch App:** Access the live demo or run locally with `streamlit run app.py`.
2. **Upload Waste Photo:** Click **Browse files** or drag-and-drop an image (`.jpg`, `.jpeg`, `.png`).
3. **Run Classification:** Click the blue **Classify Waste** button.
4. **Inspect Prediction:**
   - Review predicted class and statistical confidence percentage.
   - Check if a **Low Confidence Warning** appears if confidence falls below the threshold set in the sidebar.
   - Inspect the mapped **United Nations SDGs** icons.
   - Read the **Carbon Footprint Awareness** card to learn about emissions and recycling savings.
5. **Adjust Settings:** Use the sidebar slider to customize the low-confidence sensitivity (40% to 90%).

---

## Model Retraining & Improvement Pipeline v2 (Kaggle / Colab)

ClassifAI V2 (`exp05_moderate_aug_top40_smooth`) is now integrated as the default production model (**90.80%** official test accuracy / **87.74%** strictly deduplicated unseen accuracy / **0.9079** Macro-F1). The previous V1 `.keras` model is backed up locally as `garbage_classifier_v1_backup.keras` (ignored by Git), and `garbage_classifier.h5` remains available as a fallback.

* **Fast Kaggle Notebook (Used for V2):** [`notebooks/ClassifAI_MobileNetV2_Kaggle_Remaining.ipynb`](notebooks/ClassifAI_MobileNetV2_Kaggle_Remaining.ipynb) (caches resized `uint8` arrays in RAM, GPU-side augmentation wrapper, exports clean `core_model`)
* **Self-Contained Colab Notebook:** [`notebooks/ClassifAI_MobileNetV2_Colab.ipynb`](notebooks/ClassifAI_MobileNetV2_Colab.ipynb)
* **Technical Audit Report:** [`TECHNICAL_AUDIT_REPORT.md`](TECHNICAL_AUDIT_REPORT.md)
* **Model Improvement Report:** [`MODEL_IMPROVEMENT_REPORT.md`](MODEL_IMPROVEMENT_REPORT.md)
* **Step-by-Step Retraining Guide:** [`TRAINING_IN_COLAB.md`](TRAINING_IN_COLAB.md)
* **Dataset:** [TrashBusters/combined](https://huggingface.co/datasets/TrashBusters/combined) (20,894 train, 4,477 validation, 4,478 test images)

---

## Running Unit Tests

A comprehensive unit test suite ensures preprocessing safety, class taxonomy preservation, fallback resolution, and notebook cell validity:

```bash
python -m unittest discover tests
```

### Test Coverage Highlights:
- **`tests/test_preprocessing.py`:** Validates image resizing to $(224, 224)$, conversion to RGB, and single-pass MobileNetV2 normalization $[-1, 1]$.
- **`tests/test_class_mapping.py`:** Enforces immutable 6-class alphabetical taxonomy and validates all SDG and Carbon Impact dictionary mappings.
- **`tests/test_model_pipeline.py`:** Tests `.keras` primary and `.h5` fallback resolution, missing model handling, and confidence threshold warnings.
- **`tests/test_dataset_audit.py`:** Tests SHA-256/dHash/Hamming utilities, class imbalance ratio, exact & near-duplicate cross-split detection, and augmentation preset conversions.
- **`tests/test_experiment_and_diagnostics.py`:** Tests dead-epoch and overfitting detection, validation-only experiment selection, and v2 notebook completeness.
- **`tests/test_notebook_structure.py`:** Validates JSON structure, GPU metadata, and required code symbols across the Colab notebook and `src/training/model_builder.py`.

---

## Project Structure

```bash
ClassifAI/
├── .devcontainer/                          # Dev container specification
│   └── devcontainer.json
├── .streamlit/                             # Streamlit theme & layout configuration
│   └── config.toml
├── artifacts/
│   └── models/
│       ├── garbage_classifier.keras        # [Primary] Fine-tuned MobileNetV2 (Keras v3)
│       ├── garbage_classifier.h5           # [Fallback] Legacy baseline model
│       ├── phase1_best_model.keras         # Phase 1 classifier head checkpoint
│       ├── phase2_best_model.keras         # Phase 2 fine-tuned model checkpoint
│       ├── class_names.json                # Immutable 6-class order definition
│       ├── test_metrics.json               # Full held-out test evaluation metrics
│       ├── classification_report.csv       # Precision, recall, and F1 per class
│       ├── training_history.csv            # Epoch-by-epoch loss and accuracy metrics
│       ├── evaluation_summary.md           # Formatted evaluation benchmark summary
│       ├── confusion_matrix.png            # Held-out test split confusion matrix
│       ├── training_curves.png             # Loss and accuracy progression curves
│       ├── class_distribution.png          # Dataset split class distribution plot
│       └── README.md                       # Model artifacts documentation & rollback guide
├── assets/
│   ├── Screenshot 2026-01-31 183621.png    # Upload screen preview
│   ├── Screenshot 2026-01-31 183720.png    # Results screen preview
│   └── sdg/                                # United Nations SDG official badges
│       ├── sdg_6.png                       # SDG 6: Clean Water and Sanitation
│       ├── sdg_7.png                       # SDG 7: Affordable and Clean Energy
│       ├── sdg_12.png                      # SDG 12: Responsible Consumption and Production
│       ├── sdg_13.png                      # SDG 13: Climate Action
│       ├── sdg_14.png                      # SDG 14: Life Below Water
│       └── sdg_15.png                      # SDG 15: Life on Land
├── src/                                    # Modular ML lifecycle package
│   ├── data/                               # Preprocessing, augmentation, tf.data loader, full audit
│   ├── training/                           # MobileNetV2 builder, trainer, experiment manager
│   └── evaluation/                         # Metrics, calibration, robustness, error analysis
├── scripts/                                # CLI scripts for audit, duplicates, labels, evaluation
│   ├── audit_dataset.py
│   ├── detect_duplicates.py
│   ├── inspect_labels.py
│   ├── evaluate_model.py
│   └── analyze_misclassifications.py
├── notebooks/
│   └── ClassifAI_MobileNetV2_Colab.ipynb   # Self-contained Colab T4 GPU v2 pipeline
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py               # Preprocessing & normalization unit tests
│   ├── test_class_mapping.py               # Class taxonomy & SDG mapping unit tests
│   ├── test_model_pipeline.py              # Model fallback & threshold unit tests
│   ├── test_dataset_audit.py               # Integrity, hashing & duplicate detection tests
│   ├── test_experiment_and_diagnostics.py  # Bias-variance, experiment tracker & v2 notebook tests
│   └── test_notebook_structure.py          # Colab notebook cell integrity tests
├── app.py                                  # Main Streamlit web application
├── requirements.txt                        # Application runtime dependencies
├── TECHNICAL_AUDIT_REPORT.md               # Pre-training technical audit & bug root causes
├── MODEL_IMPROVEMENT_REPORT.md             # Staged improvement plan & next steps
├── TRAINING_IN_COLAB.md                    # Detailed Google Colab v2 retraining guide
├── implementation_plan.md                  # Project roadmap & implementation specifications
├── LICENSE                                 # MIT License
└── README.md                               # Project documentation
```

---

## Contributing

Contributions are welcomed! If you would like to contribute:
1. **Fork the Repository:** Click the 'Fork' button on GitHub.
2. **Create a Feature Branch:**
   ```bash
   git checkout -b feature/AmazingFeature
   ```
3. **Commit Your Changes:**
   ```bash
   git commit -m "Add AmazingFeature"
   ```
4. **Run Unit Tests:** Ensure all tests pass:
   ```bash
   python -m unittest discover tests
   ```
5. **Push to Branch:**
   ```bash
   git push origin feature/AmazingFeature
   ```
6. **Open a Pull Request.**

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for more details.

---

<div align="center">
  <p>Made by <b>Nithin G J</b></p>
  <p>
    <a href="https://github.com/NithinGJ2005" target="_blank">
      <img src="https://img.shields.io/badge/GitHub-Profile-black?style=for-the-badge&logo=github" alt="GitHub Profile" />
    </a>
    &nbsp;
    <a href="https://garbageclassifier-ai.streamlit.app/" target="_blank">
      <img src="https://img.shields.io/badge/Live-Demo-FF4B4B?style=for-the-badge&logo=streamlit" alt="Live Demo" />
    </a>
  </p>
</div>
