import base64
import hashlib
import io
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

try:
    import tensorflow as tf
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    HAS_TF = True
except ImportError:
    HAS_TF = False
    def preprocess_input(arr):
        """Exact numerical equivalent of MobileNetV2 preprocess_input: maps [0, 255] to [-1, 1]."""
        return (arr / 127.5) - 1.0

# --------------------------------------------------
# CONFIG & CONSTANTS
# --------------------------------------------------
st.set_page_config(
    page_title="ClassifAI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

KERAS_MODEL_PATH = Path("artifacts/models/garbage_classifier.keras")
LEGACY_MODEL_PATH = Path("artifacts/models/garbage_classifier.h5")
CLASS_NAMES_PATH = Path("artifacts/models/class_names.json")
METRICS_PATH = Path("artifacts/models/test_metrics.json")
DEDUP_METRICS_PATH = Path("artifacts/models/test_metrics_deduplicated.json")
METADATA_PATH = Path("artifacts/models/model_metadata.json")
SDG_DIR = Path("assets/sdg")

DEFAULT_CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
DEFAULT_CONFIDENCE_THRESHOLD = 65.0
DEFAULT_AMBIGUITY_MARGIN = 15.0
DEFAULT_INPUT_SIZE = (224, 224)
PREVIEW_MAX_SIDE = 640
PREVIEW_JPEG_QUALITY = 82
INFERENCE_BATCH_SIZE = 16
MAX_PRED_CACHE_ENTRIES = 64

# --------------------------------------------------
# MODEL RESOLUTION & CACHED DATA UTILITIES
# --------------------------------------------------
def get_model_path():
    """Resolves model path adhering to hierarchy: .keras first, .h5 legacy fallback."""
    if KERAS_MODEL_PATH.exists():
        return KERAS_MODEL_PATH, "MobileNetV2 (.keras)"
    elif LEGACY_MODEL_PATH.exists():
        return LEGACY_MODEL_PATH, "MobileNetV2 Legacy (.h5)"
    return None, "Missing model"


@st.cache_data(show_spinner=False)
def load_class_names():
    """Loads class names from JSON if available, otherwise defaults to the six standard classes."""
    if CLASS_NAMES_PATH.exists():
        try:
            with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
                names = json.load(f)
            if isinstance(names, list) and len(names) == 6:
                return [n.lower().strip() for n in names]
        except Exception:
            pass
    return DEFAULT_CLASS_NAMES


@st.cache_data(show_spinner=False)
def load_model_metadata():
    """Loads optional model_metadata.json (input size, calibrated threshold, version)."""
    if METADATA_PATH.exists():
        try:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


@st.cache_data(show_spinner=False)
def load_json_cached(path_str):
    """Loads a JSON metrics file once and caches it in memory across reruns."""
    p = Path(path_str)
    if p.exists():
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return None


def prepare_image(pil_image, image_size=DEFAULT_INPUT_SIZE):
    """
    Converts image to RGB, resizes to target size (default 224x224), and applies
    mobilenet_v2.preprocess_input. Ensures pixel normalization to [-1, 1] is applied exactly once.
    """
    rgb_img = pil_image.convert("RGB")
    target_w, target_h = image_size
    if rgb_img.size != (target_w, target_h):
        resized_img = rgb_img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    else:
        resized_img = rgb_img
    img_arr = np.array(resized_img, dtype=np.float32)
    preprocessed = preprocess_input(img_arr)
    return np.expand_dims(preprocessed, axis=0)


@st.cache_data(show_spinner=False, max_entries=32)
def decode_and_build_preview(file_bytes, image_size=DEFAULT_INPUT_SIZE):
    """
    Decodes uploaded bytes once, fixes EXIF orientation, builds a compact JPEG
    preview thumbnail for fast browser rendering, and caches the (1, H, W, 3) tensor.
    """
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = img.size

    preview_img = img.copy()
    if max(preview_img.size) > PREVIEW_MAX_SIDE:
        preview_img.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    preview_img.save(buf, format="JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
    preview_bytes = buf.getvalue()

    batch_tensor = prepare_image(img, image_size=image_size)
    return preview_bytes, batch_tensor, (orig_w, orig_h)


def get_prediction_summary(
    prob_vector,
    class_names,
    confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
    margin_threshold=DEFAULT_AMBIGUITY_MARGIN,
):
    """Returns predicted class, confidence %, top-2 margin, top-3 list, and uncertainty flags."""
    probs = np.asarray(prob_vector, dtype=np.float32)
    order = np.argsort(probs)[::-1]
    top1_idx = int(order[0])
    top2_idx = int(order[1]) if len(order) > 1 else top1_idx
    top1_conf = float(probs[top1_idx] * 100.0)
    top2_conf = float(probs[top2_idx] * 100.0)
    margin = top1_conf - top2_conf
    top3 = [(class_names[int(i)], float(probs[int(i)] * 100.0)) for i in order[:3]]
    return {
        "idx": top1_idx,
        "prediction": class_names[top1_idx],
        "confidence": top1_conf,
        "runner_up": class_names[top2_idx],
        "runner_up_confidence": top2_conf,
        "margin": margin,
        "top3": top3,
        "is_low_confidence": top1_conf < confidence_threshold,
        "is_ambiguous": margin < margin_threshold,
    }


def _cache_put_bounded(cache: OrderedDict, key: str, value, max_entries: int = MAX_PRED_CACHE_ENTRIES):
    """Stores a prediction in a bounded FIFO/LRU OrderedDict cache."""
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > max_entries:
        cache.popitem(last=False)


def predict_batch_with_cache(
    model_obj,
    items,
    model_key: str,
    cache: OrderedDict,
    batch_size: int = INFERENCE_BATCH_SIZE,
):
    """
    Predicts a list of decoded image dicts using bounded SHA-256 caching and batched inference.
    Duplicate images inside the same upload share a single forward pass.
    Returns dict mapping cache_key -> probability vector (np.float32).
    """
    to_run = []
    seen_keys = set()

    for item in items:
        ckey = f"{model_key}:{item['hash']}"
        if ckey in cache:
            cache.move_to_end(ckey)
        elif ckey not in seen_keys:
            seen_keys.add(ckey)
            to_run.append((ckey, item["tensor"]))

    for start in range(0, len(to_run), batch_size):
        chunk = to_run[start : start + batch_size]
        batch_arr = np.concatenate([t for _, t in chunk], axis=0)
        probs = model_obj.predict(batch_arr, verbose=0)
        for (ckey, _), p_vec in zip(chunk, probs):
            _cache_put_bounded(cache, ckey, np.asarray(p_vec, dtype=np.float32))

    return {f"{model_key}:{item['hash']}": cache[f"{model_key}:{item['hash']}"] for item in items}


def format_file_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.0f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"


CLASS_NAMES = load_class_names()
MODEL_METADATA = load_model_metadata()
ACTIVE_INPUT_SIZE = tuple(MODEL_METADATA.get("input_size", list(DEFAULT_INPUT_SIZE)))
if len(ACTIVE_INPUT_SIZE) != 2:
    ACTIVE_INPUT_SIZE = DEFAULT_INPUT_SIZE
CALIBRATED_THRESHOLD = float(
    MODEL_METADATA.get("recommended_confidence_threshold_pct", DEFAULT_CONFIDENCE_THRESHOLD)
)
CALIBRATED_THRESHOLD = max(40.0, min(90.0, CALIBRATED_THRESHOLD))
EVAL_METRICS = load_json_cached(str(METRICS_PATH))
DEDUP_METRICS = load_json_cached(str(DEDUP_METRICS_PATH))

# --------------------------------------------------
# SUSTAINABILITY & CARBON FOOTPRINT CONTENT
# --------------------------------------------------
SDG_MAPPING = {
    "plastic": [6, 12, 14],
    "paper": [12, 13, 15],
    "glass": [12, 13],
    "metal": [7, 12, 13],
    "cardboard": [12, 15],
    "trash": [7, 12],
}

IMPACT_MAPPING = {
    "cardboard": {
        "summary": "Recycling cardboard reduces water use, energy consumption and deforestation.",
        "points": [
            "Virgin cardboard: approx. 0.5–0.9 kg CO₂/kg.",
            "Recycled cardboard: approx. 0.2–0.4 kg CO₂/kg.",
        ],
    },
    "plastic": {
        "summary": "Recycling plastic saves up to 30–60% of emissions compared to virgin production.",
        "points": [
            "PET (bottles): approx. 2.1–3.5 kg CO₂/kg.",
            "HDPE (containers): approx. 1.7–2.8 kg CO₂/kg.",
            "General plastic average: approx. 3–6 kg CO₂/kg.",
        ],
    },
    "glass": {
        "summary": "Glass is 100% recyclable without loss of quality.",
        "points": [
            "New glass: approx. 0.6–1.2 kg CO₂/kg due to melting.",
            "Recycled glass: approx. 0.2–0.4 kg CO₂/kg.",
        ],
    },
    "metal": {
        "summary": "Recycling metals saves substantial energy compared to mining and refining.",
        "points": [
            "Aluminum (virgin): approx. 10–13 kg CO₂/kg.",
            "Aluminum (recycled): approx. 0.6–1 kg CO₂/kg.",
            "Steel: approx. 1.8–2.5 kg CO₂/kg (60% less if recycled).",
        ],
    },
    "paper": {
        "summary": "Recycling paper reduces landfill methane and helps preserve forests.",
        "points": [
            "Virgin paper: approx. 1.8–2.5 kg CO₂/kg.",
            "Recycled paper: approx. 0.9–1.5 kg CO₂/kg.",
        ],
    },
    "trash": {
        "summary": "Separating recyclable materials before disposal significantly reduces emissions.",
        "points": [
            "Emissions vary widely depending on material mix.",
            "Can exceed 5 kg CO₂/kg when food waste and plastics are combined.",
        ],
    },
}

# --------------------------------------------------
# PEARL & EMERALD APPLE-INSPIRED DESIGN SYSTEM
# --------------------------------------------------
st.markdown(
    """
<style>
:root {
    --pearl: #FAFAF7;
    --forest: #203A32;
    --emerald: #268568;
    --emerald-dark: #1E6B53;
    --mint: #E0EFE7;
    --white: #FFFFFF;
    --muted: #738078;
    --border: #E6E9E3;
    --hover: #F0F6F1;
    --font-stack: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Segoe UI", sans-serif;
}

html, body, [class*="css"], .stApp {
    font-family: var(--font-stack) !important;
    background-color: var(--pearl) !important;
    color: var(--forest) !important;
}

.stApp {
    background-color: var(--pearl) !important;
}

.block-container {
    max-width: 1080px !important;
    padding-top: 4.5rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

header[data-testid="stHeader"] {
    background-color: var(--pearl) !important;
    border-bottom: none !important;
}

p, .stMarkdown, li, span, label {
    color: var(--forest);
}

/* Minimal Header */
.brand-bar {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 0 14px 0;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border);
}
.brand-left {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}
.brand-leaf {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.brand-name {
    font-size: 23px;
    font-weight: 750;
    font-style: italic;
    letter-spacing: -0.025em;
    color: var(--forest);
    line-height: 1;
}
.brand-name .brand-ai {
    color: var(--emerald);
}
.brand-tagline {
    font-size: 12px;
    font-style: normal;
    font-weight: 400;
    color: var(--muted);
    letter-spacing: 0.01em;
    margin-left: 2px;
    padding-top: 4px;
}

/* Hero Section */
.hero {
    text-align: center;
    max-width: 680px;
    margin: 0 auto 24px auto;
}
.hero h1 {
    font-size: clamp(32px, 5vw, 48px) !important;
    font-weight: 700 !important;
    line-height: 1.1 !important;
    letter-spacing: -0.03em !important;
    color: var(--forest) !important;
    margin: 0 0 14px 0 !important;
}
.hero p {
    font-size: 17px !important;
    line-height: 1.55 !important;
    color: var(--muted) !important;
    margin: 0 auto !important;
}

/* Section Typography */
.section-heading {
    font-size: clamp(22px, 3vw, 28px);
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--forest);
    margin: 8px 0 6px 0;
}
.section-sub {
    font-size: 15px;
    color: var(--muted);
    margin: 0 0 18px 0;
    line-height: 1.5;
}

/* Native Streamlit File Uploader */
[data-testid="stFileUploader"] {
    width: 100%;
    margin-bottom: 8px;
}
[data-testid="stFileUploader"] section {
    background-color: var(--white) !important;
    border: 1.5px dashed #C7D4CC !important;
    border-radius: 16px !important;
    padding: 28px 24px !important;
    transition: background-color 0.18s ease, border-color 0.18s ease !important;
    box-shadow: 0 1px 2px rgba(32, 58, 50, 0.03);
}
[data-testid="stFileUploader"] section:hover {
    background-color: var(--hover) !important;
    border-color: var(--emerald) !important;
}
[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] div {
    color: var(--forest) !important;
}
[data-testid="stFileUploader"] small {
    color: var(--muted) !important;
    font-size: 13px !important;
}
/* Primary browse button only (not remove/add icon buttons inside uploaded file rows) */
[data-testid="stFileUploaderDropzone"] button:not([aria-label]) {
    background-color: var(--emerald) !important;
    color: var(--white) !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 8px 20px !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    transition: background-color 0.15s ease !important;
}
[data-testid="stFileUploaderDropzone"] button:not([aria-label]):hover {
    background-color: var(--emerald-dark) !important;
}
[data-testid="stFileUploaderDropzone"] button:not([aria-label]) * {
    color: var(--white) !important;
}
/* Keep uploaded-file remove / add / pagination icon buttons minimal and clean */
[data-testid="stFileUploader"] button[aria-label],
[data-testid="stFileUploaderFile"] button,
[data-testid="stFileUploaderDeleteBtn"] button,
[data-testid="stFileUploaderPagination"] button {
    background-color: transparent !important;
    color: var(--muted) !important;
    border: 1px solid var(--border) !important;
    padding: 4px 8px !important;
    border-radius: 999px !important;
    min-height: 28px !important;
    box-shadow: none !important;
}
[data-testid="stFileUploader"] button[aria-label]:hover,
[data-testid="stFileUploaderFile"] button:hover,
[data-testid="stFileUploaderDeleteBtn"] button:hover,
[data-testid="stFileUploaderPagination"] button:hover {
    background-color: var(--hover) !important;
    color: var(--forest) !important;
}
[data-testid="stFileUploader"] button[aria-label] svg {
    fill: var(--forest) !important;
    color: var(--forest) !important;
}

/* Buttons */
div.stButton > button {
    border-radius: 999px !important;
    font-family: var(--font-stack) !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    padding: 10px 22px !important;
    transition: background-color 0.15s ease, border-color 0.15s ease !important;
}
div.stButton > button[kind="primary"] {
    background-color: var(--emerald) !important;
    color: var(--white) !important;
    border: 1px solid var(--emerald) !important;
}
div.stButton > button[kind="primary"] * {
    color: var(--white) !important;
}
div.stButton > button[kind="primary"]:hover {
    background-color: var(--emerald-dark) !important;
    border-color: var(--emerald-dark) !important;
}
div.stButton > button[kind="secondary"] {
    background-color: var(--white) !important;
    color: var(--forest) !important;
    border: 1px solid var(--border) !important;
}
div.stButton > button[kind="secondary"] * {
    color: var(--forest) !important;
}
div.stButton > button[kind="secondary"]:hover {
    background-color: var(--hover) !important;
    border-color: #C7D4CC !important;
}

/* Surfaces & Cards */
.surface-card {
    background-color: var(--white);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: 0 1px 3px rgba(32, 58, 50, 0.04);
}
/* Compact Result & Preview Thumbnails (~1.25 inch = 120px max) */
.result-card {
    background-color: var(--white);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(32, 58, 50, 0.04);
    display: flex;
    gap: 18px;
    align-items: flex-start;
}
.thumb-box {
    flex: 0 0 116px;
    width: 116px;
    height: 116px;
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
    background-color: var(--pearl);
}
.thumb-box img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.result-body {
    flex: 1 1 auto;
    min-width: 0;
}
.preview-chip {
    display: flex;
    align-items: center;
    gap: 12px;
    background-color: var(--white);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 12px;
    margin-bottom: 10px;
}
.preview-chip-img {
    flex: 0 0 64px;
    width: 64px;
    height: 64px;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border);
    background-color: var(--pearl);
}
.preview-chip-img img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.preview-meta {
    font-size: 13px;
    color: var(--muted);
    margin-top: 6px;
    line-height: 1.4;
    word-break: break-word;
}
.preview-meta strong {
    color: var(--forest);
    font-weight: 500;
}

/* Result Typography */
.result-category {
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--forest);
    margin: 0 0 2px 0;
    line-height: 1.15;
}
.result-caption {
    font-size: 13.5px;
    color: var(--muted);
    margin: 0 0 10px 0;
    line-height: 1.4;
}
.conf-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    font-size: 13.5px;
    margin-bottom: 6px;
}
.conf-label {
    color: var(--muted);
    font-weight: 500;
}
.conf-value {
    color: var(--forest);
    font-weight: 600;
    font-size: 15px;
}
.bar-track {
    width: 100%;
    height: 7px;
    background-color: var(--mint);
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 14px;
}
.bar-fill {
    height: 100%;
    background-color: var(--emerald);
    border-radius: 999px;
}
.bar-fill.warn {
    background-color: #B45309;
}

/* Top-3 Probabilities */
.prob-title {
    font-size: 13px;
    font-weight: 500;
    color: var(--muted);
    margin: 12px 0 8px 0;
}
.prob-row {
    display: flex;
    justify-content: space-between;
    font-size: 13.5px;
    color: var(--forest);
    margin-bottom: 4px;
}
.prob-track {
    width: 100%;
    height: 5px;
    background-color: #EFF3EE;
    border-radius: 999px;
    overflow: hidden;
    margin-bottom: 9px;
}

/* Status & Notices */
.notice-mint {
    background-color: var(--mint);
    color: var(--forest);
    border-radius: 10px;
    padding: 10px 13px;
    font-size: 13.5px;
    line-height: 1.45;
    margin: 10px 0 4px 0;
}
.notice-amber {
    background-color: #FFFBEB;
    color: #78350F;
    border: 1px solid #FDE68A;
    border-radius: 10px;
    padding: 10px 13px;
    font-size: 13.5px;
    line-height: 1.45;
    margin: 10px 0 4px 0;
}
.notice-error {
    background-color: #FEF2F2;
    color: #991B1B;
    border: 1px solid #FECACA;
    border-radius: 10px;
    padding: 10px 13px;
    font-size: 13.5px;
    line-height: 1.45;
    margin: 8px 0;
}

/* Sustainability Section */
.eco-card {
    background-color: var(--white);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    margin-top: 8px;
}
.eco-title {
    font-size: 18px;
    font-weight: 600;
    color: var(--forest);
    margin: 0 0 6px 0;
    letter-spacing: -0.01em;
}
.eco-summary {
    font-size: 14.5px;
    color: var(--muted);
    margin: 0 0 12px 0;
    line-height: 1.5;
}
.eco-list {
    margin: 0;
    padding-left: 18px;
    font-size: 14px;
    color: var(--forest);
    line-height: 1.65;
}

/* Image Rounding */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid var(--border);
}

/* Subtle Class List Row */
.class-row {
    display: flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 8px;
    margin-top: 16px;
}
.class-pill {
    background-color: var(--mint);
    color: var(--forest);
    padding: 5px 13px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 500;
}

/* Sidebar */
[data-testid="stSidebar"],
section[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"] {
    background-color: var(--white) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] strong {
    color: var(--forest) !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li {
    color: var(--muted) !important;
}
[data-testid="stSidebar"] hr {
    border-color: var(--border) !important;
    margin: 16px 0 !important;
}
[data-testid="stSidebar"] details {
    background-color: var(--pearl) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}
[data-testid="stSidebar"] code {
    background-color: var(--mint) !important;
    color: var(--forest) !important;
    border-radius: 6px !important;
    padding: 2px 6px !important;
    font-size: 12.5px !important;
}

/* Footer */
.app-footer {
    border-top: 1px solid var(--border);
    margin-top: 40px;
    padding-top: 18px;
    font-size: 13px;
    color: var(--muted);
    line-height: 1.5;
}

/* Responsive adjustments */
@media (max-width: 768px) {
    .block-container {
        padding-top: 4rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }
    .hero {
        margin-bottom: 18px;
    }
    .brand-bar {
        margin-bottom: 18px;
    }
    .result-card {
        flex-direction: column;
        padding: 14px;
        gap: 12px;
    }
    .thumb-box {
        width: 96px;
        height: 96px;
        flex: 0 0 96px;
    }
    .surface-card, .eco-card {
        padding: 16px;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# LOAD MODEL (CACHED)
# --------------------------------------------------
active_model_path, active_model_type = get_model_path()


@st.cache_resource(show_spinner=False)
def load_classifier_model(path_str):
    if not path_str or not HAS_TF:
        return None
    return tf.keras.models.load_model(path_str, compile=False)


model = None
if HAS_TF and active_model_path:
    try:
        model = load_classifier_model(str(active_model_path))
    except Exception as e:
        st.error(f"We couldn't load the classification model: {e}")

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "uploader_key" not in st.session_state:
    st.session_state["uploader_key"] = 0
if "classifai_pred_cache" not in st.session_state:
    st.session_state["classifai_pred_cache"] = OrderedDict()
if "active_results" not in st.session_state:
    st.session_state["active_results"] = None


def _reset_uploader():
    st.session_state["uploader_key"] += 1
    st.session_state["active_results"] = None


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
with st.sidebar:
    st.markdown("### Settings")
    confidence_threshold = st.slider(
        "Confidence warning threshold (%)",
        min_value=40.0,
        max_value=90.0,
        value=CALIBRATED_THRESHOLD,
        step=5.0,
        help="Predictions below this value are flagged for manual verification.",
    )

    st.markdown("---")
    st.markdown("### Model information")
    st.markdown(f"**Architecture:** `{active_model_type}`")
    st.markdown(f"**Model file:** `{active_model_path.name if active_model_path else 'None'}`")
    st.markdown(f"**Input size:** `{ACTIVE_INPUT_SIZE[0]} × {ACTIVE_INPUT_SIZE[1]}`")
    st.markdown("**Classes:**")
    st.markdown(", ".join(f"`{c.capitalize()}`" for c in CLASS_NAMES))

    if EVAL_METRICS:
        st.markdown("---")
        with st.expander("Evaluation metrics", expanded=False):
            acc_val = EVAL_METRICS.get("overall_accuracy", 0) * 100
            f1_val = EVAL_METRICS.get("macro_f1", 0)
            lat_info = EVAL_METRICS.get("latency", {}) if isinstance(EVAL_METRICS.get("latency"), dict) else {}
            lat_val = EVAL_METRICS.get(
                "average_latency_ms_per_image",
                lat_info.get("batch_mean_ms_per_image", lat_info.get("single_image_mean_ms", 0)),
            )
            st.metric("Official test accuracy", f"{acc_val:.2f}%")
            if DEDUP_METRICS:
                st.metric("Deduplicated unseen", f"{DEDUP_METRICS.get('overall_accuracy', 0) * 100:.2f}%")
            st.metric("Macro F1-score", f"{f1_val:.4f}")
            st.metric("Batch latency / image", f"{lat_val:.2f} ms")
            n_official = EVAL_METRICS.get("num_samples", 4478)
            cap = f"{EVAL_METRICS.get('selected_model', 'Trained model')} on {n_official:,} official test images"
            if DEDUP_METRICS:
                cap += f" ({DEDUP_METRICS.get('num_samples', 0):,} strictly unseen)."
            else:
                cap += "."
            st.caption(cap)

    st.markdown("---")
    st.caption("ClassifAI uses MobileNetV2 with transfer learning.")

# --------------------------------------------------
# HEADER (ALWAYS VISIBLE)
# --------------------------------------------------
st.markdown(
    """
<div class="brand-bar">
    <div class="brand-left">
        <span class="brand-leaf" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M19.5 4.5C13 4.5 6.5 7.2 5 14.2C4.7 15.6 4.7 17.1 5.1 18.5C6.5 18.9 8 18.9 9.4 18.6C16.4 17.1 19.5 10.6 19.5 4.5Z" fill="#268568"/>
                <path d="M5.2 18.6C8.5 14.2 12.2 11 16.5 8.2" stroke="#FAFAF7" stroke-width="1.6" stroke-linecap="round"/>
            </svg>
        </span>
        <span class="brand-name">Classif<span class="brand-ai">AI</span></span>
        <span class="brand-tagline">Intelligence for a cleaner tomorrow.</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

if not HAS_TF or not model:
    st.markdown(
        '<div class="notice-error">The classification model is currently unavailable. '
        "Check that TensorFlow is installed and the model file is present in <code>artifacts/models/</code>.</div>",
        unsafe_allow_html=True,
    )

# --------------------------------------------------
# TWO-STATE WORKFLOW: UPLOAD VIEW vs RESULTS-ONLY VIEW
# --------------------------------------------------
active_results = st.session_state.get("active_results")

if active_results is None:
    # ---------- STATE 1: UPLOAD VIEW ----------
    st.markdown(
        """
<div class="hero">
    <h1>Waste less. Understand more.</h1>
    <p>Identify waste, understand its category and take a step towards a cleaner environment.</p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Let\'s identify your waste.</div>', unsafe_allow_html=True)
    st.markdown(
        '<p class="section-sub">Drop your images here or choose files from your device. Supports JPG, JPEG and PNG.</p>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Choose images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
        label_visibility="collapsed",
    )

    if not uploaded_files:
        st.markdown(
            '<div class="class-row">'
            + "".join(f'<span class="class-pill">{c.capitalize()}</span>' for c in CLASS_NAMES)
            + "</div>",
            unsafe_allow_html=True,
        )
    else:
        valid_items = []
        invalid_items = []
        seen_hashes = {}

        for uf in uploaded_files:
            try:
                file_bytes = uf.getvalue()
                if not file_bytes:
                    invalid_items.append({"name": uf.name, "reason": "Empty file."})
                    continue
                img_hash = hashlib.sha256(file_bytes).hexdigest()
                preview_bytes, batch_tensor, (orig_w, orig_h) = decode_and_build_preview(
                    file_bytes, image_size=ACTIVE_INPUT_SIZE
                )
                is_dup = img_hash in seen_hashes
                seen_hashes[img_hash] = uf.name
                valid_items.append(
                    {
                        "name": uf.name,
                        "size_bytes": len(file_bytes),
                        "hash": img_hash,
                        "preview_bytes": preview_bytes,
                        "tensor": batch_tensor,
                        "dims": (orig_w, orig_h),
                        "is_duplicate": is_dup,
                    }
                )
            except Exception:
                invalid_items.append({"name": uf.name, "reason": "We couldn't read this image. Try another file."})

        total_valid = len(valid_items)
        dup_count = sum(1 for item in valid_items if item["is_duplicate"])

        summary_parts = [f"**{total_valid} {'image' if total_valid == 1 else 'images'} selected**"]
        if dup_count > 0:
            summary_parts.append(f"({dup_count} duplicate {'copy' if dup_count == 1 else 'copies'} reused from cache)")
        st.markdown(" ".join(summary_parts))

        act_col1, act_col2, _ = st.columns([1.2, 1.0, 2.8])
        with act_col1:
            classify_clicked = st.button(
                "Classify image" if total_valid == 1 else "Classify images",
                type="primary",
                disabled=(total_valid == 0 or model is None),
                use_container_width=True,
            )
        with act_col2:
            st.button(
                "Clear selection",
                type="secondary",
                on_click=_reset_uploader,
                use_container_width=True,
            )

        for inv in invalid_items:
            st.markdown(
                f'<div class="notice-error"><strong>{inv["name"]}:</strong> {inv["reason"]}</div>',
                unsafe_allow_html=True,
            )

        # Compact preview chips before classification
        if total_valid > 0 and not classify_clicked:
            n_cols = min(3, total_valid)
            for row_start in range(0, total_valid, n_cols):
                cols = st.columns(n_cols, gap="medium")
                for offset, col in enumerate(cols):
                    idx = row_start + offset
                    if idx >= total_valid:
                        break
                    item = valid_items[idx]
                    b64_img = base64.b64encode(item["preview_bytes"]).decode("ascii")
                    dup_note = " · Duplicate" if item["is_duplicate"] else ""
                    with col:
                        st.markdown(
                            f'<div class="preview-chip">'
                            f'<div class="preview-chip-img"><img src="data:image/jpeg;base64,{b64_img}" alt="{item["name"]}"></div>'
                            f'<div class="preview-meta" style="margin-top:0;"><strong>{item["name"]}</strong><br>'
                            f'{format_file_size(item["size_bytes"])} · {item["dims"][0]}×{item["dims"][1]}{dup_note}</div>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )

        if classify_clicked and model is not None and total_valid > 0:
            model_key = f"{active_model_path.name if active_model_path else 'none'}:{ACTIVE_INPUT_SIZE[0]}x{ACTIVE_INPUT_SIZE[1]}"
            with st.spinner("Classifying images..."):
                probs_map = predict_batch_with_cache(
                    model,
                    valid_items,
                    model_key=model_key,
                    cache=st.session_state["classifai_pred_cache"],
                    batch_size=INFERENCE_BATCH_SIZE,
                )
            # Store lightweight display entries (drop float32 tensors!) and switch to Results-only view
            st.session_state["active_results"] = {
                "model_key": model_key,
                "invalid_items": invalid_items,
                "items": [
                    {
                        "name": it["name"],
                        "size_bytes": it["size_bytes"],
                        "hash": it["hash"],
                        "preview_bytes": it["preview_bytes"],
                        "dims": it["dims"],
                        "is_duplicate": it["is_duplicate"],
                        "probs": probs_map[f"{model_key}:{it['hash']}"],
                    }
                    for it in valid_items
                ],
            }
            st.rerun()

else:
    # ---------- STATE 2: RESULTS-ONLY VIEW (UPLOAD SECTION COMPLETELY HIDDEN) ----------
    result_items = active_results["items"]
    invalid_items = active_results.get("invalid_items", [])
    total_valid = len(result_items)

    top_left, top_right = st.columns([3.0, 1.3], vertical_alignment="center")
    with top_left:
        if total_valid == 1:
            st.markdown('<div class="section-heading" style="margin-top:0;">Your results</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="section-heading" style="margin-top:0;">Your classification results</div>', unsafe_allow_html=True)
            st.markdown(
                f'<p class="section-sub" style="margin-bottom:4px;">Successfully classified {total_valid} images.</p>',
                unsafe_allow_html=True,
            )
    with top_right:
        st.button(
            "Classify another set",
            type="secondary",
            on_click=_reset_uploader,
            use_container_width=True,
        )

    for inv in invalid_items:
        st.markdown(
            f'<div class="notice-error"><strong>{inv["name"]}:</strong> {inv["reason"]}</div>',
            unsafe_allow_html=True,
        )

    def _build_result_card_html(item, summary):
        pred = summary["prediction"]
        pred_title = pred.capitalize()
        conf = summary["confidence"]
        is_low = summary["is_low_confidence"]
        is_amb = summary["is_ambiguous"]
        bar_class = "bar-fill warn" if is_low else "bar-fill"
        b64_img = base64.b64encode(item["preview_bytes"]).decode("ascii")
        dup_note = " · Duplicate" if item["is_duplicate"] else ""

        if is_low:
            notice_html = (
                f'<div class="notice-amber">Confidence ({conf:.1f}%) is below the {confidence_threshold:.0f}% threshold. '
                f'Please verify manually.</div>'
            )
        elif is_amb:
            notice_html = (
                f'<div class="notice-amber">Close match: <strong>{pred_title}</strong> ({conf:.1f}%) vs '
                f'<strong>{summary["runner_up"].capitalize()}</strong> ({summary["runner_up_confidence"]:.1f}%).</div>'
            )
        else:
            notice_html = f'<div class="notice-mint">High-confidence identification ({conf:.1f}%).</div>'

        prob_rows = []
        for rank, (cls_name, pct) in enumerate(summary["top3"]):
            fill_color = "#268568" if rank == 0 else "#9EC4B4"
            prob_rows.append(
                f'<div class="prob-row"><span>{cls_name.capitalize()}</span><span>{pct:.1f}%</span></div>'
                f'<div class="prob-track"><div class="bar-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%; background-color:{fill_color};"></div></div>'
            )

        return (
            f'<div class="result-card">'
            f'  <div class="thumb-box"><img src="data:image/jpeg;base64,{b64_img}" alt="{item["name"]}"></div>'
            f'  <div class="result-body">'
            f'    <div class="result-category">{pred_title}</div>'
            f'    <p class="result-caption">Identified as {pred} waste · <strong>{item["name"]}</strong> ({format_file_size(item["size_bytes"])}{dup_note})</p>'
            f'    <div class="conf-header">'
            f'      <span class="conf-label">Model confidence</span>'
            f'      <span class="conf-value">{conf:.1f}%</span>'
            f'    </div>'
            f'    <div class="bar-track" style="margin-bottom:8px;"><div class="{bar_class}" style="width:{min(100.0, max(0.0, conf)):.1f}%;"></div></div>'
            f'    {notice_html}'
            f'    <div class="prob-title" style="margin:8px 0 4px 0;">Top three probabilities</div>'
            f'    {"".join(prob_rows)}'
            f'  </div>'
            f'</div>'
        )

    detected_classes = []
    grid_cols = 1 if total_valid == 1 else 2
    for row_start in range(0, total_valid, grid_cols):
        cols = st.columns(grid_cols, gap="medium")
        for offset, col in enumerate(cols):
            idx = row_start + offset
            if idx >= total_valid:
                break
            item = result_items[idx]
            summary = get_prediction_summary(
                item["probs"], CLASS_NAMES, confidence_threshold=confidence_threshold
            )
            detected_classes.append(summary["prediction"])
            with col:
                st.markdown(_build_result_card_html(item, summary), unsafe_allow_html=True)

    # Sustainability & SDG insights immediately below compact results
    unique_detected = list(dict.fromkeys(detected_classes))
    if unique_detected:
        st.markdown('<div class="section-heading" style="margin-top:20px;">Environmental impact</div>', unsafe_allow_html=True)
        for cls_name in unique_detected:
            info = IMPACT_MAPPING.get(cls_name)
            sdgs = SDG_MAPPING.get(cls_name, [])
            if not info:
                continue
            eco_left, eco_right = st.columns([2.4, 1.0], gap="medium")
            with eco_left:
                bullets = "".join(f"<li>{pt}</li>" for pt in info["points"])
                st.markdown(
                    f'<div class="eco-card" style="padding:16px 18px; margin-top:4px;">'
                    f'<div class="eco-title">{cls_name.capitalize()}</div>'
                    f'<p class="eco-summary" style="margin-bottom:8px;">{info["summary"]}</p>'
                    f'<ul class="eco-list">{bullets}</ul>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            with eco_right:
                if sdgs:
                    st.markdown('<div class="prob-title" style="margin-top:6px;">Related SDGs</div>', unsafe_allow_html=True)
                    s_cols = st.columns(len(sdgs))
                    for sc, num in zip(s_cols, sdgs):
                        with sc:
                            p = SDG_DIR / f"sdg_{num}.png"
                            if p.exists():
                                st.image(str(p), width=76)
                            else:
                                st.caption(f"SDG {num}")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown(
    """
<div class="app-footer">
    Classification results reflect statistical probabilities generated by MobileNetV2 and are not guaranteed to be 100% accurate.
    Carbon footprint figures and SDG indicators are provided for environmental awareness.
</div>
""",
    unsafe_allow_html=True,
)
