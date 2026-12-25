import hashlib
import io
import json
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
# CONFIG & PATHS
# --------------------------------------------------
st.set_page_config(
    page_title="ClassifAI - Garbage Classifier App",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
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
PREVIEW_MAX_SIDE = 720
PREVIEW_JPEG_QUALITY = 82

CLASS_ICONS = {
    "cardboard": "📦",
    "glass": "🍾",
    "metal": "🥫",
    "paper": "📄",
    "plastic": "🧴",
    "trash": "🗑️",
}

CLASS_ACCENTS = {
    "cardboard": "#f59e0b",
    "glass": "#22d3ee",
    "metal": "#94a3b8",
    "paper": "#a78bfa",
    "plastic": "#38bdf8",
    "trash": "#f87171",
}

# --------------------------------------------------
# MODEL RESOLUTION & CACHED DATA UTILITIES
# --------------------------------------------------
def get_model_path():
    """Resolves model path adhering to hierarchy: .keras first, .h5 legacy fallback."""
    if KERAS_MODEL_PATH.exists():
        return KERAS_MODEL_PATH, "MobileNetV2 (.keras)"
    elif LEGACY_MODEL_PATH.exists():
        return LEGACY_MODEL_PATH, "MobileNetV2 Legacy (.h5)"
    return None, "Missing Model"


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


@st.cache_data(show_spinner=False, max_entries=16)
def decode_and_build_preview(file_bytes, image_size=DEFAULT_INPUT_SIZE):
    """
    Decodes uploaded bytes ONCE, applies EXIF orientation fix, builds a lightweight
    JPEG display preview (~40-60 KB so reruns are instant), and caches the (1, H, W, 3)
    MobileNetV2 tensor.
    """
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = img.size

    # Lightweight preview thumbnail for fast browser re-rendering on slider/button reruns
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
# MODERN DARK GLASSMORPHIC STYLING
# --------------------------------------------------
st.markdown(
    """
<style>
/* Global canvas */
.stApp {
    background: radial-gradient(circle at 12% 0%, #0f1f3d 0%, #040914 48%, #020617 100%);
    color: #f8fafc !important;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 2rem !important;
    max-width: 1280px !important;
}
header {
    background-color: transparent !important;
}
p, .stMarkdown, h1, h2, h3, h4, h5, h6, [data-testid="stCaptionContainer"] {
    color: #f1f5f9 !important;
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92) 0%, rgba(17, 24, 39, 0.85) 55%, rgba(6, 78, 59, 0.35) 100%);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 16px;
    padding: 22px 26px;
    margin-bottom: 18px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
}
.hero-title {
    font-size: 2.1rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0 0 6px 0;
    background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 52%, #34d399 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero-subtitle {
    color: #cbd5e1 !important;
    font-size: 0.98rem;
    margin: 0 0 14px 0;
    line-height: 1.45;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    background: rgba(15, 23, 42, 0.85);
    color: #93c5fd;
    font-size: 12px;
    font-weight: 600;
    border-radius: 9999px;
    border: 1px solid rgba(59, 130, 246, 0.4);
}
.status-pill.green {
    color: #6ee7b7;
    border-color: rgba(16, 185, 129, 0.45);
    background: rgba(6, 78, 59, 0.35);
}
.status-pill.cyan {
    color: #67e8f9;
    border-color: rgba(34, 211, 238, 0.4);
    background: rgba(8, 51, 68, 0.35);
}

/* File Uploader */
[data-testid='stFileUploader'] {
    width: 100%;
}
[data-testid='stFileUploader'] section {
    background: rgba(15, 23, 42, 0.78);
    border: 1.5px dashed rgba(56, 189, 248, 0.45);
    border-radius: 14px;
    padding: 18px;
    transition: border-color 0.2s ease, background 0.2s ease;
}
[data-testid='stFileUploader'] section:hover {
    border-color: #34d399;
    background: rgba(15, 23, 42, 0.95);
}
[data-testid='stFileUploader'] * {
    color: #f8fafc !important;
}
[data-testid='stFileUploader'] button {
    background: #1e293b !important;
    color: #f8fafc !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
}
[data-testid='stFileUploader'] small {
    color: #94a3b8 !important;
}

/* Section Headers */
.section-header {
    background: rgba(15, 23, 42, 0.85);
    padding: 10px 14px;
    border-radius: 10px;
    font-weight: 700;
    margin-bottom: 12px;
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-left: 4px solid #38bdf8;
    font-size: 14px;
    letter-spacing: 0.02em;
    color: #f8fafc;
}
.section-header.eco {
    border-left-color: #10b981;
}

/* Prediction Card */
.prediction-card {
    background: linear-gradient(160deg, rgba(15, 23, 42, 0.96) 0%, rgba(17, 24, 39, 0.92) 100%);
    padding: 20px 18px;
    border-radius: 14px;
    margin-bottom: 12px;
    text-align: center;
    border: 1px solid rgba(148, 163, 184, 0.2);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.32);
}
.pred-class {
    font-size: 26px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 2px;
}
.muted-label {
    color: #94a3b8 !important;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 8px;
    font-weight: 600;
}
.pred-conf {
    font-size: 36px;
    font-weight: 800;
    line-height: 1.15;
    margin: 2px 0 10px 0;
}
.conf-track {
    width: 100%;
    height: 8px;
    background: rgba(51, 65, 85, 0.75);
    border-radius: 999px;
    overflow: hidden;
}
.conf-fill {
    height: 100%;
    border-radius: 999px;
}

/* Top-3 Probability Bars */
.top3-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 12px;
}
.top3-row {
    display: flex;
    justify-content: space-between;
    font-size: 12.5px;
    font-weight: 600;
    color: #e2e8f0;
    margin: 6px 0 3px 0;
}
.top3-track {
    width: 100%;
    height: 6px;
    background: rgba(30, 41, 59, 0.9);
    border-radius: 999px;
    overflow: hidden;
}

/* Impact & Status Boxes */
.impact-box {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.45) 0%, rgba(15, 23, 42, 0.75) 100%);
    border: 1px solid rgba(16, 185, 129, 0.28);
    border-left: 4px solid #10b981;
    border-radius: 10px;
    padding: 11px 14px;
    margin-bottom: 8px;
    font-size: 13.5px;
    line-height: 1.45;
    color: #ecfdf5 !important;
}
.warning-box {
    background: rgba(120, 53, 15, 0.55);
    border: 1px solid rgba(245, 158, 11, 0.45);
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 11px 14px;
    margin-bottom: 12px;
    font-size: 13px;
    line-height: 1.45;
    color: #fef3c7 !important;
}
.meta-caption {
    font-size: 12px;
    color: #94a3b8;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 8px;
    padding: 6px 10px;
    margin: 8px 0 6px 0;
}

/* Primary Action Button */
div.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb 0%, #0ea5e9 100%);
    color: #ffffff;
    font-weight: 700;
    letter-spacing: 0.02em;
    border: none;
    border-radius: 10px;
    padding: 11px 16px;
    margin-top: 8px;
    box-shadow: 0 6px 18px rgba(37, 99, 235, 0.35);
    transition: transform 0.12s ease, box-shadow 0.2s ease;
}
div.stButton > button:hover {
    background: linear-gradient(90deg, #1d4ed8 0%, #0284c7 100%);
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(14, 165, 233, 0.42);
}

/* Image Frame */
[data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.2);
}

/* Sidebar */
[data-testid="stSidebar"],
section[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"],
.stSidebar {
    background: #060b16 !important;
    border-right: 1px solid rgba(30, 41, 59, 0.9) !important;
}
[data-testid="stSidebar"] > div,
[data-testid="stSidebarContent"] > div,
[data-testid="stSidebarUserContent"] > div {
    background-color: #060b16 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] strong {
    color: #f8fafc !important;
}
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] li {
    color: #cbd5e1 !important;
}
code, [data-testid="stSidebar"] code, .stCode {
    background-color: #1e293b !important;
    color: #38bdf8 !important;
    border: 1px solid #334155 !important;
    padding: 2px 7px !important;
    border-radius: 5px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(51, 65, 85, 0.65) !important;
    margin: 14px 0 !important;
}
[data-testid="stSidebar"] details {
    background-color: rgba(15, 23, 42, 0.85) !important;
    border: 1px solid rgba(51, 65, 85, 0.7) !important;
    border-radius: 10px !important;
}
[data-testid="stSidebar"] details summary {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
}
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarCollapsedControl"] button,
button[aria-label="Close sidebar"],
button[aria-label="Open sidebar"] {
    color: #94a3b8 !important;
}

/* Empty State Hint Cards */
.class-chip-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
    gap: 10px;
    margin-top: 12px;
}
.class-chip {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 12px;
    text-align: center;
    font-size: 13px;
    font-weight: 600;
    color: #e2e8f0;
}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# SUSTAINABLE DEVELOPMENT GOALS & CARBON DATA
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
    "cardboard": [
        "📦 <b>Cardboard Waste:</b>",
        "• Virgin cardboard: emits approx. 0.5–0.9 kg CO₂/kg.",
        "• Recycled cardboard: 0.2–0.4 kg CO₂/kg.",
        "♻️ Recycling reduces water, energy use, and deforestation.",
    ],
    "plastic": [
        "🧴 <b>Plastic Waste:</b>",
        "• PET (bottles): 2.1–3.5 kg CO₂/kg.",
        "• HDPE (containers): 1.7–2.8 kg CO₂/kg.",
        "• General plastic avg: 3–6 kg CO₂/kg.",
        "♻️ Recycling plastic saves up to 30–60% emissions.",
    ],
    "glass": [
        "🍾 <b>Glass Waste:</b>",
        "• New glass: 0.6–1.2 kg CO₂/kg due to melting.",
        "• Recycled glass: 0.2–0.4 kg CO₂/kg.",
        "♻️ Glass is 100% recyclable without quality loss.",
    ],
    "metal": [
        "🥫 <b>Metal Waste:</b>",
        "• Aluminum: 10–13 kg CO₂/kg (virgin).",
        "• Aluminum (Recycled): 0.6–1 kg CO₂/kg.",
        "• Steel: 1.8–2.5 kg CO₂/kg (60% less if recycled).",
        "♻️ Recycling metals saves significant energy.",
    ],
    "paper": [
        "📄 <b>Paper Waste:</b>",
        "• Virgin paper: 1.8–2.5 kg CO₂/kg.",
        "• Recycled paper: 0.9–1.5 kg CO₂/kg.",
        "♻️ Recycling paper reduces landfill methane & preserves forests.",
    ],
    "trash": [
        "🗑️ <b>Mixed General Trash:</b>",
        "• Emissions vary widely depending on materials.",
        "• Can exceed 5 kg CO₂/kg (esp. with food/plastic).",
        "♻️ Waste separation reduces footprint significantly.",
    ],
}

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
        st.error(f"Error loading model from {active_model_path}: {e}")

# --------------------------------------------------
# SIDEBAR CONFIGURATION
# --------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Classification Settings")
    confidence_threshold = st.slider(
        "Low Confidence Warning Threshold (%)",
        min_value=40.0,
        max_value=90.0,
        value=CALIBRATED_THRESHOLD,
        step=5.0,
        help="Alerts the user when model confidence is low, indicating uncertain predictions.",
    )
    st.markdown("---")
    st.markdown("### ℹ️ Active Model Information")
    st.markdown(f"**Loaded Architecture:** `{active_model_type}`")
    st.markdown(f"**Source File:** `{active_model_path.name if active_model_path else 'None'}`")
    st.markdown(f"**Target Classes ({len(CLASS_NAMES)}):**")
    for i, c in enumerate(CLASS_NAMES):
        st.markdown(f"  {i + 1}. {CLASS_ICONS.get(c, '•')} `{c}`")

    if EVAL_METRICS:
        st.markdown("---")
        with st.expander("📊 Held-Out Test Evaluation", expanded=False):
            acc_val = EVAL_METRICS.get("overall_accuracy", 0) * 100
            f1_val = EVAL_METRICS.get("macro_f1", 0)
            lat_info = EVAL_METRICS.get("latency", {}) if isinstance(EVAL_METRICS.get("latency"), dict) else {}
            lat_val = EVAL_METRICS.get(
                "average_latency_ms_per_image",
                lat_info.get("batch_mean_ms_per_image", lat_info.get("single_image_mean_ms", 0)),
            )
            st.metric("Official Test Accuracy", f"{acc_val:.2f}%")
            if DEDUP_METRICS:
                st.metric("Deduplicated Unseen Acc", f"{DEDUP_METRICS.get('overall_accuracy', 0) * 100:.2f}%")
            st.metric("Macro F1-Score", f"{f1_val:.4f}")
            st.metric("Batch Latency / Image", f"{lat_val:.2f} ms")
            n_official = EVAL_METRICS.get("num_samples", 4478)
            cap = f"Model: {EVAL_METRICS.get('selected_model', 'Trained Model')} on {n_official:,} official test images"
            if DEDUP_METRICS:
                cap += f" ({DEDUP_METRICS.get('num_samples', 0):,} strictly unseen after dedup)."
            else:
                cap += "."
            st.caption(cap)

    st.markdown("---")
    st.caption("ClassifAI uses MobileNetV2 with transfer learning and ImageNet weights.")

# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------
off_pill = (
    f'<span class="status-pill green">Official Test: {EVAL_METRICS.get("overall_accuracy", 0) * 100:.2f}%</span>'
    if EVAL_METRICS
    else ""
)
dedup_pill = (
    f'<span class="status-pill cyan">Unseen Dedup: {DEDUP_METRICS.get("overall_accuracy", 0) * 100:.2f}%</span>'
    if DEDUP_METRICS
    else ""
)

st.markdown(
    f"""
<div class="hero-card">
    <div class="hero-title">♻️ ClassifAI — Smart Waste Classifier</div>
    <p class="hero-subtitle">
        Upload a photo of waste to identify its material category, review top-3 model probabilities,
        and explore recycling carbon-footprint savings &amp; UN Sustainable Development Goals.
    </p>
    <div class="pill-row">
        <span class="status-pill">⚡ {active_model_type}</span>
        {off_pill}
        {dedup_pill}
        <span class="status-pill">🎯 Warning Threshold: {confidence_threshold:.0f}%</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

if not HAS_TF:
    st.warning(
        "⏳ **TensorFlow is not available in the local environment.**\n\n"
        f"The model file `{active_model_path.name if active_model_path else 'model'}` is present in `artifacts/models/`, "
        "but TensorFlow is required to run inference locally.\n\n"
        "Please install `requirements.txt` (or use Linux/WSL/Streamlit Cloud) and refresh this page."
    )
elif not model:
    st.error(
        "⚠️ **No trained model found!**\n\n"
        "Please place `garbage_classifier.keras` (or fallback `garbage_classifier.h5`) into "
        "`artifacts/models/` and follow `TRAINING_IN_COLAB.md`."
    )

# --------------------------------------------------
# FAST UPLOAD & CLASSIFICATION WORKFLOW
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a waste photo (JPG, JPEG, PNG — max 10 MB; compressed photos under 500 KB upload fastest)",
    type=["jpg", "jpeg", "png"],
    key="uploader",
)

if uploaded_file is None:
    st.markdown(
        """
        <div class="class-chip-grid">
            <div class="class-chip">📦 Cardboard</div>
            <div class="class-chip">🍾 Glass</div>
            <div class="class-chip">🥫 Metal</div>
            <div class="class-chip">📄 Paper</div>
            <div class="class-chip">🧴 Plastic</div>
            <div class="class-chip">🗑️ Trash</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif model:
    try:
        file_bytes = uploaded_file.getvalue()
        img_hash = hashlib.sha256(file_bytes).hexdigest()
        preview_bytes, batch_tensor, (orig_w, orig_h) = decode_and_build_preview(
            file_bytes, image_size=ACTIVE_INPUT_SIZE
        )
        size_kb = len(file_bytes) / 1024.0
    except Exception as e:
        st.error(f"Could not read uploaded image: {e}")
        st.stop()

    # Cache predictions in session_state per (image hash, model name) so threshold slider reruns are instant
    pred_cache = st.session_state.setdefault("classifai_pred_cache", {})
    cache_key = f"{active_model_path.name if active_model_path else 'none'}:{img_hash}"

    col1, col2, col3 = st.columns([1.05, 1.15, 1.0], gap="medium")

    with col1:
        st.markdown('<div class="section-header">📸 Uploaded Image</div>', unsafe_allow_html=True)
        st.image(preview_bytes, use_container_width=True)
        st.markdown(
            f'<div class="meta-caption">File: <b>{uploaded_file.name}</b> &bull; {size_kb:.0f} KB &bull; {orig_w}×{orig_h}px &rarr; {ACTIVE_INPUT_SIZE[0]}×{ACTIVE_INPUT_SIZE[1]}px</div>',
            unsafe_allow_html=True,
        )
        classify_btn = st.button("Classify Waste", type="primary")

    if classify_btn or cache_key in pred_cache:
        if cache_key not in pred_cache:
            with st.spinner("Analyzing material..."):
                preds = model.predict(batch_tensor, verbose=0)
                pred_cache[cache_key] = preds[0].astype(np.float32)

        summary = get_prediction_summary(
            pred_cache[cache_key],
            CLASS_NAMES,
            confidence_threshold=confidence_threshold,
        )
        prediction = summary["prediction"]
        confidence = summary["confidence"]
        sdgs = SDG_MAPPING.get(prediction, [])
        impact = IMPACT_MAPPING.get(prediction, [])
        is_low_confidence = summary["is_low_confidence"]
        is_ambiguous = summary["is_ambiguous"]

        if confidence >= 80.0:
            conf_color = "#4ade80"
        elif confidence >= confidence_threshold:
            conf_color = "#facc15"
        else:
            conf_color = "#fb923c"

        accent = CLASS_ACCENTS.get(prediction, "#facc15")
        icon = CLASS_ICONS.get(prediction, "♻️")

        with col2:
            st.markdown('<div class="section-header">🎯 Classification Result</div>', unsafe_allow_html=True)

            st.markdown(
                f"""
            <div class="prediction-card">
                <div class="pred-class" style="color:{accent};">
                    {icon} {prediction}
                </div>
                <div class="muted-label">Statistical Model Confidence</div>
                <div class="pred-conf" style="color:{conf_color};">
                    {confidence:.2f}%
                </div>
                <div class="conf-track">
                    <div class="conf-fill" style="width:{min(100.0, max(0.0, confidence)):.1f}%; background:{conf_color};"></div>
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )

            if is_low_confidence:
                st.markdown(
                    f"""
                <div class="warning-box">
                    ⚠️ <b>Low Confidence / Possible Unsupported Image ({confidence:.1f}% &lt; {confidence_threshold:.0f}% threshold)</b><br>
                    The model is uncertain about this classification. The item might be partially obscured,
                    contain mixed materials, have unusual lighting, or fall outside the 6 waste categories. Please verify manually.
                </div>
                """,
                    unsafe_allow_html=True,
                )
            elif is_ambiguous:
                st.markdown(
                    f"""
                <div class="warning-box">
                    ⚠️ <b>Closely Contested Prediction</b><br>
                    Top choice <b>{prediction.capitalize()} ({confidence:.1f}%)</b> is close to
                    <b>{summary['runner_up'].capitalize()} ({summary['runner_up_confidence']:.1f}%)</b>.
                    Please double-check the material type.
                </div>
                """,
                    unsafe_allow_html=True,
                )

            # Top-3 Class Probabilities
            top3_html = ['<div class="top3-card"><div class="muted-label" style="margin-top:0; margin-bottom:4px;">Top-3 Class Probabilities</div>']
            for cls_name, pct in summary["top3"]:
                bar_col = CLASS_ACCENTS.get(cls_name, "#38bdf8")
                c_icon = CLASS_ICONS.get(cls_name, "•")
                top3_html.append(
                    f'<div class="top3-row"><span>{c_icon} {cls_name.capitalize()}</span><span>{pct:.1f}%</span></div>'
                    f'<div class="top3-track"><div class="conf-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%; background:{bar_col};"></div></div>'
                )
            top3_html.append("</div>")
            st.markdown("".join(top3_html), unsafe_allow_html=True)

            # SDG Icons
            if sdgs:
                st.markdown(
                    '<div style="font-weight:700; font-size:13px; color:#e2e8f0; margin-bottom:8px;">Related UN Sustainable Development Goals</div>',
                    unsafe_allow_html=True,
                )
                sdg_cols = st.columns(len(sdgs))
                for c_box, num in zip(sdg_cols, sdgs):
                    with c_box:
                        sdg_icon_path = SDG_DIR / f"sdg_{num}.png"
                        if sdg_icon_path.exists():
                            st.image(str(sdg_icon_path), use_container_width=True)
                        else:
                            st.caption(f"SDG {num}")

        with col3:
            st.markdown('<div class="section-header eco">🌱 Carbon Footprint Awareness</div>', unsafe_allow_html=True)
            for line in impact:
                st.markdown(f'<div class="impact-box">{line}</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="impact-box" style="margin-top:10px; border-left-color:#34d399;">✅ Classified as <b>{prediction.capitalize()}</b> — recycle cleanly when uncontaminated.</div>',
                unsafe_allow_html=True,
            )

st.markdown("---")
st.caption(
    "Disclaimer: Classification results reflect statistical probabilities generated by MobileNetV2 and are not guaranteed "
    "to be 100% correct. SDG indicators and carbon estimates are provided for environmental education and awareness."
)
