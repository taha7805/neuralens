"""dashboard.py — NeuraLens landing page with KPI metrics and module overview."""
import streamlit as st
from app.components.cards import feature_card, page_header
from app.components.metrics import metrics_row


def render():
    page_header(
        "NeuraLens",
        "Unified Computer Vision Platform — Detection · Tracking · Recognition · OCR",
        "🔬",
    )

    metrics_row([
        {"label": "AI Modules",      "value": "5",      "delta": None},
        {"label": "Tasks Supported", "value": "7",      "delta": None},
        {"label": "API Endpoints",   "value": "8",      "delta": None},
        {"label": "Avg Inference",   "value": "~45 ms", "delta": None},
    ])

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🧩 Available Modules")

    col1, col2 = st.columns(2)

    with col1:
        feature_card(
            "🎯", "YOLOv8 Object Detection",
            "Real-time multi-object detection with confidence scores and "
            "annotated bounding boxes. Supports image upload and live webcam.",
            "Live",
        )
        feature_card(
            "📝", "Persian OCR",
            "Extract Farsi and English text using EasyOCR with "
            "region-level confidence scores and RTL text rendering.",
            "RTL Ready",
        )

    with col2:
        feature_card(
            "👤", "Face Recognition",
            "Detect and identify faces against a custom database. "
            "Add and remove people directly from the UI — no file management needed.",
            "Live",
        )
        feature_card(
            "🚗", "License Plate OCR",
            "Detect Iranian and international plates with adaptive preprocessing. "
            "Outputs normalised format: NN-LETTER-NNN for Iranian plates.",
            "Beta",
        )
        feature_card(
            "⚡", "FastAPI Backend",
            "Thread-safe REST API with auto-generated Swagger and ReDoc docs. "
            "All CV tasks accessible via HTTP — ready for integration.",
            "Live",
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### 🏗️ Architecture")
    st.markdown("""
    <div class="glass-card">
        <p style="color:#94a3b8; margin:0; line-height:1.9; font-size:0.9rem;">
            <strong style="color:#818cf8;">Streamlit UI</strong> →
            multipage dashboard with realtime webcam inference via <code>streamlit-webrtc</code><br>
            <strong style="color:#818cf8;">FastAPI Backend</strong> →
            modular REST endpoints for all CV tasks, auto-documented at <code>/docs</code><br>
            <strong style="color:#818cf8;">Detection Engines</strong> →
            YOLOv8 (ultralytics), face_recognition (dlib HOG/CNN), EasyOCR<br>
            <strong style="color:#818cf8;">Config-driven</strong> →
            all thresholds and paths in <code>config/config.yaml</code>
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 🚀 Quick Start")
    st.code(
        "pip install -r requirements.txt\n"
        "python run.py\n\n"
        "# API  → http://localhost:8000/docs\n"
        "# UI   → http://localhost:8501",
        language="bash",
    )
