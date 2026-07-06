import streamlit as st
from app.components.cards import page_header


def render():
    page_header("Settings", "Configure models, thresholds, and platform options", "⚙️")

    # Load current overrides if any
    ov = st.session_state.get("settings_override", {})

    st.markdown("### 🎯 Detection Thresholds")
    col1, col2 = st.columns(2)

    with col1:
        yolo_conf = st.slider("YOLO Confidence", 0.1, 1.0, ov.get("yolo_conf", 0.50), 0.05)
        yolo_iou  = st.slider("YOLO IoU Threshold", 0.1, 1.0, ov.get("yolo_iou", 0.45), 0.05)

    with col2:
        face_tol   = st.slider("Face Recognition Tolerance", 0.1, 1.0, ov.get("face_tolerance", 0.50), 0.05)
        plate_conf = st.slider("Plate Detection Confidence", 0.1, 1.0, ov.get("plate_conf", 0.60), 0.05)

    st.markdown("### 🤖 Model Paths")
    yolo_model = st.text_input("YOLOv8 Model Path", value=ov.get("yolo_model", "models/yolov8n.pt"))

    st.markdown("### 🌐 OCR Languages")
    ocr_langs = st.multiselect(
        "OCR Languages",
        ["fa", "en", "ar", "de", "fr", "es"],
        default=ov.get("ocr_langs", ["fa", "en"]),
    )

    st.markdown("### 🖥️ Inference Device")
    device = st.radio("Device", ["cpu", "cuda"], horizontal=True,
                      index=["cpu", "cuda"].index(ov.get("device", "cpu")))

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("💾 Save Settings", type="primary"):
        st.session_state["settings_override"] = {
            "yolo_conf":     yolo_conf,
            "yolo_iou":      yolo_iou,
            "face_tolerance": face_tol,
            "plate_conf":    plate_conf,
            "yolo_model":    yolo_model,
            "ocr_langs":     ocr_langs,
            "device":        device,
        }
        # Clear face recognizer so it picks up new tolerance on next use.
        # We do NOT call st.cache_resource.clear() to avoid nuking the face DB.
        for key in ("face_db", "face_recognizer"):
            st.session_state.pop(key, None)
        st.success("✅ Settings saved. Navigate to any page to apply the new thresholds.")

    if ov:
        st.info("ℹ️ Custom settings are active for this session.")

    st.markdown("### 📋 System Info")
    import platform, sys
    st.markdown(f"""
    <div class="glass-card">
        <p style="color:#94a3b8; font-size:0.85rem; margin:0; line-height:1.9;">
            <strong style="color:#818cf8;">Python:</strong> {sys.version.split()[0]}<br>
            <strong style="color:#818cf8;">OS:</strong> {platform.system()} {platform.release()}<br>
            <strong style="color:#818cf8;">Platform:</strong> {platform.machine()}
        </p>
    </div>
    """, unsafe_allow_html=True)

    try:
        import torch
        cuda_available = torch.cuda.is_available()
        gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"
        st.markdown(f"""
        <div class="glass-card">
            <p style="color:#94a3b8; font-size:0.85rem; margin:0; line-height:1.9;">
                <strong style="color:#818cf8;">CUDA Available:</strong>
                <span class="badge {'badge-green' if cuda_available else 'badge-red'}">
                    {'Yes' if cuda_available else 'No'}</span><br>
                <strong style="color:#818cf8;">GPU:</strong> {gpu_name}
            </p>
        </div>
        """, unsafe_allow_html=True)
    except ImportError:
        pass
