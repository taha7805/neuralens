"""
yolo_page.py — Object Detection UI
Supports COCO-80, Open Images V7 (601 classes), and YOLO-World (open vocabulary).
"""
import time
import streamlit as st
from PIL import Image

from app.components.cards import page_header
from app.components.metrics import metrics_row
from detection.yolo.yolo_detector import MODEL_REGISTRY
from utils.image_utils import pil_to_cv2, streamlit_image

_RTC_CONFIG = {
    "iceServers": [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
}


@st.cache_resource(show_spinner="Loading model…")
def _load_detector(model_key: str):
    from detection.yolo.yolo_detector import YOLODetector
    from config.settings import settings
    cfg = MODEL_REGISTRY[model_key]
    return YOLODetector(
        model_path=cfg["weights"],
        confidence=0.25,
        iou=0.45,
        device=settings.yolo.device,
        model_type=cfg["type"],
    )


def _model_selector() -> tuple:
    """Render model selector and return (model_key, world_classes_str)."""
    options = {k: v["label"] for k, v in MODEL_REGISTRY.items()}
    model_key = st.selectbox(
        "🤖 Detection model",
        options=list(options.keys()),
        format_func=lambda k: options[k],
        index=0,
        help=(
            "COCO-80: standard 80 classes  |  "
            "Open Images V7: 601 classes  |  "
            "YOLO-World: type any object name"
        ),
    )
    cfg = MODEL_REGISTRY[model_key]
    st.caption(f"ℹ️ {cfg['desc']}")

    world_classes = ""
    if cfg["type"] == "world":
        world_classes = st.text_input(
            "🔍 Objects to detect (comma-separated)",
            value="telephone, padlock, key, bread, dice, binoculars, money, egg, boot, radio",
            help="Type the names of objects you want to detect — any word works",
        )

    return model_key, world_classes


def render():
    page_header("Object Detection", "YOLOv8 — COCO-80 · Open Images V7 · YOLO-World", "🎯")

    tab_upload, tab_webcam = st.tabs(["📁 Upload Image", "📷 Webcam (Live)"])

    # ── Upload ────────────────────────────────────────────────
    with tab_upload:
        model_key, world_classes = _model_selector()

        _ov = st.session_state.get("settings_override", {})
        conf_thresh = st.slider(
            "Confidence threshold", 0.05, 1.0,
            _ov.get("yolo_conf", 0.25), 0.05,
        )

        uploaded = st.file_uploader(
            "Drop an image here",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
        )

        if uploaded:
            pil_img = Image.open(uploaded).convert("RGB")
            bgr     = pil_to_cv2(pil_img)

            try:
                detector = _load_detector(model_key)

                # YOLO-World: apply text prompt classes
                if MODEL_REGISTRY[model_key]["type"] == "world" and world_classes.strip():
                    classes = [c.strip() for c in world_classes.split(",") if c.strip()]
                    detector.set_world_classes(classes)

                t0         = time.perf_counter()
                detections = detector.detect(bgr, confidence=conf_thresh)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                annotated  = detector.annotate(bgr, detections)

                col_orig, col_ann = st.columns(2)
                with col_orig:
                    st.markdown("**Original**")
                    st.image(pil_img, use_container_width=True)
                with col_ann:
                    st.markdown("**Detected**")
                    st.image(streamlit_image(annotated), use_container_width=True)

                metrics_row([
                    {"label": "Objects Found", "value": str(len(detections))},
                    {"label": "Inference",     "value": f"{elapsed_ms:.0f} ms"},
                    {"label": "Model Classes", "value": str(MODEL_REGISTRY[model_key]["classes"] or "∞")},
                    {"label": "Threshold",     "value": f"{conf_thresh:.0%}"},
                ])

                if detections:
                    st.markdown("#### 🗂️ Detection Results")
                    st.table([
                        {
                            "Class":      d.class_name,
                            "Confidence": f"{d.confidence:.1%}",
                            "Box":        f"({d.box[0]},{d.box[1]}) → ({d.box[2]},{d.box[3]})",
                        }
                        for d in detections
                    ])
                else:
                    st.info(
                        "No objects detected. Try lowering the confidence threshold "
                        "or switch to **Open Images V7** / **YOLO-World** for more classes."
                    )

            except Exception as e:
                st.error(f"Detection failed: {e}")

    # ── Webcam ────────────────────────────────────────────────
    with tab_webcam:
        model_key_cam, world_classes_cam = _model_selector()

        st.info("Click **START** to open your camera. Each frame is processed in real-time.")
        st.warning(
            "⚠️ Works on `localhost`. Cloud deployments need a TURN server."
        )

        try:
            from streamlit_webrtc import webrtc_streamer
            import av

            _mk   = model_key_cam
            _wc   = world_classes_cam
            _conf = st.slider("Webcam confidence", 0.05, 1.0, 0.25, 0.05, key="cam_conf")

            _det = _load_detector(_mk)
            if MODEL_REGISTRY[_mk]["type"] == "world" and _wc.strip():
                _det.set_world_classes([c.strip() for c in _wc.split(",") if c.strip()])

            def _yolo_cb(frame: av.VideoFrame) -> av.VideoFrame:
                bgr = frame.to_ndarray(format="bgr24")
                try:
                    dets = _det.detect(bgr, confidence=_conf)
                    out  = _det.annotate(bgr, dets)
                except Exception as exc:
                    out = bgr.copy()
                    cv2.putText(out, f"Error: {exc}", (8, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
                return av.VideoFrame.from_ndarray(out, format="bgr24")

            webrtc_streamer(
                key=f"yolo-{_mk}",
                video_frame_callback=_yolo_cb,
                rtc_configuration=_RTC_CONFIG,
                media_stream_constraints={
                    "video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                              "frameRate": {"ideal": 15, "max": 30}},
                    "audio": False,
                },
                async_processing=False,
            )
        except ImportError:
            st.warning("Install: `pip install streamlit-webrtc av`")
