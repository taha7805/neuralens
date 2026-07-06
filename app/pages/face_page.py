import time
import streamlit as st
from PIL import Image

from app.components.cards import page_header
from app.components.metrics import metrics_row
from utils.image_utils import pil_to_cv2, streamlit_image


# ── Singleton DB + Recognizer ─────────────────────────────────────────────────

def _get_db():
    """Return a singleton FaceDatabase, loaded once per session."""
    if "face_db" not in st.session_state:
        from detection.face.face_database import FaceDatabase
        from config.settings import settings
        db = FaceDatabase(settings.paths.faces_dir)
        db.load()
        st.session_state["face_db"] = db
    return st.session_state["face_db"]


def _get_recognizer():
    if "face_recognizer" not in st.session_state:
        from detection.face.face_recognition_engine import FaceRecognizer
        from config.settings import settings
        db = _get_db()
        st.session_state["face_recognizer"] = FaceRecognizer(
            db=db,
            tolerance=settings.face.tolerance,
            model=settings.face.model,
            upsample=settings.face.upsample,
            unknown_label=settings.face.unknown_label,
        )
    return st.session_state["face_recognizer"]


def _reset_recognizer():
    for key in ("face_db", "face_recognizer"):
        st.session_state.pop(key, None)


# ── Page ──────────────────────────────────────────────────────────────────────

def render():
    page_header("Face Recognition", "Fully automatic — add faces directly from the UI", "👤")

    db = _get_db()
    stats = db.stats()

    # ── DB Status bar ────────────────────────────────────────
    col_stat, col_btn = st.columns([3, 1])
    with col_stat:
        badge = "badge-green" if stats["total"] > 0 else "badge-orange"
        names_preview = ", ".join(stats["names"][:5])
        if len(stats["names"]) > 5:
            names_preview += f" +{len(stats['names'])-5} more"
        st.markdown(
            f'<span class="badge {badge}">👥 {stats["total"]} known faces</span>'
            + (f'<span style="color:#64748b; font-size:0.8rem; margin-left:10px;">{names_preview}</span>'
               if stats["names"] else ""),
            unsafe_allow_html=True,
        )
    with col_btn:
        if st.button("🔄 Reload DB"):
            _reset_recognizer()
            st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Tabs ──────────────────────────────────────────────────
    tab_recognize, tab_add, tab_manage, tab_webcam = st.tabs([
        "🔍 Recognize", "➕ Add Face", "🗂️ Manage", "📷 Webcam"
    ])

    # ════════════════════════════════════════════════════════════
    # TAB 1 — Recognize
    # ════════════════════════════════════════════════════════════
    with tab_recognize:
        uploaded = st.file_uploader(
            "Upload a photo to identify faces",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="rec_upload",
        )
        if uploaded:
            if stats["total"] == 0:
                st.warning("⚠️ No faces in database yet. Go to **➕ Add Face** tab to register someone.")
            else:
                pil_img = Image.open(uploaded).convert("RGB")
                bgr = pil_to_cv2(pil_img)
                try:
                    recognizer = _get_recognizer()
                    t0 = time.perf_counter()
                    results = recognizer.recognize(bgr)
                    elapsed_ms = (time.perf_counter() - t0) * 1000
                    annotated = recognizer.annotate(bgr, results)

                    col_orig, col_ann = st.columns(2)
                    with col_orig:
                        st.markdown("**Original**")
                        st.image(pil_img, use_container_width=True)
                    with col_ann:
                        st.markdown("**Result**")
                        st.image(streamlit_image(annotated), use_container_width=True)

                    known_count = sum(1 for r in results if r.is_known)
                    unknown_count = len(results) - known_count
                    metrics_row([
                        {"label": "Faces Detected", "value": str(len(results))},
                        {"label": "Identified",     "value": str(known_count)},
                        {"label": "Unknown",        "value": str(unknown_count)},
                        {"label": "Inference",      "value": f"{elapsed_ms:.0f} ms"},
                    ])

                    if results:
                        st.markdown("#### 📋 Detail")
                        for r in results:
                            color = "#10b981" if r.is_known else "#f87171"
                            icon = "✅" if r.is_known else "❓"
                            st.markdown(
                                f'<div style="padding:10px 14px; margin:6px 0; '
                                f'background:rgba(255,255,255,0.04); border-radius:10px; '
                                f'border-left:3px solid {color};">'
                                f'<span style="font-size:1rem;">{icon}</span> '
                                f'<strong style="color:{color};">{r.name}</strong>'
                                f'<span style="color:#64748b; font-size:0.82rem; float:right;">'
                                f'confidence: {r.confidence:.0f}%</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("No faces detected in this photo.")
                except Exception as e:
                    st.error(f"Recognition error: {e}")

    # ════════════════════════════════════════════════════════════
    # TAB 2 — Add Face
    # ════════════════════════════════════════════════════════════
    with tab_add:
        st.markdown(
            '<div class="glass-card">'
            '<p style="color:#94a3b8; font-size:0.88rem; margin:0; line-height:1.7;">'
            '📌 <strong style="color:#818cf8;">How it works:</strong> '
            'Enter the person\'s name, upload a clear frontal photo, and click Register. '
            'The face is encoded and saved automatically — no manual file management needed.'
            '</p></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

        person_name = st.text_input(
            "Person's full name",
            placeholder="e.g. Ali Mohammadi",
            key="add_name",
        )
        face_file = st.file_uploader(
            "Upload a clear photo (one face only)",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="add_photo",
        )

        if face_file:
            preview = Image.open(face_file).convert("RGB")
            col_prev, col_info = st.columns([1, 2])
            with col_prev:
                st.image(preview, caption="Preview", use_container_width=True)
            with col_info:
                st.markdown(
                    f'<p style="color:#94a3b8; font-size:0.85rem;">'
                    f'File: <strong>{face_file.name}</strong><br>'
                    f'Size: {face_file.size // 1024} KB<br>'
                    f'Resolution: {preview.width}×{preview.height}'
                    f'</p>',
                    unsafe_allow_html=True,
                )

        if st.button("💾 Register Face", type="primary"):
            if not person_name.strip():
                st.error("Please enter the person's name.")
            elif not face_file:
                st.error("Please upload a photo.")
            else:
                with st.spinner("Encoding face…"):
                    face_file.seek(0)
                    img_bytes = face_file.read()
                    success, msg = db.add_face_from_bytes(
                        person_name.strip(), img_bytes, face_file.name
                    )
                if success:
                    st.success(msg)
                    _reset_recognizer()   # force recognizer reload with new DB
                    st.rerun()
                else:
                    st.error(msg)

    # ════════════════════════════════════════════════════════════
    # TAB 3 — Manage
    # ════════════════════════════════════════════════════════════
    with tab_manage:
        names = db.list_names()
        if not names:
            st.info("No faces registered yet. Go to **➕ Add Face** to add someone.")
        else:
            st.markdown(f"**{len(names)} registered people:**")
            for name in names:
                col_name, col_del = st.columns([4, 1])
                with col_name:
                    st.markdown(
                        f'<div style="padding:10px 14px; background:rgba(255,255,255,0.04); '
                        f'border-radius:10px; border:1px solid rgba(99,102,241,0.2);">'
                        f'👤 <strong style="color:#e2e8f0;">{name}</strong>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with col_del:
                    if st.button("🗑️", key=f"del_{name}", help=f"Remove {name}"):
                        ok, msg = db.remove_face(name)
                        if ok:
                            st.success(msg)
                            _reset_recognizer()
                            st.rerun()
                        else:
                            st.error(msg)

    # ════════════════════════════════════════════════════════════
    # TAB 4 — Webcam
    # ════════════════════════════════════════════════════════════
    with tab_webcam:
        if stats["total"] == 0:
            st.warning("⚠️ Register at least one face first in the **➕ Add Face** tab.")
        else:
            st.info(f"Live recognition against {stats['total']} known faces. Click **Start** to begin.")
            st.warning(
                "⚠️ **Cloud/remote deployment note:** `streamlit-webrtc` requires a "
                "TURN/STUN server to work in cloud environments. "
                "Camera access works reliably only on `localhost`."
            )
            try:
                from streamlit_webrtc import webrtc_streamer
                import av

                _recognizer = _get_recognizer()

                def _face_cb(frame: av.VideoFrame) -> av.VideoFrame:
                    bgr = frame.to_ndarray(format="bgr24")
                    try:
                        results   = _recognizer.recognize(bgr)
                        annotated = _recognizer.annotate(bgr, results)
                    except Exception as exc:
                        annotated = bgr.copy()
                        cv2.putText(annotated, f"Error: {exc}", (8, 28),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
                    return av.VideoFrame.from_ndarray(annotated, format="bgr24")

                _RTC = {"iceServers": [
                    {"urls": ["stun:stun.l.google.com:19302"]},
                    {"urls": ["stun:stun1.l.google.com:19302"]},
                    {"urls": ["stun:stun2.l.google.com:19302"]},
                ]}
                webrtc_streamer(
                    key="face-live",
                    video_frame_callback=_face_cb,
                    rtc_configuration=_RTC,
                    media_stream_constraints={
                        "video": {"width": {"ideal": 640}, "height": {"ideal": 480},
                                  "frameRate": {"ideal": 15, "max": 30}},
                        "audio": False,
                    },
                    async_processing=False,
                )
            except ImportError:
                st.warning("Install: `pip install streamlit-webrtc av`")
