import time
import cv2
import streamlit as st
from PIL import Image

from app.components.cards import page_header
from app.components.metrics import metrics_row
from utils.image_utils import pil_to_cv2, streamlit_image


@st.cache_resource(show_spinner="Loading License Plate OCR engine…")
def _load_plate_ocr():
    from ocr.license_plate.plate_ocr import PlateOCR
    from config.settings import settings
    return PlateOCR(languages=settings.plate.languages, gpu=settings.ocr.gpu)


def render():
    page_header(
        "License Plate Detection & OCR",
        "Detect and read Iranian / standard license plates from images",
        "🚗",
    )

    uploaded = st.file_uploader(
        "Upload an image with a visible license plate",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        bgr = pil_to_cv2(pil_img)

        with st.spinner("Detecting plates…"):
            try:
                plate_ocr = _load_plate_ocr()
                t0 = time.perf_counter()
                plates = plate_ocr.read(bgr)
                elapsed_ms = (time.perf_counter() - t0) * 1000
                annotated = plate_ocr.annotate(bgr, plates)

                col_img, col_res = st.columns([1, 1])

                with col_img:
                    st.markdown("**Annotated Result**")
                    st.image(streamlit_image(annotated), use_container_width=True)

                with col_res:
                    metrics_row([
                        {"label": "Plates Found", "value": str(len(plates))},
                        {"label": "Inference",    "value": f"{elapsed_ms:.0f} ms"},
                    ])

                    if plates:
                        st.markdown("#### 🔢 Detected Plates")
                        for i, p in enumerate(plates):
                            text = p.ocr_text if p.ocr_text else "— unreadable —"
                            conf_label = f"{p.confidence:.0%}" if p.confidence else "—"
                            st.markdown(
                                f'<div class="glass-card" style="text-align:center;">'
                                f'<p style="color:#64748b; font-size:0.75rem; margin:0;">Plate #{i+1}</p>'
                                f'<h2 style="color:#818cf8; font-size:1.6rem; letter-spacing:4px; margin:0.4rem 0;">'
                                f'{text}</h2>'
                                f'<span class="badge badge-green">Confidence: {conf_label}</span>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

                            # Show cropped plate
                            x1, y1, x2, y2 = p.box
                            crop = bgr[y1:y2, x1:x2]
                            if crop.size > 0:
                                crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                st.image(crop_rgb, caption=f"Plate #{i+1} crop",
                                         use_container_width=True)
                    else:
                        st.warning(
                            "No license plate detected. Ensure the plate is clearly visible "
                            "and the image is well-lit."
                        )

            except Exception as e:
                st.error(f"Plate detection failed: {e}")
