import time
import streamlit as st
from PIL import Image

from app.components.cards import page_header
from app.components.metrics import metrics_row
from utils.image_utils import pil_to_cv2, streamlit_image


@st.cache_resource(show_spinner="Loading EasyOCR (Persian + English)…")
def _load_ocr():
    from ocr.persian.persian_ocr import PersianOCR
    from config.settings import settings
    return PersianOCR(
        languages=settings.ocr.languages,
        gpu=settings.ocr.gpu,
        paragraph=settings.ocr.paragraph,
    )


def render():
    page_header(
        "Persian OCR",
        "Extract Farsi & English text from images — powered by EasyOCR",
        "📝",
    )

    uploaded = st.file_uploader(
        "Upload an image containing Persian or English text",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    show_regions = st.checkbox("Highlight text regions on image", value=True)

    if uploaded:
        pil_img = Image.open(uploaded).convert("RGB")
        bgr = pil_to_cv2(pil_img)

        with st.spinner("Running OCR…"):
            try:
                ocr = _load_ocr()
                t0 = time.perf_counter()
                results = ocr.extract(bgr)
                elapsed_ms = (time.perf_counter() - t0) * 1000

                col_img, col_text = st.columns([1, 1])

                with col_img:
                    if show_regions and results:
                        # Pass pre-computed results — no double inference
                        annotated = ocr.annotate(bgr, results=results)
                        st.image(streamlit_image(annotated),
                                 caption="Detected regions", use_container_width=True)
                    else:
                        st.image(pil_img, use_container_width=True)

                with col_text:
                    metrics_row([
                        {"label": "Regions Found", "value": str(len(results))},
                        {"label": "Inference",     "value": f"{elapsed_ms:.0f} ms"},
                    ])
                    st.markdown("<br>", unsafe_allow_html=True)

                    if results:
                        full_text = "\n".join(r["text"] for r in results)
                        st.markdown("#### 📄 Extracted Text")
                        st.markdown(
                            f'<div class="glass-card" style="direction:rtl; text-align:right; '
                            f'font-size:1rem; line-height:1.9; color:#e2e8f0;">'
                            f'{full_text.replace(chr(10), "<br>")}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.download_button(
                            "⬇️ Download extracted text",
                            data=full_text,
                            file_name="extracted_text.txt",
                            mime="text/plain",
                        )

                        st.markdown("#### 🔍 Region Details")
                        for i, r in enumerate(results):
                            conf_color = "#10b981" if r["confidence"] > 0.7 else "#fbbf24"
                            st.markdown(
                                f'<div style="padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.06);">'
                                f'<span style="color:#64748b; font-size:0.78rem;">Region {i+1}</span> '
                                f'<span style="color:#e2e8f0; margin-left:8px; direction:rtl;">{r["text"]}</span> '
                                f'<span style="color:{conf_color}; font-size:0.78rem; float:right;">'
                                f'{r["confidence"]:.1%}</span></div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.warning("No text detected. Try a clearer image.")

            except Exception as e:
                st.error(f"OCR failed: {e}")
