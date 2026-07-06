import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from app.styles.theme import inject_css
from app.components.navbar import render_sidebar

st.set_page_config(
    page_title="NeuraLens",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_css()


def main():
    page = render_sidebar()

    if page == "Dashboard":
        from app.pages.dashboard import render
    elif page == "YOLO Detection":
        from app.pages.yolo_page import render
    elif page == "Face Recognition":
        from app.pages.face_page import render
    elif page == "Persian OCR":
        from app.pages.ocr_page import render
    elif page == "License Plate":
        from app.pages.license_plate_page import render
    elif page == "Settings":
        from app.pages.settings_page import render
    else:
        from app.pages.dashboard import render

    render()


if __name__ == "__main__":
    main()
