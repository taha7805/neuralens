import streamlit as st


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 1rem 0 1.5rem;'>
            <div style='font-size:2.5rem;'>🔬</div>
            <h2 style='color:#818cf8; font-size:1.1rem; font-weight:700; letter-spacing:2px; margin:0;'>
                NEURALENS
            </h2>
            <p style='color:#475569; font-size:0.75rem; margin:0;'>v1.2.2 — Production</p>
        </div>
        <hr style='border-color:rgba(99,102,241,0.2); margin: 0 0 1rem;'>
        """, unsafe_allow_html=True)

        pages = {
            "🏠  Dashboard":        "Dashboard",
            "🎯  Object Detection": "YOLO Detection",
            "👤  Face Recognition": "Face Recognition",
            "📝  Persian OCR":      "Persian OCR",
            "🚗  License Plate":    "License Plate",
            "⚙️  Settings":         "Settings",
        }

        selection = st.radio(
            label="Navigation",
            options=list(pages.keys()),
            label_visibility="collapsed",
        )

        st.markdown(
            "<hr style='border-color:rgba(99,102,241,0.15); margin: 1rem 0;'>",
            unsafe_allow_html=True,
        )
        st.markdown("""
        <div style='padding: 0.75rem; background: rgba(99,102,241,0.08);
                    border-radius: 10px; border: 1px solid rgba(99,102,241,0.2);'>
            <p style='color:#64748b; font-size:0.72rem; margin:0; text-align:center;'>
                Built with ❤️ using<br>
                <span style='color:#818cf8;'>Streamlit · FastAPI · YOLOv8</span>
            </p>
        </div>
        """, unsafe_allow_html=True)

        return pages[selection]
