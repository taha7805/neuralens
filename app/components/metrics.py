import streamlit as st


def metrics_row(items: list[dict]):
    """
    items: list of dicts with keys: label, value, delta (optional)
    """
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            st.metric(
                label=item.get("label", ""),
                value=item.get("value", "—"),
                delta=item.get("delta"),
            )


def fps_badge(fps: float):
    color = "#10b981" if fps >= 20 else "#fbbf24" if fps >= 10 else "#f87171"
    st.markdown(
        f'<span style="background:rgba(0,0,0,0.3); border:1px solid {color}; '
        f'color:{color}; padding:3px 10px; border-radius:20px; font-size:0.8rem; '
        f'font-weight:600;">⚡ {fps:.1f} FPS</span>',
        unsafe_allow_html=True,
    )


def detection_count_badge(count: int):
    color = "#818cf8"
    st.markdown(
        f'<span style="background:rgba(99,102,241,0.1); border:1px solid {color}; '
        f'color:{color}; padding:3px 10px; border-radius:20px; font-size:0.8rem; '
        f'font-weight:600;">🎯 {count} detected</span>',
        unsafe_allow_html=True,
    )
