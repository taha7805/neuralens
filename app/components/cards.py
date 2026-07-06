import streamlit as st


def stat_card(icon: str, title: str, value: str, badge: str = "", badge_type: str = "blue"):
    st.markdown(f"""
    <div class="glass-card" style="text-align:center;">
        <div style="font-size:2rem;">{icon}</div>
        <p style="color:#64748b; font-size:0.75rem; text-transform:uppercase;
                  letter-spacing:1px; margin:0.5rem 0 0.2rem;">{title}</p>
        <h2 style="color:#818cf8; font-size:1.8rem; font-weight:700; margin:0;">{value}</h2>
        {"" if not badge else f'<span class="badge badge-{badge_type}">{badge}</span>'}
    </div>
    """, unsafe_allow_html=True)


def feature_card(icon: str, title: str, description: str, badge: str = ""):
    st.markdown(f"""
    <div class="glass-card" style="display:flex; gap:1rem; align-items:flex-start;">
        <div style="font-size:2rem; min-width:40px;">{icon}</div>
        <div>
            <h4 style="color:#e2e8f0; margin:0 0 0.3rem; font-size:1rem;">{title}
                {"" if not badge else f' <span class="badge badge-green">{badge}</span>'}
            </h4>
            <p style="color:#64748b; margin:0; font-size:0.85rem; line-height:1.5;">{description}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


def result_card(title: str, content: str, icon: str = "✅"):
    st.markdown(f"""
    <div class="glass-card">
        <h4 style="color:#818cf8; margin:0 0 0.8rem; font-size:0.9rem;
                   text-transform:uppercase; letter-spacing:1px;">{icon} {title}</h4>
        <p style="color:#e2e8f0; margin:0; font-size:0.95rem; line-height:1.7;
                  direction:rtl; text-align:right;">{content}</p>
    </div>
    """, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", icon: str = ""):
    st.markdown(f"""
    <div style="padding: 1.5rem 0 1rem;">
        <h1 style="margin:0; font-size:1.9rem; font-weight:700;">
            {icon} {title}
        </h1>
        {f'<p style="color:#64748b; margin:0.3rem 0 0; font-size:0.95rem;">{subtitle}</p>' if subtitle else ''}
    </div>
    <hr style="border-color:rgba(99,102,241,0.2); margin-bottom:1.5rem;">
    """, unsafe_allow_html=True)
