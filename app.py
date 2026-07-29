import os
import base64
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from PIL import Image

from config import DISEASE_CONFIG
from utils import load_artifact, predict_risk

# --------------------------------------------------------------------------
# Logo / page icon
# --------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
LOGO_PATH = os.path.join(APP_DIR, "assets", "logo.png")


@st.cache_data
def get_logo_data_uri(path):
    """Read the logo once and return it as a base64 data URI for inline <img> use."""
    with open(path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{encoded}"


if os.path.exists(LOGO_PATH):
    PAGE_ICON = Image.open(LOGO_PATH)
    LOGO_DATA_URI = get_logo_data_uri(LOGO_PATH)
else:
    PAGE_ICON = "🌐"  # fallback if the logo file isn't bundled with the app
    LOGO_DATA_URI = None

st.set_page_config(page_title="MultiCure AI", page_icon=PAGE_ICON, layout="wide")

ACCENT_DEFAULT = "#0EA5A0"  # signature "ECG teal" — used anywhere a module accent isn't active


# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
def inject_base_css():
    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500;600&display=swap');

    :root {{
        --ink: #0B1220;
        --ink-soft: #475569;
        --paper: #F6F7F9;
        --panel: #FFFFFF;
        --line: #E4E7EC;
        --accent: {ACCENT_DEFAULT};
        --danger: #DC2626;
        --safe: #16A34A;
    }}

    html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
    h1, h2, h3, .mc-display {{ font-family: 'Space Grotesk', sans-serif; }}
    .mc-mono {{ font-family: 'IBM Plex Mono', monospace; }}

    .stApp {{ background: var(--paper); }}
    .main .block-container {{ padding-top: 2rem; max-width: 1100px; }}

    /* Sidebar */
    section[data-testid="stSidebar"] {{
        background: var(--ink);
        border-right: 1px solid #1E293B;
    }}
    section[data-testid="stSidebar"] * {{ color: #E2E8F0 !important; }}
    section[data-testid="stSidebar"] .stButton>button {{
        background: transparent;
        border: 1px solid transparent;
        text-align: left;
        justify-content: flex-start;
        width: 100%;
        font-weight: 500;
        padding: 0.5rem 0.75rem;
        border-radius: 8px;
    }}
    section[data-testid="stSidebar"] .stButton>button:hover {{
        background: rgba(255,255,255,0.06);
        border-color: rgba(255,255,255,0.1);
    }}
    section[data-testid="stSidebar"] .stButton>button[kind="primary"] {{
        background: rgba(14,165,160,0.18);
        border: 1px solid var(--accent);
        color: #fff !important;
    }}
    section[data-testid="stSidebar"] input {{
        background: #101A2E !important;
        color: #E2E8F0 !important;
        border-color: #1E293B !important;
    }}

    /* Buttons (main area) */
    .stButton>button {{
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid var(--line);
    }}
    .stButton>button[kind="primary"] {{
        background: var(--accent);
        border-color: var(--accent);
    }}

    /* Cards */
    .mc-card {{
        background: var(--panel);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        height: 100%;
        transition: box-shadow .15s ease, transform .15s ease;
    }}
    .mc-card:hover {{ box-shadow: 0 6px 18px rgba(15,23,42,0.08); transform: translateY(-2px); }}
    .mc-icon-badge {{
        display: inline-flex; align-items: center; justify-content: center;
        width: 42px; height: 42px; border-radius: 10px;
        font-size: 1.3rem; margin-bottom: 0.6rem;
    }}
    .mc-card-title {{ font-family: 'Space Grotesk', sans-serif; font-weight: 600; font-size: 1.02rem; color: var(--ink); margin: 0 0 0.25rem 0; }}
    .mc-card-desc {{ color: var(--ink-soft); font-size: 0.86rem; line-height: 1.35; min-height: 2.6em; }}
    .mc-accuracy-pill {{
        display: inline-block; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem;
        color: var(--ink-soft); background: var(--paper); border: 1px solid var(--line);
        border-radius: 999px; padding: 2px 9px; margin-top: 0.5rem;
    }}

    /* Hero */
    .mc-hero {{
        background: linear-gradient(135deg, var(--ink) 0%, #10233A 100%);
        border-radius: 16px; padding: 2.1rem 2.3rem; color: #fff; margin-bottom: 1.6rem;
    }}
    .mc-hero h1 {{ color: #fff; margin: 0 0 0.4rem 0; font-size: 2.1rem; }}
    .mc-hero p {{ color: #B8C4D9; margin: 0; font-size: 0.98rem; max-width: 640px; }}
    .mc-hero-stats {{ display: flex; gap: 2.2rem; margin-top: 1.3rem; }}
    .mc-hero-stat-num {{ font-family: 'IBM Plex Mono', monospace; font-size: 1.5rem; color: var(--accent); font-weight: 600; }}
    .mc-hero-stat-label {{ font-size: 0.76rem; color: #93A4BD; text-transform: uppercase; letter-spacing: 0.04em; }}

    /* Module header */
    .mc-module-header {{ display: flex; align-items: center; gap: 0.9rem; margin-bottom: 0.2rem; }}
    .mc-module-badge {{
        width: 52px; height: 52px; border-radius: 12px; display: flex; align-items: center;
        justify-content: center; font-size: 1.7rem; flex-shrink: 0;
    }}
    .mc-module-title {{ font-size: 1.55rem; font-weight: 700; margin: 0; color: var(--ink); }}
    .mc-module-desc {{ color: var(--ink-soft); margin: 0.1rem 0 0 0; font-size: 0.93rem; }}

    /* Form panel */
    .mc-panel-label {{
        font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--ink-soft);
        text-transform: uppercase; letter-spacing: 0.06em; margin: 1.2rem 0 0.4rem 0;
    }}

    /* Result badges */
    .mc-badge {{
        display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.5rem 1rem;
        border-radius: 10px; font-weight: 600; font-size: 0.95rem;
    }}
    .mc-badge-high {{ background: rgba(220,38,38,0.09); color: var(--danger); border: 1px solid rgba(220,38,38,0.25); }}
    .mc-badge-low {{ background: rgba(22,163,74,0.09); color: var(--safe); border: 1px solid rgba(22,163,74,0.25); }}

    .mc-readout {{
        font-family: 'IBM Plex Mono', monospace; font-size: 3rem; font-weight: 600; line-height: 1;
        color: var(--ink);
    }}
    .mc-readout-label {{ color: var(--ink-soft); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}

    hr {{ border-color: var(--line); }}
    footer, #MainMenu {{ visibility: hidden; }}
    </style>
    """, unsafe_allow_html=True)


def hex_to_rgba(hex_color, alpha):
    hex_color = hex_color.lstrip("#")
    r, g, b = tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


# --------------------------------------------------------------------------
# Sidebar / navigation
# --------------------------------------------------------------------------
def render_sidebar():
    logo_html = (
        f"<img src='{LOGO_DATA_URI}' style='height:28px;width:auto;vertical-align:middle;margin-right:8px;' />"
        if LOGO_DATA_URI else "🌐"
    )
    st.sidebar.markdown(
        "<div style='padding:0.4rem 0 1rem 0;'>"
        f"<div class='mc-display' style='font-size:1.3rem;font-weight:700;display:flex;align-items:center;'>{logo_html}MultiCure AI</div>"
        "<div style='color:#93A4BD;font-size:0.8rem;'>Unified health risk prediction</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    query = st.sidebar.text_input("Search modules", placeholder="🔍 Search…", label_visibility="collapsed")

    st.sidebar.markdown(
        "<div style='font-size:0.7rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;margin:0.6rem 0 0.3rem 2px;'>Navigate</div>",
        unsafe_allow_html=True,
    )

    if st.sidebar.button("🏠  Home", type="primary" if st.session_state.page == "Home" else "secondary",
                          use_container_width=True):
        st.session_state.page = "Home"
        st.rerun()

    st.sidebar.markdown(
        "<div style='font-size:0.7rem;color:#64748B;text-transform:uppercase;letter-spacing:0.06em;margin:0.9rem 0 0.3rem 2px;'>Modules</div>",
        unsafe_allow_html=True,
    )

    names = [n for n in DISEASE_CONFIG if query.lower() in n.lower()] if query else list(DISEASE_CONFIG.keys())
    if not names:
        st.sidebar.caption("No modules match your search.")

    for name in names:
        cfg = DISEASE_CONFIG[name]
        is_active = st.session_state.page == name
        if st.sidebar.button(f"{cfg['icon']}  {name}", key=f"nav_{name}",
                              type="primary" if is_active else "secondary",
                              use_container_width=True):
            st.session_state.page = name
            st.rerun()

    st.sidebar.markdown("<div style='margin-top:2rem;'></div>", unsafe_allow_html=True)
    st.sidebar.caption("⚠️ Research & screening tool only — not a substitute for professional medical diagnosis.")


# --------------------------------------------------------------------------
# Home dashboard
# --------------------------------------------------------------------------
def render_home():
    trained_count = sum(1 for c in DISEASE_CONFIG.values() if os.path.exists(c["model_path"]))

    st.markdown(f"""
    <div class="mc-hero">
        <h1>MultiCure AI</h1>
        <p>Eight machine-learning risk models, one dashboard. Enter a patient's clinical
        vitals and get a real-time, explainable probability score for each condition below.</p>
        <div class="mc-hero-stats">
            <div><div class="mc-hero-stat-num">{len(DISEASE_CONFIG)}</div><div class="mc-hero-stat-label">Modules</div></div>
            <div><div class="mc-hero-stat-num">{trained_count}/{len(DISEASE_CONFIG)}</div><div class="mc-hero-stat-label">Models Trained</div></div>
            <div><div class="mc-hero-stat-num">RF</div><div class="mc-hero-stat-label">Random Forest</div></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    names = list(DISEASE_CONFIG.keys())
    for row_start in range(0, len(names), 4):
        cols = st.columns(4)
        for col, name in zip(cols, names[row_start:row_start + 4]):
            cfg = DISEASE_CONFIG[name]
            with col:
                acc_html = ""
                if os.path.exists(cfg["model_path"]):
                    try:
                        artifact = load_artifact(cfg["model_path"])
                        if artifact.get("accuracy") is not None:
                            acc_html = f"<span class='mc-accuracy-pill'>✓ {artifact['accuracy']*100:.0f}% test accuracy</span>"
                    except Exception:
                        acc_html = "<span class='mc-accuracy-pill'>⚠ model unreadable</span>"
                else:
                    acc_html = "<span class='mc-accuracy-pill'>model not trained</span>"

                st.markdown(f"""
                <div class="mc-card">
                    <div class="mc-icon-badge" style="background:{hex_to_rgba(cfg['color'], 0.12)};">{cfg['icon']}</div>
                    <div class="mc-card-title">{name}</div>
                    <div class="mc-card-desc">{cfg['description']}</div>
                    {acc_html}
                </div>
                """, unsafe_allow_html=True)
                if st.button("Open →", key=f"open_{name}", use_container_width=True):
                    st.session_state.page = name
                    st.rerun()
        st.write("")


# --------------------------------------------------------------------------
# Module page
# --------------------------------------------------------------------------
def render_module(name):
    cfg = DISEASE_CONFIG[name]
    accent = cfg["color"]

    st.markdown(f"<style>:root {{ --accent: {accent}; }}</style>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="mc-module-header">
        <div class="mc-module-badge" style="background:{hex_to_rgba(accent, 0.14)};">{cfg['icon']}</div>
        <div>
            <p class="mc-module-title">{name} Risk Predictor</p>
            <p class="mc-module-desc">{cfg['description']}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")

    if not os.path.exists(cfg["model_path"]):
        st.warning(f"Model for **{name}** hasn't been trained yet. Run `python train_all.py` "
                   f"after placing the dataset at `{cfg['dataset_path']}`.")
        return

    try:
        artifact = load_artifact(cfg["model_path"])
    except Exception as e:
        st.error(f"Couldn't load the model artifact for {name}: {e}")
        return

    with st.container(border=True):
        st.markdown("<div class='mc-panel-label'>Patient parameters</div>", unsafe_allow_html=True)
        user_inputs = []
        cols = st.columns(3)
        for idx, feature in enumerate(cfg["features"]):
            col = cols[idx % 3]
            with col:
                if feature["type"] == "number":
                    val = st.number_input(feature["label"], min_value=feature["min"],
                                           max_value=feature["max"], value=feature["default"],
                                           key=f"{name}_{feature['name']}")
                elif feature["type"] == "float":
                    val = st.number_input(feature["label"], min_value=feature["min"],
                                           max_value=feature["max"], value=feature["default"],
                                           step=0.01, key=f"{name}_{feature['name']}")
                elif feature["type"] == "select":
                    val = st.selectbox(feature["label"], feature["options"],
                                        key=f"{name}_{feature['name']}")
                user_inputs.append(val)

        analyze = st.button(f"Analyze {name} Risk", type="primary", use_container_width=False,
                             key=f"analyze_{name}")

    if not analyze:
        if artifact.get("accuracy") is not None:
            st.caption(f"Model reliability: held-out test accuracy is "
                       f"**{artifact['accuracy']*100:.1f}%** (trained on {artifact.get('trained_rows', '—')} records).")
        return

    feature_names = [f["name"] for f in cfg["features"]]
    risk_pct, accuracy = predict_risk(artifact, feature_names, user_inputs)

    st.write("")
    result_col, gauge_col = st.columns([1.1, 1])

    with result_col:
        st.markdown("<div class='mc-readout-label'>Estimated risk probability</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='mc-readout'>{risk_pct:.1f}<span style='font-size:1.6rem;'>%</span></div>",
                     unsafe_allow_html=True)
        st.write("")
        if risk_pct >= 50:
            st.markdown("<span class='mc-badge mc-badge-high'>🚨 High Risk Indicated</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='mc-badge mc-badge-low'>✅ Low Risk Indicated</span>", unsafe_allow_html=True)
        st.write("")
        st.info("MultiCure AI predictions are for screening and research purposes only. "
                "Consult a qualified physician for formal clinical diagnosis.")
        if accuracy is not None:
            st.caption(f"Model reliability: held-out test accuracy is **{accuracy*100:.1f}%**.")

    with gauge_col:
        fig = go.Figure(go.Indicator(
            mode="gauge",
            value=risk_pct,
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": accent, "thickness": 0.35},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#E4E7EC",
                "steps": [
                    {"range": [0, 50], "color": hex_to_rgba("#16A34A", 0.12)},
                    {"range": [50, 100], "color": hex_to_rgba("#DC2626", 0.10)},
                ],
                "threshold": {"line": {"color": "#0B1220", "width": 2}, "thickness": 0.8, "value": risk_pct},
            },
        ))
        fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=10),
                           paper_bgcolor="rgba(0,0,0,0)", font={"family": "Inter"})
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # Feature importance — gives the number some "why" behind it.
    try:
        rf_step = artifact["pipeline"].steps[-1][1]
        importances = getattr(rf_step, "feature_importances_", None)
        if importances is not None:
            pairs = sorted(zip(feature_names, importances), key=lambda p: p[1], reverse=True)[:5]
            labels = {f["name"]: f["label"] for f in cfg["features"]}
            st.markdown("<div class='mc-panel-label'>What most influenced this model</div>", unsafe_allow_html=True)
            bar = go.Figure(go.Bar(
                x=[p[1] for p in pairs][::-1],
                y=[labels.get(p[0], p[0]) for p in pairs][::-1],
                orientation="h",
                marker_color=accent,
            ))
            bar.update_layout(height=210, margin=dict(l=10, r=10, t=10, b=10),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               xaxis=dict(showgrid=False, title="Relative importance"),
                               font={"family": "Inter", "size": 12})
            st.plotly_chart(bar, use_container_width=True, config={"displayModeBar": False})
    except Exception:
        pass


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------
def main():
    inject_base_css()
    if "page" not in st.session_state:
        st.session_state.page = "Home"

    render_sidebar()

    if st.session_state.page == "Home" or st.session_state.page not in DISEASE_CONFIG:
        render_home()
    else:
        render_module(st.session_state.page)


if __name__ == "__main__":
    main()