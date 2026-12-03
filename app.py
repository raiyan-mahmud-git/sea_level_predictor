"""
app.py – Streamlit entrypoint for the Sea Level Predictor app.

Navigation
----------
Uses st.navigation (Streamlit ≥ 1.36) to define four pages:
  - Overview       – dataset facts and attribution
  - Trend Explorer – interactive chart and predictions
  - Model Lab      – model comparison and residuals
  - Methodology    – formulas and limitations

Page config is set here once (must be the first Streamlit call in the script).
"""

from pathlib import Path

import streamlit as st

# Page config
st.set_page_config(
    page_title="Sea Level Predictor",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": "https://github.com/raiyan-mahmud-git/sea_level_predictor",
        "Report a bug": "https://github.com/raiyan-mahmud-git/sea_level_predictor/issues",
        "About": (
            "**Sea Level Predictor** – freeCodeCamp Data Analysis project.  \n"
            "Built with Streamlit, Plotly, pandas, scipy, numpy.  \n"
            "Educational use only. Not for policy decisions."
        ),
    },
)

# Pages
from views import methodology, model_lab, overview, trends  # noqa: E402

pages = {
    "📊 Overview": overview.show,
    "📈 Trend Explorer": trends.show,
    "🔬 Model Lab": model_lab.show,
    "📐 Methodology": methodology.show,
}

# Sidebar navigation
with st.sidebar:
    dark_mode = st.toggle("🌙 Dark mode", key="dark_mode")
    st.markdown("---")
    st.image(
        str(Path(__file__).parent / "assets" / "sea_level_rise.png"),
        caption="Sea level rise",
        use_container_width=True,
    )
    st.markdown("---")
    st.caption("🌊 Sea Level Predictor  \n*freeCodeCamp Data Analysis Project*")
    st.markdown("---")
    selected = st.radio(
        "Navigate",
        list(pages.keys()),
        key="nav_page",
        label_visibility="collapsed",
    )

if dark_mode:
    st.markdown(
        """
        <style>
        [data-testid="stAppViewContainer"], .stApp {
            background: #0e1117;
            color: #e6edf3;
        }
        [data-testid="stSidebar"] {
            background: #161b22;
        }
        [data-testid="stHeader"] {
            background: rgba(14, 17, 23, 0.85);
        }
        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] label,
        h1, h2, h3, h4, h5, h6, p, label, .stCaption {
            color: #e6edf3;
        }
        a { color: #79c0ff !important; }
        [data-testid="stMetric"],
        [data-testid="stExpander"],
        [data-testid="stAlert"] {
            background-color: #161b22;
            border-color: #30363d;
        }
        [data-testid="stPlotlyChart"] .bg {
            fill: #0e1117 !important;
        }
        [data-testid="stPlotlyChart"] .plotbg {
            fill: #111820 !important;
        }
        [data-testid="stPlotlyChart"] .gridlayer path,
        [data-testid="stPlotlyChart"] .zerolinelayer path {
            stroke: #303a46 !important;
        }
        [data-testid="stPlotlyChart"] .xtick text,
        [data-testid="stPlotlyChart"] .ytick text,
        [data-testid="stPlotlyChart"] .gtitle,
        [data-testid="stPlotlyChart"] .legend text {
            fill: #e6edf3 !important;
        }
        [data-testid="stPlotlyChart"] .legend rect {
            fill: #161b22 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ── Render selected page
pages[selected]()
