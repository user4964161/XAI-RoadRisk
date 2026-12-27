"""Main Streamlit entry point for the XAI-RoadRisk Intelligence Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components.ui import (
    artifacts_ready,
    inject_theme_css,
    load_dashboard_bundle,
)
from dashboard.pages_views.analysis_sim import render_road_analysis_page, render_what_if_page
from dashboard.pages_views.monitoring import render_live_monitoring_page, render_overview_page
from dashboard.pages_views.perf_about import render_about_page, render_model_performance_page
from dashboard.pages_views.xai_recs_hist import (
    render_recommendations_page,
    render_risk_history_page,
    render_xai_dashboard_page,
)
from src.utils.config import load_config

st.set_page_config(
    page_title="XAI-RoadRisk | Dynamic Accident Risk ITS",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Overview Dashboard",
    "Live-Style Risk Monitoring",
    "Accident Risk Analysis",
    "What-If Simulator",
    "Explainable AI Dashboard",
    "Safety Recommendations",
    "Risk History",
    "Model Performance",
    "About Project",
]


def main() -> None:
    cfg = load_config()
    with st.sidebar:
        st.markdown("## 🚦 XAI-RoadRisk")
        st.caption("Explainable Deep Learning ITS Platform")
        st.divider()
        page = st.radio("Navigation", PAGES, index=0, label_visibility="collapsed")
        st.divider()
        theme = st.radio("Interface Theme", ["Dark", "Light"], horizontal=True, index=0)
        st.divider()
        status = artifacts_ready(cfg)
        st.caption("**Pipeline Readiness**")
        st.write(
            f"{'✅' if status['data'] else '⏳'} Real Data Panel\n\n"
            f"{'✅' if status['models'] else '⏳'} Trained Models (5)\n\n"
            f"{'✅' if status['xai'] else '⏳'} SHAP & IG Explanations"
        )
        st.caption(f"Study Area: *{cfg['project']['study_area']}*")

    inject_theme_css(theme)
    status = artifacts_ready(cfg)
    bundle = load_dashboard_bundle()

    if page == "About Project":
        render_about_page(bundle, theme)
        return

    if not (status["data"] and status["models"]):
        st.warning(
            "**Models or processed datasets are not yet ready.** "
            "Run the end-to-end training pipeline first:\n\n"
            "```bash\npython scripts/run_pipeline.py\n```"
        )
        return

    if page == "Overview Dashboard":
        render_overview_page(bundle, theme)
    elif page == "Live-Style Risk Monitoring":
        render_live_monitoring_page(bundle, theme)
    elif page == "Accident Risk Analysis":
        render_road_analysis_page(bundle, theme)
    elif page == "What-If Simulator":
        render_what_if_page(bundle, theme)
    elif page == "Explainable AI Dashboard":
        if not status["xai"]:
            st.warning("Explainability artifacts not found. Run `python -m src.explainability.xai`.")
        else:
            render_xai_dashboard_page(bundle, theme)
    elif page == "Safety Recommendations":
        render_recommendations_page(bundle, theme)
    elif page == "Risk History":
        render_risk_history_page(bundle, theme)
    elif page == "Model Performance":
        if not status["metrics"]:
            st.warning("Evaluation metrics not found. Run `python -m src.models.train`.")
        else:
            render_model_performance_page(bundle, theme)


if __name__ == "__main__":
    main()
