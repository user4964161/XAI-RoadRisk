"""Shared UI design system, theme support (Dark / Light), badges, and cached artifact loaders."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

LOGGER = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.risk.engine import RiskAssessmentEngine
from src.utils.config import load_config, resolve_path


def inject_theme_css(theme: str = "Dark") -> None:
    """Apply clean, modern ITS command-center CSS supporting Dark and Light themes."""
    if theme == "Light":
        bg = "#F4F6FA"
        card_bg = "#FFFFFF"
        border = "#E2E8F0"
        text = "#0F172A"
        muted = "#475569"
        accent = "#0284C7"
        sidebar_bg = "#FFFFFF"
    else:
        bg = "#0B1120"
        card_bg = "#111A2E"
        border = "#1F2D47"
        text = "#E8EEF7"
        muted = "#94A3B8"
        accent = "#38BDF8"
        sidebar_bg = "#0E1627"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
        }}
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        header[data-testid="stHeader"] {{
            background-color: {bg};
            color: {text};
            border-bottom: 1px solid {border};
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] span,
        header[data-testid="stHeader"] svg {{
            color: {text};
            fill: currentColor;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {border};
            color: {text};
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {{
            color: {text};
        }}
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{
            color: {muted};
        }}
        [data-testid="stMain"] [data-testid="stExpander"] summary,
        [data-testid="stMain"] [data-testid="stExpander"] summary:hover,
        [data-testid="stMain"] [data-testid="stExpander"] details[open] > summary {{
            background-color: {card_bg};
            color: {text};
        }}
        [data-testid="stMain"] code {{
            background-color: {card_bg};
            color: {text};
            border: 1px solid {border};
        }}
        [data-testid="stMain"] [data-testid="stWidgetLabel"] label,
        [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
        [data-testid="stMain"] [data-testid="stExpander"] summary span,
        [data-testid="stMain"] [role="tab"],
        [data-testid="stMain"] [role="tab"] p {{
            color: {text};
        }}
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
            color: {muted};
        }}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1420px;
        }}
        .kpi-card {{
            background: {card_bg};
            border: 1px solid {border};
            border-radius: 12px;
            padding: 15px 16px;
            margin-bottom: 10px;
            min-height: 122px;
            box-sizing: border-box;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {muted};
            margin-bottom: 4px;
            line-height: 1.25;
        }}
        .kpi-value {{
            font-size: clamp(0.95rem, 1.5vw, 1.6rem);
            font-weight: 700;
            color: {text};
            line-height: 1.2;
            white-space: nowrap;
            overflow-wrap: normal;
        }}
        .kpi-sub {{
            font-size: 0.78rem;
            color: {muted};
            margin-top: 5px;
            line-height: 1.3;
        }}
        @media (max-width: 1200px) {{
            .kpi-card {{
                padding: 12px 12px;
                min-height: 128px;
            }}
            .kpi-value {{
                font-size: 0.98rem;
            }}
            .kpi-label {{
                font-size: 0.70rem;
            }}
            .kpi-sub {{
                font-size: 0.72rem;
            }}
        }}
        .section-title {{
            font-size: 1.05rem;
            font-weight: 600;
            color: {text};
            margin: 0.9rem 0 0.5rem 0;
            padding-bottom: 0.3rem;
            border-bottom: 1px solid {border};
        }}
        .hero-header {{
            background: linear-gradient(120deg, {card_bg} 0%, rgba(2, 132, 199, 0.14) 100%);
            border: 1px solid {border};
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 16px;
        }}
        .hero-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {text};
            margin: 0;
        }}
        .hero-sub {{
            font-size: 0.90rem;
            color: {muted};
            margin-top: 4px;
        }}
        .badge {{
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }}
        .badge-high {{ background: rgba(239, 68, 68, 0.18); color: #F87171; border: 1px solid rgba(239,68,68,0.45); }}
        .badge-medium {{ background: rgba(245, 158, 11, 0.18); color: #FBBF24; border: 1px solid rgba(245,158,11,0.45); }}
        .badge-low {{ background: rgba(16, 185, 129, 0.18); color: #34D399; border: 1px solid rgba(16,185,129,0.45); }}
        .badge-info {{ background: rgba(56, 189, 248, 0.16); color: {accent}; border: 1px solid rgba(56,189,248,0.40); }}
        .rec-card {{
            background: {card_bg};
            border: 1px solid {border};
            border-left: 4px solid {accent};
            border-radius: 10px;
            padding: 13px 16px;
            margin-bottom: 10px;
        }}
        .rec-critical {{ border-left-color: #EF4444; }}
        .rec-high {{ border-left-color: #F97316; }}
        .rec-medium {{ border-left-color: #F59E0B; }}
        .rec-low {{ border-left-color: #10B981; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str, kind: str | None = None) -> str:
    k = (kind or label).lower()
    if k in {"high", "critical"}:
        cls = "badge-high"
    elif k in {"medium"}:
        cls = "badge-medium"
    elif k in {"low"}:
        cls = "badge-low"
    else:
        cls = "badge-info"
    return f'<span class="badge {cls}">{label}</span>'


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-title">{title}</div>
            <div class="hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def artifacts_ready(cfg: Dict[str, Any]) -> Dict[str, bool]:
    """Check which pipeline artifacts are trained and ready on disk."""
    proc = resolve_path(cfg, "processed_dir")
    models = resolve_path(cfg, "models_dir")
    metrics = resolve_path(cfg, "metrics_dir")
    shap_d = resolve_path(cfg, "shap_dir")
    return {
        "data": (proc / "panel_dataset.parquet").exists() and (proc / "cell_metadata.parquet").exists(),
        "models": (models / "cnn_lstm_attn.pt").exists() and (models / "xgboost.joblib").exists() and (proc / "test_predictions.parquet").exists(),
        "metrics": (metrics / "model_comparison.csv").exists(),
        "xai": (shap_d / "shap_global_importance.csv").exists() and (shap_d / "shap_sample_bundle.npz").exists(),
    }


@st.cache_resource(show_spinner="Loading trained deep learning & XAI engine...")
def get_engine() -> RiskAssessmentEngine:
    cfg = load_config()
    return RiskAssessmentEngine(cfg)


def _load_optional_json(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            LOGGER.warning("Optional JSON artifact %s ignored: expected object, got %s", path.name, type(data).__name__)
            return None
        return data
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        LOGGER.warning("Optional JSON artifact %s could not be loaded: %s", path.name, exc)
        return None


def _load_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, OSError) as exc:
        LOGGER.warning("Optional CSV artifact %s could not be loaded: %s", path.name, exc)
        return None


@st.cache_data(show_spinner=False)
def load_dashboard_bundle() -> Dict[str, Any]:
    cfg = load_config()
    proc = resolve_path(cfg, "processed_dir")
    metrics = resolve_path(cfg, "metrics_dir")
    shap_d = resolve_path(cfg, "shap_dir")
    raw_d = resolve_path(cfg, "raw_dir")

    out: Dict[str, Any] = {"cfg": cfg}
    if (proc / "cell_metadata.parquet").exists():
        out["cell_meta"] = pd.read_parquet(proc / "cell_metadata.parquet")
    if (proc / "test_predictions.parquet").exists():
        out["test_preds"] = pd.read_parquet(proc / "test_predictions.parquet")
    if (proc / "dataset_summary.json").exists():
        out["dataset_summary"] = json.loads((proc / "dataset_summary.json").read_text(encoding="utf-8"))
    if (raw_d / "data_manifest.json").exists():
        out["data_manifest"] = json.loads((raw_d / "data_manifest.json").read_text(encoding="utf-8"))
    if (metrics / "model_comparison.csv").exists():
        out["model_comparison"] = pd.read_csv(metrics / "model_comparison.csv")
    if (metrics / "pr_curves.json").exists():
        out["pr_curves"] = json.loads((metrics / "pr_curves.json").read_text(encoding="utf-8"))
    if (metrics / "dl_training_history.json").exists():
        out["dl_history"] = json.loads((metrics / "dl_training_history.json").read_text(encoding="utf-8"))
    if (metrics / "ablation_results.csv").exists():
        out["ablation"] = pd.read_csv(metrics / "ablation_results.csv")
    if (metrics / "thresholds.json").exists():
        out["thresholds"] = json.loads((metrics / "thresholds.json").read_text(encoding="utf-8"))
    if (metrics / "xai_validation.json").exists():
        out["xai_validation"] = json.loads((metrics / "xai_validation.json").read_text(encoding="utf-8"))
    if (metrics / "uncertainty_evaluation.json").exists():
        out["uncertainty_eval"] = json.loads((metrics / "uncertainty_evaluation.json").read_text(encoding="utf-8"))
    if (shap_d / "shap_global_importance.csv").exists():
        out["shap_global"] = pd.read_csv(shap_d / "shap_global_importance.csv")
    if (shap_d / "ig_global_importance.csv").exists():
        out["ig_global"] = pd.read_csv(shap_d / "ig_global_importance.csv")
    if (shap_d / "ig_temporal_mean_abs.npy").exists():
        out["ig_temporal"] = np.load(shap_d / "ig_temporal_mean_abs.npy")
    if (shap_d / "ig_spatial_channels.csv").exists():
        out["ig_spatial_channels"] = pd.read_csv(shap_d / "ig_spatial_channels.csv")
    if (shap_d / "ig_spatial_mean_abs.npy").exists():
        out["ig_spatial_mean_abs"] = np.load(shap_d / "ig_spatial_mean_abs.npy")
    if (shap_d / "shap_sample_bundle.npz").exists():
        out["shap_bundle_path"] = str(shap_d / "shap_sample_bundle.npz")
    # Optional R3-02 and R3-10 research evidence artifacts (gracefully omitted if missing/malformed)
    for key, fname, loader in (
        ("seasonal_cv_summary", "seasonal_cv_summary.csv", _load_optional_csv),
        ("seasonal_cv_per_fold", "seasonal_cv_per_fold.csv", _load_optional_csv),
        ("seasonal_cv_config", "seasonal_cv_config.json", _load_optional_json),
        ("ig_r3_10_validation", "ig_r3_10_validation.json", _load_optional_json),
        ("ig_r3_10_curves", "ig_r3_10_curves.csv", _load_optional_csv),
    ):
        loaded = loader(metrics / fname)
        if loaded is not None:
            out[key] = loaded
    return out
