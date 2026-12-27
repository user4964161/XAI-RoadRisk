"""Pages 8 & 9: Model Performance (+ Ablations) and About Project."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import (
    _transparent_layout,
    plot_confusion_matrix,
    plot_model_comparison_bars,
    plot_pr_curves,
)
from dashboard.components.ui import render_kpi_card, render_page_header


def render_model_performance_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Model Performance & Research Evaluation",
        "Strict chronological test-set benchmark across all 5 models (zero test tuning, validation-only thresholds), Precision-Recall curves, confusion matrices, and systematic ablation study.",
    )
    comp: pd.DataFrame = bundle["model_comparison"]
    pr_curves = bundle.get("pr_curves", {})
    dl_hist = bundle.get("dl_history", {})
    abl: pd.DataFrame | None = bundle.get("ablation")

    best_row = comp.sort_values("pr_auc", ascending=False).iloc[0]
    dl_row = comp[comp["model"].str.contains("CNN-LSTM", case=False)].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Best PR-AUC Model", f"{best_row['pr_auc']:.4f}", str(best_row["model"]))
    with k2:
        render_kpi_card("CNN-LSTM-Attn PR-AUC", f"{dl_row['pr_auc']:.4f}", f"ROC-AUC: {dl_row['roc_auc']:.4f}")
    with k3:
        render_kpi_card("CNN-LSTM-Attn F1", f"{dl_row['f1']:.4f}", f"Prec {dl_row['precision']:.3f} / Rec {dl_row['recall']:.3f}")
    with k4:
        brier_show = dl_row.get("brier_cal", dl_row["brier_score"])
        ece_show = dl_row.get("ece_cal", dl_row.get("ece", 0.0))
        render_kpi_card("CNN-LSTM-Attn FAR", f"{dl_row['false_alarm_rate']:.4f}", f"Cal Brier: {brier_show:.4f} • ECE: {ece_show:.4f}")

    st.markdown('<div class="section-title">Benchmark Metrics Table — Discrimination & Fair Calibration (Chronological Test Set)</div>', unsafe_allow_html=True)
    if "brier_cal" in comp.columns and "ece_cal" in comp.columns:
        show_cols = ["model", "pr_auc", "roc_auc", "f1", "precision", "recall", "false_alarm_rate", "brier_raw", "brier_cal", "ece_raw", "ece_cal"]
        pretty = comp[show_cols].copy()
        pretty.columns = ["Model", "PR-AUC", "ROC-AUC", "F1", "Prec", "Rec", "FAR", "Brier (raw)", "Brier (cal)", "ECE (raw)", "ECE (cal)"]
    else:
        show_cols = ["model", "pr_auc", "roc_auc", "f1", "precision", "recall", "false_alarm_rate", "brier_score", "threshold"]
        pretty = comp[show_cols].copy()
        pretty.columns = ["Model", "PR-AUC", "ROC-AUC", "F1-Score", "Precision", "Recall", "False Alarm Rate", "Brier Score", "Val Threshold"]
    st.dataframe(pretty, hide_index=True, width="stretch")
    st.caption("All probability calibration (Platt scaling) and F1 classification thresholds are fit strictly on the validation split — zero test labels used.")

    st.plotly_chart(plot_model_comparison_bars(comp, theme=theme), width="stretch")

    c1, c2 = st.columns([1.2, 1])
    with c1:
        if pr_curves:
            st.plotly_chart(plot_pr_curves(pr_curves, theme=theme), width="stretch")
    with c2:
        sel_m = st.selectbox("Inspect Confusion Matrix", comp["model"].tolist(), key="cm_model")
        row_m = comp[comp["model"] == sel_m].iloc[0]
        st.plotly_chart(plot_confusion_matrix(row_m, theme=theme), width="stretch")

    # DL Training curves & Ablation study
    t1, t2 = st.columns(2)
    with t1:
        if dl_hist:
            ep = list(range(1, len(dl_hist["train_loss"]) + 1))
            fig_h = go.Figure()
            fig_h.add_trace(go.Scatter(x=ep, y=dl_hist["train_loss"], name="Train Loss", line=dict(color="#38BDF8")))
            fig_h.add_trace(go.Scatter(x=ep, y=dl_hist["val_loss"], name="Val Loss", line=dict(color="#F97316")))
            fig_h.add_trace(go.Scatter(x=ep, y=dl_hist["val_pr_auc"], name="Val PR-AUC", yaxis="y2", line=dict(color="#10B981", dash="dash")))
            fig_h.update_layout(
                title="CNN-LSTM-Attention Training Convergence",
                xaxis_title="Epoch",
                yaxis=dict(title="Weighted BCE Loss"),
                yaxis2=dict(title="Val PR-AUC", overlaying="y", side="right", showgrid=False),
            )
            st.plotly_chart(_transparent_layout(fig_h, theme, height=340), width="stretch")
    with t2:
        if abl is not None and not abl.empty:
            yerr = abl["pr_auc_std"].tolist() if "pr_auc_std" in abl.columns else None
            fig_abl = go.Figure(
                go.Bar(
                    x=abl["variant"],
                    y=abl["pr_auc"],
                    error_y=dict(type="data", array=yerr, visible=True) if yerr is not None else None,
                    marker_color="#14B8A6",
                    text=[f"{v:.4f}" for v in abl["pr_auc"]],
                    textposition="outside",
                )
            )
            fig_abl.update_layout(
                title="Channel-Drop Ablation Study (Mean ± SD, Multi-Seed)",
                xaxis_title="",
                yaxis_title="Test PR-AUC",
                yaxis_range=[max(0, abl["pr_auc"].min() - 0.03), abl["pr_auc"].max() + 0.025],
            )
            st.plotly_chart(_transparent_layout(fig_abl, theme, height=340), width="stretch")
            st.dataframe(abl, hide_index=True, width="stretch")
            st.caption("Genuine input-channel removal across identical training budgets (`n=3` seeds). No formal statistical significance test is claimed from `n=3`.")

    unc = bundle.get("uncertainty_eval")
    if unc and "metrics" in unc:
        st.markdown('<div class="section-title">Uncertainty Evaluation (MC Dropout vs. Aleatoric Baseline)</div>', unsafe_allow_html=True)
        rows = []
        for k, v in unc["metrics"].items():
            rows.append({
                "Signal": k,
                "Spearman |err|": v["spearman_abs_err"],
                "Spearman sq_err": v["spearman_sq_err"],
                "AUROC (high sq_err)": v["auroc_high_sq_err"],
                "AUROC (miscls)": v["auroc_misclassification"],
                "AURC (Brier)": v["aurc_brier"],
                "Brier @ 20% cov": v["risk_coverage"]["brier_at_20pct"],
                "Brier @ 100% cov": v["risk_coverage"]["brier_at_100pct"],
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"**Interpretation:** {unc.get('interpretation_note', '')}")


def render_about_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "About Project — Architecture, Data Integrity & Methodology",
        "Explainable Deep Learning Framework for Dynamic Road Accident Risk Assessment in Intelligent Transportation Systems.",
    )
    ds = bundle.get("dataset_summary", {})
    manifest = bundle.get("data_manifest", {})
    cfg = bundle["cfg"]

    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown('<div class="section-title">System Architecture</div>', unsafe_allow_html=True)
        st.markdown(
            """
            1. **Multi-Source Data Ingestion (`src/data/download.py`)**
               - Real GPS-tagged historical crashes via Chicago Open Data Portal (`85ca-t3if`).
               - Real hourly weather (temperature, rain, snowfall, visibility, wind, humidity, clouds) via Open-Meteo Historical Forecast API.
               - Real drivable road network topology (road density, intersections, traffic signals, speed limits, arterial ratio) via OpenStreetMap / OSMnx.
               - Plug-and-play CSV/Parquet schema adapter for authorized **Jammu & Kashmir / India e-DAR** microdata.
            2. **Leakage-Free Spatiotemporal Pipeline (`src/data/preprocess.py`)**
               - Dense `(grid_cell, 3-hour bucket)` panel with strict chronological **70% / 15% / 15%** train/val/test split.
               - Training-only `StandardScaler`, historical priors, and forbidden post-accident column audit (`src/data/validate.py`).
               - Strictly shifted temporal lag/rolling crash history + 8-neighbor spillover features.
            3. **Hybrid Deep Learning Model (`src/models/cnn_lstm_attn.py`)**
               - Multi-scale **1D Temporal CNN** (parallel kernels 2 & 3) + **2-layer LSTM** + **Bahdanau Temporal Attention**.
               - Compact **2D Spatial CNN** encoding 3×3 geographic neighbor patches.
               - **Monte Carlo Dropout** (20 stochastic passes) for calibrated epistemic uncertainty.
            4. **Explainable AI & Decision Support**
               - **SHAP** (`TreeExplainer`) + **Captum Integrated Gradients** on PyTorch DL + **Permanent vs Temporary** decomposition.
               - Quantitative **Faithfulness** (top-k deletion vs random) and **Stability** (Spearman under noise) audits.
               - Transparent rule-based **Safety Recommendation Engine** + **OSMnx Risk-Aware Route Comparison**.
            """
        )
    with c2:
        st.markdown('<div class="section-title">Study Area Selection & India/J&K Evaluation</div>', unsafe_allow_html=True)
        st.info(cfg["project"]["study_area_note"])
        st.markdown('<div class="section-title">Dataset Summary (Real Records Only)</div>', unsafe_allow_html=True)
        if ds:
            st.json(
                {
                    "study_area": ds.get("study_area"),
                    "total_panel_rows": ds.get("num_rows"),
                    "active_grid_cells": ds.get("num_cells"),
                    "date_range": f"{ds.get('date_min')} to {ds.get('date_max')}",
                    "time_bucket_hours": ds.get("time_bucket_hours"),
                    "train_val_test_rows": f"{ds.get('train_rows')} / {ds.get('val_rows')} / {ds.get('test_rows')}",
                    "test_positive_rate": round(ds.get("test_pos_rate", 0), 4),
                    "leakage_audit_passed": ds.get("leakage_audit_passed"),
                }
            )
        if manifest:
            st.caption(f"Raw data downloaded UTC: `{manifest.get('downloaded_at_utc')}` • {manifest.get('data_integrity_note')}")

    st.markdown('<div class="section-title">Key Research Limitations & Future Work</div>', unsafe_allow_html=True)
    st.markdown(
        """
        - **Fixed-Network Temporal Forecasting Scope (No Regional Transfer Claim):** All `90` train-selected Chicago grid cells overlap identically across train, validation, and test splits. Results validate **temporal forecasting on a fixed monitored urban network** only — they do **not** establish generalization to unseen road corridors, India, or Jammu & Kashmir. Direct local deployment requires fine-tuning on authorized regional microdata via the provided adapter.
        - **Unobserved Exposure**: Hourly traffic volume (AADT/loop-detector counts), real-time work zones, and driver behavior are not openly available at citywide grid resolution; historical crash rates and rush-hour indicators act as imperfect proxies.
        - **Correlational Attributions**: SHAP and Integrated Gradients explain model behavior, not causal mechanisms. Interventions should always be validated by traffic engineers.
        - **Point Weather Grid**: Open-Meteo provides central-corridor hourly weather; hyper-local microclimates (e.g., lake-effect snow/fog pockets) are partially smoothed.
        """
    )
