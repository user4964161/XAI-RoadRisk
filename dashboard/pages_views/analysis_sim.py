"""Pages 3 & 4: Accident Risk Analysis ('Why This Road?') and Interactive What-If Simulator."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import (
    RISK_COLORS,
    _transparent_layout,
    plot_attention_weights,
    plot_contribution_bar,
    plot_perm_vs_temp_bar,
)
from dashboard.components.ui import badge_html, get_engine, render_kpi_card, render_page_header
from src.recommendations.rules import generate_recommendations


def render_road_analysis_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Accident Risk Analysis — Why This Road?",
        "Inspect individual sector predictions, uncertainty estimates, SHAP explanations, Integrated Gradients, and Temporal Attention weights.",
    )
    preds: pd.DataFrame = bundle["test_preds"]
    cell_meta: pd.DataFrame = bundle["cell_meta"]
    labels = {str(r["cell_id"]): f"{r['road_name']} ({r['cell_id']})" for _, r in cell_meta.iterrows()}
    times = sorted(preds["time_bucket"].unique())

    # Sort sectors by mean risk so high-interest corridors appear first
    ranked_cids = (
        preds.groupby("cell_id")["dl_risk_score"].mean().sort_values(ascending=False).index.tolist()
    )

    c1, c2 = st.columns([1.4, 1.4])
    with c1:
        sel_cid = st.selectbox("Select Road Corridor / Sector", ranked_cids, format_func=lambda x: labels.get(x, x), key="an_cid")
    with c2:
        sel_idx = st.slider("Select Timestamp", 0, len(times) - 1, len(times) - 1, key="an_ts")
        sel_ts = pd.Timestamp(times[sel_idx])
        st.caption(f"Analyzing: **{sel_ts.strftime('%Y-%m-%d %H:%M')}**")

    engine = get_engine()
    with st.spinner("Running CNN-LSTM-Attention (MC Dropout), SHAP, and Integrated Gradients..."):
        exp = engine.explain_single(sel_cid, sel_ts, compute_ig=True, ig_steps=20)

    p = exp["prediction"]
    decomp = exp["decomposition_shap"]
    risk_c = RISK_COLORS.get(p["risk_level"], "#38BDF8")

    # Top summary metrics
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Predicted Risk Score", f"{p['risk_score']:.1%}", f"Raw DL logit-prob: {p['dl_prob_raw']:.1%} | XGB: {p['xgb_prob']:.1%}")
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Risk Category</div>'
            f'<div class="kpi-value" style="color:{risk_c}">{p["risk_level"]}</div>'
            f'<div class="kpi-sub">MC 90% CI: {p["ci_low"]:.1%} – {p["ci_high"]:.1%}</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">MC Dispersion / Coverage</div>'
            f'<div class="kpi-value">{p["mc_std"]:.4f}</div>'
            f'<div class="kpi-sub">History: {p["data_coverage"]} (n={p["train_crash_count"]}) • Logit σ={p["mc_logit_std"]:.3f}</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        render_kpi_card(
            "Perm / Prior / Temp",
            f"{decomp['permanent_pct']:.0f}% / {decomp.get('spatiotemporal_prior_pct', 0):.0f}% / {decomp['temporary_pct']:.0f}%",
            "XGBoost |SHAP| share (associational)",
        )

    st.caption(f"**Uncertainty Note (raw dispersion ≠ calibrated confidence):** {p['uncertainty_note']}")

    # 3-group associational attribution breakdown bar (F-05)
    st.plotly_chart(
        plot_perm_vs_temp_bar(
            decomp,
            "XGBoost Surrogate SHAP — Group Attribution Share (Associational, Non-Causal)",
            theme=theme,
        ),
        width="stretch",
    )

    # XGBoost Surrogate SHAP + Direct CNN-LSTM Integrated Gradients side by side (F-04)
    l_col, r_col = st.columns(2)
    with l_col:
        st.plotly_chart(
            plot_contribution_bar(
                exp["shap_table"],
                "shap_value",
                title="XGBoost Surrogate SHAP (TreeExplainer — NOT CNN-LSTM)",
                top_n=12,
                theme=theme,
            ),
            width="stretch",
        )
    with r_col:
        st.plotly_chart(
            plot_contribution_bar(
                exp["ig_table"],
                "ig_value",
                title="CNN-LSTM Joint IG — Sequence Branch (zero_hazard baseline)",
                top_n=12,
                theme=theme,
            ),
            width="stretch",
        )
        if "ig_branch_shares" in exp:
            bs = exp["ig_branch_shares"]
            st.caption(
                f"**Joint IG branches (associational, not causal):** "
                f"Sequence: **`{bs['seq_branch_pct']:.1f}%`** • "
                f"3×3 Spatial CNN: **`{bs['spatial_branch_pct']:.1f}%`** • "
                f"Baseline: `{bs['baseline']}` • Convergence Δ: `{bs['convergence_delta']:+.5f}`"
            )
        if "ig_spatial_table" in exp:
            sp_tbl = exp["ig_spatial_table"][["label", "ig_value"]].copy()
            sp_tbl.columns = ["3×3 Spatial Neighbor Channel", "Joint IG Contribution"]
            st.dataframe(sp_tbl, hide_index=True, width="stretch")

    # Attention weights + triggered safety recommendations
    a_col, rec_col = st.columns([1.05, 1])
    with a_col:
        st.plotly_chart(plot_attention_weights(p["attention_weights"], engine.seq_len, theme=theme), width="stretch")
        with st.expander("View Feature Values & Exact Attributions Table"):
            tbl = exp["shap_table"][["label", "group", "raw_value", "shap_value"]].head(18).copy()
            tbl.columns = ["Factor", "Type", "Current Value", "SHAP Contribution"]
            st.dataframe(tbl, hide_index=True, width="stretch")
    with rec_col:
        st.markdown('<div class="section-title">Contextual Safety Recommendations</div>', unsafe_allow_html=True)
        recs = generate_recommendations(exp["raw_context"], risk_level=p["risk_level"], perm_pct=decomp["permanent_pct"])
        for r in recs[:5]:
            cls = f"rec-{r.severity.lower()}"
            st.markdown(
                f"""
                <div class="rec-card {cls}">
                    <b>{r.category}</b> &nbsp; {badge_html(r.severity)}<br>
                    <span style="font-size:0.83rem;"><b>Trigger:</b> {r.trigger}</span><br>
                    <span style="font-size:0.84rem;"><b>Action:</b> {r.action}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_what_if_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Interactive What-If Risk Simulator",
        "Adjust environmental and temporal sliders below. Every change re-runs the actual trained PyTorch CNN-LSTM-Attention model (with MC Dropout uncertainty) — zero hardcoded formulas.",
    )
    preds: pd.DataFrame = bundle["test_preds"]
    cell_meta: pd.DataFrame = bundle["cell_meta"]
    labels = {str(r["cell_id"]): f"{r['road_name']} ({r['cell_id']})" for _, r in cell_meta.iterrows()}
    ranked_cids = preds.groupby("cell_id")["dl_risk_score"].mean().sort_values(ascending=False).index.tolist()
    times = sorted(preds["time_bucket"].unique())

    top1, top2 = st.columns([1.4, 1.4])
    with top1:
        sel_cid = st.selectbox("Select Sector to Simulate", ranked_cids, format_func=lambda x: labels.get(x, x), key="wi_cid")
    with top2:
        sel_ts = pd.Timestamp(times[-1])
        ts_choice = st.selectbox(
            "Reference Baseline Time Window",
            times[-24:],
            index=len(times[-24:]) - 1,
            format_func=lambda t: pd.Timestamp(t).strftime("%Y-%m-%d %H:%M"),
            key="wi_ts",
        )
        sel_ts = pd.Timestamp(ts_choice)

    base_row = preds[(preds["cell_id"] == sel_cid) & (preds["time_bucket"] == sel_ts)].iloc[0]

    st.markdown('<div class="section-title">Scenario Controls</div>', unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        rain = st.slider("Rainfall (mm / 3h)", 0.0, 25.0, float(min(base_row["rain_mm"], 25.0)), 0.5)
        vis = st.slider("Visibility (meters)", 100.0, 20000.0, float(max(100.0, min(base_row["visibility_m"], 20000.0))), 200.0)
    with s2:
        temp = st.slider("Temperature (°C)", -20.0, 40.0, float(max(-20.0, min(base_row["temperature_c"], 40.0))), 0.5)
        wind = st.slider("Wind Speed (km/h)", 0.0, 80.0, float(max(0.0, min(base_row["wind_speed_kmh"], 80.0))), 1.0)
    with s3:
        hour = st.slider("Hour of Day (0–23)", 0, 23, int(base_row["hour"]), 1)
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow = st.selectbox("Day of Week", list(range(7)), index=int(base_row["dow"]), format_func=lambda i: dow_names[i])

    # Run real trained model!
    engine = get_engine()
    with st.spinner("Re-running trained CNN-LSTM-Attention & MC Dropout..."):
        sim = engine.run_what_if(sel_cid, sel_ts, rain, vis, temp, wind, hour, dow)

    b = sim["baseline"]
    s = sim["simulated"]
    delta_pp = (s["risk_score"] - b["risk_score"]) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Baseline Risk (Actual)", f"{b['risk_score']:.1%}", f"Level: {b['risk_level']} • MC σ={b['mc_std']:.4f}")
    with k2:
        render_kpi_card("Simulated Risk (Model)", f"{s['risk_score']:.1%}", f"Level: {s['risk_level']} • MC σ={s['mc_std']:.4f}")
    with k3:
        arrow = "▲" if delta_pp > 0.05 else ("▼" if delta_pp < -0.05 else "•")
        render_kpi_card("Risk Change (Δ)", f"{arrow} {delta_pp:+.2f} pp", f"Raw DL Δ: {sim['delta_raw_prob']:+.3f} | XGB Δ: {sim['delta_xgb_prob']:+.3f}")
    with k4:
        render_kpi_card("MC Dispersion / Coverage", f"{s['mc_std']:.4f}", f"History: {s['data_coverage']} • 90% MC range: {s['ci_low']:.1%} – {s['ci_high']:.1%}")

    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        fig_cmp = go.Figure()
        fig_cmp.add_trace(
            go.Bar(
                name="Calibrated Risk Score",
                x=["Baseline", "Simulated"],
                y=[b["risk_score"], s["risk_score"]],
                marker_color=["#38BDF8", RISK_COLORS.get(s["risk_level"], "#F59E0B")],
                text=[f"{b['risk_score']:.1%}", f"{s['risk_score']:.1%}"],
                textposition="outside",
            )
        )
        fig_cmp.add_trace(
            go.Scatter(
                name="Raw DL Prob",
                x=["Baseline", "Simulated"],
                y=[b["dl_prob_raw"], s["dl_prob_raw"]],
                mode="markers+lines",
                line=dict(color="#A78BFA", dash="dash"),
            )
        )
        fig_cmp.update_layout(title="Before vs After — Actual Trained Model Inference", yaxis_title="Probability / Risk Score", yaxis_tickformat=".0%")
        st.plotly_chart(_transparent_layout(fig_cmp, theme, height=340), width="stretch")

    with c_right:
        st.markdown('<div class="section-title">Updated Safety Recommendations</div>', unsafe_allow_html=True)
        sim_ctx = dict(base_row.to_dict())
        sim_ctx.update(sim["simulated_env"])
        recs = generate_recommendations(sim_ctx, risk_level=s["risk_level"])
        for r in recs[:4]:
            st.markdown(
                f"""
                <div class="rec-card rec-{r.severity.lower()}">
                    <b>{r.category}</b> &nbsp; {badge_html(r.severity)}<br>
                    <span style="font-size:0.82rem;">{r.action}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
