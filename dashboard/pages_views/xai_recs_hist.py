"""Pages 5, 6 & 7: Explainable AI Dashboard, Safety Recommendations, and Risk History."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import (
    _transparent_layout,
    plot_perm_vs_temp_bar,
    plot_shap_beeswarm,
)
from dashboard.components.ui import badge_html, render_kpi_card, render_page_header
from src.explainability.xai import FEATURE_LABELS
from src.recommendations.rules import generate_recommendations


def render_xai_dashboard_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Explainable AI Dashboard — Surrogate SHAP & Direct IG",
        "Clearly separates XGBoost Surrogate SHAP from direct CNN-LSTM-Attention Integrated Gradients. All attribution shares represent associational model reliance, not causal effects.",
    )
    shap_global: pd.DataFrame = bundle["shap_global"]
    ig_global: pd.DataFrame = bundle.get("ig_global")
    ig_temp: np.ndarray | None = bundle.get("ig_temporal")
    xai_val: Dict[str, Any] = bundle.get("xai_validation", {})

    # Quantitative XAI Validation KPIs
    if xai_val:
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("XGBoost SHAP Faithfulness", f"{xai_val['shap_faithfulness_ratio']:.2f}×", f"Top-5 drop {xai_val['shap_faithfulness_topk_prob_shift']:.3f} vs rand {xai_val['shap_faithfulness_random_prob_shift']:.3f}")
        with k2:
            render_kpi_card("CNN-LSTM IG Faithfulness", f"{xai_val['ig_faithfulness_ratio']:.2f}×", f"Top-5 drop {xai_val['ig_faithfulness_topk_prob_shift']:.3f} vs rand {xai_val['ig_faithfulness_random_prob_shift']:.3f}")
        with k3:
            render_kpi_card("SHAP / IG Stability (ρ)", f"{xai_val['shap_stability_spearman_mean']:.3f} / {xai_val.get('ig_stability_spearman_mean', 0):.3f}", f"Noise σ={xai_val.get('noise_std_tested', 0.05)}")
        with k4:
            render_kpi_card("XGBoost ↔ DL Agreement", f"{xai_val['shap_ig_global_rank_agreement']:.3f}", "Cross-model rank correlation")

        gd = xai_val.get("global_decomposition_shap") or xai_val.get("global_decomposition")
        if gd:
            st.plotly_chart(plot_perm_vs_temp_bar(gd, "XGBoost Surrogate SHAP — Group Attribution Share (Associational, Non-Causal)", theme=theme), width="stretch")
            if "spatiotemporal_prior_mean_abs_per_feature" in gd:
                st.caption(
                    f"**Per-feature mean |SHAP| (normalized by group size, XGBoost):** "
                    f"Permanent ({gd['permanent_n_features']} feats): **`{gd['permanent_mean_abs_per_feature']:.4f}`/feat** • "
                    f"Spatio-Temporal Priors ({gd['spatiotemporal_prior_n_features']} feats): **`{gd['spatiotemporal_prior_mean_abs_per_feature']:.4f}`/feat** • "
                    f"Temporary ({gd['temporary_n_features']} feats): **`{gd['temporary_mean_abs_per_feature']:.4f}`/feat** — "
                    "*associational model reliance only, not causal effect.*"
                )

    # SHAP Beeswarm + Global Feature Importance
    group_color_map = {"Permanent": "#6366F1", "Spatio-Temporal Prior": "#A855F7", "Temporary": "#0EA5E9"}
    c1, c2 = st.columns(2)
    with c1:
        if "shap_bundle_path" in bundle:
            z = np.load(bundle["shap_bundle_path"], allow_pickle=True)
            f_labels = [FEATURE_LABELS.get(str(f), str(f)) for f in z["feature_cols"]]
            st.plotly_chart(plot_shap_beeswarm(z["shap_values"], z["X_scaled"], f_labels, top_n=12, theme=theme), width="stretch")
    with c2:
        top_sh = shap_global.head(14).iloc[::-1]
        fig_bar = px.bar(
            top_sh,
            x="mean_abs_shap",
            y="label",
            color="group",
            orientation="h",
            title="XGBoost Surrogate SHAP — Global Importance (Mean |SHAP|)",
            color_discrete_map=group_color_map,
        )
        fig_bar.update_layout(xaxis_title="Mean |SHAP Value| (XGBoost)", yaxis_title="")
        st.plotly_chart(_transparent_layout(fig_bar, theme, height=450), width="stretch")

    # Integrated Gradients global & temporal heatmap + 3x3 Spatial CNN branch (R3-09)
    if ig_global is not None and ig_temp is not None:
        st.markdown('<div class="section-title">CNN-LSTM-Attention Joint Integrated Gradients (zero_hazard baseline — Associational)</div>', unsafe_allow_html=True)
        if xai_val.get("ig_is_joint"):
            st.caption(
                f"**Source:** `{xai_val.get('ig_model')}` • "
                f"Sequence branch: **`{xai_val.get('ig_joint_seq_branch_share_pct', 0):.2f}%`** • "
                f"3×3 Spatial CNN branch: **`{xai_val.get('ig_joint_spatial_branch_share_pct', 0):.2f}%`** • "
                f"Mean |Δ| convergence: **`{xai_val.get('ig_mean_abs_convergence_delta', 0):.5f}`** "
                f"(associational sensitivity, not causal effects)."
            )
        g1, g2 = st.columns([1, 1.3])
        with g1:
            top_ig = ig_global.head(12).iloc[::-1]
            fig_ig = px.bar(
                top_ig,
                x="mean_abs_ig",
                y="label",
                color="group",
                orientation="h",
                title="Joint IG — Top 12 Sequence Features (zero_hazard)",
                color_discrete_map=group_color_map,
            )
            fig_ig.update_layout(xaxis_title="Mean |IG Attribution|", yaxis_title="")
            st.plotly_chart(_transparent_layout(fig_ig, theme, height=370), width="stretch")
        with g2:
            # Show top 12 features across the 8 lookback timesteps
            feat_order = ig_temp.mean(axis=0).argsort()[::-1][:12]
            if "shap_bundle_path" in bundle:
                fcols = [str(f) for f in np.load(bundle["shap_bundle_path"], allow_pickle=True)["feature_cols"]]
                top_names = [FEATURE_LABELS.get(fcols[i], fcols[i]) for i in feat_order]
            else:
                top_names = ig_global.iloc[:12]["label"].tolist()
            t_labels = [f"t−{(ig_temp.shape[0] - 1 - ti) * 3}h" for ti in range(ig_temp.shape[0])]
            t_labels[-1] = "t (now)"
            fig_hm = go.Figure(
                go.Heatmap(
                    z=ig_temp[:, feat_order].T,
                    x=t_labels,
                    y=top_names,
                    colorscale="Viridis",
                )
            )
            fig_hm.update_layout(title="Temporal Saliency Map (Mean |IG| over 24h Window)", xaxis_title="Lookback Interval", yaxis_title="")
            st.plotly_chart(_transparent_layout(fig_hm, theme, height=370), width="stretch")

        ig_sp_df: pd.DataFrame | None = bundle.get("ig_spatial_channels")
        if ig_sp_df is not None and not ig_sp_df.empty:
            fig_sp = px.bar(
                ig_sp_df,
                x="label",
                y="mean_abs_ig",
                title="Joint IG — 3×3 Spatial Neighbor CNN Branch Channels (Mean |IG|, Non-Causal)",
                text_auto=".4f",
                color_discrete_sequence=["#14B8A6"],
            )
            fig_sp.update_layout(xaxis_title="3×3 Spatial Patch Channel", yaxis_title="Mean |IG Attribution|")
            st.plotly_chart(_transparent_layout(fig_sp, theme, height=260), width="stretch")
            st.caption(
                "*Aggregation note:* Branch shares compare `sum(|sum_T(seq_attr)|)` (temporal attribution summed across "
                "timesteps before absolute value) vs. `sum(|spatial_attr|)` (voxelwise absolute values). "
                "`ig_spatial_channels.csv` reports mean absolute net channel sums (`mean(|sum_{3×3}|)`), whereas "
                "`ig_spatial_mean_abs.npy` stores mean voxelwise absolute attribution (`mean(|attr|)`)."
            )


def render_recommendations_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Automatic Safety Recommendation Engine",
        "Transparent, auditable rule-based interventions triggered by predicted risk levels, weather hazards, sudden surges, and permanent structural exposure.",
    )
    preds: pd.DataFrame = bundle["test_preds"]
    cell_meta: pd.DataFrame = bundle["cell_meta"]
    times = sorted(preds["time_bucket"].unique())

    surge_counts = preds.groupby("time_bucket")["is_surge"].sum()
    default_idx = times.index(surge_counts.idxmax()) if surge_counts.max() > 0 else len(times) - 1
    sel_idx = st.slider("Select Monitoring Window", 0, len(times) - 1, default_idx, key="rec_ts")
    sel_ts = pd.Timestamp(times[sel_idx])
    st.caption(f"Generating active safety advisories for **{sel_ts.strftime('%Y-%m-%d %H:%M')}**")

    snap = (
        preds[preds["time_bucket"] == sel_ts]
        .merge(cell_meta[["cell_id", "road_name", "intersection_count"]], on="cell_id", how="left")
        .sort_values("dl_risk_score", ascending=False)
    )
    filter_lv = st.multiselect("Filter Risk Levels", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
    filtered = snap[snap["risk_level"].isin(filter_lv)].head(12)

    if filtered.empty:
        st.success("No sectors match the selected elevated risk filters in this window.")
        return

    for _, row in filtered.iterrows():
        recs = generate_recommendations(row.to_dict(), risk_level=str(row["risk_level"]), is_surge=bool(row["is_surge"]))
        header_badges = f"{badge_html(str(row['risk_level']))} &nbsp;" + (badge_html("SURGE", "CRITICAL") if row["is_surge"] else "")
        with st.expander(f"{row['road_name']} ({row['cell_id']}) — Risk {row['dl_risk_score']:.1%} [{row['risk_level']}]", expanded=bool(row["is_surge"] or row["risk_level"] == "HIGH")):
            st.markdown(f"{header_badges} &nbsp; History: **{row['data_coverage']}** | MC σ: **{row['mc_std']:.4f}** | Rain (prev 3h): **{row['rain_mm']:.1f} mm** | Vis: **{row['visibility_m']:.0f} m** | Temp: **{row['temperature_c']:.1f}°C**", unsafe_allow_html=True)
            for r in recs:
                st.markdown(
                    f"""
                    <div class="rec-card rec-{r.severity.lower()}">
                        <b>{r.category}</b> &nbsp; {badge_html(r.severity)}<br>
                        <span style="font-size:0.83rem;"><b>Trigger:</b> {r.trigger}</span><br>
                        <span style="font-size:0.84rem;"><b>Recommended Action:</b> {r.action}</span><br>
                        <span style="font-size:0.79rem;opacity:0.8;"><b>Rationale:</b> {r.rationale}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


def render_risk_history_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Explainable Risk History",
        "Explore historical predicted risk trajectories, observed crashes, surge spikes, and environmental drivers over time for any monitored corridor.",
    )
    preds: pd.DataFrame = bundle["test_preds"]
    cell_meta: pd.DataFrame = bundle["cell_meta"]
    labels = {str(r["cell_id"]): f"{r['road_name']} ({r['cell_id']})" for _, r in cell_meta.iterrows()}
    ranked = preds.groupby("cell_id")["dl_risk_score"].mean().sort_values(ascending=False).index.tolist()

    sel_cid = st.selectbox("Select Corridor for Historical Analysis", ranked, format_func=lambda x: labels.get(x, x), key="hist_cid")
    hist = preds[preds["cell_id"] == sel_cid].sort_values("time_bucket").copy()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Mean Risk Score", f"{hist['dl_risk_score'].mean():.1%}", f"Max: {hist['dl_risk_score'].max():.1%}")
    with k2:
        render_kpi_card("Observed Crashes", f"{int(hist['crash_count'].sum())}", f"During {len(hist)} intervals")
    with k3:
        render_kpi_card("High-Risk Windows", f"{int((hist['risk_level']=='HIGH').sum())}", f"Surges: {int(hist['is_surge'].sum())}")
    with k4:
        render_kpi_card("Mean MC Dispersion (σ)", f"{hist['mc_std'].mean():.4f}", "Raw MC Dropout std (uncalibrated)")

    # Risk trajectory vs actual crashes
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["time_bucket"], y=hist["dl_risk_score"], name="Predicted Risk Score", line=dict(color="#38BDF8", width=2)))
    surge_pts = hist[hist["is_surge"]]
    if not surge_pts.empty:
        fig.add_trace(go.Scatter(x=surge_pts["time_bucket"], y=surge_pts["dl_risk_score"], mode="markers", name="Risk Surge", marker=dict(color="#EF4444", size=8, symbol="triangle-up")))
    crash_pts = hist[hist["crash_count"] >= 1]
    if not crash_pts.empty:
        fig.add_trace(go.Scatter(x=crash_pts["time_bucket"], y=crash_pts["dl_risk_score"], mode="markers", name="Actual Crash Interval", marker=dict(color="#FBBF24", size=5.5, opacity=0.7)))
    fig.update_layout(title=f"Dynamic Risk Timeline — {labels[sel_cid]}", yaxis_title="Risk Score", yaxis_tickformat=".0%")
    st.plotly_chart(_transparent_layout(fig, theme, height=340), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        hourly = hist.groupby("hour")["dl_risk_score"].mean().reset_index()
        fig_h = px.bar(hourly, x="hour", y="dl_risk_score", title="Average Risk Profile by Hour of Day", color="dl_risk_score", color_continuous_scale="Turbo")
        fig_h.update_layout(xaxis_title="Hour of Day (local)", yaxis_title="Mean Risk Score", yaxis_tickformat=".0%")
        st.plotly_chart(_transparent_layout(fig_h, theme, height=300), width="stretch")
    with c2:
        env_grp = pd.DataFrame(
            {
                "Condition": ["Dry", "Rain/Snow (Wet/Icy)", "Daylight", "Night / Dark", "Weekday", "Weekend"],
                "Mean Risk": [
                    hist.loc[hist["is_wet_or_icy"] == 0, "dl_risk_score"].mean(),
                    hist.loc[hist["is_wet_or_icy"] == 1, "dl_risk_score"].mean(),
                    hist.loc[hist["is_dark"] == 0, "dl_risk_score"].mean(),
                    hist.loc[hist["is_dark"] == 1, "dl_risk_score"].mean(),
                    hist.loc[hist["is_weekend"] == 0, "dl_risk_score"].mean(),
                    hist.loc[hist["is_weekend"] == 1, "dl_risk_score"].mean(),
                ],
            }
        ).fillna(0.0)
        fig_e = px.bar(env_grp, x="Condition", y="Mean Risk", title="Changing Risk by Environmental & Time Factor", color="Mean Risk", color_continuous_scale="RdYlGn_r")
        fig_e.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(_transparent_layout(fig_e, theme, height=300), width="stretch")
