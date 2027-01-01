"""Pages 1 & 2: Overview Dashboard and Live-Style Risk Monitoring (+ Route Comparison)."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from dashboard.components.charts import (
    RISK_COLORS,
    _transparent_layout,
    build_risk_folium_map,
    build_route_comparison_map,
)
from dashboard.components.ui import badge_html, get_engine, render_kpi_card, render_page_header


def _sector_label_map(cell_meta: pd.DataFrame) -> Dict[str, str]:
    return {str(r["cell_id"]): f"{r['road_name']} ({r['cell_id']})" for _, r in cell_meta.iterrows()}


def render_overview_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Intelligent Road Accident Risk Overview",
        f"Real-time style spatiotemporal assessment across {bundle['cfg']['project']['study_area']} • "
        "Powered by CNN-LSTM with Temporal Attention + 2D Spatial Neighbor CNN",
    )
    preds: pd.DataFrame = bundle["test_preds"]
    cell_meta: pd.DataFrame = bundle["cell_meta"]
    cfg = bundle["cfg"]
    times = sorted(preds["time_bucket"].unique())

    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        # Default to an interesting high-activity / surge timestamp in the test set
        surge_counts = preds.groupby("time_bucket")["is_surge"].sum()
        default_ts = surge_counts.idxmax() if surge_counts.max() > 0 else times[-1]
        default_idx = times.index(default_ts) if default_ts in times else len(times) - 1
        sel_idx = st.slider(
            "Select Assessment Window (3-hour chronological test interval)",
            min_value=0,
            max_value=len(times) - 1,
            value=default_idx,
            format="%d",
            key="overview_ts_slider",
        )
        sel_ts = pd.Timestamp(times[sel_idx])
    with col_f2:
        show_heat = st.toggle("Show Risk Heatmap Layer", value=True, key="ov_heat")
        st.caption(f"Selected Window: **{sel_ts.strftime('%Y-%m-%d %H:%M')}** (local time)")

    snap = preds[preds["time_bucket"] == sel_ts].copy()
    n_total = len(snap)
    n_high = int((snap["risk_level"] == "HIGH").sum())
    n_med = int((snap["risk_level"] == "MEDIUM").sum())
    n_low = int((snap["risk_level"] == "LOW").sum())
    n_surge = int(snap["is_surge"].sum())
    avg_score = float(snap["dl_risk_score"].mean()) if n_total else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Monitored Sectors", f"{n_total}", f"{len(cell_meta)} active arterial grid cells")
    with k2:
        render_kpi_card("High Risk", f"{n_high}", f"{100 * n_high / max(n_total, 1):.1f}% of network")
    with k3:
        render_kpi_card("Medium / Low", f"{n_med} / {n_low}", "Dynamic thresholded bands")
    with k4:
        render_kpi_card("Risk Surges", f"{n_surge}", "Sharp jump vs prev 3h")
    with k5:
        render_kpi_card("Mean Risk Score", f"{avg_score:.1%}", f"Rain {float(snap['rain_mm'].mean()):.1f} mm • Vis {float(snap['visibility_m'].mean()):.0f} m")

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="section-title">Geographical Dynamic Risk Map</div>', unsafe_allow_html=True)
        fmap = build_risk_folium_map(
            snap,
            cell_meta,
            float(cfg["data"]["grid_lat_step"]),
            float(cfg["data"]["grid_lon_step"]),
            theme=theme,
            show_heatmap=show_heat,
        )
        st_folium(fmap, width=None, height=450, returned_objects=[])

    with right:
        st.markdown('<div class="section-title">Risk Distribution</div>', unsafe_allow_html=True)
        dist_df = pd.DataFrame(
            {"Risk Level": ["HIGH", "MEDIUM", "LOW"], "Sectors": [n_high, n_med, n_low]}
        )
        fig_pie = px.pie(
            dist_df,
            names="Risk Level",
            values="Sectors",
            hole=0.58,
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
        )
        fig_pie.update_traces(textinfo="percent+value")
        st.plotly_chart(_transparent_layout(fig_pie, theme, height=210), width="stretch")

        st.markdown('<div class="section-title">Top High-Risk Corridors</div>', unsafe_allow_html=True)
        top_tbl = (
            snap.merge(cell_meta[["cell_id", "road_name"]], on="cell_id", how="left")
            .sort_values("dl_risk_score", ascending=False)
            .head(8)[["road_name", "cell_id", "dl_risk_score", "risk_level", "risk_delta", "mc_std", "data_coverage"]]
            .copy()
        )
        top_tbl.columns = ["Road Corridor", "Sector", "Risk Score", "Level", "Δ 3h", "MC σ", "History"]
        top_tbl["Risk Score"] = top_tbl["Risk Score"].map(lambda x: f"{x:.1%}")
        top_tbl["Δ 3h"] = top_tbl["Δ 3h"].map(lambda x: f"{x:+.1%}")
        top_tbl["MC σ"] = top_tbl["MC σ"].map(lambda x: f"{x:.4f}")
        st.dataframe(top_tbl, hide_index=True, width="stretch", height=235)

    # Network-wide risk trend over the entire test window
    st.markdown('<div class="section-title">Network Risk Trend Across Test Period</div>', unsafe_allow_html=True)
    daily_trend = (
        preds.assign(date=preds["time_bucket"].dt.floor("D"))
        .groupby("date")
        .agg(
            mean_risk=("dl_risk_score", "mean"),
            actual_crashes=("crash_count", "sum"),
            surge_events=("is_surge", "sum"),
        )
        .reset_index()
    )
    fig_tr = go.Figure()
    fig_tr.add_trace(
        go.Scatter(x=daily_trend["date"], y=daily_trend["mean_risk"], name="Mean Predicted Risk", line=dict(color="#38BDF8", width=2.4))
    )
    fig_tr.add_trace(
        go.Bar(x=daily_trend["date"], y=daily_trend["actual_crashes"], name="Actual Crashes / Day", yaxis="y2", marker_color="rgba(239,68,68,0.35)")
    )
    fig_tr.update_layout(
        yaxis=dict(title="Predicted Risk Score", tickformat=".0%"),
        yaxis2=dict(title="Observed Crashes", overlaying="y", side="right", showgrid=False),
    )
    st.plotly_chart(_transparent_layout(fig_tr, theme, height=290), width="stretch")


def render_live_monitoring_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Live-Style Risk Monitoring & Route Comparison",
        "Replay historical 3-hour intervals chronologically, track sudden risk surges, and compare fastest vs. risk-aware routes on the real OpenStreetMap road graph.",
    )
    preds: pd.DataFrame = bundle["test_preds"]
    cell_meta: pd.DataFrame = bundle["cell_meta"]
    cfg = bundle["cfg"]
    times = sorted(preds["time_bucket"].unique())

    # Timeline replay state
    if "replay_idx" not in st.session_state:
        st.session_state.replay_idx = max(0, len(times) - 24)

    c1, c2, c3, c4 = st.columns([0.9, 0.9, 1.3, 2.2])
    with c1:
        if st.button("⏮ Prev 3h", width="stretch"):
            st.session_state.replay_idx = max(0, st.session_state.replay_idx - 1)
    with c2:
        if st.button("Next 3h ⏭", width="stretch"):
            st.session_state.replay_idx = min(len(times) - 1, st.session_state.replay_idx + 1)
    with c3:
        if st.button("⚡ Jump to Max Surge", width="stretch"):
            surge_by_t = preds.groupby("time_bucket")["is_surge"].sum()
            best_t = surge_by_t.idxmax()
            st.session_state.replay_idx = times.index(best_t)
    with c4:
        sel = st.slider(
            "Replay Timeline",
            0,
            len(times) - 1,
            st.session_state.replay_idx,
            label_visibility="collapsed",
        )
        st.session_state.replay_idx = sel

    sel_ts = pd.Timestamp(times[st.session_state.replay_idx])
    snap = preds[preds["time_bucket"] == sel_ts].copy()
    env_row = snap.iloc[0]

    st.info(
        f"**Window: {sel_ts.strftime('%a, %Y-%m-%d %H:%M')}**  |  "
        f"Temp (prev 3h): **{env_row['temperature_c']:.1f}°C**  •  "
        f"Rain (prev 3h): **{env_row['rain_mm']:.2f} mm**  •  "
        f"Snow (prev 3h): **{env_row['snowfall_cm']:.2f} cm**  •  "
        f"Visibility (prev 3h): **{env_row['visibility_m']:.0f} m**  •  "
        f"Wind (prev 3h): **{env_row['wind_speed_kmh']:.1f} km/h**  •  "
        f"{'Night / Dark' if env_row['is_dark'] >= 0.5 else 'Daylight'}"
    )

    tab_mon, tab_route = st.tabs(["📡 Dynamic Monitoring & Surge Alerts", "🧭 Risk-Aware Route Comparison (OSMnx)"])

    with tab_mon:
        m_col, s_col = st.columns([1.4, 1])
        with m_col:
            fmap = build_risk_folium_map(
                snap,
                cell_meta,
                float(cfg["data"]["grid_lat_step"]),
                float(cfg["data"]["grid_lon_step"]),
                theme=theme,
                show_heatmap=True,
            )
            st_folium(fmap, width=None, height=440, returned_objects=[])
        with s_col:
            st.markdown('<div class="section-title">Active Risk Surge Alerts</div>', unsafe_allow_html=True)
            surges = (
                snap[snap["is_surge"]]
                .merge(cell_meta[["cell_id", "road_name"]], on="cell_id", how="left")
                .sort_values("risk_delta", ascending=False)
            )
            if surges.empty:
                st.success("No sudden risk surge alerts triggered in this 3-hour window.")
            else:
                for _, sr in surges.head(6).iterrows():
                    st.markdown(
                        f"""
                        <div class="rec-card rec-critical">
                            <b>{sr['road_name']}</b> &nbsp; {badge_html('SURGE', 'CRITICAL')}<br>
                            <span style="font-size:0.84rem;">
                            Risk: <b>{sr['prev_risk_score']:.1%} → {sr['dl_risk_score']:.1%}</b>
                            (<b>{sr['risk_delta']:+.1%}</b>, {sr['risk_ratio']:.2f}×) •
                            MC σ: <b>{sr['mc_std']:.4f}</b> • History: <b>{sr['data_coverage']}</b>
                            </span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown('<div class="section-title">Biggest Interval Movers</div>', unsafe_allow_html=True)
            movers = (
                snap.merge(cell_meta[["cell_id", "road_name"]], on="cell_id", how="left")
                .sort_values("risk_delta", ascending=False)
                .head(6)[["road_name", "dl_risk_score", "risk_delta", "risk_level"]]
            )
            movers.columns = ["Corridor", "Risk", "Δ vs Prev 3h", "Level"]
            movers["Risk"] = movers["Risk"].map(lambda x: f"{x:.1%}")
            movers["Δ vs Prev 3h"] = movers["Δ vs Prev 3h"].map(lambda x: f"{x:+.1%}")
            st.dataframe(movers, hide_index=True, width="stretch")

    with tab_route:
        st.caption(
            "Compares the **fastest route** (orange) vs. a **risk-aware safer route** (green dashed) "
            "computed via Dijkstra on the real OpenStreetMap drivable road network weighted by dynamic model predictions."
        )
        labels = _sector_label_map(cell_meta)
        cids = list(labels.keys())
        rc1, rc2, rc3 = st.columns([1.5, 1.5, 1])
        with rc1:
            orig = st.selectbox("Origin Sector", cids, index=0, format_func=lambda x: labels[x], key="rt_orig")
        with rc2:
            dest = st.selectbox("Destination Sector", cids, index=min(len(cids) - 1, 25), format_func=lambda x: labels[x], key="rt_dest")
        with rc3:
            risk_w = st.slider("Risk Penalty Weight", 1.0, 12.0, 5.0, 0.5, key="rt_w")

        if st.button("Compare Routes", type="primary"):
            if orig == dest:
                st.warning("Select two different sectors to compare routes.")
            else:
                with st.spinner("Computing shortest & risk-aware routes on OpenStreetMap graph..."):
                    engine = get_engine()
                    res = engine.compare_routes(orig, dest, sel_ts, risk_weight=risk_w)
                if res is None:
                    st.warning("OSMnx road graph not available or no connected path found between selected sectors.")
                else:
                    r1, r2 = st.columns(2)
                    fast_risk_txt = f"{res['fastest']['avg_risk']:.1%}" if res["fastest"]["avg_risk"] is not None else "N/A (no coverage)"
                    with r1:
                        render_kpi_card(
                            "Fastest Route (Orange)",
                            f"{res['fastest']['travel_min']:.1f} min",
                            f"{res['fastest']['distance_km']:.2f} km • Avg Risk: {fast_risk_txt}",
                        )
                    with r2:
                        if res["safest"] is not None and res["fastest"]["avg_risk"] is not None:
                            diff_r = res["safest"]["avg_risk"] - res["fastest"]["avg_risk"]
                            diff_t = res["safest"]["travel_min"] - res["fastest"]["travel_min"]
                            render_kpi_card(
                                "Risk-Aware Route (Green)",
                                f"{res['safest']['travel_min']:.1f} min ({diff_t:+.1f})",
                                f"{res['safest']['distance_km']:.2f} km • Avg Risk: {res['safest']['avg_risk']:.1%} ({diff_r:+.1%})",
                            )
                        else:
                            render_kpi_card(
                                "Risk-Aware Route",
                                "Unavailable",
                                "Timestamp outside prediction coverage (zero risk not assumed)",
                            )
                    st_folium(build_route_comparison_map(res, theme=theme), width=None, height=430, returned_objects=[])
                    if res.get("warnings"):
                        for w in res["warnings"]:
                            st.caption(f"⚠️ {w}")
                    st.caption(
                        f"OSM speed coverage: {res['total_edges'] - res['fallback_speed_edges']:,}/{res['total_edges']:,} edges explicit maxspeed "
                        f"({res['fallback_speed_edges']:,} highway-class fallback)."
                    )
