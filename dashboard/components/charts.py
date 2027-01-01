"""Interactive Folium maps and Plotly analytical charts."""

from __future__ import annotations

from typing import Any, Dict, List

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from folium.plugins import HeatMap

RISK_COLORS = {
    "HIGH": "#EF4444",
    "MEDIUM": "#F59E0B",
    "LOW": "#10B981",
}


def _plotly_template(theme: str) -> str:
    return "plotly_white" if theme == "Light" else "plotly_dark"


def _transparent_layout(fig: go.Figure, theme: str, height: int = 360) -> go.Figure:
    text_color = "#E8EEF7" if theme == "Dark" else "#0F172A"
    grid_color = "rgba(148, 163, 184, 0.22)" if theme == "Dark" else "rgba(15, 23, 42, 0.12)"
    fig.update_layout(
        template=_plotly_template(theme),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        font=dict(color=text_color),
        title=dict(font=dict(color=text_color, size=14)),
        margin=dict(l=14, r=14, t=50, b=22),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color=text_color),
            title=dict(font=dict(color=text_color)),
        ),
        xaxis=dict(tickfont=dict(color=text_color), title_font=dict(color=text_color), gridcolor=grid_color),
        yaxis=dict(tickfont=dict(color=text_color), title_font=dict(color=text_color), gridcolor=grid_color),
    )
    return fig


def apply_bottom_legend(
    fig: go.Figure,
    theme: str,
    height: int = 400,
    legend_y: float = -0.25,
    bottom_margin: int = 90,
) -> go.Figure:
    """Apply theme-safe styling and place horizontal legend below the x-axis to avoid title/modebar collisions."""
    text_color = "#E8EEF7" if theme == "Dark" else "#0F172A"
    fig = _transparent_layout(fig, theme, height=height + 16)
    fig.update_layout(
        title=dict(font=dict(color=text_color, size=14), x=0.0, xanchor="left", y=0.92, yanchor="top", pad=dict(t=8)),
        margin=dict(l=54, r=20, t=72, b=bottom_margin),
        modebar=dict(bgcolor="rgba(0,0,0,0)"),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            title=dict(text=""),
            font=dict(color=text_color, size=11),
        ),
    )
    return fig


def build_risk_folium_map(
    snapshot: pd.DataFrame,
    cell_meta: pd.DataFrame,
    lat_step: float,
    lon_step: float,
    theme: str = "Dark",
    highlight_cell: str | None = None,
    show_heatmap: bool = True,
) -> folium.Map:
    """Create interactive geographical grid + heatmap showing dynamic road accident risk."""
    merged = snapshot.merge(
        cell_meta[["cell_id", "road_name", "lat_center", "lon_center", "total_crashes", "intersection_count"]],
        on="cell_id",
        how="inner",
    )
    center_lat = float(merged["lat_center"].mean()) if not merged.empty else 41.885
    center_lon = float(merged["lon_center"].mean()) if not merged.empty else -87.655
    tiles = "OpenStreetMap"

    fmap = folium.Map(location=[center_lat, center_lon], zoom_start=12, tiles=tiles, control_scale=True)

    if show_heatmap and not merged.empty:
        heat_data = [
            [float(r["lat_center"]), float(r["lon_center"]), float(max(r["dl_risk_score"], 0.01))]
            for _, r in merged.iterrows()
        ]
        HeatMap(heat_data, radius=28, blur=24, max_zoom=14, min_opacity=0.28).add_to(fmap)

    for _, row in merged.iterrows():
        cid = str(row["cell_id"])
        level = str(row.get("risk_level", "LOW"))
        color = RISK_COLORS.get(level, "#38BDF8")
        score = float(row.get("dl_risk_score", 0.0))
        is_surge = bool(row.get("is_surge", False))
        coverage = str(row.get("data_coverage", "ADEQUATE"))
        mc_std = float(row.get("mc_std", 0.0))
        lat, lon = float(row["lat_center"]), float(row["lon_center"])
        bounds = [
            [lat - lat_step / 2.0, lon - lon_step / 2.0],
            [lat + lat_step / 2.0, lon + lon_step / 2.0],
        ]
        border_w = 3.5 if cid == highlight_cell else (2.5 if is_surge else 0.9)
        border_c = "#38BDF8" if cid == highlight_cell else ("#FFFFFF" if is_surge else color)

        popup_html = (
            f"<div style='font-family:Inter,sans-serif;font-size:12px;min-width:210px'>"
            f"<b>{row['road_name']}</b><br>"
            f"Sector ID: <code>{cid}</code><br>"
            f"Risk Level: <b style='color:{color}'>{level}</b> ({score:.1%})<br>"
            f"Delta vs Prev 3h: <b>{float(row.get('risk_delta', 0)):+.1%}</b><br>"
            f"History Coverage: <b>{coverage}</b><br>"
            f"MC Dispersion (σ, uncalibrated): <b>{mc_std:.4f}</b><br>"
            f"Surge Alert: <b>{'YES' if is_surge else 'No'}</b><br>"
            f"Historical Crashes: {int(row.get('total_crashes', 0))}<br>"
            f"Intersections: {int(row.get('intersection_count', 0))}"
            f"</div>"
        )
        folium.Rectangle(
            bounds=bounds,
            color=border_c,
            weight=border_w,
            fill=True,
            fill_color=color,
            fill_opacity=0.16 + 0.42 * min(score / 0.65, 1.0),
            tooltip=f"{row['road_name']} | {level} ({score:.1%})" + (" ⚡SURGE" if is_surge else ""),
            popup=folium.Popup(popup_html, max_width=280),
        ).add_to(fmap)

        if is_surge:
            folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                color="#FFFFFF",
                weight=2,
                fill=True,
                fill_color="#EF4444",
                fill_opacity=0.95,
                tooltip=f"RISK SURGE: {row['road_name']} ({float(row.get('risk_delta', 0)):+.1%})",
            ).add_to(fmap)

    return fmap


def build_route_comparison_map(route_res: Dict[str, Any], theme: str = "Dark") -> folium.Map:
    """Plot fastest vs risk-aware route on OpenStreetMap road network."""
    fast_coords = route_res["fastest"]["coords"]
    safest = route_res.get("safest")
    mid = fast_coords[len(fast_coords) // 2]
    tiles = "OpenStreetMap"
    m = folium.Map(location=mid, zoom_start=13, tiles=tiles)

    folium.PolyLine(fast_coords, color="#F97316", weight=5, opacity=0.85, tooltip="Fastest Route").add_to(m)
    if safest is not None:
        folium.PolyLine(safest["coords"], color="#10B981", weight=5, opacity=0.88, dash_array="6,6", tooltip="Risk-Aware Safer Route").add_to(m)
    folium.Marker(fast_coords[0], tooltip=f"Origin: {route_res['origin_name']}", icon=folium.Icon(color="blue", icon="play")).add_to(m)
    folium.Marker(fast_coords[-1], tooltip=f"Destination: {route_res['dest_name']}", icon=folium.Icon(color="green", icon="flag")).add_to(m)
    return m


def plot_contribution_bar(
    df: pd.DataFrame,
    value_col: str,
    label_col: str = "label",
    title: str = "Top Contributing Factors",
    top_n: int = 12,
    theme: str = "Dark",
) -> go.Figure:
    sub = df.reindex(df[value_col].abs().sort_values(ascending=False).index).head(top_n).iloc[::-1]
    colors = ["#EF4444" if v > 0 else "#10B981" for v in sub[value_col]]
    fig = go.Figure(
        go.Bar(
            x=sub[value_col],
            y=sub[label_col],
            orientation="h",
            marker_color=colors,
            hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#64748B")
    fig.update_layout(title=title, xaxis_title="Signed Contribution (+ increases risk, − decreases risk)", yaxis_title="")
    return _transparent_layout(fig, theme, height=max(320, 28 * top_n + 80))


def plot_perm_vs_temp_bar(
    decomp: Dict[str, Any],
    title: str = "Associational Attribution Share (Non-Causal)",
    theme: str = "Dark",
) -> go.Figure:
    fig = go.Figure()
    if "spatiotemporal_prior_pct" in decomp:
        perm_p = float(decomp["permanent_pct"])
        prior_p = float(decomp["spatiotemporal_prior_pct"])
        temp_p = float(decomp["temporary_pct"])
        fig.add_trace(go.Bar(y=["Attribution Share"], x=[perm_p], name="Permanent (Static Road & Loc.)", orientation="h", marker_color="#6366F1", text=[f"{perm_p:.1f}%"], textposition="inside"))
        fig.add_trace(go.Bar(y=["Attribution Share"], x=[prior_p], name="Spatio-Temporal Priors (Hist/Hour)", orientation="h", marker_color="#A855F7", text=[f"{prior_p:.1f}%"], textposition="inside"))
        fig.add_trace(go.Bar(y=["Attribution Share"], x=[temp_p], name="Temporary (Weather, Time & Recent)", orientation="h", marker_color="#0EA5E9", text=[f"{temp_p:.1f}%"], textposition="inside"))
    else:
        fig.add_trace(go.Bar(y=["Attribution Share"], x=[decomp["permanent_pct"]], name="Permanent (Road & History)", orientation="h", marker_color="#6366F1", text=[f"{decomp['permanent_pct']:.1f}%"], textposition="inside"))
        fig.add_trace(go.Bar(y=["Attribution Share"], x=[decomp["temporary_pct"]], name="Temporary (Weather, Time & Recent)", orientation="h", marker_color="#0EA5E9", text=[f"{decomp['temporary_pct']:.1f}%"], textposition="inside"))
    fig.update_layout(barmode="stack", title=title, xaxis_title="Share of Total |Attribution| (%, Associational — Not Causal)", xaxis_range=[0, 100])
    return _transparent_layout(fig, theme, height=195)


def plot_attention_weights(weights: List[float], seq_len: int, theme: str = "Dark") -> go.Figure:
    labels = [f"t−{(seq_len - 1 - i) * 3}h" for i in range(seq_len)]
    labels[-1] = "t (now)"
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=weights,
            marker_color="#38BDF8",
            text=[f"{w:.2f}" for w in weights],
            textposition="outside",
        )
    )
    fig.update_layout(title="Temporal Attention Weights (24h Lookback)", xaxis_title="Historical 3-Hour Interval", yaxis_title="Attention Weight")
    return _transparent_layout(fig, theme, height=290)


def plot_pr_curves(pr_curves: Dict[str, Dict[str, List[float]]], theme: str = "Dark") -> go.Figure:
    fig = go.Figure()
    palette = ["#38BDF8", "#10B981", "#F59E0B", "#A78BFA", "#94A3B8"]
    for i, (name, pts) in enumerate(pr_curves.items()):
        fig.add_trace(
            go.Scatter(
                x=pts["recall"],
                y=pts["precision"],
                mode="lines",
                name=name,
                line=dict(width=3 if "CNN-LSTM" in name else 2, color=palette[i % len(palette)]),
            )
        )
    fig.update_layout(title="Precision-Recall Curves (Chronological Test Set)", xaxis_title="Recall", yaxis_title="Precision", xaxis_range=[0, 1], yaxis_range=[0, 1])
    return _transparent_layout(fig, theme, height=390)


def plot_confusion_matrix(row: pd.Series, theme: str = "Dark") -> go.Figure:
    z = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
    text = [[f"TN<br>{z[0][0]:,}", f"FP<br>{z[0][1]:,}"], [f"FN<br>{z[1][0]:,}", f"TP<br>{z[1][1]:,}"]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted Safe (0)", "Predicted Crash (1)"],
            y=["Actual Safe (0)", "Actual Crash (1)"],
            text=text,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(title=f"Confusion Matrix — {row['model']} (thr={row['threshold']:.3f})")
    return _transparent_layout(fig, theme, height=310)


def plot_model_comparison_bars(metrics_df: pd.DataFrame, theme: str = "Dark") -> go.Figure:
    melt = metrics_df.melt(
        id_vars=["model"],
        value_vars=["pr_auc", "roc_auc", "f1", "precision", "recall"],
        var_name="metric",
        value_name="score",
    )
    metric_names = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1-Score", "precision": "Precision", "recall": "Recall"}
    melt["metric"] = melt["metric"].map(metric_names)
    fig = px.bar(melt, x="model", y="score", color="metric", barmode="group", title="Model Performance Comparison (Chronological Test Set)")
    fig.update_layout(xaxis_title="", yaxis_title="Score", yaxis_range=[0, 1])
    return _transparent_layout(fig, theme, height=380)


def plot_shap_beeswarm(shap_vals: np.ndarray, X_scaled: np.ndarray, feature_labels: List[str], top_n: int = 12, theme: str = "Dark") -> go.Figure:
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(-mean_abs)[:top_n][::-1]
    rng = np.random.default_rng(7)
    fig = go.Figure()
    for pos, fi in enumerate(top_idx):
        sv = shap_vals[:, fi]
        fv = np.clip(X_scaled[:, fi], -3.0, 3.0)
        jitter = rng.uniform(-0.26, 0.26, size=len(sv))
        fig.add_trace(
            go.Scatter(
                x=sv,
                y=pos + jitter,
                mode="markers",
                showlegend=False,
                marker=dict(
                    size=5.5,
                    opacity=0.72,
                    color=fv,
                    colorscale="RdBu_r",
                    cmin=-2.5,
                    cmax=2.5,
                    showscale=(pos == len(top_idx) - 1),
                    colorbar=dict(title="Feature<br>(z-score)", len=0.7) if pos == len(top_idx) - 1 else None,
                ),
                hovertemplate=f"<b>{feature_labels[fi]}</b><br>SHAP: %{{x:+.4f}}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_color="#64748B", line_width=1)
    fig.update_layout(
        title="SHAP Summary (Beeswarm) — Global Impact & Direction",
        xaxis_title="SHAP Value (Impact on Log-Odds of Crash)",
        yaxis=dict(tickmode="array", tickvals=list(range(len(top_idx))), ticktext=[feature_labels[i] for i in top_idx]),
    )
    return _transparent_layout(fig, theme, height=max(380, 32 * top_n + 80))
