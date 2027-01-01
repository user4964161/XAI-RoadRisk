"""Pages 8 & 9: Model Performance (+ Ablations) and About Project."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.charts import (
    _transparent_layout,
    apply_bottom_legend,
    plot_confusion_matrix,
    plot_model_comparison_bars,
    plot_pr_curves,
)
from dashboard.components.ui import render_kpi_card, render_page_header


def _fmt_num(value: Any, fmt: str, suffix: str = "") -> str:
    if value is None or isinstance(value, bool):
        return "—"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{num:{fmt}}{suffix}"


def _fmt_ci(metric: Dict[str, Any] | None, decimals: int = 4) -> str:
    if not isinstance(metric, dict) or metric.get("estimate") is None:
        return "—"
    try:
        est = float(metric["estimate"])
    except (TypeError, ValueError):
        return "—"
    lo = metric.get("ci95_low")
    hi = metric.get("ci95_high")
    if lo is None or hi is None:
        return f"{est:.{decimals}f}"
    try:
        return f"{est:.{decimals}f} [{float(lo):.{decimals}f}, {float(hi):.{decimals}f}]"
    except (TypeError, ValueError):
        return f"{est:.{decimals}f}"


def _render_seasonal_validation_section(bundle: Dict[str, Any], theme: str) -> None:
    """Section A: R3-02 Design C CY2025 Expanding-Window Seasonal Validation."""
    st.markdown(
        '<div class="section-title">A. Seasonal Out-of-Time Validation — Expanding-Window CY2025 (R3-02 Design C)</div>',
        unsafe_allow_html=True,
    )
    summary_df: pd.DataFrame | None = bundle.get("seasonal_cv_summary")
    per_fold_df: pd.DataFrame | None = bundle.get("seasonal_cv_per_fold")
    cv_cfg: Dict[str, Any] | None = bundle.get("seasonal_cv_config")

    if summary_df is None or summary_df.empty or per_fold_df is None or per_fold_df.empty:
        st.info(
            "Optional R3-02 seasonal validation artifacts (`outputs/metrics/seasonal_cv_summary.csv` and "
            "`seasonal_cv_per_fold.csv`) are not available. Showing the single chronological split above only."
        )
        return

    req_summary_cols = {
        "model", "pooled_pr_auc", "pooled_roc_auc", "pooled_f1_cal",
        "pooled_brier_raw", "pooled_brier_cal", "pooled_ece_cal", "pooled_bias_cal",
        "macro_pr_auc_mean", "macro_pr_auc_std", "macro_roc_auc_mean", "macro_roc_auc_std",
        "macro_f1_cal_mean", "macro_f1_cal_std", "macro_brier_cal_mean", "macro_brier_cal_std",
    }
    req_fold_cols = {
        "fold_id", "quarter_label", "active_cells", "model", "n_rows", "n_pos",
        "pos_rate", "pr_auc", "roc_auc", "f1_cal", "brier_raw", "brier_cal",
        "ece_cal", "bias_cal", "thr_cal",
    }
    if not req_summary_cols.issubset(summary_df.columns) or not req_fold_cols.issubset(per_fold_df.columns):
        st.info(
            "Optional R3-02 seasonal validation artifacts are missing required columns and could not be rendered."
        )
        return

    st.caption(
        "Source: `outputs/metrics/seasonal_cv_summary.csv`, `outputs/metrics/seasonal_cv_per_fold.csv`, and "
        "`outputs/metrics/seasonal_cv_config.json` (read-only artifacts; separate from the single 70/15/15 split above). "
        "Fixed-network Chicago corridors only — does **not** establish generalization to unseen corridors, India, or Jammu & Kashmir."
    )

    best_pr_row = summary_df.sort_values("pooled_pr_auc", ascending=False).iloc[0]
    best_f1_row = summary_df.sort_values("pooled_f1_cal", ascending=False).iloc[0]

    pooled_checks = (cv_cfg or {}).get("pooled_oot_checks", {})
    n_oot_rows = int(pooled_checks.get("rows", per_fold_df.groupby("fold_id")["n_rows"].first().sum()))
    n_oot_pos = int(pooled_checks.get("positives", per_fold_df.groupby("fold_id")["n_pos"].first().sum()))
    n_oot_ts = pooled_checks.get("unique_cy2025_timestamps")
    ts_sub = f"{n_oot_pos:,} positives • {n_oot_ts:,} timestamps" if n_oot_ts is not None else f"{n_oot_pos:,} positives"

    f2_bias = per_fold_df[per_fold_df["fold_id"] == "F2"]["bias_cal"]
    f4_bias = per_fold_df[per_fold_df["fold_id"] == "F4"]["bias_cal"]
    bias_shift_val = (
        f"{f2_bias.mean():+.3f} / {f4_bias.mean():+.3f}"
        if not f2_bias.empty and not f4_bias.empty
        else "See fold table"
    )
    bias_shift_sub = (
        f"F2 [{f2_bias.min():+.3f}, {f2_bias.max():+.3f}] • F4 [{f4_bias.min():+.3f}, {f4_bias.max():+.3f}]"
        if not f2_bias.empty and not f4_bias.empty
        else "Calibrated mean_pred − pos_rate"
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Top Pooled PR-AUC", f"{best_pr_row['pooled_pr_auc']:.4f}", str(best_pr_row["model"]))
    with k2:
        render_kpi_card("Top Pooled F1 (cal)", f"{best_f1_row['pooled_f1_cal']:.4f}", str(best_f1_row["model"]))
    with k3:
        render_kpi_card("Pooled CY2025 OOT Rows", f"{n_oot_rows:,}", ts_sub)
    with k4:
        render_kpi_card("Seasonal Bias (F2 / F4)", bias_shift_val, bias_shift_sub)

    st.markdown("**Pooled & Macro Out-of-Time Comparison Across All 5 Models (Macro = mean ± SD across F1–F4)**")
    agg_df = pd.DataFrame(
        {
            "Model": summary_df["model"],
            "PR-AUC": summary_df["pooled_pr_auc"].map(lambda x: f"{x:.4f}"),
            "ROC-AUC": summary_df["pooled_roc_auc"].map(lambda x: f"{x:.4f}"),
            "F1 (cal)": summary_df["pooled_f1_cal"].map(lambda x: f"{x:.4f}"),
            "Brier raw": summary_df["pooled_brier_raw"].map(lambda x: f"{x:.5f}"),
            "Brier cal": summary_df["pooled_brier_cal"].map(lambda x: f"{x:.5f}"),
            "ECE cal": summary_df["pooled_ece_cal"].map(lambda x: f"{x:.5f}"),
            "Bias cal": summary_df["pooled_bias_cal"].map(lambda x: f"{x:+.5f}"),
            "Macro PR-AUC": summary_df.apply(
                lambda r: f"{r['macro_pr_auc_mean']:.4f} ± {r['macro_pr_auc_std']:.4f}", axis=1
            ),
            "Macro ROC-AUC": summary_df.apply(
                lambda r: f"{r['macro_roc_auc_mean']:.4f} ± {r['macro_roc_auc_std']:.4f}", axis=1
            ),
            "Macro F1": summary_df.apply(
                lambda r: f"{r['macro_f1_cal_mean']:.4f} ± {r['macro_f1_cal_std']:.4f}", axis=1
            ),
            "Macro Brier": summary_df.apply(
                lambda r: f"{r['macro_brier_cal_mean']:.5f} ± {r['macro_brier_cal_std']:.5f}", axis=1
            ),
        }
    )
    st.dataframe(agg_df, hide_index=True, width="stretch")
    st.caption(
        f"**{best_pr_row['model']}** achieves the highest pooled PR-AUC ({best_pr_row['pooled_pr_auc']:.4f}), while "
        f"**{best_f1_row['model']}** achieves the highest pooled calibrated F1 ({best_f1_row['pooled_f1_cal']:.4f}). "
        "The evidence does **not** show CNN-LSTM-Attention to be superior to XGBoost overall."
    )

    pf_plot = per_fold_df.copy()
    c_left, c_right = st.columns(2)
    with c_left:
        fig_q_pr = px.bar(
            pf_plot,
            x="fold_id",
            y="pr_auc",
            color="model",
            barmode="group",
            hover_data={"quarter_label": True},
            title="Quarterly PR-AUC by Model (F1–F4)",
        )
        fig_q_pr.update_layout(
            xaxis_title="Expanding-Window Test Fold",
            xaxis_tickangle=0,
            yaxis_title="Test PR-AUC",
            yaxis_range=[max(0.0, float(pf_plot["pr_auc"].min()) - 0.04), float(pf_plot["pr_auc"].max()) + 0.03],
        )
        st.plotly_chart(
            apply_bottom_legend(fig_q_pr, theme, height=440, legend_y=-0.28, bottom_margin=148),
            width="stretch",
        )
    with c_right:
        fig_q_bias = px.bar(
            pf_plot,
            x="fold_id",
            y="bias_cal",
            color="model",
            barmode="group",
            hover_data={"quarter_label": True},
            title="Calibrated Bias by Fold (F1–F4)",
        )
        fig_q_bias.add_hline(y=0.0, line_width=1, line_color="#64748B", line_dash="dash")
        fig_q_bias.update_layout(
            xaxis_title="Expanding-Window Test Fold",
            xaxis_tickangle=0,
            yaxis_title="Calibrated Bias (+ over / − under)",
        )
        st.plotly_chart(
            apply_bottom_legend(fig_q_bias, theme, height=440, legend_y=-0.28, bottom_margin=148),
            width="stretch",
        )
    fold_q_map = (
        per_fold_df[["fold_id", "quarter_label"]]
        .drop_duplicates()
        .sort_values("fold_id")
        .apply(lambda r: f"{r['fold_id']} = {r['quarter_label']}", axis=1)
        .tolist()
    )
    st.caption(f"Fold quarters: {' • '.join(fold_q_map)} (hover bars for exact values and quarter labels).")

    fold_options = [f"All Folds ({len(per_fold_df)} rows)"] + sorted(per_fold_df["fold_id"].unique().tolist())
    sel_fold = st.selectbox("Filter Quarterly Fold Table", fold_options, key="seasonal_cv_fold_filter")
    pf_view = per_fold_df if sel_fold.startswith("All") else per_fold_df[per_fold_df["fold_id"] == sel_fold]
    pf_table = pd.DataFrame(
        {
            "Fold": pf_view["fold_id"],
            "Qtr": pf_view["quarter_label"],
            "Cells": pf_view["active_cells"],
            "Model": pf_view["model"],
            "Rows": pf_view["n_rows"].map(lambda x: f"{int(x):,}"),
            "Pos Rate": pf_view["pos_rate"].map(lambda x: f"{x:.4f}"),
            "PR-AUC": pf_view["pr_auc"].map(lambda x: f"{x:.4f}"),
            "ROC-AUC": pf_view["roc_auc"].map(lambda x: f"{x:.4f}"),
            "F1 cal": pf_view["f1_cal"].map(lambda x: f"{x:.4f}"),
            "Brier raw": pf_view["brier_raw"].map(lambda x: f"{x:.5f}"),
            "Brier cal": pf_view["brier_cal"].map(lambda x: f"{x:.5f}"),
            "ECE cal": pf_view["ece_cal"].map(lambda x: f"{x:.5f}"),
            "Bias cal": pf_view["bias_cal"].map(lambda x: f"{x:+.5f}"),
            "Thr cal": pf_view["thr_cal"].map(lambda x: f"{x:.4f}"),
        }
    )
    st.dataframe(pf_table, hide_index=True, width="stretch")

    if cv_cfg and cv_cfg.get("folds"):
        with st.expander("Expanding-Window Design, Fold Boundaries & Calibration Role Separation"):
            role_sep = cv_cfg.get("role_separation", {})
            st.markdown(
                f"- **Protocol:** {cv_cfg.get('protocol', 'Expanding-window seasonal CV')} "
                f"(purge = `{cv_cfg.get('purge_buckets', 0)}` buckets; causal historical context preserved for lag/sequence windows).\n"
                f"- **Train:** {role_sep.get('train', 'Model weights and fold-local preprocessing only.')}\n"
                f"- **Val:** {role_sep.get('val', 'Early stopping / checkpoint selection only.')}\n"
                f"- **Cal-fit:** {role_sep.get('cal_fit', '2-parameter Platt scaling fit only.')}\n"
                f"- **Thr-sel:** {role_sep.get('thr_sel', 'Frozen F1 threshold selection only.')}\n"
                f"- **Test:** {role_sep.get('test', 'Untouched out-of-time evaluation.')}"
            )
            win_rows = []
            for f in cv_cfg["folds"]:
                if not isinstance(f, dict) or not f.get("fold_id"):
                    continue
                rows_d = f.get("rows_seq_aligned") if isinstance(f.get("rows_seq_aligned"), dict) else {}

                def _fmt_win(prefix: str, role_key: str) -> str:
                    s = str(f.get(f"{prefix}_start", ""))[:10] or "—"
                    e = str(f.get(f"{prefix}_end", ""))[:10] or "—"
                    n_txt = _fmt_num(rows_d.get(role_key), ",.0f")
                    return f"{s} → {e} ({n_txt})"

                win_rows.append(
                    {
                        "Fold": f.get("fold_id", "—"),
                        "Quarter": f.get("quarter_label", "—"),
                        "Cells": f.get("active_cells_count", "—"),
                        "Train": _fmt_win("train", "train"),
                        "Val": _fmt_win("val", "val"),
                        "Cal-fit": _fmt_win("cal_fit", "cal_fit"),
                        "Thr-sel": _fmt_win("thr_sel", "thr_sel"),
                        "Test": _fmt_win("test", "test"),
                    }
                )
            if win_rows:
                st.dataframe(pd.DataFrame(win_rows), hide_index=True, width="stretch")

    st.info(
        "**Seasonal Shift & Design Limitations:** "
        "Pooled bias cancels opposing seasonal errors — **F2 (Q2-2025)** underpredicts across all 5 models "
        "(winter `cal_fit` → higher-rate spring `test`) while **F4 (Q4-2025)** overpredicts across all 5 models "
        "(late-summer `cal_fit` → lower-rate autumn/winter `test`). "
        "Each fold uses short **~22–23 day `cal_fit` and `thr_sel` windows**, which limits seasonal representativeness of Platt scaling and frozen F1 thresholds. "
        "Road-time rows are spatiotemporally autocorrelated (no independent-sample p-values are reported). "
        + (f"OSM caveat: {cv_cfg['osm_limitation']}" if cv_cfg and cv_cfg.get("osm_limitation") else "")
    )


def _render_ig_faithfulness_section(bundle: Dict[str, Any], theme: str) -> None:
    """Section B: R3-10 Option B Integrated Gradients Faithfulness & Robustness."""
    st.markdown(
        '<div class="section-title">B. Integrated Gradients Faithfulness & Robustness — CY2025 Seasonal Models (R3-10 Option B)</div>',
        unsafe_allow_html=True,
    )
    ig_val: Dict[str, Any] | None = bundle.get("ig_r3_10_validation")
    curves_df: pd.DataFrame | None = bundle.get("ig_r3_10_curves")

    if not isinstance(ig_val, dict) or not isinstance(ig_val.get("hajek_weighted_ratio_metrics"), dict):
        st.info(
            "Optional R3-10 Integrated Gradients faithfulness artifact (`outputs/metrics/ig_r3_10_validation.json`) "
            "is not available."
        )
        return

    st.caption(
        "Source: `outputs/metrics/ig_r3_10_validation.json` and `outputs/metrics/ig_r3_10_curves.csv` "
        "(evaluated on the four CY2025 expanding-window CNN-LSTM-Attention models; separate from the production 70/15/15 `xai_validation.json`). "
        "Weighted metrics are **Hájek-weighted ratio estimates** with 1,000-resample day-cluster bootstrap 95% CIs (not strictly design-unbiased Horvitz–Thompson)."
    )
    st.warning(
        "**Non-Causal Evidence Notice:** Attribution faithfulness evaluates whether Integrated Gradients rankings agree with "
        "model output sensitivity under baseline replacement. It is **associational, NOT causal evidence**. "
        "Results apply only to the monitored fixed-network Chicago corridors — not unseen corridors, India, or Jammu & Kashmir."
    )

    hw = ig_val["hajek_weighted_ratio_metrics"]
    uw = ig_val.get("stratified_unweighted_metrics") if isinstance(ig_val.get("stratified_unweighted_metrics"), dict) else {}
    samp = ig_val.get("sampling") if isinstance(ig_val.get("sampling"), dict) else {}
    wdiag = samp.get("weight_diagnostics") if isinstance(samp.get("weight_diagnostics"), dict) else {}

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        m = hw.get("rho_faith_e3_joint") if isinstance(hw.get("rho_faith_e3_joint"), dict) else None
        ci_sub = (
            f"95% CI [{_fmt_num(m.get('ci95_low'), '+.4f')}, {_fmt_num(m.get('ci95_high'), '+.4f')}] • n={m.get('n_valid', '—')}"
            if m and m.get("ci95_low") is not None and m.get("ci95_high") is not None
            else (f"n={m.get('n_valid', '—')}" if m else "Unavailable")
        )
        render_kpi_card(
            'Faithfulness <span style="text-transform:none">ρ</span> (E3 Joint)',
            _fmt_num(m.get("estimate"), "+.4f") if m else "—",
            ci_sub,
        )
    with k2:
        mw = hw.get("rho_weather_stab") if isinstance(hw.get("rho_weather_stab"), dict) else None
        mj = hw.get("jacc5_weather_stab") if isinstance(hw.get("jacc5_weather_stab"), dict) else None
        render_kpi_card(
            'Weather Robustness <span style="text-transform:none">ρ</span>',
            _fmt_num(mw.get("estimate"), ".4f") if mw else "—",
            f"Top-5 Jaccard: {_fmt_num(mj.get('estimate'), '.4f')}" if mj else "Top-5 Jaccard: —",
        )
    with k3:
        mc48 = hw.get("conv_delta_48") if isinstance(hw.get("conv_delta_48"), dict) else None
        mc24 = hw.get("conv_delta_24") if isinstance(hw.get("conv_delta_24"), dict) else None
        mc96 = hw.get("conv_delta_96") if isinstance(hw.get("conv_delta_96"), dict) else None
        conv_sub = (
            f"24s: {_fmt_num(mc24.get('estimate'), '.5f')} • 96s: {_fmt_num(mc96.get('estimate'), '.5f')}"
            if mc24 or mc96
            else ""
        )
        render_kpi_card(
            "Convergence |Δ| (48 steps)",
            _fmt_num(mc48.get("estimate"), ".5f") if mc48 else "—",
            conv_sub,
        )
    with k4:
        mb = hw.get("rho_baseline_sens") if isinstance(hw.get("rho_baseline_sens"), dict) else None
        ess_str = _fmt_num(wdiag.get("kish_ess"), ".1f")
        ess_pct_str = _fmt_num(wdiag.get("kish_ess_pct"), ".1f", "%")
        ess_sub = (
            f"Kish ESS: {ess_str} / {samp.get('n_total_sampled', '—')} ({ess_pct_str})"
            if ess_str != "—"
            else "Kish ESS: —"
        )
        render_kpi_card(
            'Baseline Sensitivity <span style="text-transform:none">ρ</span>',
            _fmt_num(mb.get("estimate"), ".4f") if mb else "—",
            ess_sub,
        )

    st.markdown("**Headline Faithfulness, Robustness & Convergence Metrics (Hájek-Weighted vs. Unweighted)**")
    metric_specs = [
        ("Faithfulness ρ — E3 Joint (logit)", "rho_faith_e3_joint"),
        ("Faithfulness ρ — E1 Sequence only", "rho_faith_e1_seq"),
        ("Faithfulness ρ — E2 Spatial only", "rho_faith_e2_spatial"),
        ("Comprehensiveness+ (top k=1 group)", "comp_pos_k1"),
        ("Comprehensiveness+ (top k=2 groups)", "comp_pos_k2"),
        ("Comprehensiveness− (bottom k=1 group)", "comp_neg_k1"),
        ("Comprehensiveness− (bottom k=2 groups)", "comp_neg_k2"),
        ("Full spatial mask logit shift (E2)", "e2_all_sp_logit_shift"),
        ("Weather perturbation stability ρ", "rho_weather_stab"),
        ("Weather perturbation Top-5 Jaccard", "jacc5_weather_stab"),
        ("Adjacent-step stability ρ (3h apart)", "rho_adj_stab"),
        ("Adjacent-step Top-5 Jaccard", "jacc5_adj_stab"),
        ("Convergence |Δ| (24 steps)", "conv_delta_24"),
        ("Convergence |Δ| (48 steps, primary)", "conv_delta_48"),
        ("Convergence |Δ| (96 steps)", "conv_delta_96"),
        ("Step consistency ρ (48 vs 96 steps)", "rho_steps_48_96"),
        ("Step consistency Top-5 Jaccard (48 vs 96)", "jacc5_steps_48_96"),
        ("Baseline sensitivity ρ (primary vs cond.)", "rho_baseline_sens"),
        ("Baseline sensitivity Top-5 Jaccard", "jacc5_baseline_sens"),
    ]
    headline_rows = []
    for label, key in metric_specs:
        if key not in hw:
            continue
        headline_rows.append(
            {
                "Metric": label,
                "Hájek-Weighted [95% CI]": _fmt_ci(hw.get(key), decimals=5 if "conv_delta" in key or "shift" in key else 4),
                "Unweighted Stratified": _fmt_ci(uw.get(key), decimals=5 if "conv_delta" in key or "shift" in key else 4),
                "n_valid": hw[key].get("n_valid", "—"),
            }
        )
    st.dataframe(pd.DataFrame(headline_rows), hide_index=True, width="stretch")

    # Strictly separated Deletion / Insertion experiments
    st.markdown("**Deletion & Insertion Evaluation (Strictly Separated Methodologies)**")
    dir_counts = ig_val.get("baseline_direction_counts", {})
    exp_a = ig_val.get("experiment_a_signed_auc")
    exp_b = ig_val.get("experiment_b_unsigned_auc")

    tab_a, tab_b = st.tabs(
        [
            "Experiment A — Signed-Attribution Descending Ordering",
            "Experiment B — Unsigned Attribution-Magnitude Ordering",
        ]
    )

    with tab_a:
        if exp_a and "results" in exp_a:
            st.caption(
                f"{exp_a.get('description', 'Signed-attribution descending ordering.')} "
                f"Direction counts: `above_baseline` = **{dir_counts.get('above_baseline', 0)}**, "
                f"`below_baseline` = **{dir_counts.get('below_baseline', 0)}**, "
                f"`at_baseline` = **{dir_counts.get('at_baseline', 0)}**."
            )
            st.info(
                "**Interpretation Note:** Raw baseline-relative deletion AUC can be negative because of **overshoot below `z(b)`** "
                "(e.g., when replacing positively attributed groups pushes `above_baseline` predictions past the reference baseline) "
                "or because `below_baseline` samples (`z(x) < z(b)`) start below `0`. "
                "Negative deletion AUC is **not** inherently better attribution. Always interpret `above_baseline` (`z(x) > z(b)`) "
                "and `below_baseline` (`z(x) < z(b)`) curves separately."
            )
            dir_a = st.selectbox(
                "Baseline Direction Subset (Experiment A)",
                ["all", "above_baseline", "below_baseline"],
                key="ig_exp_a_dir",
            )
            res_a = exp_a["results"].get(dir_a, {})
            hw_a = res_a.get("hajek_weighted", {})
            rows_a = []
            for label, key in [
                ("Deletion AUC — Signed IG", "a_del_ig"),
                ("Deletion AUC — Signed Grad×Input", "a_del_gxi"),
                ("Deletion AUC — Random (5 seeds)", "a_del_rand"),
                ("Deletion Δ (IG − Grad×Input)", "a_del_ig_minus_gxi"),
                ("Deletion Δ (IG − Random)", "a_del_ig_minus_rand"),
                ("Insertion AUC — Signed IG", "a_ins_ig"),
                ("Insertion AUC — Signed Grad×Input", "a_ins_gxi"),
                ("Insertion AUC — Random (5 seeds)", "a_ins_rand"),
                ("Insertion Δ (IG − Grad×Input)", "a_ins_ig_minus_gxi"),
                ("Insertion Δ (IG − Random)", "a_ins_ig_minus_rand"),
            ]:
                if key in hw_a:
                    rows_a.append({"Metric": label, "Hájek-Weighted [95% CI]": _fmt_ci(hw_a[key], decimals=4), "n": res_a.get("n", "—")})
            st.dataframe(pd.DataFrame(rows_a), hide_index=True, width="stretch")

            if curves_df is not None and not curves_df.empty:
                sub_a = curves_df[
                    (curves_df["experiment"] == "exp_a_signed")
                    & (curves_df["scale"] == "raw_rel_logit")
                    & (curves_df["direction"] == dir_a)
                ]
                if not sub_a.empty:
                    ca1, ca2 = st.columns(2)
                    label_map_a = {
                        "del_ig": "Signed IG",
                        "del_grad_x_input": "Signed Grad×Input",
                        "del_random": "Random (5 seeds)",
                        "ins_ig": "Signed IG",
                        "ins_grad_x_input": "Signed Grad×Input",
                        "ins_random": "Random (5 seeds)",
                    }
                    for col, prefix, title in [
                        (ca1, "del_", f"Deletion Curve — Raw Relative Logit ({dir_a})"),
                        (ca2, "ins_", f"Insertion Curve — Raw Relative Logit ({dir_a})"),
                    ]:
                        with col:
                            part = sub_a[sub_a["curve"].str.startswith(prefix)].copy()
                            part["method"] = part["curve"].map(label_map_a)
                            fig_a = px.line(part, x="fraction", y="mean_value", color="method", markers=True, title=title)
                            fig_a.add_hline(y=0.0, line_width=1, line_color="#64748B", line_dash="dash")
                            fig_a.update_layout(xaxis_title="Fraction of Groups Replaced", yaxis_title="z(·) − z(b)")
                            st.plotly_chart(apply_bottom_legend(fig_a, theme, height=370, legend_y=-0.26), width="stretch")
        else:
            st.info("Experiment A results not found in `ig_r3_10_validation.json`.")

    with tab_b:
        if exp_b and "results" in exp_b:
            st.caption(
                f"{exp_b.get('description', 'Unsigned attribution-magnitude ordering.')} "
                "Kept strictly separate from Experiment A. Note: `|x−b|` sums heterogeneous unnormalized scales across unequal group sizes."
            )
            dir_b = st.selectbox(
                "Baseline Direction Subset (Experiment B)",
                ["all", "above_baseline", "below_baseline"],
                key="ig_exp_b_dir",
            )
            res_b = exp_b["results"].get(dir_b, {})
            hw_b = res_b.get("hajek_weighted", {})
            rows_b = []
            for label, key in [
                ("Deletion Distance AUC — |IG| (higher = larger shift)", "b_dist_del_abs_ig"),
                ("Deletion Distance AUC — |Grad×Input|", "b_dist_del_abs_gxi"),
                ("Deletion Distance AUC — |x − b|", "b_dist_del_abs_mag"),
                ("Deletion Distance AUC — Random (5 seeds)", "b_dist_del_rand"),
                ("Deletion Distance Δ (|IG| − |x − b|)", "b_dist_del_abs_ig_minus_mag"),
                ("Insertion Distance AUC — |IG| (lower = closer recovery)", "b_dist_ins_abs_ig"),
                ("Insertion Distance AUC — |Grad×Input|", "b_dist_ins_abs_gxi"),
                ("Insertion Distance AUC — |x − b|", "b_dist_ins_abs_mag"),
                ("Insertion Distance AUC — Random (5 seeds)", "b_dist_ins_rand"),
                ("Insertion Distance Δ (|IG| − |x − b|)", "b_dist_ins_abs_ig_minus_mag"),
            ]:
                if key in hw_b:
                    rows_b.append({"Metric": label, "Hájek-Weighted [95% CI]": _fmt_ci(hw_b[key], decimals=4), "n": res_b.get("n", "—")})
            st.dataframe(pd.DataFrame(rows_b), hide_index=True, width="stretch")

            if curves_df is not None and not curves_df.empty:
                sub_b = curves_df[
                    (curves_df["experiment"] == "exp_b_unsigned")
                    & (curves_df["scale"] == "abs_dist_to_orig")
                    & (curves_df["direction"] == dir_b)
                ]
                if not sub_b.empty:
                    cb1, cb2 = st.columns(2)
                    label_map_b = {
                        "del_abs_ig": "|IG|",
                        "del_abs_grad_x_input": "|Grad×Input|",
                        "del_abs_magnitude": "|x − b|",
                        "del_random": "Random (5 seeds)",
                        "ins_abs_ig": "|IG|",
                        "ins_abs_grad_x_input": "|Grad×Input|",
                        "ins_abs_magnitude": "|x − b|",
                        "ins_random": "Random (5 seeds)",
                    }
                    for col, prefix, title in [
                        (cb1, "del_", f"Deletion Distance Curve — |z − z(x)| ({dir_b})"),
                        (cb2, "ins_", f"Insertion Distance Curve — |z − z(x)| ({dir_b})"),
                    ]:
                        with col:
                            part = sub_b[sub_b["curve"].str.startswith(prefix)].copy()
                            part["method"] = part["curve"].map(label_map_b)
                            fig_b = px.line(part, x="fraction", y="mean_value", color="method", markers=True, title=title)
                            fig_b.update_layout(xaxis_title="Fraction of Groups Replaced", yaxis_title="|z(·) − z(x)|")
                            st.plotly_chart(apply_bottom_legend(fig_b, theme, height=370, legend_y=-0.26), width="stretch")
        else:
            st.info("Experiment B results not found in `ig_r3_10_validation.json`.")

    # Baseline sensitivity & spatial branch share
    sp_sens = ig_val.get("spatial_baseline_sensitivity")
    if isinstance(sp_sens, dict):
        st.markdown("**Baseline Sensitivity & Spatial Branch Attribution Share**")
        prim = sp_sens.get("primary_baseline") if isinstance(sp_sens.get("primary_baseline"), dict) else {}
        cond = (
            sp_sens.get("conditional_season_dark_baseline")
            if isinstance(sp_sens.get("conditional_season_dark_baseline"), dict)
            else {}
        )
        sp_rows = [
            {
                "Baseline": "Primary (zero_hazard)",
                "Voxel L1 (Hájek %)": _fmt_num(prim.get("voxelwise_l1_hajek_weighted_pct"), ".2f", "%"),
                "Voxel L1 (Unw. %)": _fmt_num(prim.get("voxelwise_l1_unweighted_pct"), ".2f", "%"),
                "Net Ch. L1 (Hájek %)": _fmt_num(prim.get("net_feature_channel_l1_hajek_weighted_pct"), ".2f", "%"),
                "Net Ch. L1 (Unw. %)": _fmt_num(prim.get("net_feature_channel_l1_unweighted_pct"), ".2f", "%"),
            },
            {
                "Baseline": "Sensitivity (Conditional season × dark)",
                "Voxel L1 (Hájek %)": _fmt_num(cond.get("voxelwise_l1_hajek_weighted_pct"), ".2f", "%"),
                "Voxel L1 (Unw. %)": _fmt_num(cond.get("voxelwise_l1_unweighted_pct"), ".2f", "%"),
                "Net Ch. L1 (Hájek %)": _fmt_num(cond.get("net_feature_channel_l1_hajek_weighted_pct"), ".2f", "%"),
                "Net Ch. L1 (Unw. %)": _fmt_num(cond.get("net_feature_channel_l1_unweighted_pct"), ".2f", "%"),
            },
        ]
        st.dataframe(pd.DataFrame(sp_rows), hide_index=True, width="stretch")
        rho_bs = hw.get("rho_baseline_sens") if isinstance(hw.get("rho_baseline_sens"), dict) else None
        jacc_bs = hw.get("jacc5_baseline_sens") if isinstance(hw.get("jacc5_baseline_sens"), dict) else None
        agree_parts = []
        if rho_bs and _fmt_num(rho_bs.get("estimate"), ".4f") != "—":
            rho_txt = f"ρ = **{_fmt_num(rho_bs.get('estimate'), '.4f')}**"
            if rho_bs.get("ci95_low") is not None and rho_bs.get("ci95_high") is not None:
                rho_txt += f" [{_fmt_num(rho_bs.get('ci95_low'), '.4f')}, {_fmt_num(rho_bs.get('ci95_high'), '.4f')}]"
            agree_parts.append(rho_txt)
        if jacc_bs and _fmt_num(jacc_bs.get("estimate"), ".4f") != "—":
            agree_parts.append(f"Top-5 Jaccard = **{_fmt_num(jacc_bs.get('estimate'), '.4f')}**")
        agree_txt = (
            f"Full-sample attribution agreement between primary and conditional baselines: {', '.join(agree_parts)}."
            if agree_parts
            else "Full-sample baseline agreement metrics unavailable."
        )
        st.caption(f"{sp_sens.get('interpretation', '')} {agree_txt}".strip())

    # Expandable quarterly diagnostics & sampling summary
    with st.expander("R3-10 Quarterly Diagnostics & Sampling / Hájek Weight Details"):
        pq = ig_val.get("per_quarter_diagnostics")
        if isinstance(pq, dict) and pq:
            pq_rows = []
            for fid, vals in pq.items():
                if not isinstance(vals, dict):
                    continue
                pq_rows.append(
                    {
                        "Fold": fid,
                        "n": vals.get("n", "—"),
                        "ρ (E3 joint)": vals.get("rho_faith_e3_joint", "—"),
                        "Comp+ (k=1)": vals.get("comp_pos_k1", "—"),
                        "Comp− (k=1)": vals.get("comp_neg_k1", "—"),
                        "Conv |Δ| (48s)": vals.get("conv_delta_48", "—"),
                        "Weather ρ": vals.get("rho_weather_stab", "—"),
                        "Seq Share (voxel %)": vals.get("seq_share_voxel_pct", "—"),
                    }
                )
            if pq_rows:
                st.markdown("*Per-quarter descriptive point summaries (no separate quarter-level CIs):*")
                st.dataframe(pd.DataFrame(pq_rows), hide_index=True, width="stretch")

        if samp:
            months_cov = samp.get("months_covered")
            months_txt = str(len(months_cov)) if isinstance(months_cov, list) else "—"
            pop_txt = _fmt_num(samp.get("n_total_pop"), ",.0f")
            st.markdown(
                f"- **Sample:** `{samp.get('n_total_sampled', '—')}` unique OOT rows from `{pop_txt}` population rows "
                f"(`{samp.get('duplicate_rows', '—')}` duplicates, `{samp.get('unique_cells_sampled', '—')}` cells, "
                f"`{months_txt}` months covered; per quarter: `{samp.get('per_quarter_counts', '—')}`).\n"
                f"- **Weight diagnostics:** raw HT sum = `{_fmt_num(wdiag.get('raw_ht_weight_sum'), ',.2f')}` "
                f"(ratio to N = `{_fmt_num(wdiag.get('ht_to_pop_ratio'), '.4f')}`), "
                f"Hájek sum = `{_fmt_num(wdiag.get('hajek_weight_sum'), ',.1f')}`, "
                f"**Kish ESS = `{_fmt_num(wdiag.get('kish_ess'), '.2f')}` ({_fmt_num(wdiag.get('kish_ess_pct'), '.2f', '%')})**, "
                f"CV = `{_fmt_num(wdiag.get('weight_cv'), '.4f')}`, "
                f"max weight = `{_fmt_num(wdiag.get('max_individual_weight_share_pct'), '.3f', '%')}`, "
                f"top-10 share = `{_fmt_num(wdiag.get('top_10_weight_share_pct'), '.2f', '%')}`."
            )
            notes = ig_val.get("notes") if isinstance(ig_val.get("notes"), dict) else {}
            for note_key in ["bootstrap_note", "weighting_terminology", "interventional_note"]:
                if notes.get(note_key):
                    st.caption(notes[note_key])


def render_model_performance_page(bundle: Dict[str, Any], theme: str) -> None:
    render_page_header(
        "Model Performance & Research Evaluation",
        "Strict chronological test-set benchmark across all 5 models (zero test tuning, validation-only thresholds), Precision-Recall curves, confusion matrices, systematic ablation study, CY2025 seasonal validation (R3-02), and Integrated Gradients faithfulness evidence (R3-10).",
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

    _render_seasonal_validation_section(bundle, theme)
    _render_ig_faithfulness_section(bundle, theme)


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
