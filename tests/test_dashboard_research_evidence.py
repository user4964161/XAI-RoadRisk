"""Focused tests for R3-02 seasonal validation and R3-10 IG faithfulness dashboard views."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from dashboard.components.charts import _transparent_layout, apply_bottom_legend
from dashboard.components.ui import _load_optional_csv, _load_optional_json, load_dashboard_bundle
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / "outputs" / "metrics"


def _run_perf_page_script(drop_keys: tuple[str, ...] = ()) -> AppTest:
    script = f"""
import sys
from pathlib import Path
ROOT = Path({str(ROOT)!r})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components.ui import load_dashboard_bundle
from dashboard.pages_views.perf_about import render_model_performance_page

bundle = dict(load_dashboard_bundle())
for k in {drop_keys!r}:
    bundle.pop(k, None)
render_model_performance_page(bundle, "Dark")
"""
    at = AppTest.from_string(script, default_timeout=30)
    at.run()
    return at


def _collect_all_text(at: AppTest) -> str:
    parts: list[str] = []
    for attr in ("markdown", "caption", "info", "warning", "error", "subheader", "header", "text"):
        for elem in getattr(at, attr, []):
            val = getattr(elem, "value", "")
            if val:
                parts.append(str(val))
    return "\n".join(parts)


def test_bundle_loads_authoritative_r3_02_and_r3_10_artifacts() -> None:
    bundle = load_dashboard_bundle()

    # R3-02 exact parity against disk artifacts
    expected_summary = pd.read_csv(METRICS_DIR / "seasonal_cv_summary.csv")
    expected_per_fold = pd.read_csv(METRICS_DIR / "seasonal_cv_per_fold.csv")
    expected_cv_cfg = json.loads((METRICS_DIR / "seasonal_cv_config.json").read_text(encoding="utf-8"))

    pd.testing.assert_frame_equal(bundle["seasonal_cv_summary"], expected_summary)
    pd.testing.assert_frame_equal(bundle["seasonal_cv_per_fold"], expected_per_fold)
    assert bundle["seasonal_cv_config"]["pooled_oot_checks"] == expected_cv_cfg["pooled_oot_checks"]

    # R3-10 exact parity against disk artifacts
    expected_ig = json.loads((METRICS_DIR / "ig_r3_10_validation.json").read_text(encoding="utf-8"))
    expected_curves = pd.read_csv(METRICS_DIR / "ig_r3_10_curves.csv")

    assert bundle["ig_r3_10_validation"]["hajek_weighted_ratio_metrics"] == expected_ig["hajek_weighted_ratio_metrics"]
    assert bundle["ig_r3_10_validation"]["is_causal"] is False
    pd.testing.assert_frame_equal(bundle["ig_r3_10_curves"], expected_curves)


def test_perf_page_renders_r3_02_and_r3_10_values_and_disclosures() -> None:
    at = _run_perf_page_script()
    assert not at.exception, f"Unexpected exceptions: {at.exception}"

    text = _collect_all_text(at)
    low = text.lower()

    # Section headings
    assert "A. Seasonal Out-of-Time Validation" in text
    assert "B. Integrated Gradients Faithfulness & Robustness" in text

    # Dynamic authoritative metric values from artifacts
    summ = pd.read_csv(METRICS_DIR / "seasonal_cv_summary.csv")
    xgb = summ[summ["model"] == "XGBoost"].iloc[0]
    dl = summ[summ["model"] == "CNN-LSTM-Attention"].iloc[0]
    assert f"{xgb['pooled_pr_auc']:.4f}" in text
    assert f"{dl['pooled_f1_cal']:.4f}" in text
    assert "262,080" in text

    ig = json.loads((METRICS_DIR / "ig_r3_10_validation.json").read_text(encoding="utf-8"))
    hw = ig["hajek_weighted_ratio_metrics"]
    rho = hw["rho_faith_e3_joint"]
    assert f"{rho['estimate']:+.4f}" in text
    assert f"{rho['ci95_low']:+.4f}" in text
    assert f"{rho['ci95_high']:+.4f}" in text
    assert f"{hw['rho_weather_stab']['estimate']:.4f}" in text
    assert f"{hw['conv_delta_48']['estimate']:.5f}" in text
    assert f"{hw['rho_baseline_sens']['estimate']:.4f}" in text

    # Integrity disclosures and terminology safeguards
    assert "not causal evidence" in low
    assert "underpredicts" in low
    assert "overpredicts" in low
    assert "short **~22–23 day" in low
    assert "hájek-weighted ratio estimates" in low
    assert "signed-attribution descending ordering" in low
    assert "unsigned attribution-magnitude ordering" in low
    assert "signed risk-increasing ordering" not in low
    assert "not** show cnn-lstm-attention to be superior to xgboost overall" in low
    assert "unseen corridors" in low
    assert "jammu & kashmir" in low


def test_perf_page_handles_missing_optional_artifacts_gracefully() -> None:
    # Missing all optional R3-02 and R3-10 artifacts
    at_missing_all = _run_perf_page_script(
        drop_keys=(
            "seasonal_cv_summary",
            "seasonal_cv_per_fold",
            "seasonal_cv_config",
            "ig_r3_10_validation",
            "ig_r3_10_curves",
        )
    )
    assert not at_missing_all.exception
    msg_all = _collect_all_text(at_missing_all)
    assert "Optional R3-02 seasonal validation artifacts" in msg_all
    assert "Optional R3-10 Integrated Gradients faithfulness artifact" in msg_all

    # Missing only auxiliary artifacts (config + curves)
    at_missing_aux = _run_perf_page_script(drop_keys=("seasonal_cv_config", "ig_r3_10_curves"))
    assert not at_missing_aux.exception
    msg_aux = _collect_all_text(at_missing_aux)
    assert "Top Pooled PR-AUC" in msg_aux
    assert 'Faithfulness <span style="text-transform:none">ρ</span> (E3 Joint)' in msg_aux


def test_model_performance_exp_b_tab_and_direction_selector() -> None:
    at = _run_perf_page_script()
    assert not at.exception

    # Switch Experiment A -> below_baseline, Experiment B -> above_baseline, Fold filter -> F2
    exp_a_sel = [sb for sb in at.selectbox if "Experiment A" in (sb.label or "")][0]
    exp_a_sel.select("below_baseline")
    exp_b_sel = [sb for sb in at.selectbox if "Experiment B" in (sb.label or "")][0]
    exp_b_sel.select("above_baseline")
    fold_sel = [sb for sb in at.selectbox if "Quarterly Fold Table" in (sb.label or "")][0]
    fold_sel.select("F2")
    at.run()
    assert not at.exception, f"Exceptions after interactive filtering: {at.exception}"

    # Verify F2 filter actually yields 5 model rows (all F2)
    fold_dfs = [df.value for df in at.dataframe if {"Fold", "Qtr", "Model", "PR-AUC"}.issubset(df.value.columns)]
    assert len(fold_dfs) == 1
    assert len(fold_dfs[0]) == 5
    assert set(fold_dfs[0]["Fold"].tolist()) == {"F2"}

    # Verify Experiment A table updated to n=118 and Experiment B table updated to n=282
    exp_a_dfs = [
        df.value for df in at.dataframe
        if "Metric" in df.value.columns and df.value["Metric"].str.contains("Deletion AUC — Signed IG").any()
    ]
    exp_b_dfs = [
        df.value for df in at.dataframe
        if "Metric" in df.value.columns and df.value["Metric"].str.contains("Deletion Distance AUC — \\|IG\\|").any()
    ]
    assert len(exp_a_dfs) == 1 and set(exp_a_dfs[0]["n"].tolist()) == {118}
    assert len(exp_b_dfs) == 1 and set(exp_b_dfs[0]["n"].tolist()) == {282}

    # Verify rendered Plotly chart titles reflect selected directions
    chart_titles = []
    for ch in at.get("plotly_chart"):
        spec = getattr(ch.proto, "spec", "")
        if spec:
            parsed = json.loads(spec)
            t = parsed.get("layout", {}).get("title", {})
            chart_titles.append(t.get("text", "") if isinstance(t, dict) else str(t))
    assert any("Deletion Curve" in t and "below_baseline" in t for t in chart_titles)
    assert any("Deletion Distance Curve" in t and "above_baseline" in t for t in chart_titles)

    # Verify fold filter dropdown derives row count dynamically (not hardcoded)
    assert any("All Folds (20 rows)" in opt for opt in fold_sel.options)

    # Verify config remains readable & clean
    cfg = load_config()
    assert "project" in cfg


def test_plotly_dark_and_light_styling_and_bottom_legend() -> None:
    fig_dark = apply_bottom_legend(go.Figure(go.Scatter(x=[0, 1], y=[0, 1], name="IG")), "Dark", height=390)
    assert fig_dark.layout.font.color == "#E8EEF7"
    assert fig_dark.layout.title.font.color == "#E8EEF7"
    assert fig_dark.layout.legend.font.color == "#E8EEF7"
    assert fig_dark.layout.xaxis.tickfont.color == "#E8EEF7"
    assert fig_dark.layout.yaxis.tickfont.color == "#E8EEF7"
    assert fig_dark.layout.legend.orientation == "h"
    assert float(fig_dark.layout.legend.y) < 0.0
    assert (fig_dark.layout.legend.title.text or "") == ""
    assert int(fig_dark.layout.margin.b) >= 80
    assert int(fig_dark.layout.margin.t) >= 48

    fig_light = _transparent_layout(go.Figure(go.Bar(x=["a"], y=[1], name="M")), "Light")
    assert fig_light.layout.font.color == "#0F172A"
    assert fig_light.layout.title.font.color == "#0F172A"
    assert fig_light.layout.legend.font.color == "#0F172A"


def test_dark_theme_css_and_responsive_kpi_rules() -> None:
    script = f"""
import sys
from pathlib import Path
ROOT = Path({str(ROOT)!r})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dashboard.components.ui import inject_theme_css
inject_theme_css("Dark")
"""
    at = AppTest.from_string(script, default_timeout=15).run()
    assert not at.exception
    css = "\n".join(str(m.value) for m in at.markdown)
    assert 'header[data-testid="stHeader"]' in css
    assert 'section[data-testid="stSidebar"]' in css
    assert "white-space: nowrap;" in css
    assert "clamp(" in css
    assert "@media (max-width: 1200px)" in css
    assert "#E8EEF7" in css


def test_lowercase_rho_clean_baseline_label_and_exp_a_warning_wording() -> None:
    at = _run_perf_page_script()
    assert not at.exception
    text = _collect_all_text(at)
    low = text.lower()

    # Lowercase Greek rho preserved despite uppercase KPI CSS
    assert '<span style="text-transform:none">ρ</span>' in text
    assert "Faithfulness <span" in text
    assert "Weather Robustness <span" in text
    assert "Baseline Sensitivity <span" in text

    # Clean baseline label without literal markdown backticks
    table_blobs = [df.value.to_string() for df in at.dataframe]
    all_tables = "\n".join(table_blobs)
    assert "Primary (zero_hazard)" in all_tables
    assert "`zero_hazard`" not in all_tables

    # Scientifically precise Experiment A warning wording
    assert "overshoot below `z(b)`" in low
    assert "z(x) > z(b)" in low
    assert "z(x) < z(b)" in low
    assert "inherently better attribution" in low
    assert "removing risk-increasing groups" not in low
    assert "signed risk-increasing ordering" not in low


def test_optional_artifact_loaders_handle_malformed_and_missing_files(tmp_path: Path, caplog) -> None:
    assert _load_optional_json(tmp_path / "does_not_exist.json") is None
    assert _load_optional_csv(tmp_path / "does_not_exist.csv") is None

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    assert _load_optional_json(bad_json) is None

    list_json = tmp_path / "list.json"
    list_json.write_text("[1, 2, 3]", encoding="utf-8")
    assert _load_optional_json(list_json) is None

    bad_utf8_json = tmp_path / "bad_utf8.json"
    bad_utf8_json.write_bytes(b"\xff\xfe\x00")
    assert _load_optional_json(bad_utf8_json) is None

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    assert _load_optional_csv(empty_csv) is None

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text('a,b\n"unclosed\n1,2,3\n', encoding="utf-8")
    assert _load_optional_csv(bad_csv) is None

    bad_utf8_csv = tmp_path / "bad_utf8.csv"
    bad_utf8_csv.write_bytes(b"\xff\xfe\x00")
    assert _load_optional_csv(bad_utf8_csv) is None

    assert any("could not be loaded" in rec.message or "ignored" in rec.message for rec in caplog.records)


def test_partial_ig_json_and_incomplete_seasonal_csv_render_without_crash() -> None:
    script = f"""
import sys
import pandas as pd
from pathlib import Path
ROOT = Path({str(ROOT)!r})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components.ui import load_dashboard_bundle
from dashboard.pages_views.perf_about import render_model_performance_page

bundle = dict(load_dashboard_bundle())
# Incomplete seasonal CSV missing required columns
bundle["seasonal_cv_summary"] = pd.DataFrame({{"model": ["XGBoost"]}})
# Partial IG JSON missing baseline_sens, weight_diagnostics fields, and containing None/bad values
bundle["ig_r3_10_validation"] = {{
    "hajek_weighted_ratio_metrics": {{
        "rho_faith_e3_joint": {{"estimate": None, "ci95_low": None, "ci95_high": None, "n_valid": 400}},
        "conv_delta_48": {{"estimate": "not_a_number"}},
    }},
    "spatial_baseline_sensitivity": {{
        "primary_baseline": {{"voxelwise_l1_hajek_weighted_pct": None}},
        "conditional_season_dark_baseline": {{"voxelwise_l1_unweighted_pct": "bad"}},
        "interpretation": "Partial baseline test.",
    }},
    "sampling": {{
        "n_total_sampled": 400,
        "n_total_pop": None,
        "weight_diagnostics": {{"kish_ess": None, "raw_ht_weight_sum": "bad"}},
    }},
}}
bundle.pop("ig_r3_10_curves", None)
render_model_performance_page(bundle, "Dark")
"""
    at = AppTest.from_string(script, default_timeout=30).run()
    assert not at.exception, f"Partial artifacts crashed page: {at.exception}"
    text = _collect_all_text(at)
    assert "missing required columns" in text
    assert "Full-sample baseline agreement metrics unavailable" in text
    # Must display explicit unavailable marker, never silently invent 0.00%
    all_tables = "\n".join(df.value.to_string() for df in at.dataframe)
    assert "Primary (zero_hazard)" in all_tables
    assert "0.00%" not in all_tables


def test_original_benchmark_and_unrelated_pages_preserved_without_optional_evidence() -> None:
    # Original 70/15/15 benchmark table values remain unchanged
    at_perf = _run_perf_page_script(
        drop_keys=(
            "seasonal_cv_summary",
            "seasonal_cv_per_fold",
            "seasonal_cv_config",
            "ig_r3_10_validation",
            "ig_r3_10_curves",
        )
    )
    assert not at_perf.exception
    comp = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    xgb_pr = f"{comp[comp['model'] == 'XGBoost'].iloc[0]['pr_auc']:.4f}"
    dl_pr = f"{comp[comp['model'].str.contains('CNN-LSTM', case=False)].iloc[0]['pr_auc']:.4f}"
    perf_text = _collect_all_text(at_perf)
    assert xgb_pr in perf_text
    assert dl_pr in perf_text

    # Unrelated pages load cleanly even when optional research artifacts are absent
    for page_name in ("Overview Dashboard", "About Project"):
        script = f"""
import sys
from pathlib import Path
ROOT = Path({str(ROOT)!r})
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.components.ui import load_dashboard_bundle
from dashboard.pages_views.monitoring import render_overview_page
from dashboard.pages_views.perf_about import render_about_page

bundle = dict(load_dashboard_bundle())
for k in ("seasonal_cv_summary", "seasonal_cv_per_fold", "seasonal_cv_config", "ig_r3_10_validation", "ig_r3_10_curves"):
    bundle.pop(k, None)
if {page_name!r} == "Overview Dashboard":
    render_overview_page(bundle, "Dark")
else:
    render_about_page(bundle, "Dark")
"""
        at = AppTest.from_string(script, default_timeout=30).run()
        assert not at.exception, f"{page_name} failed without optional artifacts: {at.exception}"


