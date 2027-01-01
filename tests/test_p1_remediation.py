"""Targeted regression tests for P1 methodology-validity findings (F-06, F-08, F-05, F-04, F-09)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.explainability.xai import decompose_risk_groups
from src.models.metrics import compute_ece

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_f06_train_only_cell_selection_and_no_borderline_leak():
    """F-06: Every active cell must meet min_cell_crashes strictly on training data (cell 3_9 excluded)."""
    cm_path = PROJECT_ROOT / "data" / "processed" / "cell_metadata.parquet"
    ds_path = PROJECT_ROOT / "data" / "processed" / "dataset_summary.json"
    if not (cm_path.exists() and ds_path.exists()):
        pytest.skip("Processed panel not built yet.")

    cm = pd.read_parquet(cm_path)
    ds = json.loads(ds_path.read_text(encoding="utf-8"))
    assert ds.get("cell_selection_train_only") is True
    assert ds.get("speed_fallback_train_only") is True
    assert "3_9" not in set(cm["cell_id"]), "Cell 3_9 (<25 train crashes) must be excluded (F-06)."
    assert (cm["train_crash_count"] >= 25).all()
    # total_crashes in metadata is now derived from train_crashes only
    assert np.array_equal(cm["total_crashes"].to_numpy(), cm["train_crash_count"].astype(int).to_numpy())


def test_f08_ece_and_fair_calibration_columns():
    """F-08: Verify ECE computation and ensure ALL 5 models report both raw and val-calibrated Brier & ECE."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    p_good = np.array([0.05, 0.05, 0.05, 0.05, 0.95, 0.95, 0.95, 0.95])
    p_bad = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    assert compute_ece(y, p_good) < 0.06
    assert compute_ece(y, np.full_like(p_bad, 0.9)) > 0.35

    comp_path = PROJECT_ROOT / "outputs" / "metrics" / "model_comparison.csv"
    if comp_path.exists():
        comp = pd.read_csv(comp_path)
        for col in ["brier_raw", "ece_raw", "brier_cal", "ece_cal", "mean_pred_raw", "mean_pred_cal", "cal_threshold"]:
            assert col in comp.columns, f"Missing fair calibration column `{col}` (F-08)."
        assert len(comp) == 5
        # Every model's calibrated ECE should be small (< 0.05) on test set
        assert (comp["ece_cal"] < 0.05).all(), f"Unexpectedly large calibrated ECE: {comp[['model', 'ece_cal']]}"


def test_f05_three_group_attribution_taxonomy_and_no_fake_signed():
    """F-05: 3-group taxonomy separates spatiotemporal priors, normalizes per-feature, and omits fake signed on abs."""
    fcols = ["road_density", "intersection_count", "hist_cell_crash_rate", "hist_cell_hour_rate", "rain_mm", "is_dark"]
    attrs_abs = np.array([0.1, 0.1, 0.2, 0.4, 0.1, 0.1])
    res_abs = decompose_risk_groups(
        attrs_abs,
        fcols,
        perm_features=["road_density", "intersection_count"],
        prior_features=["hist_cell_crash_rate", "hist_cell_hour_rate"],
        temp_features=["rain_mm", "is_dark"],
        is_signed=False,
    )
    assert res_abs["is_causal"] is False
    assert np.isclose(res_abs["permanent_pct"], 20.0)
    assert np.isclose(res_abs["spatiotemporal_prior_pct"], 60.0)
    assert np.isclose(res_abs["temporary_pct"], 20.0)
    assert np.isclose(res_abs["spatiotemporal_prior_mean_abs_per_feature"], 0.3)
    assert "permanent_net_signed" not in res_abs
    assert "permanent_signed" not in res_abs

    # Signed call includes real net signed sums
    res_sig = decompose_risk_groups(
        np.array([0.2, -0.5, 0.3, 0.1, -0.2, 0.4]),
        fcols,
        ["road_density", "intersection_count"],
        ["hist_cell_crash_rate", "hist_cell_hour_rate"],
        ["rain_mm", "is_dark"],
        is_signed=True,
    )
    assert np.isclose(res_sig["permanent_net_signed"], -0.3)
    assert np.isclose(res_sig["spatiotemporal_prior_net_signed"], 0.4)


def test_f04_xai_validation_explicit_model_alignment():
    """F-04: XAI validation JSON must explicitly label XGBoost SHAP vs CNN-LSTM IG and include IG stability."""
    xai_path = PROJECT_ROOT / "outputs" / "metrics" / "xai_validation.json"
    if not xai_path.exists():
        pytest.skip("XAI validation JSON not present yet.")
    xval = json.loads(xai_path.read_text(encoding="utf-8"))
    assert "XGBoost" in xval.get("shap_model", "")
    assert "CNN-LSTM" in xval.get("ig_model", "")
    assert "ig_stability_spearman_mean" in xval
    assert "global_decomposition_shap" in xval
    assert "global_decomposition_ig" in xval
    assert "permanent_signed" not in xval["global_decomposition_shap"]


def test_f09_genuine_channel_drop_multiseed_ablation():
    """F-09: Verify ablations genuinely shrunk num_features/num_params and ran >=3 seeds with std reported."""
    abl_path = PROJECT_ROOT / "outputs" / "metrics" / "ablation_results.csv"
    ps_path = PROJECT_ROOT / "outputs" / "metrics" / "ablation_per_seed.csv"
    if not (abl_path.exists() and ps_path.exists()):
        pytest.skip("P1 ablation outputs not generated yet.")

    abl = pd.read_csv(abl_path)
    ps = pd.read_csv(ps_path)
    assert (abl["n_seeds"] >= 3).all()
    assert "pr_auc_std" in abl.columns
    full_row = abl[abl["variant"] == "Full CNN-LSTM-Attention"].iloc[0]
    weather_row = abl[abl["variant"] == "w/o Weather Features"].iloc[0]
    topo_row = abl[abl["variant"] == "w/o OSM Road Topology"].iloc[0]
    assert weather_row["num_features"] < full_row["num_features"]
    assert weather_row["num_params"] < full_row["num_params"]
    assert topo_row["num_features"] < full_row["num_features"]
    assert topo_row["num_params"] < full_row["num_params"]
    assert len(ps) == len(abl) * int(full_row["n_seeds"])
