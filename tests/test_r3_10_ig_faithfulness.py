"""Regression and scientific-integrity tests for R3-10 Option B Joint IG evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.explainability.ig_eval import (
    FEATURE_GROUPS,
    GROUP_ORDER,
    _apply_group_mask,
    _group_scores_from_attrs,
    _two_stage_cell_balanced_sample,
    assign_sampling_stratum,
    classify_baseline_direction,
    compute_auc_experiments,
    perturb_continuous_weather,
    select_fold_baselines,
    stratified_sample_cy2025_oot,
    verify_baseline_physical_validity,
    verify_partition_integrity,
)
from src.features.sequences import build_spatiotemporal_tensors
from src.models.seasonal_cv import DESIGN_C_FOLDS, build_fold_panel_and_scaler
from src.utils.config import load_config, resolve_path


def test_mutually_exclusive_sequence_and_spatial_partition():
    """Every sequence feature (0..33) and spatial voxel (3x3x3=27) belongs to exactly one group."""
    verify_partition_integrity(n_seq_features=34, spatial_shape=(3, 3, 3))
    assert len(FEATURE_GROUPS) == 8
    # Verify exact audited channel/center/ring accounting
    assert FEATURE_GROUPS["G7_self_recent_crashes"]["spatial_voxels"] == [(0, 1, 1), (1, 1, 1)]
    assert len(FEATURE_GROUPS["G8_neighbor_recent_crashes"]["spatial_voxels"]) == 16
    assert len(FEATURE_GROUPS["G3_historical_prior"]["spatial_voxels"]) == 9

    # Ensure group attribution sum over disjoint joint partition equals total voxel sum
    rng = np.random.default_rng(7)
    a_seq = rng.normal(size=(8, 34)).astype(np.float32)
    a_sp = rng.normal(size=(3, 3, 3)).astype(np.float32)
    g_joint = _group_scores_from_attrs(a_seq, a_sp, mode="joint")
    assert np.isclose(g_joint.sum(), a_seq.sum() + a_sp.sum(), atol=1e-4)
    g_seq = _group_scores_from_attrs(a_seq, a_sp, mode="seq")
    assert np.isclose(g_seq.sum(), a_seq.sum(), atol=1e-4)


def test_group_masking_coherence_and_cross_branch_alignment():
    """Masking G3, G7, G8 replaces coupled sequence and spatial voxels simultaneously without contradiction."""
    rng = np.random.default_rng(11)
    xs = rng.normal(size=(1, 8, 34)).astype(np.float32)
    sp = rng.normal(size=(1, 3, 3, 3)).astype(np.float32)
    bs = np.zeros_like(xs)
    bsp = np.zeros_like(sp)

    ms, mp = _apply_group_mask(xs, sp, bs, bsp, ["G7_self_recent_crashes"], mode="joint")
    assert np.all(ms[:, :, FEATURE_GROUPS["G7_self_recent_crashes"]["seq_idx"]] == 0.0)
    # Only center pixels (1,1) of ch 0 & 1 are replaced; outer ring stays untouched!
    assert mp[0, 0, 1, 1] == 0.0 and mp[0, 1, 1, 1] == 0.0
    assert mp[0, 0, 0, 0] == sp[0, 0, 0, 0]
    assert mp[0, 2, 1, 1] == sp[0, 2, 1, 1]

    # Sequence-only mode never touches spatial input
    ms2, mp2 = _apply_group_mask(xs, sp, bs, bsp, ["G8_neighbor_recent_crashes"], mode="seq")
    assert np.all(ms2[:, :, [32, 33]] == 0.0)
    assert np.array_equal(mp2, sp)


def test_baseline_physical_validity_and_test_label_isolation():
    """Primary and conditional baselines come strictly from TRAIN and pass unit-circle/binary/thermal/cross-branch checks."""
    cfg = load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    crashes = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm = pd.read_parquet(ext_dir / "osm_grid_features.parquet")

    spec = DESIGN_C_FOLDS[0]
    fb = build_fold_panel_and_scaler(crashes, weather, osm, cfg, spec)
    tensors = build_spatiotemporal_tensors(fb["panel"], fb["cell_meta"], fb["feature_cols"], fb["scaler"], seq_len=8)
    bases = select_fold_baselines(fb["panel"], tensors, fb["scaler"], fb["feature_cols"])

    # Primary strictly inside train cutoff
    assert pd.Timestamp(bases["primary"]["time_bucket"]) <= pd.Timestamp(spec.train_end)
    assert bases["primary"]["validation"]["valid"] is True
    assert abs(bases["primary"]["validation"]["hour_circle_r"] - 1.0) < 1e-3
    assert abs(bases["primary"]["validation"]["dow_circle_r"] - 1.0) < 1e-3
    assert bases["primary"]["validation"]["cross_branch_aligned"] is True

    # Test-label mutation cannot change selected baselines!
    tensors_mut = tensors
    y_orig = tensors.y.copy()
    tensors_mut.y[tensors_mut.split == "test"] = 1.0 - tensors_mut.y[tensors_mut.split == "test"]
    bases_mut = select_fold_baselines(fb["panel"], tensors_mut, fb["scaler"], fb["feature_cols"])
    tensors_mut.y[:] = y_orig
    assert bases_mut["primary"]["cell_id"] == bases["primary"]["cell_id"]
    assert bases_mut["primary"]["time_bucket"] == bases["primary"]["time_bucket"]
    assert np.array_equal(bases_mut["primary"]["x_seq"], bases["primary"]["x_seq"])


def test_continuous_weather_perturbation_preserves_binaries_cyclics_and_crashes():
    """R1 perturbation only alters bounded continuous weather and deterministically recomputes freezing/wet flags."""
    cfg = load_config()
    sb = joblib.load(resolve_path(cfg, "models_dir") / "scaler.joblib")
    scaler = sb["scaler"]
    fcols = sb["feature_cols"]
    idx = {f: i for i, f in enumerate(fcols)}

    panel = pd.read_parquet(resolve_path(cfg, "processed_dir") / "panel_dataset.parquet")
    sample_raw = panel.iloc[:8][fcols].to_numpy(dtype=np.float32)
    x_seq = ((sample_raw - scaler.mean_) / np.maximum(scaler.scale_, 1e-6))[np.newaxis, :, :].astype(np.float32)
    x_pert = perturb_continuous_weather(x_seq, scaler, fcols, np.random.default_rng(123))

    raw_after = x_pert[0] * scaler.scale_ + scaler.mean_
    # Unchanged columns: cyclic, crash lags, priors, topology, rain, snow, is_dark, is_weekend, is_rush_hour
    for col in [
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "is_dark", "is_weekend", "is_rush_hour",
        "rain_mm", "snowfall_cm", "lag_crash_1", "rolling_crash_4", "neighbor_lag_crash_1", "hist_cell_crash_rate",
    ]:
        assert np.allclose(raw_after[:, idx[col]], sample_raw[:, idx[col]], atol=1e-4), f"{col} should not be perturbed!"

    # Bounds & deterministic recomputation
    assert np.all((raw_after[:, idx["humidity_pct"]] >= 0.0) & (raw_after[:, idx["humidity_pct"]] <= 100.0))
    assert np.all((raw_after[:, idx["cloud_cover_pct"]] >= 0.0) & (raw_after[:, idx["cloud_cover_pct"]] <= 100.0))
    assert np.all(raw_after[:, idx["wind_speed_kmh"]] >= 0.0)
    assert np.all(raw_after[:, idx["visibility_m"]] >= 50.0)
    expected_frz = (raw_after[:, idx["temperature_c"]] <= 0.5).astype(np.float32)
    assert np.allclose(raw_after[:, idx["is_freezing"]], expected_frz, atol=1e-4)


def test_two_stage_inclusion_probabilities_and_stratified_sample_uniqueness():
    """Inclusion probabilities match exact empirical sampling frequencies and produce zero duplicates."""
    # Monte Carlo sanity check on analytical inclusion probabilities (both k<=C and n>C branches!)
    syn = pd.DataFrame({
        "cell_id": ["a", "a", "b", "b", "b", "c"],
        "val": np.arange(6),
    })
    for n_tgt in (2, 4):
        rng = np.random.default_rng(99)
        counts = np.zeros(len(syn), dtype=float)
        theo_pi = None
        trials = 4000
        for _ in range(trials):
            idxs, pis = _two_stage_cell_balanced_sample(syn, n_tgt, rng)
            assert len(set(idxs)) == n_tgt
            counts[idxs] += 1
            if theo_pi is None:
                theo_pi = np.zeros(len(syn), dtype=float)
            for ii, pi in zip(idxs, pis):
                theo_pi[ii] = pi
        emp_pi = counts / trials
        assert np.allclose(emp_pi, theo_pi, atol=0.03), f"Mismatch for n={n_tgt}: emp={emp_pi} vs theo={theo_pi}"
        assert np.isclose(theo_pi.sum(), n_tgt, atol=1e-6)


def test_r3_10_artifacts_parity_and_existing_production_preserved():
    """Verify R3-10 artifacts, fold parity, sample coverage, and untouched original XAI/production files."""
    cfg = load_config()
    metrics_dir = resolve_path(cfg, "metrics_dir")
    shap_dir = resolve_path(cfg, "shap_dir")
    models_root = resolve_path(cfg, "models_dir") / "ig_r3_10"

    val_path = metrics_dir / "ig_r3_10_validation.json"
    if not val_path.exists():
        pytest.skip("Run `python -m src.explainability.ig_eval` first.")

    rep = json.loads(val_path.read_text(encoding="utf-8"))
    assert rep["parity_report"]["all_passed"] is True
    for fid in ("F1", "F2", "F3", "F4"):
        assert rep["parity_report"]["folds"][fid]["max_abs_diff_raw"] <= 1e-3
    assert (models_root / "fold_1" / "cnn_lstm_attn.pt").exists()
    assert (models_root / "fold_4" / "context.joblib").exists()

    sm = rep["sampling"]
    assert sm["n_total_sampled"] == 400
    assert sm["duplicate_rows"] == 0
    assert len(sm["months_covered"]) == 12
    assert sm["per_quarter_counts"] == {"F1": 100, "F2": 100, "F3": 100, "F4": 100}
    assert sm["unique_cells_sampled"] >= 80
    assert sm["hazards"]["snow_gt_0"]["sampled_n"] > 0
    assert sm["hazards"]["vis_lt_2km"]["sampled_n"] > 0
    assert sm["hazards"]["rain_gt_0"]["sampled_n"] > 0
    assert sm["hazards"]["is_freezing"]["sampled_n"] > 0
    assert np.isclose(sm["weight_sum_total"], 262_080, atol=1.0)

    # Check curves CSV & bundle NPZ exist
    curves = pd.read_csv(metrics_dir / "ig_r3_10_curves.csv")
    assert set(curves["experiment"].unique()) == {"exp_a_signed", "exp_b_unsigned"}
    exp_a_curves = set(curves[curves["experiment"] == "exp_a_signed"]["curve"].unique())
    assert {"del_ig", "ins_ig", "del_grad_x_input", "ins_grad_x_input", "del_random", "ins_random"} == exp_a_curves
    exp_b_curves = set(curves[curves["experiment"] == "exp_b_unsigned"]["curve"].unique())
    assert {"del_abs_ig", "ins_abs_ig", "del_abs_grad_x_input", "del_abs_magnitude", "del_random"} .issubset(exp_b_curves)

    # Legacy mixed signed-vs-unsigned magnitude columns must NOT sit in headline metrics
    assert "hajek_weighted_ratio_metrics" in rep
    assert "del_auc_mag" not in rep["hajek_weighted_ratio_metrics"]
    assert "ins_auc_mag" not in rep["hajek_weighted_ratio_metrics"]
    assert "del_auc_mag" not in rep["stratified_unweighted_metrics"]
    assert "Hájek" in rep["sampling"]["weighting_note"]
    assert "finite-sample" in rep["sampling"]["weighting_note"].lower()

    # Exact Hájek & Kish ESS diagnostics present and self-consistent
    wd = rep["sampling"]["weight_diagnostics"]
    assert wd["population_size"] == 262_080
    assert wd["sample_size"] == 400
    assert np.isclose(wd["hajek_weight_sum"], 262_080.0, atol=1.0)
    assert 100.0 < wd["kish_ess"] < 250.0
    assert 0.0 < wd["max_individual_weight_share_pct"] < 10.0
    assert wd["top_10_weight_share_pct"] > wd["max_individual_weight_share_pct"]

    # Spatial baseline sensitivity block separates full-sample vs 40-sample subset
    sp_sens = rep["spatial_baseline_sensitivity"]
    assert sp_sens["n_full_sample"] == 400
    assert "primary_baseline" in sp_sens and "conditional_season_dark_baseline" in sp_sens
    assert "audit_40_sample_subset_reference" in sp_sens
    assert "does NOT prove the spatial branch is useless" in sp_sens["interpretation"]

    # Direction counts sum to 400
    dc = rep["baseline_direction_counts"]
    assert dc["above_baseline"] + dc["below_baseline"] + dc["at_baseline"] == 400

    bundle = np.load(shap_dir / "ig_r3_10_bundle.npz")
    assert bundle["seq_time_feat_attr"].shape == (400, 8, 34)
    assert bundle["spatial_attr"].shape == (400, 3, 3, 3)

    # Original XAI & production artifacts still intact
    assert (metrics_dir / "xai_validation.json").exists()
    assert (metrics_dir / "model_comparison.csv").exists()
    assert (resolve_path(cfg, "models_dir") / "cnn_lstm_attn.pt").exists()


def test_auc_experiments_synthetic_directions_separation_and_reproducibility():
    """Verify Experiment A (signed) and Experiment B (unsigned) on synthetic linear logit model."""
    import torch

    class _LinearToy(torch.nn.Module):
        def __init__(self, weights_seq):
            super().__init__()
            self.register_buffer("w", torch.tensor(weights_seq, dtype=torch.float32))

        def forward(self, x_seq, x_sp):
            return (x_seq[:, -1, :] * self.w).sum(dim=1)

    # Two competing groups: G4 (idx 10, positive +3) and G5 (idx 13, negative -2 or -5)
    w = np.zeros(34, dtype=np.float32)
    w[10] = 3.0
    w[13] = 2.0
    toy = _LinearToy(w)
    b_seq = np.zeros((1, 8, 34), dtype=np.float32)
    b_sp = np.zeros((1, 3, 3, 3), dtype=np.float32)

    # Case 1: above_baseline z(x)=+3 - 2 = +1 > 0
    xs_above = np.zeros((1, 8, 34), dtype=np.float32)
    xs_above[:, :, 10] = 1.0
    xs_above[:, :, 13] = -1.0
    ig_above = np.zeros(len(GROUP_ORDER), dtype=np.float64)
    ig_above[GROUP_ORDER.index("G4_weather_precip_vis")] = 3.0
    ig_above[GROUP_ORDER.index("G5_thermal")] = -2.0
    mag_above = np.array([0, 0, 0, 1.0, 1.0, 0, 0, 0], dtype=np.float64)

    r1 = compute_auc_experiments(toy, xs_above, b_sp, b_seq, b_sp, ig_above, ig_above, mag_above, np.random.default_rng(7))
    assert r1["direction"] == "above_baseline"
    assert classify_baseline_direction(r1["z_x"], r1["z_b"]) == "above_baseline"
    # Endpoints verified exactly
    assert np.isclose(r1["exp_a_signed"]["curves_raw"]["ig"]["del"][0], 1.0, atol=1e-5)
    assert np.isclose(r1["exp_a_signed"]["curves_raw"]["ig"]["del"][-1], 0.0, atol=1e-5)
    assert np.isclose(r1["exp_a_signed"]["curves_raw"]["ig"]["ins"][0], 0.0, atol=1e-5)
    assert np.isclose(r1["exp_a_signed"]["curves_raw"]["ig"]["ins"][-1], 1.0, atol=1e-5)
    # Deleting positive contributor (+3) first causes overshoot below baseline (-2.0)!
    assert r1["exp_a_signed"]["curves_raw"]["ig"]["del"][1] < 0.0
    # Signed separation: mag absent from exp_a, present in exp_b
    assert "abs_magnitude" not in r1["exp_a_signed"]["auc_raw"]
    assert "abs_magnitude" in r1["exp_b_unsigned"]["auc_raw"]
    assert r1["masking_budget_steps"] == len(GROUP_ORDER) + 1
    assert r1["n_random_seeds"] == 5

    # Exact reproducibility with identical seed
    r1_rep = compute_auc_experiments(toy, xs_above, b_sp, b_seq, b_sp, ig_above, ig_above, mag_above, np.random.default_rng(7))
    assert np.isclose(r1["exp_a_signed"]["auc_raw"]["random"]["del"], r1_rep["exp_a_signed"]["auc_raw"]["random"]["del"], atol=1e-12)

    # Case 2: below_baseline z(x)=+2 - 5 = -3 < 0
    xs_below = np.zeros((1, 8, 34), dtype=np.float32)
    xs_below[:, :, 10] = 2.0 / 3.0
    xs_below[:, :, 13] = -2.5
    ig_below = np.zeros(len(GROUP_ORDER), dtype=np.float64)
    ig_below[GROUP_ORDER.index("G4_weather_precip_vis")] = 2.0
    ig_below[GROUP_ORDER.index("G5_thermal")] = -5.0
    r2 = compute_auc_experiments(toy, xs_below, b_sp, b_seq, b_sp, ig_below, ig_below, np.abs(ig_below), np.random.default_rng(7))
    assert r2["direction"] == "below_baseline"
    assert np.isclose(r2["exp_a_signed"]["curves_raw"]["ig"]["del"][0], -3.0, atol=1e-5)
    assert np.isclose(r2["exp_b_unsigned"]["curves_dist"]["abs_ig"]["del"][0], 0.0, atol=1e-5)
    assert np.isclose(r2["exp_b_unsigned"]["curves_dist"]["abs_ig"]["del"][-1], 3.0, atol=1e-5)

    # Case 3: exact equality within tolerance
    r3 = compute_auc_experiments(toy, b_seq, b_sp, b_seq, b_sp, np.zeros(8), np.zeros(8), np.zeros(8), np.random.default_rng(7))
    assert r3["direction"] == "at_baseline"
    assert np.isclose(r3["z_diff"], 0.0, atol=1e-6)
    assert np.allclose(r3["exp_a_signed"]["curves_raw"]["ig"]["del"], 0.0, atol=1e-6)
