"""Regression and integrity tests for R3-02 Design C expanding-window seasonal CV."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.seasonal_cv import DESIGN_C_FOLDS, MODEL_SPECS, _verify_fold_boundaries, build_fold_panel_and_scaler
from src.utils.config import load_config, resolve_path


def test_design_c_fold_boundaries_and_zero_purge():
    """Verify exact 3h touch gaps (zero-bucket purge), chronological ordering, and full CY2025 coverage."""
    assert len(DESIGN_C_FOLDS) == 4
    prev_test_end = None
    for spec in DESIGN_C_FOLDS:
        _verify_fold_boundaries(spec, bucket_h=3)
        if prev_test_end is not None:
            assert pd.Timestamp(spec.test_start) - prev_test_end == pd.Timedelta(hours=3)
        prev_test_end = pd.Timestamp(spec.test_end)

    assert DESIGN_C_FOLDS[0].test_start == "2025-01-01 00:00:00"
    assert DESIGN_C_FOLDS[-1].test_end == "2025-12-31 21:00:00"


def test_fold_local_preprocessing_and_active_cell_isolation():
    """Verify F1 excludes cell 1_9 strictly from train cutoff while F2 includes it, and weather stays strictly past."""
    cfg = load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    crashes = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm = pd.read_parquet(ext_dir / "osm_grid_features.parquet")

    f1 = build_fold_panel_and_scaler(crashes, weather, osm, cfg, DESIGN_C_FOLDS[0])
    f2 = build_fold_panel_and_scaler(crashes, weather, osm, cfg, DESIGN_C_FOLDS[1])

    # Active cell counts match approved spec
    assert len(f1["active_cells"]) == 89
    assert "1_9" not in f1["active_cells"]
    assert "1_9" not in set(f1["panel"]["cell_id"].unique())
    assert "1_9" not in set(f1["cell_meta"]["cell_id"].unique())

    assert len(f2["active_cells"]) == 90
    assert "1_9" in f2["active_cells"]

    # Weather causality & clipped rainfall logging
    for fb in (f1, f2):
        p = fb["panel"]
        assert (p["weather_obs_max_ts"] < p["time_bucket"]).all()
        assert len(fb["clipped_rainfall_events"]) >= 2
        assert all(ev["clipped_to_mm"] == 35.0 for ev in fb["clipped_rainfall_events"])
        # Ensure strict 5-role split ordering
        for a, b in [("train", "val"), ("val", "cal_fit"), ("cal_fit", "thr_sel"), ("thr_sel", "test")]:
            assert p.loc[p["split"] == a, "time_bucket"].max() < p.loc[p["split"] == b, "time_bucket"].min()


def test_seasonal_cv_artifacts_completeness_and_uniqueness():
    """Verify generated Design C artifacts match approved counts, zero duplicates, and preserve raw+cal outputs."""
    cfg = load_config()
    metrics_dir = resolve_path(cfg, "metrics_dir")
    proc_dir = resolve_path(cfg, "processed_dir")

    cfg_path = metrics_dir / "seasonal_cv_config.json"
    oot_path = proc_dir / "seasonal_cv_oot_predictions.parquet"
    pf_path = metrics_dir / "seasonal_cv_per_fold.csv"
    sum_path = metrics_dir / "seasonal_cv_summary.json"

    if not cfg_path.exists():
        pytest.skip("Run `python -m src.models.seasonal_cv` first to generate seasonal_cv artifacts.")

    with open(cfg_path, encoding="utf-8") as fh:
        cv_cfg = json.load(fh)
    with open(sum_path, encoding="utf-8") as fh:
        cv_sum = json.load(fh)

    pf = pd.read_csv(pf_path)
    oot = pd.read_parquet(oot_path)

    # Exact pooled uniqueness & full CY2025 coverage
    assert len(oot) == 262_080
    assert int(oot.duplicated(["cell_id", "time_bucket"]).sum()) == 0
    assert int(oot["time_bucket"].nunique()) == 2920
    assert int(oot["y_true"].sum()) == 28_927

    # Per-fold row/cell verification
    expected_fold_counts = {"F1": (89, 64_080), "F2": (90, 65_520), "F3": (90, 66_240), "F4": (90, 66_240)}
    for fid, (exp_cells, exp_rows) in expected_fold_counts.items():
        sub = oot[oot["fold_id"] == fid]
        assert sub["cell_id"].nunique() == exp_cells
        assert len(sub) == exp_rows

    # All 5 models present with finite raw & calibrated predictions + frozen thresholds
    assert len(pf) == 20  # 4 folds x 5 models
    for name, short in MODEL_SPECS:
        for col in (f"{short}_prob_raw", f"{short}_prob_cal", f"{short}_thr_raw", f"{short}_thr_cal"):
            assert col in oot.columns
            vals = oot[col].to_numpy(dtype=float)
            assert np.isfinite(vals).all()
            assert (vals >= 0.0).all() and (vals <= 1.0).all()
        assert name in cv_sum["models"]
        # Ensure hazard slices exist
        for sname in ("pooled_all", "freezing_0", "freezing_1", "snow_gt_0", "rain_gt_0", "dark_0", "dark_1"):
            assert sname in cv_sum["models"][name]["slices"]

    # Ensure XGBoost early stopping metadata and HistFreq row alignment recorded
    for fm in cv_cfg["folds"]:
        assert fm["xgb_best_iteration"] >= 0
        assert fm["dl_best_epoch"] >= 1
    assert cv_cfg["purge_buckets"] == 0
    assert cv_cfg["pooled_oot_checks"]["duplicate_keys"] == 0
    assert "osm_snapshot_date_utc" in cv_cfg
    assert "independence_note" in cv_sum


def test_existing_production_70_15_15_artifacts_preserved():
    """Verify existing single-split production files remain present and unmodified in schema."""
    cfg = load_config()
    metrics_dir = resolve_path(cfg, "metrics_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    models_dir = resolve_path(cfg, "models_dir")

    for p in (
        proc_dir / "panel_dataset.parquet",
        proc_dir / "test_predictions.parquet",
        metrics_dir / "model_comparison.csv",
        metrics_dir / "thresholds.json",
        models_dir / "cnn_lstm_attn.pt",
        models_dir / "xgboost.joblib",
    ):
        assert p.exists(), f"Missing existing production artifact: {p}"

    mc = pd.read_csv(metrics_dir / "model_comparison.csv")
    assert len(mc) == 5
    assert int(mc["support_total"].iloc[0]) == 79_020
