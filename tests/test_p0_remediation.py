"""Targeted regression tests for P0 critical audit findings (F-01, F-02, F-03, prior isolation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.metrics import evaluate_uncertainty_metric

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_f01_weather_strictly_before_prediction_timestamp():
    """F-01: Every row's weather observation timestamp must be strictly earlier than `time_bucket`."""
    panel_path = PROJECT_ROOT / "data" / "processed" / "panel_dataset.parquet"
    if not panel_path.exists():
        pytest.skip("Processed panel not built yet.")

    panel = pd.read_parquet(panel_path, columns=["time_bucket", "weather_obs_max_ts"])
    assert "weather_obs_max_ts" in panel.columns
    assert panel["weather_obs_max_ts"].notna().all(), "Found missing lagged weather observation timestamp."
    assert (panel["weather_obs_max_ts"] < panel["time_bucket"]).all(), (
        "F-01 regression: some rows contain weather observed at or after prediction timestamp `time_bucket`."
    )


def test_f01_target_not_shifted_against_raw_crashes():
    """F-01: Verify crash_count & target at `time_bucket` still align with actual raw crashes in [t, t+3h)."""
    panel_path = PROJECT_ROOT / "data" / "processed" / "panel_dataset.parquet"
    raw_path = PROJECT_ROOT / "data" / "raw" / "chicago_crashes.parquet"
    if not (panel_path.exists() and raw_path.exists()):
        pytest.skip("Data files not present.")

    panel = pd.read_parquet(panel_path, columns=["cell_id", "time_bucket", "crash_count", "target"])
    raw = pd.read_parquet(raw_path, columns=["crash_date", "latitude", "longitude"])
    raw["grid_r"] = np.floor((raw["latitude"] - 41.83) / 0.011).astype(int)
    raw["grid_c"] = np.floor((raw["longitude"] - (-87.72)) / 0.012).astype(int)
    raw["cell_id"] = raw["grid_r"].astype(str) + "_" + raw["grid_c"].astype(str)
    raw["time_bucket"] = raw["crash_date"].dt.floor("3h")

    # Spot-check a busy cell across 50 random buckets
    sample = panel[panel["cell_id"] == "5_7"].sample(n=min(50, (panel["cell_id"] == "5_7").sum()), random_state=42)
    raw_counts = raw[raw["cell_id"] == "5_7"].groupby("time_bucket").size().to_dict()
    for _, row in sample.iterrows():
        expected = float(raw_counts.get(row["time_bucket"], 0))
        assert row["crash_count"] == expected
        assert row["target"] == (1 if expected >= 1 else 0)


def test_f02_what_if_temporal_consistency_and_baseline_identity():
    """F-02: What-If updates hist_cell_hour_rate on hour change, weekend flags on dow change, and preserves baseline."""
    model_path = PROJECT_ROOT / "outputs" / "models" / "cnn_lstm_attn.pt"
    if not model_path.exists():
        pytest.skip("Trained model checkpoint not present.")

    from src.risk.engine import RiskAssessmentEngine

    eng = RiskAssessmentEngine()
    cid = "5_7"
    ts = pd.Timestamp(sorted(eng.test_preds["time_bucket"].unique())[-10])
    row = eng.panel[(eng.panel["cell_id"] == cid) & (eng.panel["time_bucket"] == ts)].iloc[0]

    # 1. Unchanged baseline scenario must match exactly (delta_score == 0.0)
    unch = eng.run_what_if(
        cid,
        ts,
        rain_mm=float(row["rain_mm"]),
        visibility_m=float(row["visibility_m"]),
        temperature_c=float(row["temperature_c"]),
        wind_speed_kmh=float(row["wind_speed_kmh"]),
        hour=int(row["hour"]),
        dow=int(row["dow"]),
    )
    assert np.isclose(unch["delta_score"], 0.0, atol=1e-6)
    assert unch["applied_overrides"] == {}

    # 2. Hour change to 3 AM (bucket_hour=3) MUST update hist_cell_hour_rate to training-only lookup
    night = eng.run_what_if(
        cid,
        ts,
        rain_mm=float(row["rain_mm"]),
        visibility_m=float(row["visibility_m"]),
        temperature_c=float(row["temperature_c"]),
        wind_speed_kmh=float(row["wind_speed_kmh"]),
        hour=4,  # snaps to bucket 3
        dow=int(row["dow"]),
    )
    expected_prior = eng.cell_hour_priors[(cid, 3)]
    assert "hist_cell_hour_rate" in night["applied_overrides"]
    assert np.isclose(night["simulated_env"]["hist_cell_hour_rate"], expected_prior, atol=1e-8)
    assert night["simulated_env"]["bucket_hour"] == 3
    assert night["applied_overrides"]["is_rush_hour"] == 0.0

    # 3. Weekend change (dow=6 Sunday) MUST set is_weekend=1 and is_rush_hour=0 even at hour 18
    wknd = eng.run_what_if(
        cid,
        ts,
        rain_mm=float(row["rain_mm"]),
        visibility_m=float(row["visibility_m"]),
        temperature_c=float(row["temperature_c"]),
        wind_speed_kmh=float(row["wind_speed_kmh"]),
        hour=18,
        dow=6,
    )
    assert wknd["simulated_env"]["is_weekend"] == 1.0
    assert wknd["simulated_env"]["is_rush_hour"] == 0.0


def test_f03_uncertainty_evaluation_metrics_and_label_honesty():
    """F-03: Verify uncertainty evaluation math and ensure misleading confidence labels are absent from predictions."""
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    p = np.array([0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95], dtype=np.float64)
    # Perfect uncertainty signal: larger near mistakes/mid-probs
    u_good = np.abs(y - p)
    res = evaluate_uncertainty_metric(y, p, u_good, cls_threshold=0.5)
    assert res["spearman_sq_err"] > 0.95
    assert res["risk_coverage"]["brier_at_20pct"] < res["risk_coverage"]["brier_at_100pct"]
    assert res["aurc_brier"] < res["full_brier"]

    tp_path = PROJECT_ROOT / "data" / "processed" / "test_predictions.parquet"
    if tp_path.exists():
        tp = pd.read_parquet(tp_path)
        assert "confidence_level" not in tp.columns, "Misleading `confidence_level` column should be removed (F-03)."
        assert "data_coverage" in tp.columns
        assert "mc_logit_std" in tp.columns
        assert "mc_mutual_info" in tp.columns


def test_priors_contain_zero_val_test_leakage():
    """Confirm cell_hour_priors.parquet matches training-split-only means strictly (zero val/test influence)."""
    panel_path = PROJECT_ROOT / "data" / "processed" / "panel_dataset.parquet"
    priors_path = PROJECT_ROOT / "data" / "processed" / "cell_hour_priors.parquet"
    if not (panel_path.exists() and priors_path.exists()):
        pytest.skip("Processed artifacts not built yet.")

    panel = pd.read_parquet(panel_path, columns=["cell_id", "time_bucket", "hour", "split", "target"])
    priors = pd.read_parquet(priors_path).set_index(["cell_id", "hour"])["hist_cell_hour_rate"]
    tr = panel[panel["split"] == "train"]
    tr_means = tr.groupby(["cell_id", "hour"])["target"].mean()

    # Check every pair is within tiny warmup-row tolerance (<0.003) and strictly far from val/test-only drift
    max_diff = float((priors - tr_means).abs().max())
    assert max_diff < 0.003, f"Prior deviates from train-only mean by {max_diff:.6f}!"
    assert len(priors) == panel["cell_id"].nunique() * 8
