"""Automated unit & integrity tests for XAI-RoadRisk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.validate import audit_no_leakage, validate_panel_features, validate_raw_crashes
from src.explainability.xai import decompose_permanent_vs_temporary
from src.models.baselines import HistoricalFrequencyBaseline
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.models.metrics import compute_classification_metrics, find_best_f1_threshold
from src.recommendations.rules import generate_recommendations


def test_raw_crash_validation_passes_and_detects_issues():
    bbox = {"lat_min": 41.83, "lat_max": 41.94, "lon_min": -87.72, "lon_max": -87.60}
    good = pd.DataFrame(
        {
            "crash_record_id": ["a1", "a2"],
            "crash_date": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"]),
            "latitude": [41.88, 41.89],
            "longitude": [-87.63, -87.65],
            "posted_speed_limit": [30.0, 35.0],
        }
    )
    rep = validate_raw_crashes(good, bbox)
    assert rep.passed

    bad_dup = pd.concat([good, good.iloc[[0]]], ignore_index=True)
    rep_bad = validate_raw_crashes(bad_dup, bbox)
    assert not rep_bad.passed
    assert not rep_bad.checks["no_duplicate_ids"]


def test_leakage_audit_blocks_post_accident_columns():
    t1 = pd.Timestamp("2024-06-01")
    t2 = pd.Timestamp("2024-06-02")
    t3 = pd.Timestamp("2024-07-01")
    ok = audit_no_leakage(["road_density", "rain_mm", "lag_crash_1"], t1, t2, t3)
    assert ok.passed

    bad_col = audit_no_leakage(["road_density", "injuries_total"], t1, t2, t3)
    assert not bad_col.passed
    assert not bad_col.checks["no_forbidden_columns"]

    bad_time = audit_no_leakage(["road_density"], t2, t1, t3)
    assert not bad_time.passed
    assert not bad_time.checks["train_before_val"]


def test_panel_validation_detects_nan():
    df = pd.DataFrame({"cell_id": ["0_0"] * 4, "f1": [1.0, 2.0, 3.0, 4.0], "target": [0, 0, 1, 0]})
    assert validate_panel_features(df, ["f1"]).passed
    df.loc[1, "f1"] = np.nan
    assert not validate_panel_features(df, ["f1"]).passed


def test_cnn_lstm_attention_forward_and_mc_dropout():
    torch.manual_seed(0)
    model = SpatioTemporalCNNLSTMAttention(
        num_features=12,
        spatial_channels=3,
        cnn_channels=8,
        lstm_hidden=16,
        lstm_layers=2,
        attn_dim=8,
        dropout=0.25,
        use_spatial_cnn=True,
        use_attention=True,
    )
    x_seq = torch.randn(4, 8, 12)
    x_sp = torch.randn(4, 3, 3, 3)

    logits, attn = model(x_seq, x_sp, return_attention=True)
    assert logits.shape == (4,)
    assert attn.shape == (4, 8)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(4), atol=1e-5)

    mc = model.predict_proba_mc(x_seq, x_sp, n_samples=10)
    assert mc["mean_prob"].shape == (4,)
    assert mc["std_prob"].shape == (4,)
    assert np.all((mc["mean_prob"] >= 0.0) & (mc["mean_prob"] <= 1.0))
    assert np.any(mc["std_prob"] > 0.0), "MC Dropout should produce non-zero epistemic variance"


def test_cnn_lstm_ablation_variants():
    x_seq = torch.randn(2, 8, 10)
    x_sp = torch.randn(2, 3, 3, 3)
    m_no_sp = SpatioTemporalCNNLSTMAttention(num_features=10, use_spatial_cnn=False, use_attention=True)
    assert m_no_sp(x_seq, None).shape == (2,)
    m_no_at = SpatioTemporalCNNLSTMAttention(num_features=10, use_spatial_cnn=True, use_attention=False)
    assert m_no_at(x_seq, x_sp).shape == (2,)


def test_historical_baseline_and_metrics():
    tr = pd.DataFrame(
        {
            "cell_id": ["0_0", "0_0", "1_1", "1_1"],
            "time_bucket": pd.to_datetime(["2024-01-01 09:00", "2024-01-02 09:00", "2024-01-01 03:00", "2024-01-02 03:00"]),
            "target": [1, 1, 0, 0],
        }
    )
    b = HistoricalFrequencyBaseline().fit(tr)
    p = b.predict_proba(tr)
    assert np.isclose(p[0], 1.0)
    assert np.isclose(p[2], 0.0)

    y_true = np.array([0, 0, 0, 1, 1, 0, 1, 0])
    y_prob = np.array([0.1, 0.2, 0.15, 0.8, 0.7, 0.4, 0.65, 0.3])
    thr = find_best_f1_threshold(y_true, y_prob)
    m = compute_classification_metrics(y_true, y_prob, threshold=thr)
    assert m["pr_auc"] > 0.8
    assert m["false_alarm_rate"] == 0.0


def test_permanent_vs_temporary_decomposition():
    attrs = np.array([0.6, -0.2, 0.1, 0.1])
    fcols = ["road_density", "hist_cell_crash_rate", "rain_mm", "visibility_m"]
    d = decompose_permanent_vs_temporary(attrs, fcols, ["road_density", "hist_cell_crash_rate"], ["rain_mm", "visibility_m"])
    assert np.isclose(d["permanent_pct"], 80.0)
    assert np.isclose(d["temporary_pct"], 20.0)


def test_recommendation_engine_rules():
    ctx = {
        "rain_mm": 4.2,
        "snowfall_cm": 0.5,
        "visibility_m": 800.0,
        "temperature_c": -2.0,
        "wind_speed_kmh": 48.0,
        "is_dark": 1.0,
        "lag_crash_1": 1.0,
        "hist_cell_crash_rate": 0.4,
    }
    recs = generate_recommendations(ctx, risk_level="HIGH", is_surge=True, perm_pct=65.0)
    cats = {r.category for r in recs}
    assert "Dynamic Surge Alert" in cats
    assert "Ice & Snow Advisory" in cats
    assert "Severe Fog / Low Visibility" in cats
    assert "Wet-Road Warning" in cats
    assert "High-Wind Advisory" in cats
    assert "Road-Lighting Inspection" in cats
    assert "Road-Safety Audit (Permanent Risk)" in cats
