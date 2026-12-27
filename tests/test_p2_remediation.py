"""Targeted regression tests for P2 findings (F-10 routing, F-11 joint IG, F-12 reproducibility, F-14 coverage)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

from src.explainability.xai import compute_joint_integrated_gradients
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.models.train import _make_seeded_loader, set_seed
from src.risk.engine import RiskAssessmentEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_f10_edge_speed_parser_and_fallbacks():
    """F-10: Parse explicit OSM maxspeed (mph/kmh/list) and fall back cleanly by highway class."""
    spd, fb = RiskAssessmentEngine._parse_edge_speed_kmh({"maxspeed": "30 mph", "highway": "primary"})
    assert not fb and np.isclose(spd, 30.0 * 1.60934, atol=0.1)

    spd_list, fb_list = RiskAssessmentEngine._parse_edge_speed_kmh({"maxspeed": ["50 km/h", "40 km/h"], "highway": "secondary"})
    assert not fb_list and np.isclose(spd_list, 50.0, atol=0.1)

    spd_fb, fb_flag = RiskAssessmentEngine._parse_edge_speed_kmh({"highway": "motorway"})
    assert fb_flag and spd_fb == 88.0

    spd_res, fb_res = RiskAssessmentEngine._parse_edge_speed_kmh({"highway": "residential"})
    assert fb_res and spd_res == 32.0


def test_f10_routing_no_graph_mutation_and_out_of_coverage_warning():
    """F-10: Cached OSM graph must not be mutated and out-of-coverage timestamps must emit warnings."""
    graph_path = PROJECT_ROOT / "data" / "external" / "chicago_drive.graphml"
    model_path = PROJECT_ROOT / "outputs" / "models" / "cnn_lstm_attn.pt"
    if not (graph_path.exists() and model_path.exists()):
        pytest.skip("OSM graph or model artifacts not present.")

    eng = RiskAssessmentEngine()
    cids = list(eng.cell_meta.sort_values("total_crashes", ascending=False)["cell_id"])
    ts = pd.Timestamp(sorted(eng.test_preds["time_bucket"].unique())[-5])

    res1 = eng.compare_routes(cids[0], cids[15], ts, risk_weight=5.0)
    assert res1 is not None
    assert res1["timestamp_in_coverage"] is True
    assert res1["total_edges"] > 0

    # Verify cached graph was NOT mutated with `travel_time_s`, `edge_risk`, or `risk_cost`
    G = eng._graph_cache
    sample_edge = next(iter(G.edges(data=True)))[2]
    assert "travel_time_s" not in sample_edge
    assert "edge_risk" not in sample_edge
    assert "risk_cost" not in sample_edge

    # Out-of-coverage timestamp must flag False, NOT assign 0.0 risk silently, and return safest=None
    old_ts = pd.Timestamp("2020-01-01 00:00:00")
    res_ooc = eng.compare_routes(cids[0], cids[15], old_ts, risk_weight=5.0)
    assert res_ooc is not None
    assert res_ooc["timestamp_in_coverage"] is False
    assert res_ooc["fallback_risk_used"] is None
    assert res_ooc["fallback_risk_method"] == "unavailable_no_coverage"
    assert res_ooc["safest"] is None
    assert res_ooc["fastest"]["avg_risk"] is None
    assert len(res_ooc["warnings"]) >= 1


def test_f10_p75_fallback_not_optimistic_and_synthetic_shortcut():
    """F-10: Uncovered-edge fallback must equal p75 (>= median), protect against unmodeled shortcuts, and handle full coverage."""
    import networkx as nx

    graph_path = PROJECT_ROOT / "data" / "external" / "chicago_drive.graphml"
    model_path = PROJECT_ROOT / "outputs" / "models" / "cnn_lstm_attn.pt"
    if not (graph_path.exists() and model_path.exists()):
        pytest.skip("OSM graph or model artifacts not present.")

    eng = RiskAssessmentEngine()
    ts = pd.Timestamp(sorted(eng.test_preds["time_bucket"].unique())[-5])
    snap = eng.test_preds[eng.test_preds["time_bucket"] == ts]
    vals = snap["dl_risk_score"].to_numpy(dtype=np.float64)
    expected_p50 = float(np.quantile(vals, 0.50))
    expected_p75 = float(np.quantile(vals, 0.75))

    cids = list(eng.cell_meta.sort_values("total_crashes", ascending=False)["cell_id"])
    res = eng.compare_routes(cids[0], cids[10], ts, risk_weight=5.0)
    assert res is not None
    assert res["fallback_risk_method"] == "p75_upper_quartile_prior"
    assert res["fallback_risk_used"] is not None
    assert res["fallback_risk_used"] >= expected_p50 - 1e-4
    assert np.isclose(res["fallback_risk_used"], round(expected_p75, 4), atol=1e-4)

    # Synthetic graph: Origin(0,0) -> Dest(0,2) via:
    #  - Modeled low-risk route: 0 -> 1 -> 2 (length 110m each, modeled risk = 0.05)
    #  - Unmodeled shortcut: 0 -> 3 -> 2 (length 100m each, outside active cells -> gets p75!)
    # With risk_weight=5.0 and active risk distribution [0.05, 0.10, 0.20, 0.30, 0.40] (p75=0.30),
    # the unmodeled shortcut MUST NOT beat the modeled low-risk path!
    syn_G = nx.MultiDiGraph()
    bbox = eng.cfg["data"]["bbox"]
    lat_s = float(eng.cfg["data"]["grid_lat_step"])
    lon_s = float(eng.cfg["data"]["grid_lon_step"])
    lat0, lon0 = bbox["lat_min"] + 0.5 * lat_s, bbox["lon_min"] + 0.5 * lon_s
    syn_G.add_node(0, y=lat0, x=lon0)
    syn_G.add_node(1, y=lat0, x=lon0 + 0.5 * lon_s)
    syn_G.add_node(2, y=lat0, x=lon0 + 1.0 * lon_s)
    syn_G.add_node(3, y=lat0 + 5.0 * lat_s, x=lon0 + 5.0 * lon_s)  # far outside modeled cells
    syn_G.add_edge(0, 1, length=110.0, maxspeed="40 km/h", highway="primary")
    syn_G.add_edge(1, 2, length=110.0, maxspeed="40 km/h", highway="primary")
    syn_G.add_edge(0, 3, length=100.0, maxspeed="40 km/h", highway="primary")
    syn_G.add_edge(3, 2, length=100.0, maxspeed="40 km/h", highway="primary")

    syn_preds = pd.DataFrame({
        "cell_id": ["0_0", "0_1", "0_2", "0_3", "0_4"],
        "time_bucket": [ts] * 5,
        "dl_risk_score": [0.05, 0.05, 0.20, 0.30, 0.40],
    })
    eng_syn = RiskAssessmentEngine.__new__(RiskAssessmentEngine)
    eng_syn.cfg = eng.cfg
    eng_syn.graph_path = eng.graph_path
    eng_syn._graph_cache = syn_G
    eng_syn.test_preds = syn_preds
    eng_syn.cell_meta = pd.DataFrame({
        "cell_id": ["0_0", "0_1"],
        "road_name": ["Origin Rd", "Dest Rd"],
        "lat_center": [lat0, lat0],
        "lon_center": [lon0, lon0 + 1.0 * lon_s],
    })
    import unittest.mock as mock
    with mock.patch("osmnx.distance.nearest_nodes", side_effect=[0, 2]):
        r_syn = eng_syn.compare_routes("0_0", "0_1", ts, risk_weight=5.0)
    assert r_syn is not None
    assert r_syn["fallback_risk_used"] == round(float(np.quantile([0.05, 0.05, 0.20, 0.30, 0.40], 0.75)), 4)
    # Fastest picks the shorter unmodeled shortcut (200m), while risk-aware picks the modeled 220m path!
    assert r_syn["fastest"]["distance_km"] == 0.20
    assert r_syn["safest"]["distance_km"] == 0.22
    assert r_syn["safest"]["avg_risk"] < r_syn["fallback_risk_used"]

    # Also verify full-coverage synthetic graph works with uncovered_edges == 0
    full_G = nx.MultiDiGraph()
    full_G.add_node(0, y=lat0, x=lon0)
    full_G.add_node(1, y=lat0, x=lon0 + 1.0 * lon_s)
    full_G.add_edge(0, 1, length=500.0, maxspeed="40 km/h", highway="primary")
    eng_syn._graph_cache = full_G
    with mock.patch("osmnx.distance.nearest_nodes", side_effect=[0, 1]):
        r_full = eng_syn.compare_routes("0_0", "0_1", ts, risk_weight=5.0)
    assert r_full is not None
    assert r_full["uncovered_edges"] == 0
    assert r_full["warnings"] == []


def test_f11_joint_integrated_gradients_completeness_and_baselines():
    """F-11: Joint IG attributes both `(x_seq, x_spatial)` and satisfies completeness axiom approximately."""
    set_seed(42)
    model = SpatioTemporalCNNLSTMAttention(
        num_features=10, spatial_channels=3, cnn_channels=8, lstm_hidden=16, lstm_layers=2, attn_dim=8, use_spatial_cnn=True, use_attention=True
    ).eval()
    x_seq = np.random.randn(1, 8, 10).astype(np.float32)
    x_sp = np.random.randn(1, 3, 3, 3).astype(np.float32)

    r_zero = compute_joint_integrated_gradients(model, x_seq, x_sp, steps=32)
    assert r_zero["seq_feat_attr"].shape == (10,)
    assert r_zero["spatial_attr"].shape == (3, 3, 3)
    assert r_zero["is_causal"] is False
    assert abs(r_zero["convergence_delta"]) < 0.08, f"Large IG convergence delta: {r_zero['convergence_delta']}"
    assert float(np.abs(r_zero["spatial_attr"]).sum()) > 0.0

    # Different baseline produces different attributions
    b_alt = np.full_like(x_seq, -1.0)
    r_alt = compute_joint_integrated_gradients(model, x_seq, x_sp, base_seq=b_alt, steps=32)
    assert not np.allclose(r_zero["seq_feat_attr"], r_alt["seq_feat_attr"])


def test_f12_lockfile_and_seeded_dataloader_repeatability():
    """F-12: Pinned lockfile exists and seeded DataLoader produces identical shuffled batches."""
    lock = PROJECT_ROOT / "requirements-lock.txt"
    assert lock.exists()
    txt = lock.read_text(encoding="utf-8")
    for pkg in ["torch==", "scikit-learn==", "xgboost==", "shap==", "captum==", "streamlit=="]:
        assert pkg in txt, f"Missing pinned package `{pkg}` in requirements-lock.txt"

    ds = TensorDataset(torch.arange(64).float().unsqueeze(1))
    l1 = [b[0].tolist() for b in _make_seeded_loader(ds, batch_size=16, shuffle=True, seed=123)]
    l2 = [b[0].tolist() for b in _make_seeded_loader(ds, batch_size=16, shuffle=True, seed=123)]
    assert l1 == l2


def test_f14_weather_calibration_and_uncertainty_invariants():
    """F-14: End-to-end invariant check tying together weather causality, calibration, and uncertainty outputs."""
    panel_path = PROJECT_ROOT / "data" / "processed" / "panel_dataset.parquet"
    comp_path = PROJECT_ROOT / "outputs" / "metrics" / "model_comparison.csv"
    unc_path = PROJECT_ROOT / "outputs" / "metrics" / "uncertainty_evaluation.json"
    if not (panel_path.exists() and comp_path.exists() and unc_path.exists()):
        pytest.skip("Processed/trained artifacts missing.")

    panel = pd.read_parquet(panel_path, columns=["time_bucket", "weather_obs_max_ts", "split"])
    assert (panel["weather_obs_max_ts"] < panel["time_bucket"]).all()

    comp = pd.read_csv(comp_path)
    assert (comp["ece_cal"] < 0.05).all()
    assert (comp["brier_cal"] < 0.10).all()

    unc = json.loads(unc_path.read_text(encoding="utf-8"))
    assert "baseline_aleatoric_p1mp" in unc["metrics"]
    assert isinstance(unc["epistemic_reliable_for_confidence_labels"], bool)
