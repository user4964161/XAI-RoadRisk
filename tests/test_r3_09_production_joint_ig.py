"""Targeted regression tests for R3-09: production Joint Integrated Gradients integration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.explainability.xai import (
    SPATIAL_CHANNEL_LABELS,
    build_zero_hazard_baselines,
    compute_joint_integrated_gradients,
)
from src.risk.engine import RiskAssessmentEngine

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_r3_09_no_legacy_single_ig_in_production_code():
    """Confirm neither RiskAssessmentEngine nor run_explainability_pipeline calls the legacy single-branch IG."""
    engine_src = (PROJECT_ROOT / "src" / "risk" / "engine.py").read_text(encoding="utf-8")
    xai_src = (PROJECT_ROOT / "src" / "explainability" / "xai.py").read_text(encoding="utf-8")
    assert "compute_integrated_gradients_single(" not in engine_src
    # Only the legacy `def compute_integrated_gradients_single(` itself should remain in xai.py
    assert xai_src.count("compute_integrated_gradients_single(") == 1


def test_r3_09_explain_single_matches_standalone_joint_ig_zero_hazard():
    """Production explain_single() must flow gradients through BOTH branches and match standalone joint IG."""
    model_path = PROJECT_ROOT / "outputs" / "models" / "cnn_lstm_attn.pt"
    if not model_path.exists():
        pytest.skip("Trained model checkpoint not present.")

    eng = RiskAssessmentEngine()
    cid = "5_7"
    ts = pd.Timestamp(sorted(eng.test_preds["time_bucket"].unique())[-5])
    steps = 24

    exp = eng.explain_single(cid, ts, compute_ig=True, ig_steps=steps)
    assert "XGBoost" in exp["shap_model_label"]
    assert "Joint Integrated Gradients" in exp["ig_model_label"]
    assert "zero_hazard" in exp["ig_model_label"]
    assert "ig_spatial_attr" in exp
    assert "ig_spatial_table" in exp
    assert "ig_branch_shares" in exp

    bs = exp["ig_branch_shares"]
    assert bs["baseline"] == "zero_hazard"
    assert bs["is_causal"] is False
    assert abs(bs["convergence_delta"]) < 0.05
    assert bs["spatial_branch_pct"] > 0.0
    assert np.isclose(bs["seq_branch_pct"] + bs["spatial_branch_pct"], 100.0, atol=0.05)

    # Spatial attribution must be non-zero and valid shape
    sp_attr = exp["ig_spatial_attr"]
    assert sp_attr.shape == (3, 3, 3)
    assert float(np.abs(sp_attr).sum()) > 0.0
    assert list(exp["ig_spatial_table"]["label"]) == SPATIAL_CHANNEL_LABELS

    # Exact mathematical parity against standalone `compute_joint_integrated_gradients`
    pred_full = eng.predict_single(cid, ts)
    b_seq, b_sp = build_zero_hazard_baselines(eng.feature_cols, eng.scaler, eng.seq_len, spatial_channels=3)
    standalone = compute_joint_integrated_gradients(
        eng.dl_model, pred_full["x_seq"], pred_full["x_sp"], base_seq=b_seq, base_spatial=b_sp, steps=steps
    )
    assert np.allclose(exp["ig_spatial_attr"], standalone["spatial_attr"], atol=1e-6)
    assert np.allclose(exp["ig_time_matrix"], standalone["seq_time_feat_attr"], atol=1e-6)


def test_r3_09_production_xai_validation_and_artifacts():
    """Regenerated xai_validation.json and spatial artifacts must reflect production joint zero_hazard IG."""
    val_path = PROJECT_ROOT / "outputs" / "metrics" / "xai_validation.json"
    sp_csv = PROJECT_ROOT / "outputs" / "shap" / "ig_spatial_channels.csv"
    sp_npy = PROJECT_ROOT / "outputs" / "shap" / "ig_spatial_mean_abs.npy"
    if not (val_path.exists() and sp_csv.exists() and sp_npy.exists()):
        pytest.skip("R3-09 regenerated XAI artifacts not present yet.")

    xv = json.loads(val_path.read_text(encoding="utf-8"))
    assert "XGBoost" in xv["shap_model"]
    assert "Joint Integrated Gradients" in xv["ig_model"]
    assert xv["ig_baseline"] == "zero_hazard"
    assert xv["ig_is_joint"] is True
    assert xv["ig_is_causal"] is False
    assert xv["ig_joint_spatial_branch_share_pct"] > 0.0
    assert xv["ig_mean_abs_convergence_delta"] < 0.01

    sp_df = pd.read_csv(sp_csv)
    assert len(sp_df) == 3
    assert (sp_df["mean_abs_ig"] > 0.0).all()
    assert np.load(sp_npy).shape == (3, 3, 3)


def test_r3_09_dashboard_displays_both_sources_and_spatial_branch():
    """Dashboard views must show XGBoost Surrogate SHAP alongside Joint IG zero_hazard & spatial branch."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    for page_name in ["Accident Risk Analysis", "Explainable AI Dashboard"]:
        at.radio[0].set_value(page_name).run()
        assert len(at.exception) == 0
        all_text = " ".join(
            [str(m.value) for m in at.markdown] + [str(c.value) for c in at.caption]
        )
        assert "zero_hazard" in all_text, f"{page_name} missing zero_hazard label"
        assert "Spatial" in all_text, f"{page_name} missing Spatial CNN attribution label"
        assert "XGBoost" in all_text, f"{page_name} missing explicit XGBoost SHAP attribution label"
        assert "not causal" in all_text.lower(), f"{page_name} missing non-causal disclaimer"
