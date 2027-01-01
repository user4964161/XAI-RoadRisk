"""R3-10 Option B: Scientifically Defensible Joint Integrated Gradients Faithfulness & Robustness.

Evaluates 400 unique CY2025 out-of-time samples (~100 per quarter) using all four expanding-window
seasonal CNN-LSTM-Attention models (Design C) and each fold's own isolated preprocessing context.

Strictly preserves existing production checkpoints, 70/15/15 artifacts, R3-02 predictions, and XAI files:
- Fold checkpoints + contexts saved exclusively under `outputs/models/ig_r3_10/fold_{1..4}/`.
- Evaluation outputs saved exclusively to:
    - `outputs/metrics/ig_r3_10_validation.json`
    - `outputs/metrics/ig_r3_10_curves.csv`
    - `outputs/shap/ig_r3_10_bundle.npz`
- Zero retraining of XGBoost, Random Forest, Logistic Regression, or Historical Frequency.
- Zero test-label usage for model selection, baseline selection, or attribution tuning.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from src.explainability.xai import compute_joint_integrated_gradients
from src.features.sequences import build_spatiotemporal_tensors
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.models.metrics import find_best_f1_threshold
from src.models.seasonal_cv import (
    DESIGN_C_FOLDS,
    FoldSpec,
    _apply_platt,
    _fit_platt,
    build_fold_panel_and_scaler,
)
from src.models.train import _predict_torch_batched, _train_torch_model, set_seed
from src.utils.config import get_device, load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

# ---------------------------------------------------------------------------
# Stage 3: Mutually Exclusive Feature-Group Partition (34 seq + 27 sp voxels)
# ---------------------------------------------------------------------------

FEATURE_GROUPS: Dict[str, Dict[str, Any]] = {
    "G1_road_topology": {
        "seq_idx": [0, 1, 2, 3, 4, 7],
        "spatial_voxels": [],  # list of (ch, r, c)
        "label": "Road Topology",
        "rationale": "Static OSM network geometry & derived arterial-hub indicator kept together.",
    },
    "G2_geography": {
        "seq_idx": [5, 6],
        "spatial_voxels": [],
        "label": "Geography (lat/lon)",
        "rationale": "Cell coordinates form a single 2D geographic position.",
    },
    "G3_historical_prior": {
        "seq_idx": [8, 9],
        "spatial_voxels": [(2, r, c) for r in range(3) for c in range(3)],
        "label": "Historical Crash Prior",
        "rationale": "Train-only cell & cell×hour rates linked with spatial channel 2 (3×3 prior map).",
    },
    "G4_weather_precip_vis": {
        "seq_idx": [10, 11, 12, 14, 15, 16, 19],
        "spatial_voxels": [],
        "label": "Weather, Precip & Visibility",
        "rationale": "Non-thermal dynamic weather, visibility & derived is_wet_or_icy indicator.",
    },
    "G5_thermal": {
        "seq_idx": [13, 18],
        "spatial_voxels": [],
        "label": "Thermal (Temp & Freezing)",
        "rationale": "Temperature and its exact threshold flag (T <= 0.5°C) kept mutually consistent.",
    },
    "G6_calendar_time": {
        "seq_idx": [17, 20, 21, 22, 23, 24, 25],
        "spatial_voxels": [],
        "label": "Calendar & Time",
        "rationale": "Keeps hour/dow unit circles, darkness, weekend & rush-hour indicators cohesive.",
    },
    "G7_self_recent_crashes": {
        "seq_idx": [26, 27, 28, 29, 30, 31],
        "spatial_voxels": [(0, 1, 1), (1, 1, 1)],
        "label": "Own-Cell Recent Crashes",
        "rationale": "Own-cell lags/rolling sums linked to spatial channels 0 & 1 center pixel (1,1).",
    },
    "G8_neighbor_recent_crashes": {
        "seq_idx": [32, 33],
        "spatial_voxels": [
            (ch, r, c)
            for ch in (0, 1)
            for r in range(3)
            for c in range(3)
            if not (r == 1 and c == 1)
        ],
        "label": "Neighbor Recent Crashes",
        "rationale": "8-neighbor lag/rolling features linked to spatial channels 0 & 1 outer ring.",
    },
}

GROUP_ORDER: List[str] = list(FEATURE_GROUPS.keys())
RING_COORDS: List[Tuple[int, int]] = [(r, c) for r in range(3) for c in range(3) if not (r == 1 and c == 1)]


def verify_partition_integrity(n_seq_features: int = 34, spatial_shape: Tuple[int, int, int] = (3, 3, 3)) -> None:
    """Assert every sequence feature (0..33) and every spatial voxel (3×3×3=27) belongs to EXACTLY ONE group."""
    seen_seq: List[int] = []
    seen_sp: List[Tuple[int, int, int]] = []
    for gname, gdef in FEATURE_GROUPS.items():
        seen_seq.extend(gdef["seq_idx"])
        seen_sp.extend(gdef["spatial_voxels"])
    assert len(seen_seq) == len(set(seen_seq)) == n_seq_features, f"Sequence partition error: {len(seen_seq)}/{len(set(seen_seq))}"
    assert set(seen_seq) == set(range(n_seq_features)), "Sequence indices do not exactly cover 0..33!"
    expected_sp = {(c, r, cc) for c in range(spatial_shape[0]) for r in range(spatial_shape[1]) for cc in range(spatial_shape[2])}
    assert len(seen_sp) == len(set(seen_sp)) == len(expected_sp), f"Spatial voxel partition error: {len(seen_sp)}/{len(set(seen_sp))}"
    assert set(seen_sp) == expected_sp, "Spatial voxels do not exactly cover all 27 voxels!"


# ---------------------------------------------------------------------------
# Stage 1: Per-Fold DL Training + Prediction-Parity Verification
# ---------------------------------------------------------------------------

def prepare_fold_dl_models(cfg: Dict[str, Any] | None = None, parity_tol: float = 1e-3) -> Dict[str, Any]:
    """Train & save isolated Design C CNN-LSTM-Attention bundles and verify exact parity vs R3-02 OOT."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    device = get_device()
    seq_len = int(cfg["sequence"]["seq_len"])
    cfg_dl = cfg["model"]["cnn_lstm_attn"]
    mc_n = int(cfg_dl.get("mc_dropout_samples", 20))

    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    models_root = resolve_path(cfg, "models_dir") / "ig_r3_10"
    models_root.mkdir(parents=True, exist_ok=True)

    oot_saved = pd.read_parquet(proc_dir / "seasonal_cv_oot_predictions.parquet")
    oot_saved["time_bucket"] = pd.to_datetime(oot_saved["time_bucket"])

    crashes_raw = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather_raw = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm_raw = pd.read_parquet(ext_dir / "osm_grid_features.parquet")

    parity_report: Dict[str, Any] = {"device": device, "seed": seed, "folds": {}, "all_passed": True}
    t0_all = time.time()

    for idx_f, spec in enumerate(DESIGN_C_FOLDS, start=1):
        t_f0 = time.time()
        fold_dir = models_root / f"fold_{idx_f}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        LOGGER.info("[R3-10 Stage 1] Rebuilding & training %s (%s) on %s...", spec.fold_id, spec.quarter_label, device)
        fb = build_fold_panel_and_scaler(crashes_raw, weather_raw, osm_raw, cfg, spec)
        panel, cell_meta, scaler, feature_cols = fb["panel"], fb["cell_meta"], fb["scaler"], fb["feature_cols"]
        tensors = build_spatiotemporal_tensors(panel, cell_meta, feature_cols, scaler, seq_len=seq_len)

        tr_m = tensors.split == "train"
        va_m = tensors.split == "val"
        cf_m = tensors.split == "cal_fit"
        th_m = tensors.split == "thr_sel"
        te_m = tensors.split == "test"

        # Match seasonal_cv.py EXACT seed sequence before CNN-LSTM-Attention initialization & training
        set_seed(seed)
        dl_m = SpatioTemporalCNNLSTMAttention(
            num_features=len(feature_cols),
            spatial_channels=int(tensors.X_spatial.shape[1]),
            cnn_channels=int(cfg_dl["cnn_channels"]),
            lstm_hidden=int(cfg_dl["lstm_hidden"]),
            lstm_layers=int(cfg_dl["lstm_layers"]),
            attn_dim=int(cfg_dl["attn_dim"]),
            dropout=float(cfg_dl["dropout"]),
            use_spatial_cnn=True,
            use_attention=True,
        )
        dl_m, dl_hist, _ = _train_torch_model(
            dl_m,
            tensors.X_seq[tr_m], tensors.X_spatial[tr_m], tensors.y[tr_m],
            tensors.X_seq[va_m], tensors.X_spatial[va_m], tensors.y[va_m],
            cfg_dl,
            device=device,
            seed=seed,
        )
        best_ep = int(np.argmax(dl_hist["val_pr_auc"]) + 1)

        # Match seasonal_cv.py EXACT MC Dropout call order (va -> cf -> th -> te) for RNG parity
        _ = _predict_torch_batched(dl_m, tensors.X_seq[va_m], tensors.X_spatial[va_m], device=device, mc_samples=1)
        cf_dl = _predict_torch_batched(dl_m, tensors.X_seq[cf_m], tensors.X_spatial[cf_m], device=device, mc_samples=mc_n)
        th_dl = _predict_torch_batched(dl_m, tensors.X_seq[th_m], tensors.X_spatial[th_m], device=device, mc_samples=mc_n)
        te_dl = _predict_torch_batched(dl_m, tensors.X_seq[te_m], tensors.X_spatial[te_m], device=device, mc_samples=mc_n)

        # Fit fold-local Platt calibrator & frozen thresholds strictly on Cal-fit / Thr-sel
        cal = _fit_platt(cf_dl["mean_prob"], tensors.y[cf_m])
        th_cal = _apply_platt(cal, th_dl["mean_prob"])
        te_cal = _apply_platt(cal, te_dl["mean_prob"])
        thr_raw = find_best_f1_threshold(tensors.y[th_m], th_dl["mean_prob"])
        thr_cal = find_best_f1_threshold(tensors.y[th_m], th_cal)

        # Parity comparison against saved R3-02 seasonal_cv_oot_predictions.parquet
        regen_df = pd.DataFrame({
            "cell_id": tensors.cell_ids[te_m].astype(str),
            "time_bucket": pd.to_datetime(tensors.timestamps[te_m]),
            "regen_raw": te_dl["mean_prob"].astype(np.float64),
            "regen_cal": te_cal.astype(np.float64),
            "regen_y": tensors.y[te_m].astype(int),
        })
        saved_f = oot_saved[oot_saved["fold_id"] == spec.fold_id][["cell_id", "time_bucket", "y_true", "dl_prob_raw", "dl_prob_cal"]]
        merged = saved_f.merge(regen_df, on=["cell_id", "time_bucket"], how="inner")
        assert len(merged) == len(saved_f) == len(regen_df), f"{spec.fold_id}: row count mismatch!"
        assert int((merged["y_true"] != merged["regen_y"]).sum()) == 0, f"{spec.fold_id}: label mismatch!"

        diff_raw = np.abs(merged["dl_prob_raw"].to_numpy(float) - merged["regen_raw"].to_numpy(float))
        diff_cal = np.abs(merged["dl_prob_cal"].to_numpy(float) - merged["regen_cal"].to_numpy(float))
        sp_corr = float(spearmanr(merged["dl_prob_raw"], merged["regen_raw"]).statistic)
        passed = bool(float(diff_raw.max()) <= parity_tol)
        if not passed:
            parity_report["all_passed"] = False

        # Save isolated model checkpoint + complete preprocessing context
        model_kwargs = {
            "num_features": len(feature_cols),
            "spatial_channels": int(tensors.X_spatial.shape[1]),
            "cnn_channels": int(cfg_dl["cnn_channels"]),
            "lstm_hidden": int(cfg_dl["lstm_hidden"]),
            "lstm_layers": int(cfg_dl["lstm_layers"]),
            "attn_dim": int(cfg_dl["attn_dim"]),
            "dropout": float(cfg_dl["dropout"]),
            "use_spatial_cnn": True,
            "use_attention": True,
        }
        torch.save(
            {
                "state_dict": dl_m.state_dict(),
                "model_kwargs": model_kwargs,
                "feature_cols": feature_cols,
                "seq_len": seq_len,
                "history": dl_hist,
                "best_epoch": best_ep,
                "device_trained": device,
                "fold_id": spec.fold_id,
            },
            fold_dir / "cnn_lstm_attn.pt",
        )
        joblib.dump(
            {
                "spec": spec,
                "scaler": scaler,
                "feature_cols": feature_cols,
                "active_cells": fb["active_cells"],
                "active_cells_hash": fb["active_cells_hash"],
                "cell_meta": cell_meta,
                "calibrator": cal,
                "thr_raw": float(thr_raw),
                "thr_cal": float(thr_cal),
                "best_epoch": best_ep,
                "epochs_run": len(dl_hist["train_loss"]),
            },
            fold_dir / "context.joblib",
        )

        finfo = {
            "quarter_label": spec.quarter_label,
            "active_cells": len(fb["active_cells"]),
            "active_cells_hash": fb["active_cells_hash"],
            "n_test_rows": int(len(merged)),
            "best_epoch": best_ep,
            "epochs_run": len(dl_hist["train_loss"]),
            "max_abs_diff_raw": float(diff_raw.max()),
            "mean_abs_diff_raw": float(diff_raw.mean()),
            "max_abs_diff_cal": float(diff_cal.max()),
            "mean_abs_diff_cal": float(diff_cal.mean()),
            "spearman_raw": round(sp_corr, 6),
            "parity_passed": passed,
            "wall_sec": round(time.time() - t_f0, 2),
        }
        parity_report["folds"][spec.fold_id] = finfo
        LOGGER.info(
            "  %s parity=%s | max|Δraw|=%.2e | mean|Δraw|=%.2e | max|Δcal|=%.2e | ρ=%.6f | ep=%d/%d | %.1fs",
            spec.fold_id, passed, finfo["max_abs_diff_raw"], finfo["mean_abs_diff_raw"], finfo["max_abs_diff_cal"], sp_corr, best_ep, finfo["epochs_run"], finfo["wall_sec"],
        )

        del dl_m, tensors
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    parity_report["total_wall_sec"] = round(time.time() - t0_all, 2)
    parity_report["parity_tolerance"] = parity_tol
    (models_root / "parity_report.json").write_text(json.dumps(parity_report, indent=2), encoding="utf-8")
    return parity_report


# ---------------------------------------------------------------------------
# Stage 4: Physically Valid Real Training Baselines (Zero Test Labels)
# ---------------------------------------------------------------------------

def _season_of_month(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


def verify_baseline_physical_validity(
    x_seq: np.ndarray,
    x_sp: np.ndarray,
    scaler: Any,
    feature_cols: List[str],
    tol: float = 1e-3,
) -> Dict[str, Any]:
    """Verify cyclical unit-circle, binary validity, thermal consistency & seq↔spatial alignment."""
    inv = x_seq[0, -1] * scaler.scale_ + scaler.mean_
    idx = {f: i for i, f in enumerate(feature_cols)}

    hour_r = float(np.hypot(inv[idx["hour_sin"]], inv[idx["hour_cos"]]))
    dow_r = float(np.hypot(inv[idx["dow_sin"]], inv[idx["dow_cos"]]))

    bin_cols = ["is_arterial_hub", "is_dark", "is_freezing", "is_wet_or_icy", "is_weekend", "is_rush_hour"]
    bin_ok = all(min(abs(inv[idx[c]]), abs(inv[idx[c]] - 1.0)) <= tol for c in bin_cols)

    temp = float(inv[idx["temperature_c"]])
    is_frz = float(round(inv[idx["is_freezing"]]))
    thermal_ok = (is_frz == (1.0 if temp <= 0.5 else 0.0))

    # Cross-branch center-pixel alignment
    sp_lag1 = float(np.expm1(max(x_sp[0, 0, 1, 1], 0.0)))
    sp_roll4 = float(np.expm1(max(x_sp[0, 1, 1, 1], 0.0)))
    sp_prior = float(x_sp[0, 2, 1, 1])
    seq_lag1 = float(inv[idx["lag_crash_1"]])
    seq_roll4 = float(inv[idx["rolling_crash_4"]])
    seq_prior = float(inv[idx["hist_cell_crash_rate"]])
    cross_ok = (
        abs(sp_lag1 - seq_lag1) <= 1e-2
        and abs(sp_roll4 - seq_roll4) <= 1e-2
        and abs(sp_prior - seq_prior) <= 1e-3
    )

    ok = (abs(hour_r - 1.0) <= tol) and (abs(dow_r - 1.0) <= tol) and bin_ok and thermal_ok and cross_ok
    return {
        "valid": bool(ok),
        "hour_circle_r": round(hour_r, 6),
        "dow_circle_r": round(dow_r, 6),
        "binaries_valid": bool(bin_ok),
        "thermal_consistent": bool(thermal_ok),
        "cross_branch_aligned": bool(cross_ok),
        "temp_c": round(temp, 2),
        "hist_cell_crash_rate": round(seq_prior, 5),
        "sp_center_prior": round(sp_prior, 5),
    }


def select_fold_baselines(
    panel: pd.DataFrame,
    tensors: Any,
    scaler: Any,
    feature_cols: List[str],
) -> Dict[str, Any]:
    """Select real, low-risk, physically valid Primary & Sensitivity reference pairs strictly from TRAIN."""
    tr_positions = np.where(tensors.split == "train")[0]
    tr_meta = pd.DataFrame({
        "t_pos": tr_positions,
        "cell_id": tensors.cell_ids[tr_positions].astype(str),
        "time_bucket": pd.to_datetime(tensors.timestamps[tr_positions]),
    }).merge(
        panel[panel["split"] == "train"],
        on=["cell_id", "time_bucket"],
        how="left",
    )
    tr_meta["season"] = tr_meta["time_bucket"].dt.month.map(_season_of_month)

    # Primary: strict dry, clear, mild, daylight, weekday, non-rush, zero-crash training row closest to p10 prior
    strict_mask = (
        (tr_meta["rain_mm"] == 0)
        & (tr_meta["snowfall_cm"] == 0)
        & (tr_meta["is_wet_or_icy"] == 0)
        & (tr_meta["is_freezing"] == 0)
        & (tr_meta["is_dark"] == 0)
        & (tr_meta["is_weekend"] == 0)
        & (tr_meta["is_rush_hour"] == 0)
        & (tr_meta["temperature_c"].between(12.0, 18.0))
        & (tr_meta["visibility_m"] >= 15000.0)
        & (tr_meta["lag_crash_1"] == 0)
        & (tr_meta["rolling_crash_4"] == 0)
        & (tr_meta["neighbor_lag_crash_1"] == 0)
        & (tr_meta["neighbor_rolling_4"] == 0)
    )
    cands = tr_meta[strict_mask]
    if cands.empty:
        # Relax mild temperature only if a shorter fold had zero exact matches
        cands = tr_meta[
            (tr_meta["rain_mm"] == 0)
            & (tr_meta["snowfall_cm"] == 0)
            & (tr_meta["is_wet_or_icy"] == 0)
            & (tr_meta["is_dark"] == 0)
            & (tr_meta["lag_crash_1"] == 0)
            & (tr_meta["rolling_crash_4"] == 0)
        ]
    p10_rate = float(tr_meta["hist_cell_crash_rate"].quantile(0.10))
    prim_row = cands.iloc[(cands["hist_cell_crash_rate"] - p10_rate).abs().argsort().iloc[0]]
    prim_pos = int(prim_row["t_pos"])
    prim_seq = tensors.X_seq[prim_pos : prim_pos + 1].copy()
    prim_sp = tensors.X_spatial[prim_pos : prim_pos + 1].copy()
    prim_check = verify_baseline_physical_validity(prim_seq, prim_sp, scaler, feature_cols)
    assert prim_check["valid"], f"Primary baseline failed physical validity check: {prim_check}"

    # Sensitivity baselines: real train-only dry/zero-crash row per (season, is_dark) closest to median prior
    med_rate = float(tr_meta["hist_cell_crash_rate"].median())
    cond_baselines: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for season in ("DJF", "MAM", "JJA", "SON"):
        for dark_flag in (0, 1):
            sub = tr_meta[
                (tr_meta["season"] == season)
                & (tr_meta["is_dark"].round().astype(int) == dark_flag)
                & (tr_meta["rain_mm"] == 0)
                & (tr_meta["snowfall_cm"] == 0)
                & (tr_meta["is_wet_or_icy"] == 0)
                & (tr_meta["lag_crash_1"] == 0)
                & (tr_meta["rolling_crash_4"] == 0)
                & (tr_meta["neighbor_lag_crash_1"] == 0)
            ]
            if sub.empty:
                sub = tr_meta[
                    (tr_meta["season"] == season)
                    & (tr_meta["is_dark"].round().astype(int) == dark_flag)
                    & (tr_meta["rain_mm"] == 0)
                    & (tr_meta["snowfall_cm"] == 0)
                    & (tr_meta["lag_crash_1"] == 0)
                ]
            if sub.empty:
                chosen = prim_row
            else:
                chosen = sub.iloc[(sub["hist_cell_crash_rate"] - med_rate).abs().argsort().iloc[0]]
            pos = int(chosen["t_pos"])
            sx = tensors.X_seq[pos : pos + 1].copy()
            sp = tensors.X_spatial[pos : pos + 1].copy()
            vchk = verify_baseline_physical_validity(sx, sp, scaler, feature_cols)
            assert vchk["valid"], f"Conditional baseline {(season, dark_flag)} invalid: {vchk}"
            cond_baselines[(season, dark_flag)] = {
                "x_seq": sx,
                "x_sp": sp,
                "cell_id": str(chosen["cell_id"]),
                "time_bucket": str(chosen["time_bucket"]),
                "validation": vchk,
            }

    return {
        "primary": {
            "x_seq": prim_seq,
            "x_sp": prim_sp,
            "cell_id": str(prim_row["cell_id"]),
            "time_bucket": str(prim_row["time_bucket"]),
            "validation": prim_check,
            "n_strict_candidates": int(len(cands)),
        },
        "conditional": cond_baselines,
    }


# ---------------------------------------------------------------------------
# Stage 5: Stratified Sampling With Exact Two-Stage Inclusion Probabilities
# ---------------------------------------------------------------------------

def assign_sampling_stratum(row_df: pd.DataFrame) -> np.ndarray:
    """Assign 10 mutually exclusive, exhaustive strata per quarter (rare hazards first, then risk×y)."""
    snow = row_df["snowfall_cm"].to_numpy(float) > 0
    fog = (~snow) & (row_df["visibility_m"].to_numpy(float) < 2000.0)
    rain = (~snow) & (~fog) & (row_df["rain_mm"].to_numpy(float) > 0)
    frz = (~snow) & (~fog) & (~rain) & (row_df["is_freezing"].to_numpy(float) > 0)
    clr = ~(snow | fog | rain | frz)

    out = np.empty(len(row_df), dtype=object)
    out[snow] = "H_snow"
    out[fog] = "H_fog"
    out[rain] = "H_rain"
    out[frz] = "H_freeze"
    rl = row_df["risk_level"].to_numpy(str)
    yt = row_df["y_true"].to_numpy(int)
    for i in np.where(clr)[0]:
        out[i] = f"C_{rl[i]}_y{yt[i]}"
    return out


def _two_stage_cell_balanced_sample(
    df_stratum: pd.DataFrame,
    n_target: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample `n_target` unique rows inside one stratum with EXACT analytical inclusion probabilities.

    Design:
    - Round 1: pick `k = min(n_target, C)` distinct cells uniformly without replacement from the
      `C` cells present in the stratum, and draw 1 row uniformly from each chosen cell's `M_c` rows.
      Marginal probability for row `i` in cell `c`: `pi_1(i) = k / (C * M_c)`.
    - Round 2 (only if `n_target > C`): all `C` cells are selected in Round 1 (`pi_1(i) = 1 / M_c`).
      Draw `rem = n_target - C` rows via SRSWOR from the remaining `N - C` unselected rows.
      Exact marginal inclusion probability for row `i` in cell `c`:
          pi(i) = 1 / M_c + (1 - 1 / M_c) * (rem / (N - C)).
    Guaranteed: zero duplicates, sum(E[I_i]) = n_target identically!
    """
    N = len(df_stratum)
    if n_target <= 0 or N == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float64)
    if n_target >= N:
        return df_stratum.index.to_numpy(int), np.ones(N, dtype=np.float64)

    cell_groups = df_stratum.groupby("cell_id", sort=True).indices
    cells = sorted(cell_groups.keys())
    C = len(cells)
    k = min(n_target, C)

    chosen_cells = rng.choice(cells, size=k, replace=False)
    selected_local: List[int] = []
    for c in chosen_cells:
        locs = cell_groups[c]
        pick = int(rng.choice(locs, size=1, replace=False)[0])
        selected_local.append(pick)

    selected_set = set(selected_local)
    rem = n_target - k
    if rem > 0:
        leftover_pool = np.array([i for i in range(N) if i not in selected_set], dtype=int)
        extra = rng.choice(leftover_pool, size=rem, replace=False)
        selected_local.extend(extra.tolist())

    sel_arr = np.array(selected_local, dtype=int)
    # Exact analytical inclusion probability for each selected row
    pi_arr = np.empty(len(sel_arr), dtype=np.float64)
    cell_col = df_stratum["cell_id"].to_numpy()
    for j, loc in enumerate(sel_arr):
        M_c = len(cell_groups[cell_col[loc]])
        p1 = k / (C * M_c)
        if rem > 0:
            pi_arr[j] = p1 + (1.0 - p1) * (rem / (N - C))
        else:
            pi_arr[j] = p1

    return df_stratum.index.to_numpy(int)[sel_arr], pi_arr


def stratified_sample_cy2025_oot(
    oot_df: pd.DataFrame,
    n_per_quarter: int = 100,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Select ~400 unique CY2025 OOT rows (~100/quarter) with exact design-consistent weights."""
    rng = np.random.default_rng(seed)
    df = oot_df.copy().reset_index(drop=True)
    # Derive risk_level from production thresholds (read-only) — never from y_true
    low_t, high_t = 0.099, 0.199
    p_cal = df["dl_prob_cal"].to_numpy(float)
    df["risk_level"] = np.where(p_cal < low_t, "LOW", np.where(p_cal >= high_t, "HIGH", "MEDIUM"))
    df["stratum"] = assign_sampling_stratum(df)
    df["month"] = pd.to_datetime(df["time_bucket"]).dt.to_period("M").astype(str)

    # Quarter-level hazard targets (capped at available; never duplicated!)
    hazard_targets = {"H_snow": 12, "H_fog": 10, "H_rain": 12, "H_freeze": 12}

    selected_parts: List[pd.DataFrame] = []
    stratum_audit: List[Dict[str, Any]] = []

    for spec in DESIGN_C_FOLDS:
        qf = df[df["fold_id"] == spec.fold_id].copy()
        alloc: Dict[str, int] = {}
        used = 0
        for hname, hgoal in hazard_targets.items():
            avail = int((qf["stratum"] == hname).sum())
            take = min(hgoal, avail)
            alloc[hname] = take
            used += take

        # Allocate remaining quarter budget evenly across the 6 clear (risk_level × y_true) strata
        rem_q = n_per_quarter - used
        clr_strata = [s for s in sorted(qf["stratum"].unique()) if s.startswith("C_")]
        base_each = rem_q // max(len(clr_strata), 1)
        left = rem_q - base_each * len(clr_strata)
        for si, cs in enumerate(clr_strata):
            avail = int((qf["stratum"] == cs).sum())
            want = base_each + (1 if si < left else 0)
            alloc[cs] = min(want, avail)

        # Top up any shortfall from remaining largest clear strata (strictly without replacement)
        shortfall = n_per_quarter - sum(alloc.values())
        while shortfall > 0:
            room = [(s, int((qf["stratum"] == s).sum()) - alloc[s]) for s in clr_strata if int((qf["stratum"] == s).sum()) > alloc[s]]
            if not room:
                break
            room.sort(key=lambda x: -x[1])
            s_top = room[0][0]
            add = min(shortfall, room[0][1])
            alloc[s_top] += add
            shortfall -= add

        for sname, n_take in sorted(alloc.items()):
            sdf = qf[qf["stratum"] == sname]
            N_s = len(sdf)
            if N_s == 0:
                continue
            idxs, pis = _two_stage_cell_balanced_sample(sdf, n_take, rng)
            if len(idxs) == 0:
                continue
            raw_w = 1.0 / pis
            # Hajek finite-sample calibration within stratum so sum(w) == N_s exactly
            cal_w = raw_w * (N_s / raw_w.sum())
            part = df.loc[idxs].copy()
            part["inclusion_prob"] = pis
            part["ht_weight_raw"] = raw_w
            part["sample_weight"] = cal_w
            selected_parts.append(part)
            stratum_audit.append({
                "fold_id": spec.fold_id,
                "stratum": sname,
                "pop_n": int(N_s),
                "sampled_n": int(len(idxs)),
                "pop_unique_cells": int(sdf["cell_id"].nunique()),
                "sampled_unique_cells": int(part["cell_id"].nunique()),
                "weight_sum": round(float(cal_w.sum()), 2),
                "min_pi": round(float(pis.min()), 8),
                "max_pi": round(float(pis.max()), 8),
            })

    sampled = pd.concat(selected_parts, ignore_index=True)
    assert int(sampled.duplicated(["cell_id", "time_bucket"]).sum()) == 0, "Duplicate row in stratified sample!"

    # Audit summary including marginal hazard counts (population vs sampled)
    hazards = {
        "snow_gt_0": (df["snowfall_cm"] > 0, sampled["snowfall_cm"] > 0),
        "vis_lt_2km": (df["visibility_m"] < 2000.0, sampled["visibility_m"] < 2000.0),
        "rain_gt_0": (df["rain_mm"] > 0, sampled["rain_mm"] > 0),
        "is_freezing": (df["is_freezing"] > 0, sampled["is_freezing"] > 0),
        "is_dark": (df["is_dark"] > 0, sampled["is_dark"] > 0),
        "y_true_1": (df["y_true"] == 1, sampled["y_true"] == 1),
    }
    hazard_summary = {
        hk: {"pop_n": int(pm.sum()), "sampled_n": int(sm.sum()), "weighted_pct": round(100.0 * float(sampled.loc[sm, "sample_weight"].sum() / sampled["sample_weight"].sum()), 2)}
        for hk, (pm, sm) in hazards.items()
    }
    raw_w_all = sampled["ht_weight_raw"].to_numpy(np.float64)
    cal_w_all = sampled["sample_weight"].to_numpy(np.float64)
    w_sum = float(cal_w_all.sum())
    kish_ess = float((w_sum ** 2) / max(np.sum(cal_w_all ** 2), 1e-12))
    weight_diagnostics = {
        "raw_ht_weight_sum": round(float(raw_w_all.sum()), 2),
        "population_size": int(len(df)),
        "ht_to_pop_ratio": round(float(raw_w_all.sum() / max(len(df), 1)), 6),
        "hajek_weight_sum": round(w_sum, 2),
        "sample_size": int(len(sampled)),
        "kish_ess": round(kish_ess, 2),
        "kish_ess_pct": round(100.0 * kish_ess / max(len(sampled), 1), 2),
        "weight_cv": round(float(cal_w_all.std(ddof=0) / max(cal_w_all.mean(), 1e-12)), 4),
        "max_individual_weight_share_pct": round(100.0 * float(cal_w_all.max() / max(w_sum, 1e-12)), 4),
        "top_10_weight_share_pct": round(100.0 * float(np.sort(cal_w_all)[-10:].sum() / max(w_sum, 1e-12)), 4),
    }

    meta = {
        "n_total_sampled": int(len(sampled)),
        "n_total_pop": int(len(df)),
        "duplicate_rows": 0,
        "unique_cells_sampled": int(sampled["cell_id"].nunique()),
        "months_covered": sorted(sampled["month"].unique().tolist()),
        "per_quarter_counts": sampled["fold_id"].value_counts().sort_index().to_dict(),
        "per_risk_level_counts": sampled["risk_level"].value_counts().to_dict(),
        "per_target_counts": {str(k): int(v) for k, v in sampled["y_true"].value_counts().sort_index().items()},
        "hazards": hazard_summary,
        "weight_sum_total": round(w_sum, 2),
        "weight_diagnostics": weight_diagnostics,
        "strata": stratum_audit,
        "weighting_note": (
            "Hájek-weighted ratio estimates built from two-stage analytical inclusion probabilities pi_i "
            "(uniform cell selection + uniform row within cell, plus SRSWOR remainder when n_s > C_s), "
            "ratio-normalized within each stratum so sum(w_i) == N_s. Hájek estimators are approximately "
            "unbiased under the sampling design but carry finite-sample ratio-estimator bias (not strictly "
            "design-unbiased Horvitz–Thompson estimates)."
        ),
    }
    return sampled, meta


# ---------------------------------------------------------------------------
# Stage 6, 7 & 8: Metrics, Branch Shares, Masking, Robustness & Bootstrap
# ---------------------------------------------------------------------------

def _weighted_mean(vals: np.ndarray, weights: np.ndarray) -> float:
    m = np.isfinite(vals)
    if not m.any():
        return float("nan")
    w = weights[m]
    return float(np.sum(vals[m] * w) / max(np.sum(w), 1e-12))


def _day_cluster_bootstrap_ci(
    vals: np.ndarray,
    days: np.ndarray,
    weights: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Descriptive 95% CI resampling unique calendar days (preserves intra-day spatiotemporal corr)."""
    rng = np.random.default_rng(seed)
    w = np.ones_like(vals, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    uniq_days = np.unique(days)
    day_to_idx = [np.where(days == d)[0] for d in uniq_days]
    point = _weighted_mean(vals, w)
    boots = np.empty(n_boot, dtype=np.float64)
    n_d = len(uniq_days)
    for b in range(n_boot):
        chosen = rng.integers(0, n_d, size=n_d)
        idx = np.concatenate([day_to_idx[c] for c in chosen])
        boots[b] = _weighted_mean(vals[idx], w[idx])
    boots = boots[np.isfinite(boots)]
    if len(boots) == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return round(point, 5), round(float(lo), 5), round(float(hi), 5)


def _compute_grad_x_input(
    model: SpatioTemporalCNNLSTMAttention,
    x_seq: np.ndarray,
    x_sp: np.ndarray,
    b_seq: np.ndarray,
    b_sp: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local Gradient × (x - baseline) baseline attribution for both branches."""
    m = model.to("cpu").eval()
    xs = torch.from_numpy(x_seq.astype(np.float32)).detach().requires_grad_(True)
    sp = torch.from_numpy(x_sp.astype(np.float32)).detach().requires_grad_(True)
    out = m(xs, sp).sum()
    gs, gsp = torch.autograd.grad(out, (xs, sp))
    a_seq = (gs.detach().numpy() * (x_seq - b_seq))[0].astype(np.float32)
    a_sp = (gsp.detach().numpy() * (x_sp - b_sp))[0].astype(np.float32)
    return a_seq, a_sp


def _apply_group_mask(
    x_seq: np.ndarray,
    x_sp: np.ndarray,
    b_seq: np.ndarray,
    b_sp: np.ndarray,
    groups: List[str],
    mode: str = "joint",
) -> Tuple[np.ndarray, np.ndarray]:
    """Replace selected mutually exclusive groups with baseline values (mode: 'seq' | 'spatial' | 'joint')."""
    xs = x_seq.copy()
    sp = x_sp.copy()
    for gname in groups:
        gdef = FEATURE_GROUPS[gname]
        if mode in ("seq", "joint") and gdef["seq_idx"]:
            xs[:, :, gdef["seq_idx"]] = b_seq[:, :, gdef["seq_idx"]]
        if mode in ("spatial", "joint") and gdef["spatial_voxels"]:
            for ch, r, c in gdef["spatial_voxels"]:
                sp[:, ch, r, c] = b_sp[:, ch, r, c]
    return xs, sp


def _group_scores_from_attrs(a_seq: np.ndarray, a_sp: np.ndarray, mode: str = "joint") -> np.ndarray:
    """Aggregate signed group attribution strictly respecting the disjoint partition."""
    out = np.zeros(len(GROUP_ORDER), dtype=np.float64)
    for gi, gname in enumerate(GROUP_ORDER):
        gdef = FEATURE_GROUPS[gname]
        val = 0.0
        if mode in ("seq", "joint") and gdef["seq_idx"]:
            val += float(a_seq[:, gdef["seq_idx"]].sum())
        if mode in ("spatial", "joint") and gdef["spatial_voxels"]:
            for ch, r, c in gdef["spatial_voxels"]:
                val += float(a_sp[ch, r, c])
        out[gi] = val
    return out


def _top_k_jaccard(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    sa = set(np.argsort(-np.abs(a))[:k].tolist())
    sb = set(np.argsort(-np.abs(b))[:k].tolist())
    return float(len(sa & sb) / max(len(sa | sb), 1))


def perturb_continuous_weather(
    x_seq: np.ndarray,
    scaler: Any,
    feature_cols: List[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """In-distribution continuous-weather perturbation with physical clipping + derived flag recomputation.

    NEVER perturbs binary indicators, cyclical encodings, historical priors, or crash-count channels!
    """
    idx = {f: i for i, f in enumerate(feature_cols)}
    raw = x_seq[0] * scaler.scale_ + scaler.mean_
    raw_p = raw.copy()
    T = raw_p.shape[0]

    # Small physically realistic sensor/reanalysis noise applied consistently per timestep
    raw_p[:, idx["temperature_c"]] += rng.normal(0.0, 0.5, size=T)
    raw_p[:, idx["wind_speed_kmh"]] = np.clip(raw_p[:, idx["wind_speed_kmh"]] + rng.normal(0.0, 1.0, size=T), 0.0, 150.0)
    raw_p[:, idx["humidity_pct"]] = np.clip(raw_p[:, idx["humidity_pct"]] + rng.normal(0.0, 2.0, size=T), 0.0, 100.0)
    raw_p[:, idx["visibility_m"]] = np.clip(raw_p[:, idx["visibility_m"]] + rng.normal(0.0, 250.0, size=T), 50.0, 50000.0)
    raw_p[:, idx["cloud_cover_pct"]] = np.clip(raw_p[:, idx["cloud_cover_pct"]] + rng.normal(0.0, 3.0, size=T), 0.0, 100.0)

    # Deterministically recompute derived binary flags from perturbed continuous values
    raw_p[:, idx["is_freezing"]] = (raw_p[:, idx["temperature_c"]] <= 0.5).astype(np.float32)
    raw_p[:, idx["is_wet_or_icy"]] = (
        (raw_p[:, idx["rain_mm"]] > 0.2)
        | (raw_p[:, idx["snowfall_cm"]] > 0.05)
        | ((raw_p[:, idx["rain_mm"]] + raw_p[:, idx["snowfall_cm"]] > 0.1) & (raw_p[:, idx["temperature_c"]] <= 1.0))
    ).astype(np.float32)

    out = ((raw_p - scaler.mean_) / np.maximum(scaler.scale_, 1e-6)).astype(np.float32)
    return out[np.newaxis, :, :]


def _batched_logits(model: SpatioTemporalCNNLSTMAttention, seq_list: List[np.ndarray], sp_list: List[np.ndarray]) -> np.ndarray:
    bx = torch.from_numpy(np.concatenate(seq_list, axis=0).astype(np.float32))
    bsp = torch.from_numpy(np.concatenate(sp_list, axis=0).astype(np.float32))
    with torch.no_grad():
        return model(bx, bsp).cpu().numpy().astype(np.float64)


def run_r3_10_evaluation(
    cfg: Dict[str, Any] | None = None,
    retrain_fold_models: bool = True,
    n_per_quarter: int = 100,
    n_boot: int = 1000,
) -> Dict[str, Any]:
    """Run full R3-10 Option B evaluation across all 4 CY2025 folds."""
    cfg = cfg or load_config()
    verify_partition_integrity()
    t_start = time.time()
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)

    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    metrics_dir = resolve_path(cfg, "metrics_dir")
    shap_dir = resolve_path(cfg, "shap_dir")
    models_root = resolve_path(cfg, "models_dir") / "ig_r3_10"

    parity_path = models_root / "parity_report.json"
    if retrain_fold_models or not parity_path.exists():
        parity = prepare_fold_dl_models(cfg)
    else:
        parity = json.loads(parity_path.read_text(encoding="utf-8"))

    if not parity["all_passed"]:
        raise RuntimeError(f"Aborting R3-10 faithfulness evaluation: fold-model parity failed! {parity}")

    oot_all = pd.read_parquet(proc_dir / "seasonal_cv_oot_predictions.parquet")
    oot_all["time_bucket"] = pd.to_datetime(oot_all["time_bucket"])
    sampled_df, sampling_meta = stratified_sample_cy2025_oot(oot_all, n_per_quarter=n_per_quarter, seed=seed)
    LOGGER.info(
        "[R3-10] Sampled %d unique CY2025 OOT rows | cells=%d | quarters=%s | hazards=%s",
        len(sampled_df), sampling_meta["unique_cells_sampled"], sampling_meta["per_quarter_counts"],
        {k: v["sampled_n"] for k, v in sampling_meta["hazards"].items()},
    )

    crashes_raw = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather_raw = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm_raw = pd.read_parquet(ext_dir / "osm_grid_features.parquet")
    seq_len = int(cfg["sequence"]["seq_len"])

    # Storage for per-sample diagnostics & curves
    sample_records: List[Dict[str, Any]] = []
    curve_accum: Dict[str, List[np.ndarray]] = {}
    baseline_meta: Dict[str, Any] = {}

    bundle_seq_attrs: List[np.ndarray] = []
    bundle_sp_attrs: List[np.ndarray] = []
    bundle_seq_gxi: List[np.ndarray] = []
    bundle_weights: List[float] = []
    bundle_folds: List[str] = []
    bundle_days: List[str] = []
    bundle_y: List[int] = []
    bundle_cells: List[str] = []
    bundle_ts: List[str] = []

    n_groups = len(GROUP_ORDER)
    frac_grid = np.linspace(0.0, 1.0, n_groups + 1)

    for idx_f, spec in enumerate(DESIGN_C_FOLDS, start=1):
        sub_s = sampled_df[sampled_df["fold_id"] == spec.fold_id].reset_index(drop=True)
        if sub_s.empty:
            continue
        fold_dir = models_root / f"fold_{idx_f}"
        ckpt = torch.load(fold_dir / "cnn_lstm_attn.pt", map_location="cpu", weights_only=False)
        ctx = joblib.load(fold_dir / "context.joblib")

        model = SpatioTemporalCNNLSTMAttention(**ckpt["model_kwargs"]).eval()
        model.load_state_dict(ckpt["state_dict"])

        fb = build_fold_panel_and_scaler(crashes_raw, weather_raw, osm_raw, cfg, spec)
        panel, cell_meta, scaler, feature_cols = fb["panel"], fb["cell_meta"], fb["scaler"], fb["feature_cols"]
        assert ctx["active_cells_hash"] == fb["active_cells_hash"], f"{spec.fold_id}: active_cells_hash mismatch!"
        tensors = build_spatiotemporal_tensors(panel, cell_meta, feature_cols, scaler, seq_len=seq_len)

        key_to_pos = {
            (str(c), pd.Timestamp(t)): i
            for i, (c, t) in enumerate(zip(tensors.cell_ids, tensors.timestamps))
        }
        bases = select_fold_baselines(panel, tensors, scaler, feature_cols)
        b_seq_p = bases["primary"]["x_seq"]
        b_sp_p = bases["primary"]["x_sp"]
        baseline_meta[spec.fold_id] = {
            "primary": {k: v for k, v in bases["primary"].items() if k not in ("x_seq", "x_sp")},
            "conditional_keys": {
                f"{sk[0]}_dark{sk[1]}": {kk: vv for kk, vv in sv.items() if kk not in ("x_seq", "x_sp")}
                for sk, sv in bases["conditional"].items()
            },
        }

        idx_f_map = {fn: i for i, fn in enumerate(feature_cols)}

        for si in range(len(sub_s)):
            row = sub_s.iloc[si]
            cid = str(row["cell_id"])
            ts = pd.Timestamp(row["time_bucket"])
            pos = key_to_pos[(cid, ts)]
            xs = tensors.X_seq[pos : pos + 1]
            sp = tensors.X_spatial[pos : pos + 1]

            season = _season_of_month(ts.month)
            dark_flag = int(round(float(row["is_dark"])))
            cb = bases["conditional"][(season, dark_flag)]
            b_seq_c, b_sp_c = cb["x_seq"], cb["x_sp"]

            # 1. Primary Joint IG @ 48 steps + Sensitivity conditional IG @ 48 steps
            ig_p = compute_joint_integrated_gradients(model, xs, sp, b_seq_p, b_sp_p, steps=48)
            ig_c = compute_joint_integrated_gradients(model, xs, sp, b_seq_c, b_sp_c, steps=48)
            a_seq, a_sp = ig_p["seq_time_feat_attr"], ig_p["spatial_attr"]
            g_seq_feat = ig_p["seq_feat_attr"]
            g_sp_chan = ig_p["spatial_channel_attr"]

            # 2. Gradient × Input baseline
            gxi_seq, gxi_sp = _compute_grad_x_input(model, xs, sp, b_seq_p, b_sp_p)

            # 3. Magnitude |x - b| baseline (unsigned group magnitudes)
            mag_seq = np.abs(xs[0] - b_seq_p[0])
            mag_sp = np.abs(sp[0] - b_sp_p[0])

            # Symmetric branch shares (Primary IG)
            vox_seq = float(np.abs(a_seq).sum())
            vox_sp = float(np.abs(a_sp).sum())
            vox_share_seq = 100.0 * vox_seq / max(vox_seq + vox_sp, 1e-12)

            net_seq = float(np.abs(g_seq_feat).sum())
            net_sp = float(np.abs(g_sp_chan).sum())
            net_share_seq = 100.0 * net_seq / max(net_seq + net_sp, 1e-12)

            sp_ch01_center = float(np.abs(a_sp[0, 1, 1]) + np.abs(a_sp[1, 1, 1]))
            sp_ch01_ring = float(sum(np.abs(a_sp[ch, r, c]) for ch in (0, 1) for r, c in RING_COORDS))
            sp_ch2_total = float(np.abs(a_sp[2]).sum())

            # 4. E1 (seq-only), E2 (spatial-only), E3 (joint) single-group masking
            batch_seq, batch_sp = [xs, b_seq_p], [sp, b_sp_p]
            # E1: 8 groups
            for gname in GROUP_ORDER:
                ms, mp = _apply_group_mask(xs, sp, b_seq_p, b_sp_p, [gname], mode="seq")
                batch_seq.append(ms); batch_sp.append(mp)
            # E2: S1_center, S1_ring, S2_prior, all_spatial (4 masks)
            for sp_mask_def in [
                [(0, 1, 1), (1, 1, 1)],
                [(ch, r, c) for ch in (0, 1) for r, c in RING_COORDS],
                [(2, r, c) for r in range(3) for c in range(3)],
                [(ch, r, c) for ch in range(3) for r in range(3) for c in range(3)],
            ]:
                mp = sp.copy()
                for ch, r, c in sp_mask_def:
                    mp[:, ch, r, c] = b_sp_p[:, ch, r, c]
                batch_seq.append(xs); batch_sp.append(mp)
            # E3: 8 joint groups
            for gname in GROUP_ORDER:
                ms, mp = _apply_group_mask(xs, sp, b_seq_p, b_sp_p, [gname], mode="joint")
                batch_seq.append(ms); batch_sp.append(mp)

            logits_all = _batched_logits(model, batch_seq, batch_sp)
            z_x, z_b = float(logits_all[0]), float(logits_all[1])
            p_x, p_b = float(1.0 / (1.0 + np.exp(-z_x))), float(1.0 / (1.0 + np.exp(-z_b)))

            dz_e1 = z_x - logits_all[2 : 2 + n_groups]
            dz_e2 = z_x - logits_all[2 + n_groups : 2 + n_groups + 4]
            dz_e3 = z_x - logits_all[2 + n_groups + 4 : 2 + 2 * n_groups + 4]
            dp_e3 = p_x - (1.0 / (1.0 + np.exp(-logits_all[2 + n_groups + 4 : 2 + 2 * n_groups + 4])))

            # Signed group attributions
            A_e1 = _group_scores_from_attrs(a_seq, a_sp, mode="seq")
            A_e3 = _group_scores_from_attrs(a_seq, a_sp, mode="joint")
            A_e2 = np.array([
                float(a_sp[0, 1, 1] + a_sp[1, 1, 1]),
                float(sum(a_sp[ch, r, c] for ch in (0, 1) for r, c in RING_COORDS)),
                float(a_sp[2].sum()),
                float(a_sp.sum()),
            ], dtype=np.float64)

            rho_e1 = float(spearmanr(A_e1, dz_e1).statistic)
            rho_e3 = float(spearmanr(A_e3, dz_e3).statistic)
            rho_e3_prob = float(spearmanr(A_e3, dp_e3).statistic)
            rho_e2 = float(spearmanr(A_e2[:3], dz_e2[:3]).statistic)

            # Comprehensiveness (positive & negative top-k joint groups, k=1,2)
            pos_ord = [i for i in np.argsort(-A_e3) if A_e3[i] > 0]
            neg_ord = [i for i in np.argsort(A_e3) if A_e3[i] < 0]
            comp_pos = {}
            comp_neg = {}
            c_seq_l, c_sp_l = [], []
            c_tags: List[Tuple[str, int]] = []
            for k in (1, 2):
                if len(pos_ord) >= k:
                    ms, mp = _apply_group_mask(xs, sp, b_seq_p, b_sp_p, [GROUP_ORDER[i] for i in pos_ord[:k]], mode="joint")
                    c_seq_l.append(ms); c_sp_l.append(mp); c_tags.append(("pos", k))
                if len(neg_ord) >= k:
                    ms, mp = _apply_group_mask(xs, sp, b_seq_p, b_sp_p, [GROUP_ORDER[i] for i in neg_ord[:k]], mode="joint")
                    c_seq_l.append(ms); c_sp_l.append(mp); c_tags.append(("neg", k))
            if c_seq_l:
                cz = _batched_logits(model, c_seq_l, c_sp_l)
                for (sign_t, k), zval in zip(c_tags, cz):
                    if sign_t == "pos":
                        comp_pos[k] = float(z_x - zval)
                    else:
                        comp_neg[k] = float(z_x - zval)

            # Deletion & Insertion AUCs (joint mode, signed descending order for IG & GxI, magnitude desc, 5 random seeds)
            gxi_e3 = _group_scores_from_attrs(gxi_seq, gxi_sp, mode="joint")
            mag_e3 = _group_scores_from_attrs(mag_seq, mag_sp, mode="joint")
            orders: Dict[str, List[int]] = {
                "ig": np.argsort(-A_e3).tolist(),
                "grad_x_input": np.argsort(-gxi_e3).tolist(),
                "magnitude": np.argsort(-mag_e3).tolist(),
            }
            for rs in range(5):
                orders[f"random_{rs}"] = rng.permutation(n_groups).tolist()

            d_seq_l, d_sp_l, i_seq_l, i_sp_l = [], [], [], []
            order_names = list(orders.keys())
            for oname in order_names:
                ord_idx = orders[oname]
                for step_k in range(1, n_groups):
                    g_sub = [GROUP_ORDER[j] for j in ord_idx[:step_k]]
                    ds, dp = _apply_group_mask(xs, sp, b_seq_p, b_sp_p, g_sub, mode="joint")
                    d_seq_l.append(ds); d_sp_l.append(dp)
                    is_, ip_ = _apply_group_mask(b_seq_p, b_sp_p, xs, sp, g_sub, mode="joint")
                    i_seq_l.append(is_); i_sp_l.append(ip_)

            z_del_all = _batched_logits(model, d_seq_l, d_sp_l).reshape(len(order_names), n_groups - 1)
            z_ins_all = _batched_logits(model, i_seq_l, i_sp_l).reshape(len(order_names), n_groups - 1)

            del_aucs: Dict[str, float] = {}
            ins_aucs: Dict[str, float] = {}
            for oi, oname in enumerate(order_names):
                d_curve = np.concatenate([[z_x - z_b], z_del_all[oi] - z_b, [0.0]])
                u_curve = np.concatenate([[0.0], z_ins_all[oi] - z_b, [z_x - z_b]])
                del_aucs[oname] = float(np.trapezoid(d_curve, frac_grid))
                ins_aucs[oname] = float(np.trapezoid(u_curve, frac_grid))
                ckey_d = f"del_{oname if not oname.startswith('random') else 'random'}"
                ckey_u = f"ins_{oname if not oname.startswith('random') else 'random'}"
                curve_accum.setdefault(ckey_d, []).append(d_curve)
                curve_accum.setdefault(ckey_u, []).append(u_curve)

            del_rand = float(np.mean([del_aucs[f"random_{rs}"] for rs in range(5)]))
            ins_rand = float(np.mean([ins_aucs[f"random_{rs}"] for rs in range(5)]))

            # 5. Baseline sensitivity: Primary vs Conditional
            rho_base_sens = float(spearmanr(g_seq_feat, ig_c["seq_feat_attr"]).statistic)
            jacc_base_sens = _top_k_jaccard(g_seq_feat, ig_c["seq_feat_attr"], k=5)

            # 6. R1: Physically bounded continuous-weather perturbation stability
            xs_wp = perturb_continuous_weather(xs, scaler, feature_cols, rng)
            ig_wp = compute_joint_integrated_gradients(model, xs_wp, sp, b_seq_p, b_sp_p, steps=48)
            rho_weather_stab = float(spearmanr(g_seq_feat, ig_wp["seq_feat_attr"]).statistic)
            jacc_weather_stab = _top_k_jaccard(g_seq_feat, ig_wp["seq_feat_attr"], k=5)

            # 7. R2: Adjacent-timestep stability (first 50 samples/quarter when matched!)
            rho_adj = float("nan")
            jacc_adj = float("nan")
            prev_ts = ts - pd.Timedelta(hours=3)
            if (cid, prev_ts) in key_to_pos:
                p_prev = key_to_pos[(cid, prev_ts)]
                r_curr = xs[0, -1] * scaler.scale_ + scaler.mean_
                r_prev = tensors.X_seq[p_prev, -1] * scaler.scale_ + scaler.mean_
                t_diff = abs(float(r_curr[idx_f_map["temperature_c"]] - r_prev[idx_f_map["temperature_c"]]))
                same_dark = round(r_curr[idx_f_map["is_dark"]]) == round(r_prev[idx_f_map["is_dark"]])
                same_wet = round(r_curr[idx_f_map["is_wet_or_icy"]]) == round(r_prev[idx_f_map["is_wet_or_icy"]])
                if t_diff <= 2.0 and same_dark and same_wet and si < 50:
                    ig_prev = compute_joint_integrated_gradients(
                        model, tensors.X_seq[p_prev : p_prev + 1], tensors.X_spatial[p_prev : p_prev + 1], b_seq_p, b_sp_p, steps=48
                    )
                    rho_adj = float(spearmanr(g_seq_feat, ig_prev["seq_feat_attr"]).statistic)
                    jacc_adj = _top_k_jaccard(g_seq_feat, ig_prev["seq_feat_attr"], k=5)

            # 8. R3: Integration-step convergence (24, 48, 96 on first 50 samples/quarter = 200 total!)
            conv24 = conv96 = rho_24_48 = rho_48_96 = jacc_48_96 = float("nan")
            if si < 50:
                ig_24 = compute_joint_integrated_gradients(model, xs, sp, b_seq_p, b_sp_p, steps=24)
                ig_96 = compute_joint_integrated_gradients(model, xs, sp, b_seq_p, b_sp_p, steps=96)
                conv24 = abs(float(ig_24["convergence_delta"]))
                conv96 = abs(float(ig_96["convergence_delta"]))
                rho_24_48 = float(spearmanr(ig_24["seq_feat_attr"], g_seq_feat).statistic)
                rho_48_96 = float(spearmanr(g_seq_feat, ig_96["seq_feat_attr"]).statistic)
                jacc_48_96 = _top_k_jaccard(g_seq_feat, ig_96["seq_feat_attr"], k=5)

            sample_records.append({
                "fold_id": spec.fold_id,
                "cell_id": cid,
                "time_bucket": str(ts),
                "day": ts.strftime("%Y-%m-%d"),
                "y_true": int(row["y_true"]),
                "risk_level": str(row["risk_level"]),
                "stratum": str(row["stratum"]),
                "sample_weight": float(row["sample_weight"]),
                "is_freezing": int(row["is_freezing"] > 0),
                "snow_gt_0": int(row["snowfall_cm"] > 0),
                "rain_gt_0": int(row["rain_mm"] > 0),
                "vis_lt_2km": int(row["visibility_m"] < 2000.0),
                "logit_x": z_x,
                "prob_x": p_x,
                "conv_delta_48": abs(float(ig_p["convergence_delta"])),
                "conv_delta_24": conv24,
                "conv_delta_96": conv96,
                "conv_delta_cond_48": abs(float(ig_c["convergence_delta"])),
                "seq_share_voxel_pct": vox_share_seq,
                "sp_share_voxel_pct": 100.0 - vox_share_seq,
                "seq_share_net_pct": net_share_seq,
                "sp_share_net_pct": 100.0 - net_share_seq,
                "sp_ch01_center_abs": sp_ch01_center,
                "sp_ch01_ring_abs": sp_ch01_ring,
                "sp_ch2_total_abs": sp_ch2_total,
                "rho_faith_e1_seq": rho_e1,
                "rho_faith_e2_spatial": rho_e2,
                "rho_faith_e3_joint": rho_e3,
                "rho_faith_e3_prob": rho_e3_prob,
                "comp_pos_k1": comp_pos.get(1, float("nan")),
                "comp_pos_k2": comp_pos.get(2, float("nan")),
                "comp_neg_k1": comp_neg.get(1, float("nan")),
                "comp_neg_k2": comp_neg.get(2, float("nan")),
                "e2_all_sp_logit_shift": float(dz_e2[3]),
                "del_auc_ig": del_aucs["ig"],
                "del_auc_gxi": del_aucs["grad_x_input"],
                "del_auc_mag": del_aucs["magnitude"],
                "del_auc_rand": del_rand,
                "ins_auc_ig": ins_aucs["ig"],
                "ins_auc_gxi": ins_aucs["grad_x_input"],
                "ins_auc_mag": ins_aucs["magnitude"],
                "ins_auc_rand": ins_rand,
                "rho_baseline_sens": rho_base_sens,
                "jacc5_baseline_sens": jacc_base_sens,
                "rho_weather_stab": rho_weather_stab,
                "jacc5_weather_stab": jacc_weather_stab,
                "rho_adj_stab": rho_adj,
                "jacc5_adj_stab": jacc_adj,
                "rho_steps_24_48": rho_24_48,
                "rho_steps_48_96": rho_48_96,
                "jacc5_steps_48_96": jacc_48_96,
            })

            bundle_seq_attrs.append(a_seq)
            bundle_sp_attrs.append(a_sp)
            bundle_seq_gxi.append(gxi_seq)
            bundle_weights.append(float(row["sample_weight"]))
            bundle_folds.append(spec.fold_id)
            bundle_days.append(ts.strftime("%Y-%m-%d"))
            bundle_y.append(int(row["y_true"]))
            bundle_cells.append(cid)
            bundle_ts.append(str(ts))

        LOGGER.info("  Completed R3-10 evaluation for %s (%d samples)", spec.fold_id, len(sub_s))
        del model, tensors

    rdf = pd.DataFrame(sample_records)
    weights = rdf["sample_weight"].to_numpy(np.float64)
    days = rdf["day"].to_numpy(str)

    metric_cols = [
        "conv_delta_48", "conv_delta_24", "conv_delta_96", "conv_delta_cond_48",
        "seq_share_voxel_pct", "sp_share_voxel_pct", "seq_share_net_pct", "sp_share_net_pct",
        "rho_faith_e1_seq", "rho_faith_e2_spatial", "rho_faith_e3_joint", "rho_faith_e3_prob",
        "comp_pos_k1", "comp_pos_k2", "comp_neg_k1", "comp_neg_k2", "e2_all_sp_logit_shift",
        "del_auc_ig", "del_auc_gxi", "del_auc_mag", "del_auc_rand",
        "ins_auc_ig", "ins_auc_gxi", "ins_auc_mag", "ins_auc_rand",
        "rho_baseline_sens", "jacc5_baseline_sens",
        "rho_weather_stab", "jacc5_weather_stab",
        "rho_adj_stab", "jacc5_adj_stab",
        "rho_steps_24_48", "rho_steps_48_96", "jacc5_steps_48_96",
    ]

    weighted_out: Dict[str, Any] = {}
    unweighted_out: Dict[str, Any] = {}
    for col in metric_cols:
        arr = rdf[col].to_numpy(np.float64)
        p_w, lo_w, hi_w = _day_cluster_bootstrap_ci(arr, days, weights=weights, n_boot=n_boot, seed=seed)
        p_u, lo_u, hi_u = _day_cluster_bootstrap_ci(arr, days, weights=None, n_boot=n_boot, seed=seed)
        weighted_out[col] = {"estimate": p_w, "ci95_low": lo_w, "ci95_high": hi_w, "n_valid": int(np.isfinite(arr).sum())}
        unweighted_out[col] = {"estimate": p_u, "ci95_low": lo_u, "ci95_high": hi_u, "n_valid": int(np.isfinite(arr).sum())}

    # Per-quarter diagnostic breakdown
    per_quarter: Dict[str, Any] = {}
    for fid, gdf in rdf.groupby("fold_id", sort=True):
        per_quarter[str(fid)] = {
            "n": int(len(gdf)),
            "rho_faith_e3_joint": round(float(np.nanmean(gdf["rho_faith_e3_joint"])), 4),
            "comp_pos_k1": round(float(np.nanmean(gdf["comp_pos_k1"])), 4),
            "comp_neg_k1": round(float(np.nanmean(gdf["comp_neg_k1"])), 4),
            "del_auc_ig": round(float(np.nanmean(gdf["del_auc_ig"])), 4),
            "del_auc_rand": round(float(np.nanmean(gdf["del_auc_rand"])), 4),
            "ins_auc_ig": round(float(np.nanmean(gdf["ins_auc_ig"])), 4),
            "ins_auc_rand": round(float(np.nanmean(gdf["ins_auc_rand"])), 4),
            "conv_delta_48": round(float(np.nanmean(gdf["conv_delta_48"])), 5),
            "rho_weather_stab": round(float(np.nanmean(gdf["rho_weather_stab"])), 4),
            "seq_share_voxel_pct": round(float(np.nanmean(gdf["seq_share_voxel_pct"])), 2),
            "seq_share_net_pct": round(float(np.nanmean(gdf["seq_share_net_pct"])), 2),
        }

    # Hazard diagnostic breakdown
    hazard_diag: Dict[str, Any] = {}
    for hcol in ("snow_gt_0", "vis_lt_2km", "rain_gt_0", "is_freezing"):
        hdf = rdf[rdf[hcol] == 1]
        if len(hdf) > 0:
            hazard_diag[hcol] = {
                "n": int(len(hdf)),
                "rho_faith_e3_joint": round(float(np.nanmean(hdf["rho_faith_e3_joint"])), 4),
                "comp_pos_k1": round(float(np.nanmean(hdf["comp_pos_k1"])), 4),
                "comp_neg_k1": round(float(np.nanmean(hdf["comp_neg_k1"])), 4),
                "rho_weather_stab": round(float(np.nanmean(hdf["rho_weather_stab"])), 4),
                "conv_delta_48": round(float(np.nanmean(hdf["conv_delta_48"])), 5),
            }

    # Save deletion/insertion mean curves CSV
    curve_rows: List[Dict[str, Any]] = []
    for ck, carr in sorted(curve_accum.items()):
        mat = np.stack(carr, axis=0)
        mean_c = mat.mean(axis=0)
        for fi, fr in enumerate(frac_grid):
            curve_rows.append({"curve": ck, "fraction": round(float(fr), 4), "mean_logit_rel_baseline": round(float(mean_c[fi]), 5), "n_curves": int(mat.shape[0])})
    pd.DataFrame(curve_rows).to_csv(metrics_dir / "ig_r3_10_curves.csv", index=False)

    # Save compact bundle NPZ
    bundle_path = shap_dir / "ig_r3_10_bundle.npz"
    np.savez_compressed(
        bundle_path,
        seq_time_feat_attr=np.stack(bundle_seq_attrs, axis=0).astype(np.float32),
        spatial_attr=np.stack(bundle_sp_attrs, axis=0).astype(np.float32),
        seq_grad_x_input=np.stack(bundle_seq_gxi, axis=0).astype(np.float32),
        sample_weight=np.array(bundle_weights, dtype=np.float64),
        fold_id=np.array(bundle_folds),
        day=np.array(bundle_days),
        y_true=np.array(bundle_y, dtype=np.int8),
        cell_id=np.array(bundle_cells),
        time_bucket=np.array(bundle_ts),
        group_order=np.array(GROUP_ORDER),
    )

    # Save main JSON report
    report = {
        "protocol": "R3-10 Option B: Joint IG Faithfulness & Robustness across CY2025 Expanding-Window Models",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "is_causal": False,
        "parity_report": parity,
        "feature_groups": {
            gn: {"seq_idx": gd["seq_idx"], "n_spatial_voxels": len(gd["spatial_voxels"]), "label": gd["label"], "rationale": gd["rationale"]}
            for gn, gd in FEATURE_GROUPS.items()
        },
        "baselines": baseline_meta,
        "sampling": sampling_meta,
        "population_weighted_metrics": weighted_out,
        "stratified_unweighted_metrics": unweighted_out,
        "per_quarter_diagnostics": per_quarter,
        "hazard_diagnostics": hazard_diag,
        "spatial_center_vs_ring_abs_mean": {
            "ch01_center": round(float(rdf["sp_ch01_center_abs"].mean()), 5),
            "ch01_ring": round(float(rdf["sp_ch01_ring_abs"].mean()), 5),
            "ch2_prior_total": round(float(rdf["sp_ch2_total_abs"].mean()), 5),
        },
        "notes": {
            "sign_convention": "delta_z(g) = z(x) - z(x^(g<-b)); positive attribution A(g)>0 expects delta_z>0 (Comp+>0), negative A(g)<0 expects delta_z<0 (Comp-<0).",
            "branch_share_note": "Voxelwise L1 counts every (t,f) and (c,r,cc) voxel symmetrically; net L1 sums across T timesteps and 3x3 pixels before taking abs, so sign cancellation lowers net L1 relative to voxelwise L1.",
            "bootstrap_note": "1,000-resample day-cluster bootstrap captures intra-day spatial/3h correlation; multi-day synoptic weather persistence is NOT fully captured (descriptive 95% CIs only).",
            "interventional_note": "Mutually exclusive group replacement prevents within-group contradictions but breaks inter-group correlations (associational sensitivity proxy, NOT causal effect).",
        },
        "total_wall_sec": round(time.time() - t_start, 2),
    }
    out_json = metrics_dir / "ig_r3_10_validation.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("R3-10 Option B COMPLETE in %.1fs | saved %s", report["total_wall_sec"], out_json)
    return report


# ---------------------------------------------------------------------------
# Post-Audit Corrections (Zero Retraining, Preserves Bundle & Checkpoints)
# ---------------------------------------------------------------------------

def classify_baseline_direction(z_x: float, z_b: float, tol: float = 1e-4) -> str:
    """Classify baseline-relative output direction using explicit numerical tolerance."""
    diff = float(z_x - z_b)
    if diff > tol:
        return "above_baseline"
    if diff < -tol:
        return "below_baseline"
    return "at_baseline"


def compute_auc_experiments(
    model: SpatioTemporalCNNLSTMAttention,
    xs: np.ndarray,
    sp: np.ndarray,
    b_seq: np.ndarray,
    b_sp: np.ndarray,
    ig_scores_joint: np.ndarray,
    gxi_scores_joint: np.ndarray,
    mag_scores_joint: np.ndarray,
    rng: np.random.Generator,
    n_random_seeds: int = 5,
    eq_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Compute strictly separated Experiment A (signed) and Experiment B (unsigned) AUC metrics.

    Experiment A (signed-attribution descending ordering):
      Compares signed IG, signed Grad×Input, and 5-seed Random under identical masking budgets.
      Curves use raw baseline-relative logits:
          d_A(r) = z(x^(S_r <- b)) - z(b),   u_A(r) = z(b^(S_r <- x)) - z(b).
      NOTE: Negative raw d_A AUC may reflect overshoot below z(b) and is NOT universally "better".

    Experiment B (Unsigned attribution-magnitude ordering):
      Compares |IG|, |Grad×Input|, |x - b| magnitude, and 5-seed Random under identical masking budgets.
      Reports BOTH raw baseline-relative logit curves AND direction-independent distance curves:
          del_dist_B(r) = |z(x^(S_r <- b)) - z(x)|  (0 -> |z(x)-z(b)|),
          ins_dist_B(r) = |z(b^(S_r <- x)) - z(x)|  (|z(x)-z(b)| -> 0).
    """
    n_groups = len(GROUP_ORDER)
    frac_grid = np.linspace(0.0, 1.0, n_groups + 1)

    z_xb = _batched_logits(model, [xs, b_seq], [sp, b_sp])
    z_x, z_b = float(z_xb[0]), float(z_xb[1])
    direction = classify_baseline_direction(z_x, z_b, tol=eq_tol)

    rand_orders = [rng.permutation(n_groups).tolist() for _ in range(n_random_seeds)]

    exp_a_orders: Dict[str, List[int]] = {
        "ig": np.argsort(-np.asarray(ig_scores_joint, dtype=np.float64)).tolist(),
        "grad_x_input": np.argsort(-np.asarray(gxi_scores_joint, dtype=np.float64)).tolist(),
    }
    exp_b_orders: Dict[str, List[int]] = {
        "abs_ig": np.argsort(-np.abs(np.asarray(ig_scores_joint, dtype=np.float64))).tolist(),
        "abs_grad_x_input": np.argsort(-np.abs(np.asarray(gxi_scores_joint, dtype=np.float64))).tolist(),
        "abs_magnitude": np.argsort(-np.asarray(mag_scores_joint, dtype=np.float64)).tolist(),
    }
    for rs, rord in enumerate(rand_orders):
        exp_a_orders[f"random_{rs}"] = rord
        exp_b_orders[f"random_{rs}"] = rord

    def _eval_order_set(orders: Dict[str, List[int]]) -> Dict[str, Any]:
        names = list(orders.keys())
        d_seq_l, d_sp_l, i_seq_l, i_sp_l = [], [], [], []
        for oname in names:
            ord_idx = orders[oname]
            for step_k in range(1, n_groups):
                g_sub = [GROUP_ORDER[j] for j in ord_idx[:step_k]]
                ds, dp = _apply_group_mask(xs, sp, b_seq, b_sp, g_sub, mode="joint")
                d_seq_l.append(ds); d_sp_l.append(dp)
                is_, ip_ = _apply_group_mask(b_seq, b_sp, xs, sp, g_sub, mode="joint")
                i_seq_l.append(is_); i_sp_l.append(ip_)

        z_del_all = _batched_logits(model, d_seq_l, d_sp_l).reshape(len(names), n_groups - 1)
        z_ins_all = _batched_logits(model, i_seq_l, i_sp_l).reshape(len(names), n_groups - 1)

        out_curves_raw: Dict[str, Dict[str, np.ndarray]] = {}
        out_curves_dist: Dict[str, Dict[str, np.ndarray]] = {}
        out_auc_raw: Dict[str, Dict[str, float]] = {}
        out_auc_dist: Dict[str, Dict[str, float]] = {}

        for oi, oname in enumerate(names):
            z_del_full = np.concatenate([[z_x], z_del_all[oi], [z_b]])
            z_ins_full = np.concatenate([[z_b], z_ins_all[oi], [z_x]])
            d_rel = z_del_full - z_b
            u_rel = z_ins_full - z_b
            d_dist = np.abs(z_del_full - z_x)
            u_dist = np.abs(z_ins_full - z_x)
            out_curves_raw[oname] = {"del": d_rel, "ins": u_rel}
            out_curves_dist[oname] = {"del": d_dist, "ins": u_dist}
            out_auc_raw[oname] = {
                "del": float(np.trapezoid(d_rel, frac_grid)),
                "ins": float(np.trapezoid(u_rel, frac_grid)),
            }
            out_auc_dist[oname] = {
                "del": float(np.trapezoid(d_dist, frac_grid)),
                "ins": float(np.trapezoid(u_dist, frac_grid)),
            }
        return {
            "curves_raw": out_curves_raw,
            "curves_dist": out_curves_dist,
            "auc_raw": out_auc_raw,
            "auc_dist": out_auc_dist,
        }

    ea = _eval_order_set(exp_a_orders)
    eb = _eval_order_set(exp_b_orders)
    # Collapse 5 random seeds inside each experiment
    def _collapse_rand(res: Dict[str, Any]) -> None:
        rkeys = [f"random_{rs}" for rs in range(n_random_seeds)]
        for bucket in ("auc_raw", "auc_dist"):
            res[bucket]["random"] = {
                "del": float(np.mean([res[bucket][rk]["del"] for rk in rkeys])),
                "ins": float(np.mean([res[bucket][rk]["ins"] for rk in rkeys])),
            }
        for bucket in ("curves_raw", "curves_dist"):
            res[bucket]["random"] = {
                "del": np.mean([res[bucket][rk]["del"] for rk in rkeys], axis=0),
                "ins": np.mean([res[bucket][rk]["ins"] for rk in rkeys], axis=0),
            }

    _collapse_rand(ea)
    _collapse_rand(eb)

    return {
        "z_x": z_x,
        "z_b": z_b,
        "z_diff": z_x - z_b,
        "direction": direction,
        "exp_a_signed": ea,
        "exp_b_unsigned": eb,
        "masking_budget_steps": n_groups + 1,
        "n_random_seeds": n_random_seeds,
    }


def apply_r3_10_audit_corrections(
    cfg: Dict[str, Any] | None = None,
    n_boot: int = 1000,
    eq_tol: float = 1e-4,
) -> Dict[str, Any]:
    """Apply narrowly scoped post-audit corrections WITHOUT retraining or modifying ig_r3_10_bundle.npz.

    1. Replaces mixed signed/unsigned AUC comparison with separated Experiment A (signed) and
       Experiment B (unsigned), stratified by z(x)>z(b), z(x)<z(b), and |z(x)-z(b)|<=eq_tol.
    2. Updates sampling terminology to Hájek-weighted ratio estimates and records exact HT/Hájek/ESS diagnostics.
    3. Computes full-sample (n=400) conditional-baseline spatial voxelwise & net L1 shares from saved fold
       checkpoints alongside the full-sample primary shares and documents baseline sensitivity.
    """
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)

    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    metrics_dir = resolve_path(cfg, "metrics_dir")
    shap_dir = resolve_path(cfg, "shap_dir")
    models_root = resolve_path(cfg, "models_dir") / "ig_r3_10"

    val_path = metrics_dir / "ig_r3_10_validation.json"
    bundle_path = shap_dir / "ig_r3_10_bundle.npz"
    rep = json.loads(val_path.read_text(encoding="utf-8"))
    bundle = np.load(bundle_path, allow_pickle=False)

    # Recompute exact sampling weights & verify 400/400 identical sample IDs
    oot_all = pd.read_parquet(proc_dir / "seasonal_cv_oot_predictions.parquet")
    oot_all["time_bucket"] = pd.to_datetime(oot_all["time_bucket"])
    sampled_df, sampling_meta = stratified_sample_cy2025_oot(oot_all, n_per_quarter=100, seed=seed)
    assert (sampled_df["cell_id"].to_numpy(str) == bundle["cell_id"]).all(), "Sample cell_id mismatch!"
    assert (sampled_df["time_bucket"].astype(str).to_numpy() == bundle["time_bucket"]).all(), "Sample timestamp mismatch!"
    assert np.allclose(sampled_df["sample_weight"].to_numpy(float), bundle["sample_weight"], atol=1e-9), "Sample weight mismatch!"

    crashes_raw = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather_raw = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm_raw = pd.read_parquet(ext_dir / "osm_grid_features.parquet")
    seq_len = int(cfg["sequence"]["seq_len"])

    n_groups = len(GROUP_ORDER)
    frac_grid = np.linspace(0.0, 1.0, n_groups + 1)

    rows_rec: List[Dict[str, Any]] = []
    # Curve buckets: (experiment, method, direction, kind) -> list of arrays
    curve_buckets: Dict[Tuple[str, str, str, str], List[np.ndarray]] = {}
    sp_prim_vox: List[float] = []
    sp_prim_net: List[float] = []
    sp_cond_vox: List[float] = []
    sp_cond_net: List[float] = []

    b_seq_attr = bundle["seq_time_feat_attr"]
    b_sp_attr = bundle["spatial_attr"]

    for idx_f, spec in enumerate(DESIGN_C_FOLDS, start=1):
        fold_dir = models_root / f"fold_{idx_f}"
        ckpt = torch.load(fold_dir / "cnn_lstm_attn.pt", map_location="cpu", weights_only=False)
        ctx = joblib.load(fold_dir / "context.joblib")
        model = SpatioTemporalCNNLSTMAttention(**ckpt["model_kwargs"]).eval()
        model.load_state_dict(ckpt["state_dict"])

        fb = build_fold_panel_and_scaler(crashes_raw, weather_raw, osm_raw, cfg, spec)
        assert ctx["active_cells_hash"] == fb["active_cells_hash"]
        tensors = build_spatiotemporal_tensors(fb["panel"], fb["cell_meta"], fb["feature_cols"], fb["scaler"], seq_len=seq_len)
        bases = select_fold_baselines(fb["panel"], tensors, fb["scaler"], fb["feature_cols"])
        b_seq_p, b_sp_p = bases["primary"]["x_seq"], bases["primary"]["x_sp"]
        key2pos = {(str(c), pd.Timestamp(t)): i for i, (c, t) in enumerate(zip(tensors.cell_ids, tensors.timestamps))}

        f_idxs = np.where(bundle["fold_id"] == spec.fold_id)[0]
        for gi in f_idxs:
            cid = str(bundle["cell_id"][gi])
            ts = pd.Timestamp(str(bundle["time_bucket"][gi]))
            pos = key2pos[(cid, ts)]
            xs = tensors.X_seq[pos : pos + 1]
            sp = tensors.X_spatial[pos : pos + 1]

            # Exact saved primary IG attribution from untouched bundle
            a_seq_p = b_seq_attr[gi]
            a_sp_p = b_sp_attr[gi]
            gxi_seq, gxi_sp = _compute_grad_x_input(model, xs, sp, b_seq_p, b_sp_p)
            mag_seq = np.abs(xs[0] - b_seq_p[0])
            mag_sp = np.abs(sp[0] - b_sp_p[0])

            ig_e3 = _group_scores_from_attrs(a_seq_p, a_sp_p, mode="joint")
            gxi_e3 = _group_scores_from_attrs(gxi_seq, gxi_sp, mode="joint")
            mag_e3 = _group_scores_from_attrs(mag_seq, mag_sp, mode="joint")

            res_auc = compute_auc_experiments(
                model, xs, sp, b_seq_p, b_sp_p,
                ig_e3, gxi_e3, mag_e3, rng=rng, n_random_seeds=5, eq_tol=eq_tol,
            )
            direc = res_auc["direction"]

            # Store curves for all directions AND stratified by direction
            for dlabel in ("all", direc):
                for mname in ("ig", "grad_x_input", "random"):
                    curve_buckets.setdefault(("exp_a_signed", f"del_{mname}", dlabel, "raw_rel_logit"), []).append(res_auc["exp_a_signed"]["curves_raw"][mname]["del"])
                    curve_buckets.setdefault(("exp_a_signed", f"ins_{mname}", dlabel, "raw_rel_logit"), []).append(res_auc["exp_a_signed"]["curves_raw"][mname]["ins"])
                for mname in ("abs_ig", "abs_grad_x_input", "abs_magnitude", "random"):
                    curve_buckets.setdefault(("exp_b_unsigned", f"del_{mname}", dlabel, "raw_rel_logit"), []).append(res_auc["exp_b_unsigned"]["curves_raw"][mname]["del"])
                    curve_buckets.setdefault(("exp_b_unsigned", f"ins_{mname}", dlabel, "raw_rel_logit"), []).append(res_auc["exp_b_unsigned"]["curves_raw"][mname]["ins"])
                    curve_buckets.setdefault(("exp_b_unsigned", f"del_{mname}", dlabel, "abs_dist_to_orig"), []).append(res_auc["exp_b_unsigned"]["curves_dist"][mname]["del"])
                    curve_buckets.setdefault(("exp_b_unsigned", f"ins_{mname}", dlabel, "abs_dist_to_orig"), []).append(res_auc["exp_b_unsigned"]["curves_dist"][mname]["ins"])

            # Full-sample (n=400) primary & conditional spatial branch shares
            vp_s = float(np.abs(a_seq_p).sum()); vp_sp = float(np.abs(a_sp_p).sum())
            np_s = float(np.abs(a_seq_p.sum(axis=0)).sum()); np_sp = float(np.abs(a_sp_p.sum(axis=(1, 2))).sum())
            sp_prim_vox.append(100.0 * vp_sp / max(vp_s + vp_sp, 1e-12))
            sp_prim_net.append(100.0 * np_sp / max(np_s + np_sp, 1e-12))

            season = _season_of_month(ts.month)
            dark_flag = int(round(float(sampled_df.iloc[gi]["is_dark"])))
            cb = bases["conditional"][(season, dark_flag)]
            ig_c = compute_joint_integrated_gradients(model, xs, sp, cb["x_seq"], cb["x_sp"], steps=48)
            vc_s = float(np.abs(ig_c["seq_time_feat_attr"]).sum()); vc_sp = float(np.abs(ig_c["spatial_attr"]).sum())
            nc_s = float(np.abs(ig_c["seq_feat_attr"]).sum()); nc_sp = float(np.abs(ig_c["spatial_channel_attr"]).sum())
            sp_cond_vox.append(100.0 * vc_sp / max(vc_s + vc_sp, 1e-12))
            sp_cond_net.append(100.0 * nc_sp / max(nc_s + nc_sp, 1e-12))

            ea_r = res_auc["exp_a_signed"]["auc_raw"]
            eb_r = res_auc["exp_b_unsigned"]["auc_raw"]
            eb_d = res_auc["exp_b_unsigned"]["auc_dist"]
            rows_rec.append({
                "fold_id": spec.fold_id,
                "day": str(bundle["day"][gi]),
                "weight": float(bundle["sample_weight"][gi]),
                "direction": direc,
                "z_x": res_auc["z_x"],
                "z_b": res_auc["z_b"],
                "z_diff": res_auc["z_diff"],
                # Experiment A (Signed)
                "a_del_ig": ea_r["ig"]["del"],
                "a_del_gxi": ea_r["grad_x_input"]["del"],
                "a_del_rand": ea_r["random"]["del"],
                "a_del_ig_minus_gxi": ea_r["ig"]["del"] - ea_r["grad_x_input"]["del"],
                "a_del_ig_minus_rand": ea_r["ig"]["del"] - ea_r["random"]["del"],
                "a_ins_ig": ea_r["ig"]["ins"],
                "a_ins_gxi": ea_r["grad_x_input"]["ins"],
                "a_ins_rand": ea_r["random"]["ins"],
                "a_ins_ig_minus_gxi": ea_r["ig"]["ins"] - ea_r["grad_x_input"]["ins"],
                "a_ins_ig_minus_rand": ea_r["ig"]["ins"] - ea_r["random"]["ins"],
                # Experiment B (Unsigned — raw baseline-relative & direction-independent dist)
                "b_raw_del_abs_ig": eb_r["abs_ig"]["del"],
                "b_raw_del_abs_gxi": eb_r["abs_grad_x_input"]["del"],
                "b_raw_del_abs_mag": eb_r["abs_magnitude"]["del"],
                "b_raw_del_rand": eb_r["random"]["del"],
                "b_raw_ins_abs_ig": eb_r["abs_ig"]["ins"],
                "b_raw_ins_abs_gxi": eb_r["abs_grad_x_input"]["ins"],
                "b_raw_ins_abs_mag": eb_r["abs_magnitude"]["ins"],
                "b_raw_ins_rand": eb_r["random"]["ins"],
                "b_dist_del_abs_ig": eb_d["abs_ig"]["del"],
                "b_dist_del_abs_gxi": eb_d["abs_grad_x_input"]["del"],
                "b_dist_del_abs_mag": eb_d["abs_magnitude"]["del"],
                "b_dist_del_rand": eb_d["random"]["del"],
                "b_dist_del_abs_ig_minus_gxi": eb_d["abs_ig"]["del"] - eb_d["abs_grad_x_input"]["del"],
                "b_dist_del_abs_ig_minus_mag": eb_d["abs_ig"]["del"] - eb_d["abs_magnitude"]["del"],
                "b_dist_del_abs_ig_minus_rand": eb_d["abs_ig"]["del"] - eb_d["random"]["del"],
                "b_dist_ins_abs_ig": eb_d["abs_ig"]["ins"],
                "b_dist_ins_abs_gxi": eb_d["abs_grad_x_input"]["ins"],
                "b_dist_ins_abs_mag": eb_d["abs_magnitude"]["ins"],
                "b_dist_ins_abs_rand": eb_d["random"]["ins"],
                "b_dist_ins_abs_ig_minus_gxi": eb_d["abs_ig"]["ins"] - eb_d["abs_grad_x_input"]["ins"],
                "b_dist_ins_abs_ig_minus_mag": eb_d["abs_ig"]["ins"] - eb_d["abs_magnitude"]["ins"],
                "b_dist_ins_abs_ig_minus_rand": eb_d["abs_ig"]["ins"] - eb_d["random"]["ins"],
            })

    cdf = pd.DataFrame(rows_rec)

    def _summarize_block(sub: pd.DataFrame, cols: List[str]) -> Dict[str, Any]:
        w_s = sub["weight"].to_numpy(np.float64)
        d_s = sub["day"].to_numpy(str)
        out_b: Dict[str, Any] = {"n": int(len(sub))}
        if len(sub) == 0:
            return out_b
        out_b["hajek_weighted"] = {}
        out_b["unweighted"] = {}
        for col in cols:
            arr = sub[col].to_numpy(np.float64)
            pw, lw, hw = _day_cluster_bootstrap_ci(arr, d_s, weights=w_s, n_boot=n_boot, seed=seed)
            pu, lu, hu = _day_cluster_bootstrap_ci(arr, d_s, weights=None, n_boot=n_boot, seed=seed)
            out_b["hajek_weighted"][col] = {"estimate": pw, "ci95_low": lw, "ci95_high": hw}
            out_b["unweighted"][col] = {"estimate": pu, "ci95_low": lu, "ci95_high": hu}
        return out_b

    exp_a_cols = [
        "a_del_ig", "a_del_gxi", "a_del_rand", "a_del_ig_minus_gxi", "a_del_ig_minus_rand",
        "a_ins_ig", "a_ins_gxi", "a_ins_rand", "a_ins_ig_minus_gxi", "a_ins_ig_minus_rand",
    ]
    exp_b_cols = [
        "b_raw_del_abs_ig", "b_raw_del_abs_gxi", "b_raw_del_abs_mag", "b_raw_del_rand",
        "b_raw_ins_abs_ig", "b_raw_ins_abs_gxi", "b_raw_ins_abs_mag", "b_raw_ins_rand",
        "b_dist_del_abs_ig", "b_dist_del_abs_gxi", "b_dist_del_abs_mag", "b_dist_del_rand",
        "b_dist_del_abs_ig_minus_gxi", "b_dist_del_abs_ig_minus_mag", "b_dist_del_abs_ig_minus_rand",
        "b_dist_ins_abs_ig", "b_dist_ins_abs_gxi", "b_dist_ins_abs_mag", "b_dist_ins_abs_rand",
        "b_dist_ins_abs_ig_minus_gxi", "b_dist_ins_abs_ig_minus_mag", "b_dist_ins_abs_ig_minus_rand",
    ]

    dir_counts = {k: int((cdf["direction"] == k).sum()) for k in ("above_baseline", "below_baseline", "at_baseline")}
    exp_a_by_dir: Dict[str, Any] = {"all": _summarize_block(cdf, exp_a_cols)}
    exp_b_by_dir: Dict[str, Any] = {"all": _summarize_block(cdf, exp_b_cols)}
    for dk in ("above_baseline", "below_baseline", "at_baseline"):
        exp_a_by_dir[dk] = _summarize_block(cdf[cdf["direction"] == dk], exp_a_cols)
        exp_b_by_dir[dk] = _summarize_block(cdf[cdf["direction"] == dk], exp_b_cols)

    # Full-sample spatial baseline sensitivity summary
    w_all = bundle["sample_weight"].astype(np.float64)
    sp_prim_vox_arr = np.array(sp_prim_vox, dtype=np.float64)
    sp_prim_net_arr = np.array(sp_prim_net, dtype=np.float64)
    sp_cond_vox_arr = np.array(sp_cond_vox, dtype=np.float64)
    sp_cond_net_arr = np.array(sp_cond_net, dtype=np.float64)

    spatial_sens = {
        "n_full_sample": int(len(sp_prim_vox_arr)),
        "primary_baseline": {
            "voxelwise_l1_hajek_weighted_pct": round(_weighted_mean(sp_prim_vox_arr, w_all), 4),
            "voxelwise_l1_unweighted_pct": round(float(sp_prim_vox_arr.mean()), 4),
            "net_feature_channel_l1_hajek_weighted_pct": round(_weighted_mean(sp_prim_net_arr, w_all), 4),
            "net_feature_channel_l1_unweighted_pct": round(float(sp_prim_net_arr.mean()), 4),
        },
        "conditional_season_dark_baseline": {
            "voxelwise_l1_hajek_weighted_pct": round(_weighted_mean(sp_cond_vox_arr, w_all), 4),
            "voxelwise_l1_unweighted_pct": round(float(sp_cond_vox_arr.mean()), 4),
            "net_feature_channel_l1_hajek_weighted_pct": round(_weighted_mean(sp_cond_net_arr, w_all), 4),
            "net_feature_channel_l1_unweighted_pct": round(float(sp_cond_net_arr.mean()), 4),
        },
        "audit_40_sample_subset_reference": {
            "note": "Earlier independent 40-sample audit (10/fold, unweighted voxelwise L1) yielded 2.20% (primary) vs 3.21% (conditional); NOT directly comparable to full-sample weighted figures above.",
            "primary_voxelwise_pct": 2.20,
            "conditional_voxelwise_pct": 3.21,
        },
        "e2_full_spatial_mask_logit_shift_preserved": rep["population_weighted_metrics"]["e2_all_sp_logit_shift"],
        "interpretation": (
            "Low spatial attribution share does NOT prove the spatial branch is useless. "
            "Branch attribution share depends on the trained model, input pair, reference baseline, "
            "and aggregation definition (voxelwise L1 vs net-per-feature/channel L1)."
        ),
    }

    # Write separated Experiment A & Experiment B curves CSV
    curve_rows: List[Dict[str, Any]] = []
    for (exp_name, ckey, dlabel, kind), arrs in sorted(curve_buckets.items()):
        mat = np.stack(arrs, axis=0)
        mean_c = mat.mean(axis=0)
        for fi, fr in enumerate(frac_grid):
            curve_rows.append({
                "experiment": exp_name,
                "curve": ckey,
                "direction": dlabel,
                "scale": kind,
                "fraction": round(float(fr), 4),
                "mean_value": round(float(mean_c[fi]), 5),
                "n_curves": int(mat.shape[0]),
            })
    pd.DataFrame(curve_rows).to_csv(metrics_dir / "ig_r3_10_curves.csv", index=False)

    # Update validation JSON cleanly with explicit Hájek terminology & separated experiments
    rep["sampling"] = sampling_meta
    rep["auc_tolerance_eq"] = eq_tol
    rep["baseline_direction_counts"] = dir_counts
    rep["experiment_a_signed_auc"] = {
        "description": "signed-attribution descending ordering (IG, Grad×Input, 5-seed Random) under identical masking budgets (k=0..8).",
        "equations": {
            "del_curve": "d_A(r) = z(x^(S_r <- b)) - z(b)",
            "ins_curve": "u_A(r) = z(b^(S_r <- x)) - z(b)",
        },
        "interpretation_warning": (
            "Negative raw baseline-relative deletion AUC may reflect overshoot below z(b) after removing risk-increasing "
            "groups — NOT an automatically superior normalized metric. Interpret separately for z(x)>z(b) vs z(x)<z(b)."
        ),
        "results": exp_a_by_dir,
    }
    rep["experiment_b_unsigned_auc"] = {
        "description": "Unsigned attribution-magnitude ordering (|IG|, |Grad×Input|, |x-b|, 5-seed Random) under identical masking budgets (k=0..8). Never combined with Experiment A.",
        "equations": {
            "raw_del_curve": "d_B(r) = z(x^(S_r <- b)) - z(b)",
            "raw_ins_curve": "u_B(r) = z(b^(S_r <- x)) - z(b)",
            "dist_del_curve": "|z(x^(S_r <- b)) - z(x)|  (higher = larger movement away from original output)",
            "dist_ins_curve": "|z(b^(S_r <- x)) - z(x)|  (lower = closer recovery to original output)",
        },
        "results": exp_b_by_dir,
    }
    # Rename / explicitly clarify legacy mixed block inside top-level JSON so nobody mistakes mag vs signed IG
    if "population_weighted_metrics" in rep:
        rep["hajek_weighted_ratio_metrics"] = rep.pop("population_weighted_metrics")
        for legacy_k in ("del_auc_mag", "ins_auc_mag"):
            rep["hajek_weighted_ratio_metrics"].pop(legacy_k, None)
    if "stratified_unweighted_metrics" in rep:
        for legacy_k in ("del_auc_mag", "ins_auc_mag"):
            rep["stratified_unweighted_metrics"].pop(legacy_k, None)

    rep["spatial_baseline_sensitivity"] = spatial_sens
    rep["notes"]["weighting_terminology"] = (
        "All weighted headline metrics are Hájek-weighted ratio estimates (not strictly design-unbiased "
        "Horvitz–Thompson estimates); finite-sample ratio bias and Kish ESS reduction apply."
    )
    rep["notes"]["deprecated_auc_note"] = (
        "Legacy mixed signed-vs-unsigned `del_auc_mag`/`ins_auc_mag` removed from top-level headline metrics; "
        "use `experiment_a_signed_auc` (signed IG, GxI, Random) and `experiment_b_unsigned_auc` (|IG|, |GxI|, |x-b|, Random) separately."
    )
    rep["notes"]["optional_ci_limitation"] = (
        "All headline metrics and Experiment A/B summaries carry 1,000-resample day-cluster bootstrap 95% CIs; "
        "per-quarter and hazard-slice diagnostics remain descriptive point summaries without separate CIs."
    )
    rep["audit_corrections_applied_utc"] = datetime.now(timezone.utc).isoformat()
    val_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    LOGGER.info("Applied R3-10 audit corrections (zero retraining, bundle preserved) -> %s", val_path)
    return rep


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run R3-10 Option B Joint IG faithfulness & robustness evaluation.")
    parser.add_argument("--skip-retrain", action="store_true", help="Reuse verified fold checkpoints under outputs/models/ig_r3_10/.")
    parser.add_argument("--apply-audit-corrections", action="store_true", help="Apply post-audit Experiment A/B, Hájek/ESS & spatial sensitivity updates without retraining or overwriting bundle.")
    parser.add_argument("--n-per-quarter", type=int, default=100)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()
    if args.apply_audit_corrections:
        apply_r3_10_audit_corrections(n_boot=args.n_boot)
    else:
        run_r3_10_evaluation(retrain_fold_models=not args.skip_retrain, n_per_quarter=args.n_per_quarter, n_boot=args.n_boot)
