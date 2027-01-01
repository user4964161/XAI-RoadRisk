"""R3-02 Design C: 4-Fold Expanding-Window Seasonal Cross-Validation Pipeline.

Strictly implements the approved Final Implementation Specification without touching
existing production checkpoints, single-split (70/15/15) metrics, or dashboard predictions:
- Zero-bucket purge between adjacent splits (non-overlapping half-open [t, t+3h) targets;
  historical observations from preceding splits remain available strictly as causal context).
- 4 expanding-window folds covering all 12 months of CY2025 out-of-time:
    F1 (Q1-25): Train 2024-01-02..2024-09-30 | Val Oct 1..Nov 15 | Cal-fit Nov 16..Dec 8 | Thr-sel Dec 9..Dec 31 | Test Jan 1..Mar 31 2025
    F2 (Q2-25): Train 2024-01-02..2024-12-31 | Val Jan 1..Feb 15 | Cal-fit Feb 16..Mar 9 | Thr-sel Mar 10..Mar 31 | Test Apr 1..Jun 30 2025
    F3 (Q3-25): Train 2024-01-02..2025-03-31 | Val Apr 1..May 15 | Cal-fit May 16..Jun 7 | Thr-sel Jun 8..Jun 30 | Test Jul 1..Sep 30 2025
    F4 (Q4-25): Train 2024-01-02..2025-06-30 | Val Jul 1..Aug 15 | Cal-fit Aug 16..Sep 7 | Thr-sel Sep 8..Sep 30 | Test Oct 1..Dec 31 2025
- Fold-local preprocessing rebuilt independently from raw data per fold: active-cell selection,
  OSM/train-crash metadata fallbacks, is_arterial_hub quantiles, historical priors, StandardScaler,
  8-neighbor lag features, and 3x3 spatial CNN patches.
- Strict 5-role separation: Train / Val (early stopping) / Cal-fit (Platt fit) / Thr-sel (frozen F1
  thresholds) / Test (untouched out-of-time evaluation). Zero test-set tuning.
- All 5 models aligned on the exact same sequence-aligned Train rows (skipping first 7 steps/cell).
- Preserves BOTH raw and calibrated predictions for every model.
- Saves exclusively to dedicated seasonal_cv artifact paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.data.preprocess import _assign_grid_cells, _derive_cell_name, _estimate_chicago_is_dark
from src.data.validate import audit_no_leakage, validate_panel_features
from src.features.sequences import build_spatiotemporal_tensors
from src.models.baselines import (
    HistoricalFrequencyBaseline,
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
)
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.models.metrics import compute_classification_metrics, compute_ece, find_best_f1_threshold
from src.models.train import _predict_torch_batched, _train_torch_model, set_seed
from src.utils.config import get_device, load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

MODEL_SPECS = [
    ("Historical Frequency", "hist"),
    ("Logistic Regression", "lr"),
    ("Random Forest", "rf"),
    ("XGBoost", "xgb"),
    ("CNN-LSTM-Attention", "dl"),
]


@dataclass(frozen=True)
class FoldSpec:
    """Inclusive timestamp boundaries for one expanding-window seasonal CV fold."""

    fold_id: str
    quarter_label: str
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    cal_fit_start: str
    cal_fit_end: str
    thr_sel_start: str
    thr_sel_end: str
    test_start: str
    test_end: str


DESIGN_C_FOLDS: Tuple[FoldSpec, ...] = (
    FoldSpec(
        fold_id="F1",
        quarter_label="Q1-2025",
        train_start="2024-01-02 00:00:00",
        train_end="2024-09-30 21:00:00",
        val_start="2024-10-01 00:00:00",
        val_end="2024-11-15 21:00:00",
        cal_fit_start="2024-11-16 00:00:00",
        cal_fit_end="2024-12-08 21:00:00",
        thr_sel_start="2024-12-09 00:00:00",
        thr_sel_end="2024-12-31 21:00:00",
        test_start="2025-01-01 00:00:00",
        test_end="2025-03-31 21:00:00",
    ),
    FoldSpec(
        fold_id="F2",
        quarter_label="Q2-2025",
        train_start="2024-01-02 00:00:00",
        train_end="2024-12-31 21:00:00",
        val_start="2025-01-01 00:00:00",
        val_end="2025-02-15 21:00:00",
        cal_fit_start="2025-02-16 00:00:00",
        cal_fit_end="2025-03-09 21:00:00",
        thr_sel_start="2025-03-10 00:00:00",
        thr_sel_end="2025-03-31 21:00:00",
        test_start="2025-04-01 00:00:00",
        test_end="2025-06-30 21:00:00",
    ),
    FoldSpec(
        fold_id="F3",
        quarter_label="Q3-2025",
        train_start="2024-01-02 00:00:00",
        train_end="2025-03-31 21:00:00",
        val_start="2025-04-01 00:00:00",
        val_end="2025-05-15 21:00:00",
        cal_fit_start="2025-05-16 00:00:00",
        cal_fit_end="2025-06-07 21:00:00",
        thr_sel_start="2025-06-08 00:00:00",
        thr_sel_end="2025-06-30 21:00:00",
        test_start="2025-07-01 00:00:00",
        test_end="2025-09-30 21:00:00",
    ),
    FoldSpec(
        fold_id="F4",
        quarter_label="Q4-2025",
        train_start="2024-01-02 00:00:00",
        train_end="2025-06-30 21:00:00",
        val_start="2025-07-01 00:00:00",
        val_end="2025-08-15 21:00:00",
        cal_fit_start="2025-08-16 00:00:00",
        cal_fit_end="2025-09-07 21:00:00",
        thr_sel_start="2025-09-08 00:00:00",
        thr_sel_end="2025-09-30 21:00:00",
        test_start="2025-10-01 00:00:00",
        test_end="2025-12-31 21:00:00",
    ),
)


def _verify_fold_boundaries(spec: FoldSpec, bucket_h: int = 3) -> None:
    """Assert exact zero-bucket purge (3h touch gaps) and non-overlapping chronological order."""
    delta = pd.Timedelta(hours=bucket_h)
    tr0, tr1 = pd.Timestamp(spec.train_start), pd.Timestamp(spec.train_end)
    va0, va1 = pd.Timestamp(spec.val_start), pd.Timestamp(spec.val_end)
    cf0, cf1 = pd.Timestamp(spec.cal_fit_start), pd.Timestamp(spec.cal_fit_end)
    th0, th1 = pd.Timestamp(spec.thr_sel_start), pd.Timestamp(spec.thr_sel_end)
    te0, te1 = pd.Timestamp(spec.test_start), pd.Timestamp(spec.test_end)

    for lbl, a, b in [("train", tr0, tr1), ("val", va0, va1), ("cal_fit", cf0, cf1), ("thr_sel", th0, th1), ("test", te0, te1)]:
        if not (a < b):
            raise ValueError(f"{spec.fold_id} invalid {lbl} range: {a}..{b}")

    expected_touches = [
        ("train->val", tr1, va0),
        ("val->cal_fit", va1, cf0),
        ("cal_fit->thr_sel", cf1, th0),
        ("thr_sel->test", th1, te0),
    ]
    for name, prev_end, next_start in expected_touches:
        if next_start - prev_end != delta:
            raise ValueError(f"{spec.fold_id} boundary {name} gap is {next_start - prev_end}, expected {delta}")


def _assign_role(ts: pd.Timestamp, spec: FoldSpec) -> str:
    if ts <= pd.Timestamp(spec.train_end):
        return "train"
    if ts <= pd.Timestamp(spec.val_end):
        return "val"
    if ts <= pd.Timestamp(spec.cal_fit_end):
        return "cal_fit"
    if ts <= pd.Timestamp(spec.thr_sel_end):
        return "thr_sel"
    return "test"


def build_fold_panel_and_scaler(
    crashes_raw: pd.DataFrame,
    weather_raw: pd.DataFrame,
    osm_raw: pd.DataFrame,
    cfg: Dict[str, Any],
    spec: FoldSpec,
) -> Dict[str, Any]:
    """Rebuild a completely fold-local feature panel, cell_meta, scaler, and audit metadata.

    Every fitted decision (active cells, crash speed/name fallbacks, is_arterial_hub quantiles,
    historical priors, StandardScaler) uses strictly `time_bucket <= spec.train_end`.
    Lagged crash/weather context remains causally available across the fold timeline (`< t`).
    """
    data_cfg = cfg["data"]
    bbox = data_cfg["bbox"]
    lat_step = float(data_cfg["grid_lat_step"])
    lon_step = float(data_cfg["grid_lon_step"])
    bucket_h = int(data_cfg["time_bucket_hours"])
    min_crashes = int(data_cfg["min_cell_crashes"])
    seq_len = int(cfg["sequence"]["seq_len"])

    _verify_fold_boundaries(spec, bucket_h=bucket_h)
    train_end_ts = pd.Timestamp(spec.train_end)
    test_end_ts = pd.Timestamp(spec.test_end)

    # Full chronological time axis starting at raw start_date (for warmup lag/weather context)
    t_min = pd.to_datetime(data_cfg["start_date"]).floor(f"{bucket_h}h")
    all_times = pd.date_range(t_min, test_end_ts, freq=f"{bucket_h}h")

    crashes = _assign_grid_cells(crashes_raw, bbox, lat_step, lon_step)
    crashes["time_bucket"] = pd.to_datetime(crashes["crash_date"]).dt.floor(f"{bucket_h}h")
    max_r = int(np.floor((bbox["lat_max"] - bbox["lat_min"]) / lat_step))
    max_c = int(np.floor((bbox["lon_max"] - bbox["lon_min"]) / lon_step))
    crashes = crashes[
        crashes["grid_r"].between(0, max_r)
        & crashes["grid_c"].between(0, max_c)
        & (crashes["time_bucket"] <= test_end_ts)
    ].copy()

    # Fold-local active-cell selection strictly from TRAIN period only
    train_crashes = crashes[crashes["time_bucket"] <= train_end_ts].copy()
    train_cell_counts = train_crashes.groupby("cell_id").size()
    active_cells = sorted(train_cell_counts[train_cell_counts >= min_crashes].index.tolist())
    if not active_cells:
        raise RuntimeError(f"{spec.fold_id}: zero active cells qualified under train_end={train_end_ts}")
    assert int(train_cell_counts.loc[active_cells].min()) >= min_crashes

    crashes = crashes[crashes["cell_id"].isin(active_cells)].copy()
    train_crashes = train_crashes[train_crashes["cell_id"].isin(active_cells)].copy()

    bucket_counts = (
        crashes.groupby(["cell_id", "time_bucket"]).size().rename("crash_count").reset_index()
    )

    # Strictly lagged weather (+3h) — weather_obs_max_ts < time_bucket guaranteed
    weather = weather_raw.copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    weather = weather[weather["timestamp"] <= test_end_ts].copy()
    weather["obs_bucket"] = weather["timestamp"].dt.floor(f"{bucket_h}h")
    weather_agg = (
        weather.groupby("obs_bucket")
        .agg(
            weather_obs_max_ts=("timestamp", "max"),
            temperature_c=("temperature_c", "mean"),
            rain_mm=("rain_mm", "sum"),
            precipitation_mm=("precipitation_mm", "sum"),
            snowfall_cm=("snowfall_cm", "sum"),
            visibility_m=("visibility_m", "min"),
            wind_speed_kmh=("wind_speed_kmh", "max"),
            humidity_pct=("humidity_pct", "mean"),
            cloud_cover_pct=("cloud_cover_pct", "mean"),
            weather_code=("weather_code", "max"),
        )
        .reset_index()
    )
    weather_agg["time_bucket"] = weather_agg["obs_bucket"] + pd.Timedelta(hours=bucket_h)
    weather_agg = weather_agg.drop(columns=["obs_bucket"])

    # Record clipped rainfall spikes (>35 mm/3h) transparently
    clipped_events: List[Dict[str, Any]] = []
    spike_rows = weather_agg[
        (weather_agg["time_bucket"] >= pd.Timestamp(spec.train_start))
        & (weather_agg["time_bucket"] <= test_end_ts)
        & ((weather_agg["rain_mm"] > 35.0) | (weather_agg["precipitation_mm"] > 35.0))
    ].sort_values("time_bucket")
    for _, sr in spike_rows.iterrows():
        tb = pd.Timestamp(sr["time_bucket"])
        clipped_events.append(
            {
                "served_time_bucket": str(tb),
                "weather_obs_max_ts": str(sr["weather_obs_max_ts"]),
                "raw_rain_mm": round(float(sr["rain_mm"]), 2),
                "raw_precip_mm": round(float(sr["precipitation_mm"]), 2),
                "clipped_to_mm": 35.0,
                "role": _assign_role(tb, spec),
            }
        )

    # Dense fold panel
    idx = pd.MultiIndex.from_product([active_cells, all_times], names=["cell_id", "time_bucket"])
    panel = pd.DataFrame(index=idx).reset_index()
    panel = panel.merge(bucket_counts, on=["cell_id", "time_bucket"], how="left")
    panel["crash_count"] = panel["crash_count"].fillna(0).astype(np.float32)
    panel["target"] = (panel["crash_count"] >= 1).astype(np.int8)

    rc_split = panel["cell_id"].str.split("_", expand=True).astype(int)
    panel["grid_r"] = rc_split[0]
    panel["grid_c"] = rc_split[1]
    panel["lat_center"] = bbox["lat_min"] + (panel["grid_r"] + 0.5) * lat_step
    panel["lon_center"] = bbox["lon_min"] + (panel["grid_c"] + 0.5) * lon_step
    panel["cell_lat_norm"] = (panel["lat_center"] - bbox["lat_min"]) / max(bbox["lat_max"] - bbox["lat_min"], 1e-6)
    panel["cell_lon_norm"] = (panel["lon_center"] - bbox["lon_min"]) / max(bbox["lon_max"] - bbox["lon_min"], 1e-6)

    # Fold-local train-only cell metadata fallbacks & quantiles
    cell_speed = (
        train_crashes[train_crashes["posted_speed_limit"].between(5, 75)]
        .groupby("cell_id")["posted_speed_limit"]
        .mean()
        .mul(1.60934)
        .rename("crash_avg_speed_kmh")
    )
    cell_names = train_crashes.groupby("cell_id")["street_name"].apply(lambda s: _derive_cell_name(s, 0, 0)).rename("road_name")
    cell_totals = train_crashes.groupby("cell_id").size().rename("total_crashes")

    cell_meta = (
        pd.DataFrame({"cell_id": active_cells})
        .merge(
            osm_raw[["cell_id", "road_density", "intersection_count", "traffic_signal_count", "major_road_ratio", "osm_avg_speed_kmh", "road_length_km"]],
            on="cell_id",
            how="left",
        )
        .merge(cell_speed, on="cell_id", how="left")
        .merge(cell_names, on="cell_id", how="left")
        .merge(cell_totals, on="cell_id", how="left")
    )
    rc_m = cell_meta["cell_id"].str.split("_", expand=True).astype(int)
    cell_meta["grid_r"] = rc_m[0]
    cell_meta["grid_c"] = rc_m[1]
    cell_meta["lat_center"] = bbox["lat_min"] + (cell_meta["grid_r"] + 0.5) * lat_step
    cell_meta["lon_center"] = bbox["lon_min"] + (cell_meta["grid_c"] + 0.5) * lon_step
    cell_meta["avg_speed_limit"] = cell_meta["osm_avg_speed_kmh"].fillna(cell_meta["crash_avg_speed_kmh"]).fillna(48.0).clip(20.0, 110.0)
    for col in ["road_density", "intersection_count", "traffic_signal_count", "major_road_ratio", "road_length_km"]:
        cell_meta[col] = cell_meta[col].fillna(cell_meta[col].median() if cell_meta[col].notna().any() else 0.0)
    cell_meta["is_arterial_hub"] = (
        (cell_meta["intersection_count"] >= cell_meta["intersection_count"].quantile(0.75))
        & (cell_meta["major_road_ratio"] >= cell_meta["major_road_ratio"].quantile(0.50))
    ).astype(float)

    perm_static_cols = ["cell_id", "road_density", "intersection_count", "traffic_signal_count", "avg_speed_limit", "major_road_ratio", "is_arterial_hub"]
    panel = panel.merge(cell_meta[perm_static_cols], on="cell_id", how="left")

    # Fold-local train-only historical priors
    train_mask_full = panel["time_bucket"] <= train_end_ts
    panel["hour"] = panel["time_bucket"].dt.hour
    panel["dow"] = panel["time_bucket"].dt.dayofweek

    train_cell_rate = panel.loc[train_mask_full].groupby("cell_id")["target"].mean().rename("hist_cell_crash_rate")
    global_train_rate = float(panel.loc[train_mask_full, "target"].mean())
    train_cell_hour_rate = panel.loc[train_mask_full].groupby(["cell_id", "hour"])["target"].mean().rename("hist_cell_hour_rate")

    cell_meta = cell_meta.merge(train_cell_rate, on="cell_id", how="left")
    cell_meta["hist_cell_crash_rate"] = cell_meta["hist_cell_crash_rate"].fillna(global_train_rate)

    panel = panel.merge(train_cell_rate, on="cell_id", how="left")
    panel["hist_cell_crash_rate"] = panel["hist_cell_crash_rate"].fillna(global_train_rate)
    panel = panel.merge(train_cell_hour_rate, on=["cell_id", "hour"], how="left")
    panel["hist_cell_hour_rate"] = panel["hist_cell_hour_rate"].fillna(panel["hist_cell_crash_rate"])

    # Merge strictly lagged weather with forward-fill ONLY
    panel = panel.merge(weather_agg, on="time_bucket", how="left")
    weather_cols = ["temperature_c", "rain_mm", "precipitation_mm", "snowfall_cm", "visibility_m", "wind_speed_kmh", "humidity_pct", "cloud_cover_pct", "weather_code"]
    panel["weather_obs_max_ts"] = panel["weather_obs_max_ts"].ffill()
    for wcol in weather_cols:
        panel[wcol] = panel[wcol].ffill()
    panel["rain_mm"] = panel["rain_mm"].clip(lower=0.0, upper=35.0)
    panel["precipitation_mm"] = panel["precipitation_mm"].clip(lower=0.0, upper=35.0)

    panel["is_dark"] = _estimate_chicago_is_dark(panel["time_bucket"])
    panel["is_freezing"] = (panel["temperature_c"] <= 0.5).astype(float)
    panel["is_wet_or_icy"] = (
        (panel["rain_mm"] > 0.2)
        | (panel["snowfall_cm"] > 0.05)
        | ((panel["precipitation_mm"] > 0.1) & (panel["temperature_c"] <= 1.0))
    ).astype(float)

    panel["hour_sin"] = np.sin(2.0 * np.pi * panel["hour"] / 24.0)
    panel["hour_cos"] = np.cos(2.0 * np.pi * panel["hour"] / 24.0)
    panel["dow_sin"] = np.sin(2.0 * np.pi * panel["dow"] / 7.0)
    panel["dow_cos"] = np.cos(2.0 * np.pi * panel["dow"] / 7.0)
    panel["is_weekend"] = (panel["dow"] >= 5).astype(float)
    panel["is_rush_hour"] = (((panel["hour"].isin([6, 9, 15, 18])) & (panel["dow"] < 5))).astype(float)

    # Strictly shifted per-cell lags & rolling sums
    panel = panel.sort_values(["cell_id", "time_bucket"]).reset_index(drop=True)
    grp = panel.groupby("cell_id")["crash_count"]
    panel["lag_crash_1"] = grp.shift(1).fillna(0.0)
    panel["lag_crash_2"] = grp.shift(2).fillna(0.0)
    panel["lag_crash_4"] = grp.shift(4).fillna(0.0)
    panel["lag_crash_8"] = grp.shift(8).fillna(0.0)
    panel["rolling_crash_4"] = panel.groupby("cell_id")["lag_crash_1"].transform(lambda s: s.rolling(4, min_periods=1).sum()).fillna(0.0)
    panel["rolling_crash_8"] = panel.groupby("cell_id")["lag_crash_1"].transform(lambda s: s.rolling(8, min_periods=1).sum()).fillna(0.0)

    # Fold-local 8-neighbor lag features over ONLY this fold's active_cells
    pivot_lag1 = panel.pivot(index="time_bucket", columns="cell_id", values="lag_crash_1").fillna(0.0)
    pivot_roll4 = panel.pivot(index="time_bucket", columns="cell_id", values="rolling_crash_4").fillna(0.0)
    cell_rc = cell_meta.set_index("cell_id")[["grid_r", "grid_c"]].to_dict("index")
    rc_to_cell = {(int(v["grid_r"]), int(v["grid_c"])): k for k, v in cell_rc.items()}

    nbr_lag1_vals = np.zeros_like(pivot_lag1.to_numpy(dtype=np.float32))
    nbr_roll4_vals = np.zeros_like(pivot_roll4.to_numpy(dtype=np.float32))
    col_to_idx = {cid: i for i, cid in enumerate(pivot_lag1.columns)}
    p_lag1_np = pivot_lag1.to_numpy(dtype=np.float32)
    p_roll4_np = pivot_roll4.to_numpy(dtype=np.float32)

    for cid, i in col_to_idx.items():
        r, c = int(cell_rc[cid]["grid_r"]), int(cell_rc[cid]["grid_c"])
        nbrs = [
            col_to_idx[rc_to_cell[(r + dr, c + dc)]]
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if (dr != 0 or dc != 0) and (r + dr, c + dc) in rc_to_cell
        ]
        if nbrs:
            nbr_lag1_vals[:, i] = p_lag1_np[:, nbrs].mean(axis=1)
            nbr_roll4_vals[:, i] = p_roll4_np[:, nbrs].mean(axis=1)

    nbr_lag1_df = pd.DataFrame(nbr_lag1_vals, index=pivot_lag1.index, columns=pivot_lag1.columns).stack().rename("neighbor_lag_crash_1")
    nbr_roll4_df = pd.DataFrame(nbr_roll4_vals, index=pivot_roll4.index, columns=pivot_roll4.columns).stack().rename("neighbor_rolling_4")
    nbr_df = pd.concat([nbr_lag1_df, nbr_roll4_df], axis=1).reset_index()
    panel = panel.merge(nbr_df, on=["time_bucket", "cell_id"], how="left")
    panel["neighbor_lag_crash_1"] = panel["neighbor_lag_crash_1"].fillna(0.0)
    panel["neighbor_rolling_4"] = panel["neighbor_rolling_4"].fillna(0.0)

    # Drop initial warmup (2024-01-01, first seq_len buckets)
    warmup_cutoff = all_times[seq_len]
    assert warmup_cutoff == pd.Timestamp(spec.train_start), f"Unexpected warmup_cutoff {warmup_cutoff} vs {spec.train_start}"
    panel = panel[panel["time_bucket"] >= warmup_cutoff].sort_values(["time_bucket", "cell_id"]).reset_index(drop=True)

    # Assign 5 strictly disjoint chronological roles
    ts = panel["time_bucket"]
    panel["split"] = np.where(
        ts <= pd.Timestamp(spec.train_end),
        "train",
        np.where(
            ts <= pd.Timestamp(spec.val_end),
            "val",
            np.where(
                ts <= pd.Timestamp(spec.cal_fit_end),
                "cal_fit",
                np.where(ts <= pd.Timestamp(spec.thr_sel_end), "thr_sel", "test"),
            ),
        ),
    )

    # Strict causality & leakage assertions
    if panel["weather_obs_max_ts"].isna().any():
        raise RuntimeError(f"{spec.fold_id}: missing weather_obs_max_ts after warmup drop")
    if not bool((panel["weather_obs_max_ts"] < panel["time_bucket"]).all()):
        raise RuntimeError(f"{spec.fold_id}: weather causality violated!")
    assert panel.loc[panel["split"] == "train", "time_bucket"].max() < panel.loc[panel["split"] == "val", "time_bucket"].min()
    assert panel.loc[panel["split"] == "val", "time_bucket"].max() < panel.loc[panel["split"] == "cal_fit", "time_bucket"].min()
    assert panel.loc[panel["split"] == "cal_fit", "time_bucket"].max() < panel.loc[panel["split"] == "thr_sel", "time_bucket"].min()
    assert panel.loc[panel["split"] == "thr_sel", "time_bucket"].max() < panel.loc[panel["split"] == "test", "time_bucket"].min()

    perm_features: List[str] = list(cfg["features"]["permanent"])
    prior_features: List[str] = list(cfg["features"].get("spatiotemporal_priors", []))
    temp_features: List[str] = list(cfg["features"]["temporary"])
    feature_cols: List[str] = perm_features + prior_features + temp_features

    leak_report = audit_no_leakage(
        feature_cols,
        panel.loc[panel["split"] == "train", "time_bucket"].max(),
        panel.loc[panel["split"] == "val", "time_bucket"].min(),
        panel.loc[panel["split"] == "test", "time_bucket"].min(),
    )
    if not leak_report.passed:
        raise RuntimeError(f"{spec.fold_id}: leakage audit FAILED: {leak_report.messages}")
    panel_report = validate_panel_features(panel, feature_cols)
    if not panel_report.passed:
        raise RuntimeError(f"{spec.fold_id}: panel validation FAILED: {panel_report.messages}")

    # Fold-local StandardScaler fit strictly on train split only
    scaler = StandardScaler()
    tr_idx = panel["split"] == "train"
    scaler.fit(panel.loc[tr_idx, feature_cols].to_numpy(dtype=np.float32))

    active_hash = hashlib.sha256(",".join(active_cells).encode("utf-8")).hexdigest()[:16]
    return {
        "panel": panel,
        "cell_meta": cell_meta,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "active_cells": active_cells,
        "active_cells_hash": active_hash,
        "clipped_rainfall_events": clipped_events,
    }


def _fit_platt(cal_fit_probs: np.ndarray, y_cal_fit: np.ndarray) -> Any:
    """Fit 2-parameter Platt scaling strictly on the dedicated Cal-fit subset."""
    from sklearn.linear_model import LogisticRegression

    def _logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)

    cal = LogisticRegression(C=1.0)
    cal.fit(_logit(cal_fit_probs), y_cal_fit.astype(int))
    return cal


def _apply_platt(cal: Any, probs: np.ndarray) -> np.ndarray:
    pc = np.clip(probs, 1e-5, 1.0 - 1e-5)
    logits = np.log(pc / (1.0 - pc)).reshape(-1, 1)
    return cal.predict_proba(logits)[:, 1].astype(np.float32)


def _eval_slice(y: np.ndarray, p_raw: np.ndarray, p_cal: np.ndarray, thr_raw: float, thr_cal: float) -> Dict[str, Any]:
    y_i = np.asarray(y, dtype=int)
    m_raw = compute_classification_metrics(y_i, p_raw, threshold=thr_raw)
    m_cal = compute_classification_metrics(y_i, p_cal, threshold=thr_cal)
    return {
        "n_rows": int(len(y_i)),
        "n_pos": int(y_i.sum()),
        "pos_rate": round(float(y_i.mean()), 5),
        "pr_auc": m_raw["pr_auc"],
        "roc_auc": m_raw["roc_auc"],
        "pr_auc_cal": m_cal["pr_auc"],
        "roc_auc_cal": m_cal["roc_auc"],
        "f1_raw": m_raw["f1"],
        "precision_raw": m_raw["precision"],
        "recall_raw": m_raw["recall"],
        "far_raw": m_raw["false_alarm_rate"],
        "alert_rate_raw": round(float((p_raw >= thr_raw).mean()), 5),
        "brier_raw": m_raw["brier_score"],
        "ece_raw": m_raw["ece"],
        "mean_pred_raw": m_raw["mean_pred"],
        "bias_raw": round(float(p_raw.mean() - y_i.mean()), 5),
        "f1_cal": m_cal["f1"],
        "precision_cal": m_cal["precision"],
        "recall_cal": m_cal["recall"],
        "far_cal": m_cal["false_alarm_rate"],
        "alert_rate_cal": round(float((p_cal >= thr_cal).mean()), 5),
        "brier_cal": m_cal["brier_score"],
        "ece_cal": m_cal["ece"],
        "mean_pred_cal": m_cal["mean_pred"],
        "bias_cal": round(float(p_cal.mean() - y_i.mean()), 5),
        "thr_raw": round(float(thr_raw), 5),
        "thr_cal": round(float(thr_cal), 5),
    }


def _git_head_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _run_single_fold(
    spec: FoldSpec,
    crashes_raw: pd.DataFrame,
    weather_raw: pd.DataFrame,
    osm_raw: pd.DataFrame,
    cfg: Dict[str, Any],
    device: str,
    save_models: bool = False,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame, Dict[str, Any]]:
    t_fold0 = time.time()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    seq_len = int(cfg["sequence"]["seq_len"])
    cfg_dl = cfg["model"]["cnn_lstm_attn"]
    mc_n = int(cfg_dl.get("mc_dropout_samples", 20))

    LOGGER.info("=== %s (%s) | Train<=%s | Test %s..%s ===", spec.fold_id, spec.quarter_label, spec.train_end, spec.test_start, spec.test_end)
    fb = build_fold_panel_and_scaler(crashes_raw, weather_raw, osm_raw, cfg, spec)
    panel = fb["panel"]
    cell_meta = fb["cell_meta"]
    scaler = fb["scaler"]
    feature_cols = fb["feature_cols"]
    active_cells = fb["active_cells"]

    tensors = build_spatiotemporal_tensors(panel, cell_meta, feature_cols, scaler, seq_len=seq_len)
    tr_m = tensors.split == "train"
    va_m = tensors.split == "val"
    cf_m = tensors.split == "cal_fit"
    th_m = tensors.split == "thr_sel"
    te_m = tensors.split == "test"

    LOGGER.info(
        "  %s cells=%d | seq rows: train=%d | val=%d | cal_fit=%d | thr_sel=%d | test=%d",
        spec.fold_id, len(active_cells), int(tr_m.sum()), int(va_m.sum()), int(cf_m.sum()), int(th_m.sum()), int(te_m.sum()),
    )

    # Sequence-aligned DataFrame rows for Historical Frequency baseline (fixes R3-07: exact same train rows!)
    panel_y_lookup = panel[["cell_id", "time_bucket", "target"]].copy()
    tr_align = pd.DataFrame({"cell_id": tensors.cell_ids[tr_m], "time_bucket": pd.to_datetime(tensors.timestamps[tr_m])}).merge(
        panel_y_lookup, on=["cell_id", "time_bucket"], how="left"
    )
    assert tr_align["target"].notna().all() and len(tr_align) == int(tr_m.sum())
    va_align = pd.DataFrame({"cell_id": tensors.cell_ids[va_m], "time_bucket": pd.to_datetime(tensors.timestamps[va_m])})
    cf_align = pd.DataFrame({"cell_id": tensors.cell_ids[cf_m], "time_bucket": pd.to_datetime(tensors.timestamps[cf_m])})
    th_align = pd.DataFrame({"cell_id": tensors.cell_ids[th_m], "time_bucket": pd.to_datetime(tensors.timestamps[th_m])})
    te_align = pd.DataFrame({"cell_id": tensors.cell_ids[te_m], "time_bucket": pd.to_datetime(tensors.timestamps[te_m])})

    y_tr = tensors.y[tr_m]
    y_va = tensors.y[va_m]
    y_cf = tensors.y[cf_m]
    y_th = tensors.y[th_m]
    y_te = tensors.y[te_m]

    pos_rate_tr = float(y_tr.mean())
    pos_weight = min((1.0 - pos_rate_tr) / max(pos_rate_tr, 1e-4), float(cfg_dl["pos_weight_cap"]))

    fold_model_dir = resolve_path(cfg, "models_dir") / "seasonal_cv" / f"fold_{spec.fold_id.lower()}"
    if save_models:
        fold_model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": scaler, "feature_cols": feature_cols, "active_cells": active_cells}, fold_model_dir / "scaler.joblib")

    # Assemble OOT prediction frame for this fold's untouched test quarter
    ctx_cols = ["cell_id", "time_bucket", "is_freezing", "snowfall_cm", "rain_mm", "is_dark", "temperature_c", "visibility_m"]
    oot_df = te_align.merge(panel[ctx_cols], on=["cell_id", "time_bucket"], how="left")
    oot_df.insert(0, "fold_id", spec.fold_id)
    oot_df["quarter_label"] = spec.quarter_label
    oot_df["y_true"] = y_te.astype(np.int8)

    fold_records: List[Dict[str, Any]] = []
    model_timings: Dict[str, float] = {}

    def _finalize_model(
        name: str,
        short: str,
        p_va: np.ndarray,
        p_cf: np.ndarray,
        p_th: np.ndarray,
        p_te: np.ndarray,
        extra: Dict[str, Any] | None = None,
    ) -> None:
        # Strict non-reuse:
        #   Cal-fit -> Platt scaler ONLY
        #   Thr-sel -> frozen raw & calibrated F1 thresholds ONLY
        #   Test    -> single untouched evaluation (raw & cal preserved)
        cal = _fit_platt(p_cf, y_cf)
        p_th_cal = _apply_platt(cal, p_th)
        p_te_cal = _apply_platt(cal, p_te)

        assert np.isfinite(p_te).all() and np.isfinite(p_te_cal).all()
        assert (p_te >= 0.0).all() and (p_te <= 1.0).all()
        assert (p_te_cal >= 0.0).all() and (p_te_cal <= 1.0).all()

        thr_raw = find_best_f1_threshold(y_th, p_th)
        thr_cal = find_best_f1_threshold(y_th, p_th_cal)

        oot_df[f"{short}_prob_raw"] = p_te.astype(np.float32)
        oot_df[f"{short}_prob_cal"] = p_te_cal.astype(np.float32)
        oot_df[f"{short}_thr_raw"] = np.float32(thr_raw)
        oot_df[f"{short}_thr_cal"] = np.float32(thr_cal)

        metrics = _eval_slice(y_te, p_te, p_te_cal, thr_raw, thr_cal)
        rec = {
            "fold_id": spec.fold_id,
            "quarter_label": spec.quarter_label,
            "active_cells": len(active_cells),
            "model": name,
            "val_pr_auc": round(float(average_precision_score(y_va, p_va)), 4),
            "val_roc_auc": round(float(roc_auc_score(y_va, p_va)), 4),
            **metrics,
        }
        if extra:
            rec.update(extra)
        fold_records.append(rec)
        LOGGER.info(
            "  [%s | %s] TEST PR-AUC=%.4f | ROC=%.4f | F1(raw/cal)=%.4f/%.4f | Brier(raw/cal)=%.5f/%.5f | ECE(raw/cal)=%.5f/%.5f | bias_cal=%+.5f",
            spec.fold_id, name, rec["pr_auc"], rec["roc_auc"], rec["f1_raw"], rec["f1_cal"],
            rec["brier_raw"], rec["brier_cal"], rec["ece_raw"], rec["ece_cal"], rec["bias_cal"],
        )
        if save_models:
            joblib.dump(cal, fold_model_dir / f"{short}_calibrator.joblib")

    # 1. Historical Frequency (aligned to exact same sequence-window train rows!)
    t0 = time.time()
    hist_m = HistoricalFrequencyBaseline().fit(tr_align)
    model_timings["hist"] = round(time.time() - t0, 2)
    if save_models:
        joblib.dump(hist_m, fold_model_dir / "historical_baseline.joblib")
    _finalize_model(
        "Historical Frequency",
        "hist",
        hist_m.predict_proba(va_align),
        hist_m.predict_proba(cf_align),
        hist_m.predict_proba(th_align),
        hist_m.predict_proba(te_align),
    )

    # 2. Logistic Regression
    t0 = time.time()
    lr_m = build_logistic_regression(cfg, seed=seed)
    lr_m.fit(tensors.flat_X[tr_m], y_tr)
    model_timings["lr"] = round(time.time() - t0, 2)
    if save_models:
        joblib.dump(lr_m, fold_model_dir / "logistic_regression.joblib")
    _finalize_model(
        "Logistic Regression",
        "lr",
        lr_m.predict_proba(tensors.flat_X[va_m])[:, 1],
        lr_m.predict_proba(tensors.flat_X[cf_m])[:, 1],
        lr_m.predict_proba(tensors.flat_X[th_m])[:, 1],
        lr_m.predict_proba(tensors.flat_X[te_m])[:, 1],
    )

    # 3. Random Forest
    t0 = time.time()
    rf_m = build_random_forest(cfg, seed=seed)
    rf_m.fit(tensors.flat_X[tr_m], y_tr)
    model_timings["rf"] = round(time.time() - t0, 2)
    if save_models:
        joblib.dump(rf_m, fold_model_dir / "random_forest.joblib")
    _finalize_model(
        "Random Forest",
        "rf",
        rf_m.predict_proba(tensors.flat_X[va_m])[:, 1],
        rf_m.predict_proba(tensors.flat_X[cf_m])[:, 1],
        rf_m.predict_proba(tensors.flat_X[th_m])[:, 1],
        rf_m.predict_proba(tensors.flat_X[te_m])[:, 1],
    )

    # 4. XGBoost (explicit Val early stopping on aucpr — verified compatible with XGBoost 3.5.0!)
    t0 = time.time()
    xgb_m = build_xgboost(cfg, pos_weight=pos_weight, seed=seed, use_gpu=False)
    xgb_m.set_params(early_stopping_rounds=30)
    xgb_m.fit(
        tensors.flat_X[tr_m],
        y_tr,
        eval_set=[(tensors.flat_X[va_m], y_va)],
        verbose=False,
    )
    xgb_best_iter = int(getattr(xgb_m, "best_iteration", xgb_m.n_estimators - 1))
    model_timings["xgb"] = round(time.time() - t0, 2)
    if save_models:
        joblib.dump(xgb_m, fold_model_dir / "xgboost.joblib")
    _finalize_model(
        "XGBoost",
        "xgb",
        xgb_m.predict_proba(tensors.flat_X[va_m])[:, 1],
        xgb_m.predict_proba(tensors.flat_X[cf_m])[:, 1],
        xgb_m.predict_proba(tensors.flat_X[th_m])[:, 1],
        xgb_m.predict_proba(tensors.flat_X[te_m])[:, 1],
        extra={"best_iteration_or_epoch": xgb_best_iter},
    )

    # 5. CNN-LSTM-Attention (PyTorch, Val early stopping on val_pr_auc)
    t0 = time.time()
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
        tensors.X_seq[tr_m], tensors.X_spatial[tr_m], y_tr,
        tensors.X_seq[va_m], tensors.X_spatial[va_m], y_va,
        cfg_dl,
        device=device,
        seed=seed,
    )
    dl_best_ep = int(np.argmax(dl_hist["val_pr_auc"]) + 1)
    if save_models:
        torch.save(
            {"state_dict": dl_m.state_dict(), "feature_cols": feature_cols, "seq_len": seq_len, "history": dl_hist},
            fold_model_dir / "cnn_lstm_attn.pt",
        )

    va_dl = _predict_torch_batched(dl_m, tensors.X_seq[va_m], tensors.X_spatial[va_m], device=device, mc_samples=1)
    cf_dl = _predict_torch_batched(dl_m, tensors.X_seq[cf_m], tensors.X_spatial[cf_m], device=device, mc_samples=mc_n)
    th_dl = _predict_torch_batched(dl_m, tensors.X_seq[th_m], tensors.X_spatial[th_m], device=device, mc_samples=mc_n)
    te_dl = _predict_torch_batched(dl_m, tensors.X_seq[te_m], tensors.X_spatial[te_m], device=device, mc_samples=mc_n)
    oot_df["dl_mc_std"] = te_dl["std_prob"].astype(np.float32)
    oot_df["dl_mc_logit_std"] = te_dl["std_logit"].astype(np.float32)
    oot_df["dl_mc_mutual_info"] = te_dl["mutual_info"].astype(np.float32)
    model_timings["dl"] = round(time.time() - t0, 2)

    _finalize_model(
        "CNN-LSTM-Attention",
        "dl",
        va_dl["mean_prob"],
        cf_dl["mean_prob"],
        th_dl["mean_prob"],
        te_dl["mean_prob"],
        extra={
            "best_iteration_or_epoch": dl_best_ep,
            "epochs_run": len(dl_hist["train_loss"]),
            "mean_mc_std": round(float(te_dl["std_prob"].mean()), 5),
        },
    )

    fold_meta = {
        **asdict(spec),
        "active_cells_count": len(active_cells),
        "active_cells_hash": fb["active_cells_hash"],
        "rows_seq_aligned": {
            "train": int(tr_m.sum()),
            "val": int(va_m.sum()),
            "cal_fit": int(cf_m.sum()),
            "thr_sel": int(th_m.sum()),
            "test": int(te_m.sum()),
        },
        "positives": {
            "train": int(y_tr.sum()),
            "val": int(y_va.sum()),
            "cal_fit": int(y_cf.sum()),
            "thr_sel": int(y_th.sum()),
            "test": int(y_te.sum()),
        },
        "clipped_rainfall_events": fb["clipped_rainfall_events"],
        "xgb_best_iteration": xgb_best_iter,
        "dl_best_epoch": dl_best_ep,
        "dl_epochs_run": len(dl_hist["train_loss"]),
        "timings_sec": model_timings,
        "fold_wall_sec": round(time.time() - t_fold0, 2),
    }

    # Explicit cleanup between folds (helpful on 4 GB RTX 3050)
    del dl_m, rf_m, xgb_m, lr_m, tensors
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return fold_records, oot_df, fold_meta


def _summarize_pooled_and_macro(
    per_fold_df: pd.DataFrame,
    oot_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    summary_rows: List[Dict[str, Any]] = []
    macro_cols = ["pr_auc", "roc_auc", "f1_raw", "f1_cal", "precision_cal", "recall_cal", "far_cal", "alert_rate_cal", "brier_raw", "brier_cal", "ece_raw", "ece_cal", "bias_cal"]

    slice_defs = [
        ("pooled_all", np.ones(len(oot_df), dtype=bool)),
        ("freezing_0", oot_df["is_freezing"].to_numpy() == 0),
        ("freezing_1", oot_df["is_freezing"].to_numpy() > 0),
        ("snow_gt_0", oot_df["snowfall_cm"].to_numpy() > 0),
        ("rain_gt_0", oot_df["rain_mm"].to_numpy() > 0),
        ("dark_0", oot_df["is_dark"].to_numpy() == 0),
        ("dark_1", oot_df["is_dark"].to_numpy() > 0),
    ]

    summary_json: Dict[str, Any] = {
        "independence_note": "Road-time panel rows are spatiotemporally autocorrelated; metrics are descriptive summaries without independent-sample p-values.",
        "pooled_rows": int(len(oot_df)),
        "pooled_positives": int(oot_df["y_true"].sum()),
        "pooled_pos_rate": round(float(oot_df["y_true"].mean()), 5),
        "unique_timestamps": int(oot_df["time_bucket"].nunique()),
        "models": {},
    }

    for name, short in MODEL_SPECS:
        mdf = per_fold_df[per_fold_df["model"] == name]
        macro_stats: Dict[str, float] = {}
        for col in macro_cols:
            macro_stats[f"macro_{col}_mean"] = round(float(mdf[col].mean()), 5)
            macro_stats[f"macro_{col}_std"] = round(float(mdf[col].std(ddof=1)), 5)

        # Pooled metrics use each row's OWN fold-frozen threshold (never refit on pooled test!)
        y_all = oot_df["y_true"].to_numpy(int)
        p_raw = oot_df[f"{short}_prob_raw"].to_numpy(float)
        p_cal = oot_df[f"{short}_prob_cal"].to_numpy(float)
        yhat_raw = (p_raw >= oot_df[f"{short}_thr_raw"].to_numpy(float)).astype(int)
        yhat_cal = (p_cal >= oot_df[f"{short}_thr_cal"].to_numpy(float)).astype(int)

        def _pooled_bin(yy: np.ndarray, yhat: np.ndarray) -> Tuple[float, float, float, float]:
            tp = int(((yhat == 1) & (yy == 1)).sum())
            fp = int(((yhat == 1) & (yy == 0)).sum())
            fn = int(((yhat == 0) & (yy == 1)).sum())
            tn = int(((yhat == 0) & (yy == 0)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-12)
            far = fp / max(fp + tn, 1)
            return round(prec, 4), round(rec, 4), round(f1, 4), round(far, 4)

        pr_p, rc_p, f1_raw_p, far_raw_p = _pooled_bin(y_all, yhat_raw)
        pc_p, rcc_p, f1_cal_p, far_cal_p = _pooled_bin(y_all, yhat_cal)

        pooled_overall = {
            "pooled_pr_auc": round(float(average_precision_score(y_all, p_raw)), 4),
            "pooled_roc_auc": round(float(roc_auc_score(y_all, p_raw)), 4),
            "pooled_f1_raw": f1_raw_p,
            "pooled_f1_cal": f1_cal_p,
            "pooled_precision_cal": pc_p,
            "pooled_recall_cal": rcc_p,
            "pooled_far_cal": far_cal_p,
            "pooled_alert_rate_cal": round(float(yhat_cal.mean()), 5),
            "pooled_brier_raw": round(float(brier_score_loss(y_all, p_raw)), 5),
            "pooled_brier_cal": round(float(brier_score_loss(y_all, p_cal)), 5),
            "pooled_ece_raw": compute_ece(y_all, p_raw),
            "pooled_ece_cal": compute_ece(y_all, p_cal),
            "pooled_bias_cal": round(float(p_cal.mean() - y_all.mean()), 5),
        }

        row = {"model": name, **pooled_overall, **macro_stats}
        summary_rows.append(row)

        slices_out: Dict[str, Any] = {}
        for sname, smask in slice_defs:
            yy = y_all[smask]
            pr_s = p_raw[smask]
            pc_s = p_cal[smask]
            yh_s = yhat_cal[smask]
            sp, sr, sf1, sfar = _pooled_bin(yy, yh_s)
            slices_out[sname] = {
                "n_rows": int(smask.sum()),
                "n_pos": int(yy.sum()),
                "pos_rate": round(float(yy.mean()), 5),
                "pr_auc": round(float(average_precision_score(yy, pr_s)), 4),
                "roc_auc": round(float(roc_auc_score(yy, pr_s)), 4),
                "f1_cal": sf1,
                "precision_cal": sp,
                "recall_cal": sr,
                "far_cal": sfar,
                "alert_rate_cal": round(float(yh_s.mean()), 5),
                "brier_raw": round(float(brier_score_loss(yy, pr_s)), 5),
                "brier_cal": round(float(brier_score_loss(yy, pc_s)), 5),
                "ece_raw": compute_ece(yy, pr_s),
                "ece_cal": compute_ece(yy, pc_s),
                "bias_cal": round(float(pc_s.mean() - yy.mean()), 5),
            }

        summary_json["models"][name] = {
            "macro": macro_stats,
            "pooled": pooled_overall,
            "slices": slices_out,
        }

    return pd.DataFrame(summary_rows), summary_json


def run_seasonal_cv(cfg: Dict[str, Any] | None = None, save_models: bool = False) -> Dict[str, Any]:
    """Execute full 4-fold expanding-window CY2025 seasonal cross-validation."""
    cfg = cfg or load_config()
    t_all0 = time.time()
    device = get_device()
    seed = int(cfg["project"]["seed"])
    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    metrics_dir = resolve_path(cfg, "metrics_dir")

    LOGGER.info("Starting R3-02 Design C Seasonal CV on device=%s | seed=%d | save_models=%s", device, seed, save_models)
    crashes_raw = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather_raw = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm_raw = pd.read_parquet(ext_dir / "osm_grid_features.parquet")

    graph_path = ext_dir / "chicago_drive.graphml"
    osm_snapshot_utc = (
        datetime.fromtimestamp(graph_path.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")
        if graph_path.exists()
        else "unknown"
    )

    all_records: List[Dict[str, Any]] = []
    oot_parts: List[pd.DataFrame] = []
    fold_metas: List[Dict[str, Any]] = []

    for spec in DESIGN_C_FOLDS:
        f_recs, f_oot, f_meta = _run_single_fold(
            spec, crashes_raw, weather_raw, osm_raw, cfg, device=device, save_models=save_models
        )
        all_records.extend(f_recs)
        oot_parts.append(f_oot)
        fold_metas.append(f_meta)

    oot_df = pd.concat(oot_parts, ignore_index=True).sort_values(["time_bucket", "cell_id"]).reset_index(drop=True)

    # Mandatory pooled OOT integrity assertions
    dupes = int(oot_df.duplicated(["cell_id", "time_bucket"]).sum())
    if dupes != 0:
        raise RuntimeError(f"Pooled OOT duplicate key check FAILED: {dupes} duplicates!")
    n_ts = int(oot_df["time_bucket"].nunique())
    if n_ts != 2920:
        raise RuntimeError(f"Pooled OOT timestamp coverage FAILED: got {n_ts}, expected 2920 (full CY2025)!")
    for spec in DESIGN_C_FOLDS:
        sub = oot_df[oot_df["fold_id"] == spec.fold_id]
        assert sub["time_bucket"].min() >= pd.Timestamp(spec.test_start)
        assert sub["time_bucket"].max() <= pd.Timestamp(spec.test_end)
        assert sub["time_bucket"].min() > pd.Timestamp(spec.thr_sel_end)

    per_fold_df = pd.DataFrame(all_records)
    summary_df, summary_json = _summarize_pooled_and_macro(per_fold_df, oot_df)

    # Save exclusively to dedicated seasonal_cv artifact paths (preserve all 70/15/15 files!)
    per_fold_df.to_csv(metrics_dir / "seasonal_cv_per_fold.csv", index=False)
    with open(metrics_dir / "seasonal_cv_per_fold.json", "w", encoding="utf-8") as fh:
        json.dump(all_records, fh, indent=2)

    summary_df.to_csv(metrics_dir / "seasonal_cv_summary.csv", index=False)
    with open(metrics_dir / "seasonal_cv_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary_json, fh, indent=2)

    oot_path = proc_dir / "seasonal_cv_oot_predictions.parquet"
    oot_df.to_parquet(oot_path, index=False)

    config_log = {
        "protocol": "R3-02 Design C: 4-Fold Expanding-Window Seasonal CV (Zero-Bucket Purge)",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head_sha(),
        "device": device,
        "torch_version": torch.__version__,
        "seed": seed,
        "save_models": save_models,
        "purge_buckets": 0,
        "osm_snapshot_date_utc": osm_snapshot_utc,
        "osm_limitation": "OSMnx road graph and static cell topology fetched on osm_snapshot_date_utc and applied retroactively to 2024-2025 crashes (R3-05).",
        "rainfall_clip_cap_mm_3h": 35.0,
        "independence_note": "Road-time rows are spatiotemporally autocorrelated; no independent-sample p-values are reported.",
        "role_separation": {
            "train": "Model weights, active cells (>=25 train crashes), cell_meta fallbacks, is_arterial_hub quantiles, historical priors, StandardScaler.",
            "val": "Early stopping / model selection ONLY (XGBoost early_stopping_rounds=30 on aucpr; CNN-LSTM-Attention best val_pr_auc).",
            "cal_fit": "2-parameter Platt calibration fit ONLY.",
            "thr_sel": "Frozen F1-maximizing thresholds (thr_raw, thr_cal) ONLY.",
            "test": "Single untouched out-of-time evaluation; zero test-set tuning.",
        },
        "pooled_oot_checks": {
            "rows": int(len(oot_df)),
            "unique_keys": int(len(oot_df.drop_duplicates(["cell_id", "time_bucket"]))),
            "duplicate_keys": dupes,
            "unique_cy2025_timestamps": n_ts,
            "expected_cy2025_timestamps": 2920,
            "positives": int(oot_df["y_true"].sum()),
            "pos_rate": round(float(oot_df["y_true"].mean()), 5),
        },
        "total_wall_sec": round(time.time() - t_all0, 2),
        "folds": fold_metas,
    }
    with open(metrics_dir / "seasonal_cv_config.json", "w", encoding="utf-8") as fh:
        json.dump(config_log, fh, indent=2)

    LOGGER.info("R3-02 Design C COMPLETE in %.1fs | pooled OOT=%d rows, %d pos (%.2f%%)", config_log["total_wall_sec"], len(oot_df), int(oot_df["y_true"].sum()), 100.0 * oot_df["y_true"].mean())
    return {"per_fold": per_fold_df, "summary": summary_df, "config": config_log}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run R3-02 Design C 4-fold seasonal CV.")
    parser.add_argument("--save-models", action="store_true", help="Also persist per-fold model binaries under outputs/models/seasonal_cv/.")
    args = parser.parse_args()
    run_seasonal_cv(save_models=args.save_models)
