"""Leakage-free spatiotemporal panel builder and feature engineering pipeline.

Constructs a dense `(cell_id, time_bucket)` panel at 3-hour resolution over active
Chicago arterial grid cells (~1.1 km x 0.9 km) with:
- Permanent features (OSMnx road topology + training-only historical accident priors).
- Temporary features (Open-Meteo weather + visibility + darkness + cyclical calendar +
  strictly shifted temporal lag/rolling crash history + neighbor lag/rolling history).
- Exact chronological split (70% train / 15% val / 15% test).
- StandardScaler fit ONLY on training split.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data.validate import audit_no_leakage, validate_panel_features, validate_raw_crashes
from src.utils.config import load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def _assign_grid_cells(df: pd.DataFrame, bbox: Dict[str, float], lat_step: float, lon_step: float) -> pd.DataFrame:
    out = df.copy()
    out["grid_r"] = np.floor((out["latitude"] - bbox["lat_min"]) / lat_step).astype(int)
    out["grid_c"] = np.floor((out["longitude"] - bbox["lon_min"]) / lon_step).astype(int)
    out["cell_id"] = out["grid_r"].astype(str) + "_" + out["grid_c"].astype(str)
    return out


def _estimate_chicago_is_dark(ts: pd.Series) -> np.ndarray:
    """Approximate astronomical darkness in local Chicago time using month-based twilight bounds."""
    month = ts.dt.month.to_numpy()
    hour = ts.dt.hour.to_numpy() + ts.dt.minute.to_numpy() / 60.0
    # Approximate sunrise/sunset hours in America/Chicago (local clock time incl. DST)
    sunrise = np.array([7.3, 6.8, 7.0, 6.2, 5.5, 5.3, 5.5, 6.0, 6.5, 7.1, 6.7, 7.2])[month - 1]
    sunset = np.array([16.8, 17.4, 18.9, 19.6, 20.1, 20.5, 20.4, 19.8, 19.0, 18.1, 16.6, 16.4])[month - 1]
    return ((hour < sunrise) | (hour >= sunset)).astype(float)


def _derive_cell_name(streets: pd.Series, r: int, c: int) -> str:
    top = streets.dropna().astype(str).str.strip()
    top = top[top != ""]
    if top.empty:
        return f"Sector ({r}, {c})"
    vc = top.value_counts()
    primary = vc.index[0].title()
    if len(vc) >= 2:
        secondary = vc.index[1].title()
        return f"{primary} & {secondary}"
    return primary


def build_dataset(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Build leakage-free processed panel, cell metadata, scaler, and split indices."""
    cfg = cfg or load_config()
    raw_dir = resolve_path(cfg, "raw_dir")
    ext_dir = resolve_path(cfg, "external_dir")
    proc_dir = resolve_path(cfg, "processed_dir")
    models_dir = resolve_path(cfg, "models_dir")

    data_cfg = cfg["data"]
    bbox = data_cfg["bbox"]
    lat_step = float(data_cfg["grid_lat_step"])
    lon_step = float(data_cfg["grid_lon_step"])
    bucket_h = int(data_cfg["time_bucket_hours"])
    min_crashes = int(data_cfg["min_cell_crashes"])

    crashes = pd.read_parquet(raw_dir / "chicago_crashes.parquet")
    weather = pd.read_parquet(raw_dir / "chicago_weather_hourly.parquet")
    osm = pd.read_parquet(ext_dir / "osm_grid_features.parquet")

    raw_report = validate_raw_crashes(crashes, bbox)
    LOGGER.info("Raw crash validation passed=%s | stats=%s", raw_report.passed, raw_report.stats)
    if raw_report.messages:
        for m in raw_report.messages:
            LOGGER.warning("Validation note: %s", m)

    # Assign grid cells & 3-hour time buckets
    crashes = _assign_grid_cells(crashes, bbox, lat_step, lon_step)
    crashes["time_bucket"] = crashes["crash_date"].dt.floor(f"{bucket_h}h")

    # Build dense regular time axis across the entire study period (depends only on config dates)
    t_min = pd.to_datetime(data_cfg["start_date"]).floor(f"{bucket_h}h")
    t_max = (pd.to_datetime(data_cfg["end_date"]) + pd.Timedelta(hours=23)).floor(f"{bucket_h}h")
    all_times = pd.date_range(t_min, t_max, freq=f"{bucket_h}h")

    # Define strict chronological split cutoffs BEFORE any crash-based filtering or metadata computation
    n_times = len(all_times)
    train_end_idx = int(n_times * float(cfg["split"]["train_frac"]))
    val_end_idx = int(n_times * (float(cfg["split"]["train_frac"]) + float(cfg["split"]["val_frac"])))
    train_end_ts = all_times[train_end_idx - 1]
    val_start_ts = all_times[train_end_idx]
    val_end_ts = all_times[val_end_idx - 1]
    test_start_ts = all_times[val_end_idx]

    LOGGER.info("Chronological split: Train <= %s | Val %s..%s | Test >= %s", train_end_ts, val_start_ts, val_end_ts, test_start_ts)

    # Keep crashes inside configured bounding box
    max_r = int(np.floor((bbox["lat_max"] - bbox["lat_min"]) / lat_step))
    max_c = int(np.floor((bbox["lon_max"] - bbox["lon_min"]) / lon_step))
    crashes = crashes[crashes["grid_r"].between(0, max_r) & crashes["grid_c"].between(0, max_c)].copy()

    # F-06 FIX: Derive active cells EXCLUSIVELY from training-period crashes (zero val/test influence!)
    train_crashes = crashes[crashes["time_bucket"] <= train_end_ts].copy()
    train_cell_counts = train_crashes.groupby("cell_id").size()
    active_cells = sorted(train_cell_counts[train_cell_counts >= min_crashes].index.tolist())
    crashes = crashes[crashes["cell_id"].isin(active_cells)].copy()
    train_crashes = train_crashes[train_crashes["cell_id"].isin(active_cells)].copy()
    LOGGER.info("F-06 train-only cell selection: %d active grid cells (>=%d TRAIN crashes each), %d total crashes retained", len(active_cells), min_crashes, len(crashes))

    # Aggregate crash counts & speed limit per (cell, time_bucket)
    bucket_counts = (
        crashes.groupby(["cell_id", "time_bucket"])
        .size()
        .rename("crash_count")
        .reset_index()
    )

    # Aggregate weather to 3-hour buckets, recording latest observation timestamp inside each bucket
    weather = weather.copy()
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
    # F-01 FIX: Lag observed weather forward by one full 3-hour bucket so target bucket `t`
    # ONLY sees weather strictly observed BEFORE `t` (weather_obs_max_ts < time_bucket).
    weather_agg["time_bucket"] = weather_agg["obs_bucket"] + pd.Timedelta(hours=bucket_h)
    weather_agg = weather_agg.drop(columns=["obs_bucket"])

    # Create full dense panel
    idx = pd.MultiIndex.from_product([active_cells, all_times], names=["cell_id", "time_bucket"])
    panel = pd.DataFrame(index=idx).reset_index()
    panel = panel.merge(bucket_counts, on=["cell_id", "time_bucket"], how="left")
    panel["crash_count"] = panel["crash_count"].fillna(0).astype(np.float32)
    panel["target"] = (panel["crash_count"] >= 1).astype(np.int8)

    # Grid coordinates for each cell
    rc_split = panel["cell_id"].str.split("_", expand=True).astype(int)
    panel["grid_r"] = rc_split[0]
    panel["grid_c"] = rc_split[1]
    panel["lat_center"] = bbox["lat_min"] + (panel["grid_r"] + 0.5) * lat_step
    panel["lon_center"] = bbox["lon_min"] + (panel["grid_c"] + 0.5) * lon_step
    panel["cell_lat_norm"] = (panel["lat_center"] - bbox["lat_min"]) / max(bbox["lat_max"] - bbox["lat_min"], 1e-6)
    panel["cell_lon_norm"] = (panel["lon_center"] - bbox["lon_min"]) / max(bbox["lon_max"] - bbox["lon_min"], 1e-6)

    # F-06 FIX: Build cell metadata fallback speed, road names, and summary totals strictly from TRAIN crashes only!
    cell_speed = (
        train_crashes[train_crashes["posted_speed_limit"].between(5, 75)]
        .groupby("cell_id")["posted_speed_limit"]
        .mean()
        .mul(1.60934)  # mph -> km/h
        .rename("crash_avg_speed_kmh")
    )
    cell_names = train_crashes.groupby("cell_id")["street_name"].apply(lambda s: _derive_cell_name(s, 0, 0)).rename("road_name")
    cell_totals = train_crashes.groupby("cell_id").size().rename("total_crashes")
    cell_injuries = train_crashes.groupby("cell_id")["injuries_total"].sum(min_count=1).fillna(0).rename("total_injuries_reported")
    cell_fatal = train_crashes.groupby("cell_id")["injuries_fatal"].sum(min_count=1).fillna(0).rename("total_fatal_reported")

    cell_meta = (
        pd.DataFrame({"cell_id": active_cells})
        .merge(osm[["cell_id", "road_density", "intersection_count", "traffic_signal_count", "major_road_ratio", "osm_avg_speed_kmh", "road_length_km"]], on="cell_id", how="left")
        .merge(cell_speed, on="cell_id", how="left")
        .merge(cell_names, on="cell_id", how="left")
        .merge(cell_totals, on="cell_id", how="left")
        .merge(cell_injuries, on="cell_id", how="left")
        .merge(cell_fatal, on="cell_id", how="left")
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

    # Merge permanent OSM topology into panel
    perm_static_cols = ["cell_id", "road_density", "intersection_count", "traffic_signal_count", "avg_speed_limit", "major_road_ratio", "is_arterial_hub"]
    panel = panel.merge(cell_meta[perm_static_cols], on="cell_id", how="left")

    # TRAINING-ONLY historical accident priors (strictly zero leakage from val/test!)
    train_mask = panel["time_bucket"] <= train_end_ts
    panel["hour"] = panel["time_bucket"].dt.hour
    panel["dow"] = panel["time_bucket"].dt.dayofweek

    train_cell_rate = panel.loc[train_mask].groupby("cell_id")["target"].mean().rename("hist_cell_crash_rate")
    global_train_rate = float(panel.loc[train_mask, "target"].mean())
    train_cell_hour_rate = panel.loc[train_mask].groupby(["cell_id", "hour"])["target"].mean().rename("hist_cell_hour_rate")
    train_cell_count = panel.loc[train_mask].groupby("cell_id")["crash_count"].sum().rename("train_crash_count")

    cell_meta = cell_meta.merge(train_cell_rate, on="cell_id", how="left").merge(train_cell_count, on="cell_id", how="left")
    cell_meta["hist_cell_crash_rate"] = cell_meta["hist_cell_crash_rate"].fillna(global_train_rate)
    cell_meta["train_crash_count"] = cell_meta["train_crash_count"].fillna(0)

    panel = panel.merge(train_cell_rate, on="cell_id", how="left")
    panel["hist_cell_crash_rate"] = panel["hist_cell_crash_rate"].fillna(global_train_rate)
    panel = panel.merge(train_cell_hour_rate, on=["cell_id", "hour"], how="left")
    panel["hist_cell_hour_rate"] = panel["hist_cell_hour_rate"].fillna(panel["hist_cell_crash_rate"])

    # Merge strictly lagged weather (observed in [t-3h, t); zero same-window leakage!)
    panel = panel.merge(weather_agg, on="time_bucket", how="left")
    weather_cols = ["temperature_c", "rain_mm", "precipitation_mm", "snowfall_cm", "visibility_m", "wind_speed_kmh", "humidity_pct", "cloud_cover_pct", "weather_code"]
    # Use forward-fill ONLY (never backward-fill future weather into past rows!)
    panel["weather_obs_max_ts"] = panel["weather_obs_max_ts"].ffill()
    for wcol in weather_cols:
        panel[wcol] = panel[wcol].ffill()
    # Cap rare convective NWP model spikes so scaling & neural gradients stay well-calibrated
    panel["rain_mm"] = panel["rain_mm"].clip(lower=0.0, upper=35.0)
    panel["precipitation_mm"] = panel["precipitation_mm"].clip(lower=0.0, upper=35.0)

    panel["is_dark"] = _estimate_chicago_is_dark(panel["time_bucket"])
    panel["is_freezing"] = (panel["temperature_c"] <= 0.5).astype(float)
    panel["is_wet_or_icy"] = ((panel["rain_mm"] > 0.2) | (panel["snowfall_cm"] > 0.05) | ((panel["precipitation_mm"] > 0.1) & (panel["temperature_c"] <= 1.0))).astype(float)

    # Calendar cyclical encodings
    panel["hour_sin"] = np.sin(2.0 * np.pi * panel["hour"] / 24.0)
    panel["hour_cos"] = np.cos(2.0 * np.pi * panel["hour"] / 24.0)
    panel["dow_sin"] = np.sin(2.0 * np.pi * panel["dow"] / 7.0)
    panel["dow_cos"] = np.cos(2.0 * np.pi * panel["dow"] / 7.0)
    panel["is_weekend"] = (panel["dow"] >= 5).astype(float)
    panel["is_rush_hour"] = (((panel["hour"].isin([6, 9, 15, 18])) & (panel["dow"] < 5))).astype(float)

    # Strictly shifted temporal lag & rolling crash history WITHIN each cell (zero cross-cell or future leakage!)
    panel = panel.sort_values(["cell_id", "time_bucket"]).reset_index(drop=True)
    grp = panel.groupby("cell_id")["crash_count"]
    panel["lag_crash_1"] = grp.shift(1).fillna(0.0)
    panel["lag_crash_2"] = grp.shift(2).fillna(0.0)
    panel["lag_crash_4"] = grp.shift(4).fillna(0.0)
    panel["lag_crash_8"] = grp.shift(8).fillna(0.0)
    panel["rolling_crash_4"] = (
        panel.groupby("cell_id")["lag_crash_1"]
        .transform(lambda s: s.rolling(4, min_periods=1).sum())
        .fillna(0.0)
    )
    panel["rolling_crash_8"] = (
        panel.groupby("cell_id")["lag_crash_1"]
        .transform(lambda s: s.rolling(8, min_periods=1).sum())
        .fillna(0.0)
    )

    # Neighboring cell lag features via vectorized 8-neighbor pivot shifts
    pivot_lag1 = panel.pivot(index="time_bucket", columns="cell_id", values="lag_crash_1").fillna(0.0)
    pivot_roll4 = panel.pivot(index="time_bucket", columns="cell_id", values="rolling_crash_4").fillna(0.0)

    cell_rc = cell_meta.set_index("cell_id")[["grid_r", "grid_c"]].to_dict("index")
    rc_to_cell = {(v["grid_r"], v["grid_c"]): k for k, v in cell_rc.items()}

    nbr_lag1_vals = np.zeros_like(pivot_lag1.to_numpy(dtype=np.float32))
    nbr_roll4_vals = np.zeros_like(pivot_roll4.to_numpy(dtype=np.float32))
    col_to_idx = {cid: i for i, cid in enumerate(pivot_lag1.columns)}
    p_lag1_np = pivot_lag1.to_numpy(dtype=np.float32)
    p_roll4_np = pivot_roll4.to_numpy(dtype=np.float32)

    for cid, i in col_to_idx.items():
        r, c = cell_rc[cid]["grid_r"], cell_rc[cid]["grid_c"]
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

    # Drop warm-up period (first seq_len time buckets) so every row has valid lag history AND valid lagged weather
    warmup_cutoff = all_times[int(cfg["sequence"]["seq_len"])]
    panel = panel[panel["time_bucket"] >= warmup_cutoff].sort_values(["time_bucket", "cell_id"]).reset_index(drop=True)

    # F-01 strict causal weather verification: every prediction row must use weather observed strictly BEFORE `time_bucket`
    if panel["weather_obs_max_ts"].isna().any():
        raise RuntimeError("F-01 check FAILED: missing lagged weather observation timestamp after warmup drop.")
    if not bool((panel["weather_obs_max_ts"] < panel["time_bucket"]).all()):
        bad_cnt = int((panel["weather_obs_max_ts"] >= panel["time_bucket"]).sum())
        raise RuntimeError(f"F-01 check FAILED: {bad_cnt} rows have weather_obs_max_ts >= time_bucket.")
    LOGGER.info("F-01 weather causality PASSED: 100%% of rows have weather_obs_max_ts < time_bucket.")

    # Save training-only (cell_id, hour) historical prior lookup table for F-02 What-If consistency
    cell_hour_priors = (
        train_cell_hour_rate.reset_index()
        .rename(columns={"hist_cell_hour_rate": "hist_cell_hour_rate"})
    )
    cell_hour_priors.to_parquet(proc_dir / "cell_hour_priors.parquet", index=False)

    # Assign explicit split label
    panel["split"] = np.where(
        panel["time_bucket"] <= train_end_ts,
        "train",
        np.where(panel["time_bucket"] <= val_end_ts, "val", "test"),
    )

    perm_features: List[str] = list(cfg["features"]["permanent"])
    prior_features: List[str] = list(cfg["features"].get("spatiotemporal_priors", []))
    temp_features: List[str] = list(cfg["features"]["temporary"])
    feature_cols: List[str] = perm_features + prior_features + temp_features

    # Strict leakage & integrity audits
    leak_report = audit_no_leakage(
        feature_cols,
        panel.loc[panel["split"] == "train", "time_bucket"].max(),
        panel.loc[panel["split"] == "val", "time_bucket"].min(),
        panel.loc[panel["split"] == "test", "time_bucket"].min(),
    )
    if not leak_report.passed:
        raise RuntimeError(f"Leakage audit FAILED: {leak_report.messages}")
    LOGGER.info("Leakage audit PASSED (%d features, strict chronological split).", len(feature_cols))

    panel_report = validate_panel_features(panel, feature_cols)
    if not panel_report.passed:
        raise RuntimeError(f"Panel validation FAILED: {panel_report.messages}")
    LOGGER.info("Panel validation PASSED | %s", panel_report.stats)

    # Fit StandardScaler STRICTLY on training data only
    scaler = StandardScaler()
    train_idx = panel["split"] == "train"
    scaler.fit(panel.loc[train_idx, feature_cols].to_numpy(dtype=np.float32))
    joblib.dump(
        {
            "scaler": scaler,
            "feature_cols": feature_cols,
            "perm_features": perm_features,
            "prior_features": prior_features,
            "temp_features": temp_features,
        },
        models_dir / "scaler.joblib",
    )

    # Save processed outputs
    panel_path = proc_dir / "panel_dataset.parquet"
    meta_path = proc_dir / "cell_metadata.parquet"
    panel.to_parquet(panel_path, index=False)
    cell_meta.to_parquet(meta_path, index=False)

    # Save dataset summary metadata
    summary = {
        "study_area": cfg["project"]["study_area"],
        "num_rows": int(len(panel)),
        "num_cells": int(panel["cell_id"].nunique()),
        "num_timesteps": int(panel["time_bucket"].nunique()),
        "time_bucket_hours": bucket_h,
        "date_min": str(panel["time_bucket"].min()),
        "date_max": str(panel["time_bucket"].max()),
        "train_rows": int((panel["split"] == "train").sum()),
        "val_rows": int((panel["split"] == "val").sum()),
        "test_rows": int((panel["split"] == "test").sum()),
        "train_pos_rate": float(panel.loc[panel["split"] == "train", "target"].mean()),
        "val_pos_rate": float(panel.loc[panel["split"] == "val", "target"].mean()),
        "test_pos_rate": float(panel.loc[panel["split"] == "test", "target"].mean()),
        "global_train_rate": global_train_rate,
        "num_features": len(feature_cols),
        "permanent_features": perm_features,
        "spatiotemporal_prior_features": prior_features,
        "temporary_features": temp_features,
        "cell_selection_train_only": True,
        "speed_fallback_train_only": True,
        "grid_bbox": bbox,
        "grid_lat_step": lat_step,
        "grid_lon_step": lon_step,
        "weather_lag_buckets": 1,
        "weather_strictly_past": True,
        "leakage_audit_passed": True,
        "seq_len_note": f"Sequence models skip the first {int(cfg['sequence']['seq_len']) - 1} timestamps per cell inside the train split.",
    }
    with open(proc_dir / "dataset_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    LOGGER.info("Saved processed panel (%d rows, %d cells, pos_rate=%.4f) to %s", len(panel), panel["cell_id"].nunique(), panel["target"].mean(), panel_path)
    return summary


if __name__ == "__main__":
    build_dataset()
