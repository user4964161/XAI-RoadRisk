"""Strict dataset validation and data-leakage audit utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

# Post-accident columns that MUST NEVER enter model feature matrices
FORBIDDEN_LEAKAGE_COLUMNS = {
    "injuries_total",
    "injuries_fatal",
    "injuries_incapacitating",
    "injuries_non_incapacitating",
    "injuries_reported_not_evident",
    "injuries_no_indication",
    "injuries_unknown",
    "damage",
    "crash_type",
    "first_crash_type",
    "hit_and_run_i",
    "prim_contributory_cause",
    "sec_contributory_cause",
    "most_severe_injury",
    "date_police_notified",
    "target",
    "crash_count",
    "severity",
}


@dataclass
class ValidationReport:
    passed: bool
    checks: Dict[str, bool] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)
    stats: Dict[str, float | int | str] = field(default_factory=dict)


def validate_raw_crashes(df: pd.DataFrame, bbox: Dict[str, float]) -> ValidationReport:
    """Validate raw crash DataFrame schema, bounds, duplicates, and timestamps."""
    checks: Dict[str, bool] = {}
    msgs: List[str] = []

    req_cols = {"crash_date", "latitude", "longitude"}
    missing = req_cols - set(df.columns)
    checks["required_columns_present"] = len(missing) == 0
    if missing:
        msgs.append(f"Missing required columns: {sorted(missing)}")

    checks["non_empty"] = len(df) > 0
    if len(df) == 0:
        return ValidationReport(False, checks, ["DataFrame is empty."])

    lat_ok = df["latitude"].between(bbox["lat_min"] - 0.05, bbox["lat_max"] + 0.05).all()
    lon_ok = df["longitude"].between(bbox["lon_min"] - 0.05, bbox["lon_max"] + 0.05).all()
    checks["coordinates_within_bbox"] = bool(lat_ok and lon_ok)
    if not checks["coordinates_within_bbox"]:
        msgs.append("Some coordinates lie outside the configured bounding box.")

    null_frac = float(df[["crash_date", "latitude", "longitude"]].isna().mean().max())
    checks["core_null_free"] = null_frac == 0.0
    if null_frac > 0:
        msgs.append(f"Core columns have up to {null_frac:.2%} nulls.")

    if "crash_record_id" in df.columns:
        dup_cnt = int(df["crash_record_id"].duplicated().sum())
        checks["no_duplicate_ids"] = dup_cnt == 0
        if dup_cnt:
            msgs.append(f"Found {dup_cnt} duplicate crash_record_id rows.")

    is_sorted = bool(pd.to_datetime(df["crash_date"]).is_monotonic_increasing)
    checks["chronologically_sorted"] = is_sorted
    if not is_sorted:
        msgs.append("crash_date is not monotonically sorted.")

    stats = {
        "row_count": int(len(df)),
        "date_min": str(pd.to_datetime(df["crash_date"]).min()),
        "date_max": str(pd.to_datetime(df["crash_date"]).max()),
        "missing_speed_limit_pct": float(df["posted_speed_limit"].isna().mean() * 100) if "posted_speed_limit" in df.columns else 100.0,
    }
    return ValidationReport(all(checks.values()), checks, msgs, stats)


def audit_no_leakage(feature_cols: Sequence[str], train_max_ts: pd.Timestamp, val_min_ts: pd.Timestamp, test_min_ts: pd.Timestamp) -> ValidationReport:
    """Verify feature list contains zero post-accident columns and splits are strictly chronological."""
    checks: Dict[str, bool] = {}
    msgs: List[str] = []

    leaked = sorted(set(feature_cols) & FORBIDDEN_LEAKAGE_COLUMNS)
    checks["no_forbidden_columns"] = len(leaked) == 0
    if leaked:
        msgs.append(f"DATA LEAKAGE DETECTED! Forbidden columns in features: {leaked}")

    checks["train_before_val"] = train_max_ts < val_min_ts
    if not checks["train_before_val"]:
        msgs.append(f"Temporal leakage: train_max ({train_max_ts}) >= val_min ({val_min_ts})")

    checks["val_before_test"] = val_min_ts < test_min_ts
    if not checks["val_before_test"]:
        msgs.append(f"Temporal leakage: val_min ({val_min_ts}) >= test_min ({test_min_ts})")

    return ValidationReport(all(checks.values()), checks, msgs, {
        "num_features": len(feature_cols),
        "train_max_ts": str(train_max_ts),
        "val_min_ts": str(val_min_ts),
        "test_min_ts": str(test_min_ts),
    })


def validate_panel_features(df: pd.DataFrame, feature_cols: Sequence[str]) -> ValidationReport:
    """Check processed spatiotemporal panel for NaNs, infinities, and target balance."""
    checks: Dict[str, bool] = {}
    msgs: List[str] = []

    missing = [c for c in feature_cols if c not in df.columns]
    checks["all_features_present"] = len(missing) == 0
    if missing:
        msgs.append(f"Missing feature columns: {missing}")
        return ValidationReport(False, checks, msgs)

    feat_vals = df[list(feature_cols)].to_numpy(dtype=np.float64)
    has_nan = bool(np.isnan(feat_vals).any())
    has_inf = bool(np.isinf(feat_vals).any())
    checks["no_nan_features"] = not has_nan
    checks["no_inf_features"] = not has_inf
    if has_nan:
        msgs.append("Feature matrix contains NaN values.")
    if has_inf:
        msgs.append("Feature matrix contains infinite values.")

    pos_rate = float(df["target"].mean()) if "target" in df.columns else 0.0
    checks["non_degenerate_target"] = 0.005 < pos_rate < 0.95
    if not checks["non_degenerate_target"]:
        msgs.append(f"Target positive rate looks degenerate: {pos_rate:.4f}")

    return ValidationReport(
        all(checks.values()),
        checks,
        msgs,
        {"rows": int(len(df)), "positive_rate": round(pos_rate, 5), "cells": int(df["cell_id"].nunique()) if "cell_id" in df.columns else 0},
    )
