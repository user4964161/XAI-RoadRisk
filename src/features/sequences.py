"""Spatiotemporal sequence & 3x3 spatial patch tensor construction for CNN-LSTM-Attention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class SpatioTemporalTensors:
    """Aligned sequence and 3x3 spatial neighborhood tensors for a dataset panel."""

    X_seq: np.ndarray        # (N, seq_len, F) scaled float32
    X_spatial: np.ndarray    # (N, C_sp, 3, 3) float32
    y: np.ndarray            # (N,) float32
    split: np.ndarray        # (N,) str ('train' | 'val' | 'test')
    cell_ids: np.ndarray     # (N,) str
    timestamps: np.ndarray   # (N,) datetime64[ns]
    flat_X: np.ndarray       # (N, F) scaled float32 (for tabular baselines & SHAP)
    feature_cols: List[str]


def build_spatiotemporal_tensors(
    panel: pd.DataFrame,
    cell_meta: pd.DataFrame,
    feature_cols: List[str],
    scaler: Any,
    seq_len: int = 8,
    spatial_channels: int = 3,
) -> SpatioTemporalTensors:
    """Build causal lookback sequences (t-seq_len+1 .. t) and 3x3 spatial patches for each (cell, t).

    Strictly causal: sequence ending at timestamp `t` uses only feature values at `<= t`,
    where crash history features inside the panel are already shifted by >= 1 bucket.
    """
    # Ensure regular sorted order: (cell, time)
    df = panel.sort_values(["cell_id", "time_bucket"]).reset_index(drop=True)
    cells = sorted(df["cell_id"].unique().tolist())
    times = np.sort(df["time_bucket"].unique())
    n_cells = len(cells)
    n_times = len(times)
    n_feat = len(feature_cols)

    # Transform features using training-only scaler
    X_all_scaled = scaler.transform(df[feature_cols].to_numpy(dtype=np.float32)).astype(np.float32)
    X_grid = X_all_scaled.reshape(n_cells, n_times, n_feat)
    y_grid = df["target"].to_numpy(dtype=np.float32).reshape(n_cells, n_times)
    split_grid = df["split"].to_numpy().reshape(n_cells, n_times)

    # Build dense 2D geographic grid maps for 3x3 spatial CNN patches:
    # Channels: [lag_crash_1, rolling_crash_4, hist_cell_crash_rate]
    cell_rc = cell_meta.set_index("cell_id")[["grid_r", "grid_c"]].to_dict("index")
    max_r = max(v["grid_r"] for v in cell_rc.values()) + 1
    max_c = max(v["grid_c"] for v in cell_rc.values()) + 1

    # Use raw lag/rolling/hist scaled globally via simple training-safe log1p / ratio
    raw_lag1 = df["lag_crash_1"].to_numpy(dtype=np.float32).reshape(n_cells, n_times)
    raw_roll4 = df["rolling_crash_4"].to_numpy(dtype=np.float32).reshape(n_cells, n_times)
    raw_hist = df["hist_cell_crash_rate"].to_numpy(dtype=np.float32).reshape(n_cells, n_times)

    # Zero-padded (n_times, C, max_r+2, max_c+2) map so 3x3 slice needs no bounds checks
    sp_map = np.zeros((n_times, spatial_channels, max_r + 2, max_c + 2), dtype=np.float32)
    cell_r_arr = np.zeros(n_cells, dtype=np.int32)
    cell_c_arr = np.zeros(n_cells, dtype=np.int32)
    for ci, cid in enumerate(cells):
        r, c = int(cell_rc[cid]["grid_r"]), int(cell_rc[cid]["grid_c"])
        cell_r_arr[ci] = r
        cell_c_arr[ci] = c
        sp_map[:, 0, r + 1, c + 1] = np.log1p(raw_lag1[ci])
        sp_map[:, 1, r + 1, c + 1] = np.log1p(raw_roll4[ci])
        sp_map[:, 2, r + 1, c + 1] = raw_hist[ci]

    # Collect valid windows (t_idx >= seq_len - 1)
    valid_t = n_times - seq_len + 1
    total_n = n_cells * valid_t

    X_seq = np.empty((total_n, seq_len, n_feat), dtype=np.float32)
    X_spatial = np.empty((total_n, spatial_channels, 3, 3), dtype=np.float32)
    y = np.empty(total_n, dtype=np.float32)
    split_out = np.empty(total_n, dtype=object)
    cell_out = np.empty(total_n, dtype=object)
    ts_out = np.empty(total_n, dtype="datetime64[ns]")
    flat_X = np.empty((total_n, n_feat), dtype=np.float32)

    cursor = 0
    for ci, cid in enumerate(cells):
        r1 = cell_r_arr[ci]
        c1 = cell_c_arr[ci]
        # Slice all valid windows for this cell cleanly
        for ti in range(seq_len - 1, n_times):
            X_seq[cursor] = X_grid[ci, ti - seq_len + 1 : ti + 1, :]
            X_spatial[cursor] = sp_map[ti, :, r1 : r1 + 3, c1 : c1 + 3]
            y[cursor] = y_grid[ci, ti]
            split_out[cursor] = split_grid[ci, ti]
            cell_out[cursor] = cid
            ts_out[cursor] = times[ti]
            flat_X[cursor] = X_grid[ci, ti, :]
            cursor += 1

    return SpatioTemporalTensors(
        X_seq=X_seq,
        X_spatial=X_spatial,
        y=y,
        split=split_out,
        cell_ids=cell_out,
        timestamps=ts_out,
        flat_X=flat_X,
        feature_cols=list(feature_cols),
    )


def build_single_sample_tensors(
    panel_cell: pd.DataFrame,
    target_time: pd.Timestamp,
    spatial_patch: np.ndarray,
    feature_cols: List[str],
    scaler: Any,
    seq_len: int = 8,
    feature_overrides: Dict[str, float] | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct `(1, seq_len, F)` and `(1, C, 3, 3)` tensors for live / What-If inference.

    `feature_overrides` modifies the target timestamp step (and weather/calendar steps where
    applicable) so the actual trained neural network responds genuinely to user sliders.
    """
    hist = panel_cell[panel_cell["time_bucket"] <= target_time].sort_values("time_bucket").tail(seq_len).copy()
    if len(hist) < seq_len:
        # Pad from earliest available row if near start of panel
        pad = pd.concat([hist.iloc[[0]]] * (seq_len - len(hist)), ignore_index=True)
        hist = pd.concat([pad, hist], ignore_index=True)

    if feature_overrides:
        # Environmental overrides apply to the latest window step (and recent 2 steps for sustained weather)
        env_keys = {"rain_mm", "snowfall_cm", "visibility_m", "temperature_c", "wind_speed_kmh", "humidity_pct", "cloud_cover_pct", "is_freezing", "is_wet_or_icy"}
        for k, v in feature_overrides.items():
            if k in hist.columns:
                if k in env_keys:
                    hist.iloc[-min(3, len(hist)):, hist.columns.get_loc(k)] = v
                else:
                    hist.iloc[-1, hist.columns.get_loc(k)] = v

    X_scaled = scaler.transform(hist[feature_cols].to_numpy(dtype=np.float32)).astype(np.float32)
    return X_scaled[np.newaxis, :, :], spatial_patch[np.newaxis, :, :, :].astype(np.float32)
