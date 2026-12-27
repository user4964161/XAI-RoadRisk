"""Explainable AI engine: SHAP, Captum Integrated Gradients, Faithfulness & Stability tests.

Provides:
1. Global & local SHAP explanations via `shap.TreeExplainer` on the trained XGBoost model
   (fast, exact Shapley values across all permanent & temporary features).
2. Local & sequence-level Integrated Gradients via `captum.attr.IntegratedGradients` on the
   trained PyTorch `SpatioTemporalCNNLSTMAttention` model (with graceful custom IG fallback
   if Captum cuDNN backward constraints occur).
3. Permanent vs Temporary Risk Decomposition (sum of |attribution| and signed net contribution).
4. Explainability Validation Tests:
   - Faithfulness (feature deletion drop in predicted risk when top-k vs random features are masked).
   - Stability (Spearman rank correlation of attributions under small Gaussian input noise).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr

from src.features.sequences import build_spatiotemporal_tensors
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.utils.config import get_device, load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

# Human-readable display names for dashboard explanations
FEATURE_LABELS: Dict[str, str] = {
    "road_density": "Road Density (km/km²)",
    "intersection_count": "Intersection Count",
    "traffic_signal_count": "Traffic Signal Count",
    "avg_speed_limit": "Avg Speed Limit (km/h)",
    "major_road_ratio": "Major Arterial Ratio",
    "hist_cell_crash_rate": "Historical Cell Crash Rate",
    "hist_cell_hour_rate": "Historical Cell×Hour Rate",
    "cell_lat_norm": "Latitude Position",
    "cell_lon_norm": "Longitude Position",
    "is_arterial_hub": "Major Arterial Hub",
    "rain_mm": "Rainfall (mm / 3h)",
    "snowfall_cm": "Snowfall (cm / 3h)",
    "visibility_m": "Visibility (m)",
    "temperature_c": "Temperature (°C)",
    "wind_speed_kmh": "Wind Speed (km/h)",
    "humidity_pct": "Relative Humidity (%)",
    "cloud_cover_pct": "Cloud Cover (%)",
    "is_dark": "Darkness / Nighttime",
    "is_freezing": "Freezing Condition (≤0.5°C)",
    "is_wet_or_icy": "Wet / Icy Road Risk",
    "hour_sin": "Time of Day (sin)",
    "hour_cos": "Time of Day (cos)",
    "dow_sin": "Day of Week (sin)",
    "dow_cos": "Day of Week (cos)",
    "is_weekend": "Weekend Indicator",
    "is_rush_hour": "Peak Rush Hour",
    "lag_crash_1": "Crashes (Prev 3h)",
    "lag_crash_2": "Crashes (6h Ago)",
    "lag_crash_4": "Crashes (12h Ago)",
    "lag_crash_8": "Crashes (24h Ago)",
    "rolling_crash_4": "Rolling Crashes (12h)",
    "rolling_crash_8": "Rolling Crashes (24h)",
    "neighbor_lag_crash_1": "Neighbor Crashes (Prev 3h)",
    "neighbor_rolling_4": "Neighbor Rolling Crashes (12h)",
}


SPATIAL_CHANNEL_LABELS: List[str] = [
    "Neighbor Crashes (Prev 3h, log1p)",
    "Neighbor Rolling Crashes (12h, log1p)",
    "Neighbor Hist. Cell Rate (train prior)",
]


def build_zero_hazard_baselines(
    feature_cols: List[str],
    scaler: Any,
    seq_len: int,
    spatial_channels: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build physically neutral `zero_hazard` baselines for joint `(x_seq, x_spatial)` IG (R3-09).

    Dry, clear, mild weather with zero recent crashes in both sequence and 3x3 spatial branches,
    scaled using the training-only `StandardScaler`. Non-dynamic features remain at training mean (0.0).
    """
    neutral_raw = {
        "rain_mm": 0.0,
        "snowfall_cm": 0.0,
        "visibility_m": 16000.0,
        "temperature_c": 15.0,
        "wind_speed_kmh": 8.0,
        "humidity_pct": 50.0,
        "cloud_cover_pct": 20.0,
        "is_dark": 0.0,
        "is_freezing": 0.0,
        "is_wet_or_icy": 0.0,
        "is_weekend": 0.0,
        "is_rush_hour": 0.0,
        "lag_crash_1": 0.0,
        "lag_crash_2": 0.0,
        "lag_crash_4": 0.0,
        "lag_crash_8": 0.0,
        "rolling_crash_4": 0.0,
        "rolling_crash_8": 0.0,
        "neighbor_lag_crash_1": 0.0,
        "neighbor_rolling_4": 0.0,
    }
    neutral_scaled = np.zeros(len(feature_cols), dtype=np.float32)
    for fi, fname in enumerate(feature_cols):
        if fname in neutral_raw:
            neutral_scaled[fi] = float((neutral_raw[fname] - scaler.mean_[fi]) / max(scaler.scale_[fi], 1e-6))

    base_seq = np.tile(neutral_scaled, (1, seq_len, 1)).astype(np.float32)
    base_sp = np.zeros((1, spatial_channels, 3, 3), dtype=np.float32)
    return base_seq, base_sp


def compute_integrated_gradients_single(
    model: SpatioTemporalCNNLSTMAttention,
    x_seq: np.ndarray,
    x_spatial: np.ndarray,
    steps: int = 24,
    device: str = "cpu",
) -> Tuple[np.ndarray, np.ndarray]:
    """[LEGACY] Sequence-only Integrated Gradients holding `x_spatial` fixed with train_mean baseline.

    Retained only for backward compatibility; production code uses `compute_joint_integrated_gradients()`.
    """
    model.eval()
    # Disable cuDNN RNN backward error in eval mode by running IG on CPU safely when needed
    run_device = "cpu"
    model_cpu = model.to(run_device)

    x_t = torch.from_numpy(x_seq.astype(np.float32)).to(run_device)
    sp_t = torch.from_numpy(x_spatial.astype(np.float32)).to(run_device)
    baseline = torch.zeros_like(x_t)

    try:
        from captum.attr import IntegratedGradients

        def _forward_fn(seq_in: torch.Tensor) -> torch.Tensor:
            sp_rep = sp_t.expand(seq_in.size(0), -1, -1, -1)
            return model_cpu(seq_in, sp_rep)

        ig = IntegratedGradients(_forward_fn)
        attr = ig.attribute(x_t, baselines=baseline, n_steps=steps, internal_batch_size=min(steps, 16))
        attr_np = attr.squeeze(0).detach().cpu().numpy().astype(np.float32)
    except Exception as exc:
        LOGGER.warning("Captum IG fallback triggered (%s); using Riemann-sum IG.", exc)
        # Clean Riemann-sum Integrated Gradients fallback
        total_grad = torch.zeros_like(x_t)
        for alpha in np.linspace(0.0, 1.0, steps, endpoint=False) + 0.5 / steps:
            inp = (baseline + float(alpha) * (x_t - baseline)).detach().requires_grad_(True)
            out = model_cpu(inp, sp_t).sum()
            grad = torch.autograd.grad(out, inp)[0]
            total_grad += grad.detach()
        attr_np = (((x_t - baseline) * total_grad / steps).squeeze(0).cpu().numpy()).astype(np.float32)

    if device != "cpu":
        model.to(device)

    feat_attr = attr_np.sum(axis=0)
    return feat_attr, attr_np


def decompose_risk_groups(
    attributions: np.ndarray,
    feature_cols: List[str],
    perm_features: List[str],
    prior_features: List[str],
    temp_features: List[str],
    is_signed: bool = True,
) -> Dict[str, Any]:
    """Decompose associational (non-causal) model attributions across 3 feature groups (F-05).

    Groups:
    - Permanent: static road geometry & geographic coordinates.
    - Spatio-Temporal Prior: training-only historical crash rate & dynamic hour rate.
    - Temporary: lagged weather, time encodings, and recent crash context.

    Reports total absolute share (%), raw total |attr|, per-feature mean |attr| (normalized
    by group size), and — ONLY when `is_signed=True` — net signed contribution.
    """
    attrs = np.asarray(attributions, dtype=np.float64)
    groups = {
        "permanent": [feature_cols.index(f) for f in perm_features if f in feature_cols],
        "spatiotemporal_prior": [feature_cols.index(f) for f in prior_features if f in feature_cols],
        "temporary": [feature_cols.index(f) for f in temp_features if f in feature_cols],
    }

    abs_totals = {g: float(np.abs(attrs[idxs]).sum()) if idxs else 0.0 for g, idxs in groups.items()}
    grand_total = max(sum(abs_totals.values()), 1e-8)

    out: Dict[str, Any] = {
        "is_causal": False,
        "interpretation": "Associational model feature-attribution share (not causal risk decomposition).",
    }
    for g, idxs in groups.items():
        n_f = len(idxs)
        out[f"{g}_n_features"] = n_f
        out[f"{g}_total_abs"] = round(abs_totals[g], 5)
        out[f"{g}_pct"] = round(100.0 * abs_totals[g] / grand_total, 2)
        out[f"{g}_mean_abs_per_feature"] = round(abs_totals[g] / max(n_f, 1), 5)
        if is_signed:
            out[f"{g}_net_signed"] = round(float(attrs[idxs].sum()) if idxs else 0.0, 5)
    return out


def decompose_permanent_vs_temporary(
    attributions: np.ndarray,
    feature_cols: List[str],
    perm_features: List[str],
    temp_features: List[str],
) -> Dict[str, float]:
    """Legacy 2-group helper kept for backward compatibility (associational, non-causal)."""
    perm_idx = [feature_cols.index(f) for f in perm_features if f in feature_cols]
    temp_idx = [feature_cols.index(f) for f in temp_features if f in feature_cols]

    perm_abs = float(np.abs(attributions[perm_idx]).sum())
    temp_abs = float(np.abs(attributions[temp_idx]).sum())
    total_abs = max(perm_abs + temp_abs, 1e-8)

    return {
        "permanent_pct": round(100.0 * perm_abs / total_abs, 2),
        "temporary_pct": round(100.0 * temp_abs / total_abs, 2),
        "permanent_abs": round(perm_abs, 5),
        "temporary_abs": round(temp_abs, 5),
        "permanent_mean_abs_per_feature": round(perm_abs / max(len(perm_idx), 1), 5),
        "temporary_mean_abs_per_feature": round(temp_abs / max(len(temp_idx), 1), 5),
    }


def compute_joint_integrated_gradients(
    model: SpatioTemporalCNNLSTMAttention,
    x_seq: np.ndarray,
    x_spatial: np.ndarray,
    base_seq: np.ndarray | None = None,
    base_spatial: np.ndarray | None = None,
    steps: int = 32,
) -> Dict[str, Any]:
    """Compute JOINT Integrated Gradients over `(x_seq, x_spatial)` with convergence delta (F-11).

    Returns associational (non-causal) attributions for BOTH the sequence branch and
    the 3x3 spatial neighbor CNN branch, plus the exact completeness/convergence delta:
        delta = (sum(seq_attr) + sum(spatial_attr)) - (f(x) - f(baseline)).
    """
    model_cpu = model.to("cpu").eval()
    x_t = torch.from_numpy(x_seq.astype(np.float32))
    sp_t = torch.from_numpy(x_spatial.astype(np.float32))
    b_seq = torch.zeros_like(x_t) if base_seq is None else torch.from_numpy(base_seq.astype(np.float32))
    b_sp = torch.zeros_like(sp_t) if base_spatial is None else torch.from_numpy(base_spatial.astype(np.float32))

    with torch.no_grad():
        fx = float(model_cpu(x_t, sp_t).item())
        fb = float(model_cpu(b_seq, b_sp).item())
    target_diff = fx - fb

    try:
        from captum.attr import IntegratedGradients

        ig = IntegratedGradients(lambda s, sp: model_cpu(s, sp))
        attrs, conv_delta = ig.attribute(
            (x_t, sp_t),
            baselines=(b_seq, b_sp),
            n_steps=steps,
            internal_batch_size=min(steps, 16),
            return_convergence_delta=True,
        )
        seq_attr_np = attrs[0].squeeze(0).detach().cpu().numpy().astype(np.float32)
        sp_attr_np = attrs[1].squeeze(0).detach().cpu().numpy().astype(np.float32)
        delta_val = float(conv_delta.detach().cpu().numpy().ravel()[0])
    except Exception as exc:
        LOGGER.warning("Captum joint IG fallback triggered (%s); using Riemann sum.", exc)
        tot_g_seq = torch.zeros_like(x_t)
        tot_g_sp = torch.zeros_like(sp_t)
        for alpha in np.linspace(0.0, 1.0, steps, endpoint=False) + 0.5 / steps:
            inp_s = (b_seq + float(alpha) * (x_t - b_seq)).detach().requires_grad_(True)
            inp_sp = (b_sp + float(alpha) * (sp_t - b_sp)).detach().requires_grad_(True)
            out = model_cpu(inp_s, inp_sp).sum()
            gs, gsp = torch.autograd.grad(out, (inp_s, inp_sp))
            tot_g_seq += gs.detach()
            tot_g_sp += gsp.detach()
        seq_attr_np = (((x_t - b_seq) * tot_g_seq / steps).squeeze(0).cpu().numpy()).astype(np.float32)
        sp_attr_np = (((sp_t - b_sp) * tot_g_sp / steps).squeeze(0).cpu().numpy()).astype(np.float32)
        delta_val = float((seq_attr_np.sum() + sp_attr_np.sum()) - target_diff)

    return {
        "seq_time_feat_attr": seq_attr_np,               # (T, F)
        "seq_feat_attr": seq_attr_np.sum(axis=0),        # (F,)
        "spatial_attr": sp_attr_np,                      # (C_sp, 3, 3)
        "spatial_channel_attr": sp_attr_np.sum(axis=(1, 2)),  # (C_sp,)
        "logit_x": fx,
        "logit_baseline": fb,
        "logit_diff": target_diff,
        "convergence_delta": delta_val,
        "is_causal": False,
    }


def run_joint_ig_baseline_audit(cfg: Dict[str, Any] | None = None, n_samples: int = 20, steps: int = 32) -> Dict[str, Any]:
    """Compare joint `(x_seq, x_spatial)` IG across 3 baselines: train_mean, zero_hazard, low_risk_p05 (F-11)."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)
    proc_dir = resolve_path(cfg, "processed_dir")
    models_dir = resolve_path(cfg, "models_dir")
    metrics_dir = resolve_path(cfg, "metrics_dir")

    panel = pd.read_parquet(proc_dir / "panel_dataset.parquet")
    cell_meta = pd.read_parquet(proc_dir / "cell_metadata.parquet")
    sb = joblib.load(models_dir / "scaler.joblib")
    scaler = sb["scaler"]
    feature_cols: List[str] = sb["feature_cols"]
    seq_len = int(cfg["sequence"]["seq_len"])
    tensors = build_spatiotemporal_tensors(panel, cell_meta, feature_cols, scaler, seq_len=seq_len)

    ckpt = torch.load(models_dir / "cnn_lstm_attn.pt", map_location="cpu", weights_only=False)
    model = SpatioTemporalCNNLSTMAttention(**ckpt["model_kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Construct physically meaningful baseline vectors in StandardScaler space
    tr_flat = tensors.flat_X[tensors.split == "train"]
    low_p05_vec = np.quantile(tr_flat, 0.05, axis=0).astype(np.float32)
    zh_seq, zh_sp = build_zero_hazard_baselines(feature_cols, scaler, seq_len, spatial_channels=int(tensors.X_spatial.shape[1]))

    te_idx = np.where(tensors.split == "test")[0]
    pos_te = te_idx[tensors.y[te_idx] == 1]
    neg_te = te_idx[tensors.y[te_idx] == 0]
    chosen = np.concatenate([
        rng.choice(pos_te, size=n_samples // 2, replace=False),
        rng.choice(neg_te, size=n_samples - n_samples // 2, replace=False),
    ])

    baselines = {
        "train_mean": (np.zeros((1, seq_len, len(feature_cols)), dtype=np.float32), np.zeros((1, 3, 3, 3), dtype=np.float32)),
        "zero_hazard": (zh_seq, zh_sp),
        "low_risk_p05": (np.tile(low_p05_vec, (1, seq_len, 1)), np.zeros((1, 3, 3, 3), dtype=np.float32)),
    }

    noise_std = float(cfg["explainability"]["stability_noise_std"])
    report: Dict[str, Any] = {"n_samples": int(len(chosen)), "steps": steps, "is_causal": False, "baselines": {}}
    per_baseline_ranks: Dict[str, np.ndarray] = {}

    for bname, (b_seq, b_sp) in baselines.items():
        deltas, seq_shares, sp_shares, stab_corrs = [], [], [], []
        feat_abs_list = []
        for idx in chosen:
            xs = tensors.X_seq[idx : idx + 1]
            xp = tensors.X_spatial[idx : idx + 1]
            res = compute_joint_integrated_gradients(model, xs, xp, b_seq, b_sp, steps=steps)
            deltas.append(abs(res["convergence_delta"]))
            seq_m = float(np.abs(res["seq_feat_attr"]).sum())
            sp_m = float(np.abs(res["spatial_attr"]).sum())
            tot = max(seq_m + sp_m, 1e-8)
            seq_shares.append(100.0 * seq_m / tot)
            sp_shares.append(100.0 * sp_m / tot)
            feat_abs_list.append(np.abs(res["seq_feat_attr"]))

            # Noise stability check (first 10 samples)
            if len(stab_corrs) < 10:
                xs_n = xs + rng.normal(0.0, noise_std, size=xs.shape).astype(np.float32)
                xp_n = xp + rng.normal(0.0, noise_std, size=xp.shape).astype(np.float32)
                res_n = compute_joint_integrated_gradients(model, xs_n, xp_n, b_seq, b_sp, steps=steps)
                c, _ = spearmanr(res["seq_feat_attr"], res_n["seq_feat_attr"])
                if np.isfinite(c):
                    stab_corrs.append(float(c))

        mean_abs = np.mean(np.stack(feat_abs_list, axis=0), axis=0)
        per_baseline_ranks[bname] = mean_abs
        report["baselines"][bname] = {
            "mean_abs_convergence_delta": round(float(np.mean(deltas)), 5),
            "max_abs_convergence_delta": round(float(np.max(deltas)), 5),
            "seq_branch_share_pct": round(float(np.mean(seq_shares)), 2),
            "spatial_branch_share_pct": round(float(np.mean(sp_shares)), 2),
            "stability_spearman_mean": round(float(np.mean(stab_corrs)), 4),
            "stability_spearman_std": round(float(np.std(stab_corrs)), 4),
            "top_5_features": [feature_cols[i] for i in np.argsort(-mean_abs)[:5]],
        }

    # Baseline rank sensitivity (Spearman correlation of global rankings across baselines)
    pairs = [("train_mean", "zero_hazard"), ("train_mean", "low_risk_p05"), ("zero_hazard", "low_risk_p05")]
    report["baseline_rank_agreement"] = {
        f"{a}_vs_{b}": round(float(spearmanr(per_baseline_ranks[a], per_baseline_ranks[b]).statistic), 4)
        for a, b in pairs
    }
    report["note"] = "Joint IG attributes associational model sensitivity across both sequence and 3x3 spatial branches — not causal effects."

    out_path = metrics_dir / "ig_joint_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    LOGGER.info("F-11 Joint IG Audit saved to %s", out_path)
    return report


def run_explainability_pipeline(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Generate and persist SHAP values, IG validation, faithfulness, and stability metrics."""
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    rng = np.random.default_rng(seed)

    proc_dir = resolve_path(cfg, "processed_dir")
    models_dir = resolve_path(cfg, "models_dir")
    shap_dir = resolve_path(cfg, "shap_dir")
    metrics_dir = resolve_path(cfg, "metrics_dir")

    panel = pd.read_parquet(proc_dir / "panel_dataset.parquet")
    cell_meta = pd.read_parquet(proc_dir / "cell_metadata.parquet")
    scaler_bundle = joblib.load(models_dir / "scaler.joblib")
    scaler = scaler_bundle["scaler"]
    feature_cols: List[str] = scaler_bundle["feature_cols"]
    perm_features: List[str] = scaler_bundle["perm_features"]
    prior_features: List[str] = scaler_bundle.get("prior_features", [])
    temp_features: List[str] = scaler_bundle["temp_features"]
    seq_len = int(cfg["sequence"]["seq_len"])

    def _group_label(fname: str) -> str:
        if fname in perm_features:
            return "Permanent"
        if fname in prior_features:
            return "Spatio-Temporal Prior"
        return "Temporary"

    tensors = build_spatiotemporal_tensors(panel, cell_meta, feature_cols, scaler, seq_len=seq_len)
    te_idx = np.where(tensors.split == "test")[0]

    # Sample representative test instances (stratified to include high-risk cases!)
    sample_size = min(int(cfg["explainability"]["shap_sample_size"]), len(te_idx))
    pos_te = te_idx[tensors.y[te_idx] == 1]
    neg_te = te_idx[tensors.y[te_idx] == 0]
    n_pos = min(sample_size // 2, len(pos_te))
    n_neg = min(sample_size - n_pos, len(neg_te))
    chosen_idx = np.concatenate([
        rng.choice(pos_te, size=n_pos, replace=False),
        rng.choice(neg_te, size=n_neg, replace=False),
    ])
    rng.shuffle(chosen_idx)

    # 1. SHAP TreeExplainer on trained XGBoost
    LOGGER.info("Computing SHAP values (TreeExplainer on XGBoost) for %d test samples...", len(chosen_idx))
    xgb_model = joblib.load(models_dir / "xgboost.joblib")
    explainer = shap.TreeExplainer(xgb_model)
    X_sample = tensors.flat_X[chosen_idx]
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_vals = np.asarray(shap_vals, dtype=np.float32)

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[-1])
    else:
        base_val = float(base_val)

    # Save global SHAP summary dataframe
    mean_abs = np.abs(shap_vals).mean(axis=0)
    mean_signed = shap_vals.mean(axis=0)
    summary_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "label": [FEATURE_LABELS.get(f, f) for f in feature_cols],
            "group": [_group_label(f) for f in feature_cols],
            "mean_abs_shap": mean_abs,
            "mean_signed_shap": mean_signed,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    summary_df.to_csv(shap_dir / "shap_global_importance.csv", index=False)

    # Save sample-level SHAP bundle for interactive beeswarm / waterfall / dependence charts
    np.savez_compressed(
        shap_dir / "shap_sample_bundle.npz",
        shap_values=shap_vals,
        X_scaled=X_sample,
        y_true=tensors.y[chosen_idx],
        base_value=np.array([base_val], dtype=np.float32),
        feature_cols=np.array(feature_cols),
        cell_ids=tensors.cell_ids[chosen_idx].astype(str),
        timestamps=tensors.timestamps[chosen_idx].astype(str),
    )

    # Global 3-group associational attribution breakdown (is_signed=False since input is mean_abs!)
    global_decomp = decompose_risk_groups(mean_abs, feature_cols, perm_features, prior_features, temp_features, is_signed=False)
    LOGGER.info(
        "XGBoost SHAP global attribution -> Permanent: %.1f%% (%.4f/feat) | Spatio-Temporal Prior: %.1f%% (%.4f/feat) | Temporary: %.1f%% (%.4f/feat)",
        global_decomp["permanent_pct"], global_decomp["permanent_mean_abs_per_feature"],
        global_decomp["spatiotemporal_prior_pct"], global_decomp["spatiotemporal_prior_mean_abs_per_feature"],
        global_decomp["temporary_pct"], global_decomp["temporary_mean_abs_per_feature"],
    )

    # 2. Production Joint Integrated Gradients on trained PyTorch CNN-LSTM-Attention (R3-09: zero_hazard baseline)
    LOGGER.info("Computing Joint (x_seq, x_spatial) Integrated Gradients (zero_hazard baseline) on CNN-LSTM-Attention...")
    ckpt = torch.load(models_dir / "cnn_lstm_attn.pt", map_location="cpu", weights_only=False)
    dl_model = SpatioTemporalCNNLSTMAttention(**ckpt["model_kwargs"])
    dl_model.load_state_dict(ckpt["state_dict"])
    dl_model.eval()

    ig_steps = int(cfg["explainability"]["ig_steps"])
    zh_base_seq, zh_base_sp = build_zero_hazard_baselines(
        feature_cols, scaler, seq_len, spatial_channels=int(tensors.X_spatial.shape[1])
    )
    n_ig = min(40, len(chosen_idx))
    ig_idx = chosen_idx[:n_ig]
    ig_feat_attrs = []
    ig_time_attrs = []
    ig_spatial_attrs = []
    ig_conv_deltas = []
    ig_seq_shares = []
    ig_sp_shares = []
    for idx in ig_idx:
        jres = compute_joint_integrated_gradients(
            dl_model,
            tensors.X_seq[idx : idx + 1],
            tensors.X_spatial[idx : idx + 1],
            base_seq=zh_base_seq,
            base_spatial=zh_base_sp,
            steps=ig_steps,
        )
        fa = jres["seq_feat_attr"]
        ta = jres["seq_time_feat_attr"]
        sa = jres["spatial_attr"]
        ig_feat_attrs.append(fa)
        ig_time_attrs.append(ta)
        ig_spatial_attrs.append(sa)
        ig_conv_deltas.append(abs(float(jres["convergence_delta"])))
        seq_m = float(np.abs(fa).sum())
        sp_m = float(np.abs(sa).sum())
        tot_m = max(seq_m + sp_m, 1e-8)
        ig_seq_shares.append(100.0 * seq_m / tot_m)
        ig_sp_shares.append(100.0 * sp_m / tot_m)

    ig_feat_arr = np.stack(ig_feat_attrs, axis=0)         # (n_ig, F)
    ig_time_arr = np.stack(ig_time_attrs, axis=0)         # (n_ig, T, F)
    ig_spatial_arr = np.stack(ig_spatial_attrs, axis=0)   # (n_ig, C_sp, 3, 3)
    ig_global_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "label": [FEATURE_LABELS.get(f, f) for f in feature_cols],
            "group": [_group_label(f) for f in feature_cols],
            "mean_abs_ig": np.abs(ig_feat_arr).mean(axis=0),
            "mean_signed_ig": ig_feat_arr.mean(axis=0),
        }
    ).sort_values("mean_abs_ig", ascending=False).reset_index(drop=True)
    ig_global_df.to_csv(shap_dir / "ig_global_importance.csv", index=False)

    # Save 3x3 spatial neighbor CNN branch attribution summaries.
    # Documentation note:
    # - `ig_spatial_channels.csv` uses mean absolute net channel sums: mean(|sum_{3x3}(attr)|).
    # - `ig_spatial_mean_abs.npy` uses mean voxelwise absolute attribution: mean(|attr|).
    # - Branch share percentages compare sum(|sum_T(seq_attr)|) against sum(|spatial_attr|)
    #   (temporal attribution summed across timesteps before abs; spatial uses voxelwise abs).
    ig_sp_mean_abs = np.abs(ig_spatial_arr).mean(axis=0)        # (C_sp, 3, 3)
    ig_sp_chan_abs = np.abs(ig_spatial_arr.sum(axis=(2, 3))).mean(axis=0)   # (C_sp,)
    ig_sp_chan_signed = ig_spatial_arr.sum(axis=(2, 3)).mean(axis=0)        # (C_sp,)
    sp_tot_abs = max(float(ig_sp_chan_abs.sum()), 1e-8)
    ig_spatial_df = pd.DataFrame(
        {
            "channel": [f"spatial_ch_{ci}" for ci in range(len(ig_sp_chan_abs))],
            "label": [SPATIAL_CHANNEL_LABELS[ci] if ci < len(SPATIAL_CHANNEL_LABELS) else f"Spatial Channel {ci}" for ci in range(len(ig_sp_chan_abs))],
            "mean_abs_ig": ig_sp_chan_abs,
            "mean_signed_ig": ig_sp_chan_signed,
            "share_within_spatial_pct": np.round(100.0 * ig_sp_chan_abs / sp_tot_abs, 2),
        }
    )
    ig_spatial_df.to_csv(shap_dir / "ig_spatial_channels.csv", index=False)
    np.save(shap_dir / "ig_spatial_mean_abs.npy", ig_sp_mean_abs)

    ig_global_decomp = decompose_risk_groups(
        np.abs(ig_feat_arr).mean(axis=0), feature_cols, perm_features, prior_features, temp_features, is_signed=False
    )

    # Save IG temporal heatmap average (T x F)
    np.save(shap_dir / "ig_temporal_mean_abs.npy", np.abs(ig_time_arr).mean(axis=0))

    # 3. Faithfulness Test (Top-k Deletion Drop vs Random Deletion Drop on XGBoost + DL)
    faith_n = min(int(cfg["explainability"]["faithfulness_samples"]), len(chosen_idx))
    top_k = 5
    base_probs_xgb = xgb_model.predict_proba(X_sample[:faith_n])[:, 1]
    topk_drops = []
    rand_drops = []
    for i in range(faith_n):
        order = np.argsort(-np.abs(shap_vals[i]))
        top_feats = order[:top_k]
        rand_feats = rng.choice(len(feature_cols), size=top_k, replace=False)

        x_top = X_sample[i : i + 1].copy()
        x_top[0, top_feats] = 0.0  # Mean (scaled=0) baseline masking
        x_rnd = X_sample[i : i + 1].copy()
        x_rnd[0, rand_feats] = 0.0

        p_top = float(xgb_model.predict_proba(x_top)[0, 1])
        p_rnd = float(xgb_model.predict_proba(x_rnd)[0, 1])
        topk_drops.append(abs(float(base_probs_xgb[i]) - p_top))
        rand_drops.append(abs(float(base_probs_xgb[i]) - p_rnd))

    # DL Integrated Gradients Faithfulness Test
    dl_topk_drops, dl_rand_drops = [], []
    with torch.no_grad():
        for i in range(min(30, len(ig_idx))):
            idx = ig_idx[i]
            bx = torch.from_numpy(tensors.X_seq[idx : idx + 1])
            bsp = torch.from_numpy(tensors.X_spatial[idx : idx + 1])
            p0 = float(torch.sigmoid(dl_model(bx, bsp)).item())

            order = np.argsort(-np.abs(ig_feat_arr[i]))
            top_feats = order[:top_k]
            rand_feats = rng.choice(len(feature_cols), size=top_k, replace=False)

            bx_top = bx.clone()
            bx_top[:, :, top_feats] = 0.0
            bx_rnd = bx.clone()
            bx_rnd[:, :, rand_feats] = 0.0

            p_top = float(torch.sigmoid(dl_model(bx_top, bsp)).item())
            p_rnd = float(torch.sigmoid(dl_model(bx_rnd, bsp)).item())
            dl_topk_drops.append(abs(p0 - p_top))
            dl_rand_drops.append(abs(p0 - p_rnd))

    # F-04 / R3-09: Stability Test for Joint Integrated Gradients directly on CNN-LSTM-Attention
    ig_stab_n = min(15, len(ig_idx))
    noise_std = float(cfg["explainability"]["stability_noise_std"])
    ig_corrs = []
    for i in range(ig_stab_n):
        idx = ig_idx[i]
        noisy_seq = tensors.X_seq[idx : idx + 1] + rng.normal(0.0, noise_std, size=tensors.X_seq[idx : idx + 1].shape).astype(np.float32)
        noisy_sp = tensors.X_spatial[idx : idx + 1] + rng.normal(0.0, noise_std, size=tensors.X_spatial[idx : idx + 1].shape).astype(np.float32)
        jres_n = compute_joint_integrated_gradients(
            dl_model,
            noisy_seq,
            noisy_sp,
            base_seq=zh_base_seq,
            base_spatial=zh_base_sp,
            steps=ig_steps,
        )
        c, _ = spearmanr(ig_feat_arr[i], jres_n["seq_feat_attr"])
        if np.isfinite(c):
            ig_corrs.append(float(c))

    # 4. Stability Test for XGBoost Surrogate SHAP under small Gaussian noise
    stab_n = min(int(cfg["explainability"]["stability_samples"]), len(chosen_idx))
    X_noisy = X_sample[:stab_n] + rng.normal(0.0, noise_std, size=X_sample[:stab_n].shape).astype(np.float32)
    shap_noisy = explainer.shap_values(X_noisy)
    if isinstance(shap_noisy, list):
        shap_noisy = shap_noisy[1]
    corrs = []
    for i in range(stab_n):
        c, _ = spearmanr(shap_vals[i], shap_noisy[i])
        if np.isfinite(c):
            corrs.append(float(c))

    # Agreement between XGBoost SHAP and CNN-LSTM-Attention Integrated Gradients global rankings
    merged_ranks = summary_df[["feature", "mean_abs_shap"]].merge(ig_global_df[["feature", "mean_abs_ig"]], on="feature")
    cross_corr, _ = spearmanr(merged_ranks["mean_abs_shap"], merged_ranks["mean_abs_ig"])

    validation_metrics = {
        "shap_model": "XGBoost (Surrogate Tabular TreeExplainer — NOT CNN-LSTM)",
        "ig_model": "CNN-LSTM-Attention (Direct Captum Joint Integrated Gradients, zero_hazard baseline)",
        "ig_baseline": "zero_hazard",
        "ig_is_joint": True,
        "ig_is_causal": False,
        "ig_mean_abs_convergence_delta": round(float(np.mean(ig_conv_deltas)), 5),
        "ig_max_abs_convergence_delta": round(float(np.max(ig_conv_deltas)), 5),
        "ig_joint_seq_branch_share_pct": round(float(np.mean(ig_seq_shares)), 2),
        "ig_joint_spatial_branch_share_pct": round(float(np.mean(ig_sp_shares)), 2),
        "ig_spatial_channel_mean_abs": {
            SPATIAL_CHANNEL_LABELS[ci]: round(float(ig_sp_chan_abs[ci]), 5)
            for ci in range(len(ig_sp_chan_abs))
        },
        "shap_faithfulness_topk_prob_shift": round(float(np.mean(topk_drops)), 4),
        "shap_faithfulness_random_prob_shift": round(float(np.mean(rand_drops)), 4),
        "shap_faithfulness_ratio": round(float(np.mean(topk_drops) / max(np.mean(rand_drops), 1e-6)), 2),
        "ig_faithfulness_topk_prob_shift": round(float(np.mean(dl_topk_drops)), 4),
        "ig_faithfulness_random_prob_shift": round(float(np.mean(dl_rand_drops)), 4),
        "ig_faithfulness_ratio": round(float(np.mean(dl_topk_drops) / max(np.mean(dl_rand_drops), 1e-6)), 2),
        "shap_stability_spearman_mean": round(float(np.mean(corrs)), 4),
        "shap_stability_spearman_std": round(float(np.std(corrs)), 4),
        "ig_stability_spearman_mean": round(float(np.mean(ig_corrs)), 4) if ig_corrs else 0.0,
        "ig_stability_spearman_std": round(float(np.std(ig_corrs)), 4) if ig_corrs else 0.0,
        "shap_ig_global_rank_agreement": round(float(cross_corr) if np.isfinite(cross_corr) else 0.0, 4),
        "global_decomposition_shap": global_decomp,
        "global_decomposition_ig": ig_global_decomp,
        "noise_std_tested": noise_std,
        "top_k_masked": top_k,
    }
    with open(metrics_dir / "xai_validation.json", "w", encoding="utf-8") as fh:
        json.dump(validation_metrics, fh, indent=2)

    LOGGER.info("XAI Validation complete: %s", validation_metrics)
    return validation_metrics


if __name__ == "__main__":
    run_explainability_pipeline()
