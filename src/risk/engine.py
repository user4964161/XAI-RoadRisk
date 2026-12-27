"""Dynamic risk inference engine, What-If simulator, surge detector, and risk-aware router."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from src.explainability.xai import (
    FEATURE_LABELS,
    compute_integrated_gradients_single,
    decompose_risk_groups,
)
from src.features.sequences import build_single_sample_tensors
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.utils.config import get_device, load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def classify_risk_level(score: float, low_thr: float, high_thr: float) -> str:
    if score >= high_thr:
        return "HIGH"
    if score >= low_thr:
        return "MEDIUM"
    return "LOW"


def summarize_uncertainty(
    mc_std: float,
    mc_logit_std: float,
    mc_mutual_info: float,
    train_count: float,
    min_hist: float = 30.0,
) -> Dict[str, str]:
    """Return transparent uncertainty & data-coverage metadata (F-03).

    Does NOT claim calibrated HIGH/MEDIUM/LOW prediction confidence from raw MC Dropout std.
    """
    coverage = "ADEQUATE" if train_count >= min_hist else "LIMITED"
    if coverage == "LIMITED":
        note = (
            f"Limited training history ({int(train_count)} crashes in sector; threshold {int(min_hist)}). "
            f"Raw MC Dropout dispersion: prob σ={mc_std:.4f}, logit σ={mc_logit_std:.4f}, BALD MI={mc_mutual_info:.5f} "
            "(dispersion is not calibrated prediction confidence)."
        )
    else:
        note = (
            f"Adequate training history ({int(train_count)} crashes in sector). "
            f"Raw MC Dropout dispersion: prob σ={mc_std:.4f}, logit σ={mc_logit_std:.4f}, BALD MI={mc_mutual_info:.5f} "
            "(reported transparently; not calibrated error probability or confidence)."
        )
    return {
        "data_coverage": coverage,
        "uncertainty_note": note,
    }


class RiskAssessmentEngine:
    """Unified runtime engine powering dashboard live analysis, XAI, What-If, and routing."""

    def __init__(self, cfg: Dict[str, Any] | None = None) -> None:
        self.cfg = cfg or load_config()
        self.device = get_device()

        proc_dir = resolve_path(self.cfg, "processed_dir")
        models_dir = resolve_path(self.cfg, "models_dir")
        metrics_dir = resolve_path(self.cfg, "metrics_dir")
        ext_dir = resolve_path(self.cfg, "external_dir")

        self.panel = pd.read_parquet(proc_dir / "panel_dataset.parquet")
        self.cell_meta = pd.read_parquet(proc_dir / "cell_metadata.parquet")
        self.test_preds = pd.read_parquet(proc_dir / "test_predictions.parquet")
        self.bucket_h = int(self.cfg["data"]["time_bucket_hours"])

        # F-02: Load training-only (cell_id, hour) historical prior lookup for consistent What-If simulation
        priors_path = proc_dir / "cell_hour_priors.parquet"
        if priors_path.exists():
            priors_df = pd.read_parquet(priors_path)
            self.cell_hour_priors: Dict[Tuple[str, int], float] = {
                (str(r["cell_id"]), int(r["hour"])): float(r["hist_cell_hour_rate"])
                for _, r in priors_df.iterrows()
            }
        else:
            # Safe fallback strictly from training split of panel only
            tr_p = self.panel[self.panel["split"] == "train"]
            self.cell_hour_priors = {
                (str(k[0]), int(k[1])): float(v)
                for k, v in tr_p.groupby(["cell_id", "hour"])["target"].mean().items()
            }

        scaler_bundle = joblib.load(models_dir / "scaler.joblib")
        self.scaler = scaler_bundle["scaler"]
        self.feature_cols: List[str] = scaler_bundle["feature_cols"]
        self.perm_features: List[str] = scaler_bundle["perm_features"]
        self.prior_features: List[str] = scaler_bundle.get("prior_features", [])
        self.temp_features: List[str] = scaler_bundle["temp_features"]

        self.xgb_model = joblib.load(models_dir / "xgboost.joblib")
        self.calibrator = joblib.load(models_dir / "dl_calibrator.joblib")
        self.shap_explainer = shap.TreeExplainer(self.xgb_model)

        ckpt = torch.load(models_dir / "cnn_lstm_attn.pt", map_location="cpu", weights_only=False)
        self.seq_len = int(ckpt["seq_len"])
        self.dl_model = SpatioTemporalCNNLSTMAttention(**ckpt["model_kwargs"])
        self.dl_model.load_state_dict(ckpt["state_dict"])
        self.dl_model.eval()
        self.dl_model.to("cpu")  # Fast & deterministic for single-sample live UI / IG

        with open(metrics_dir / "thresholds.json", "r", encoding="utf-8") as fh:
            self.thresholds = json.load(fh)

        self.cell_rc = self.cell_meta.set_index("cell_id")[["grid_r", "grid_c"]].to_dict("index")
        self.graph_path = ext_dir / "chicago_drive.graphml"
        self._graph_cache = None

    def _calibrate(self, raw_prob: float) -> float:
        p = float(np.clip(raw_prob, 1e-5, 1.0 - 1e-5))
        logit = np.array([[np.log(p / (1.0 - p))]], dtype=np.float32)
        return float(self.calibrator.predict_proba(logit)[0, 1])

    def _build_spatial_patch(self, cell_id: str, target_time: pd.Timestamp) -> np.ndarray:
        """Build 3x3 neighbor spatial tensor `[log1p(lag1), log1p(roll4), hist_rate]` at `target_time`."""
        rc = self.cell_rc[cell_id]
        r0, c0 = int(rc["grid_r"]), int(rc["grid_c"])
        snap = self.panel[self.panel["time_bucket"] == target_time]
        rc_lookup = snap.set_index(["grid_r", "grid_c"])[["lag_crash_1", "rolling_crash_4", "hist_cell_crash_rate"]]
        patch = np.zeros((3, 3, 3), dtype=np.float32)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                key = (r0 + dr, c0 + dc)
                if key in rc_lookup.index:
                    row = rc_lookup.loc[key]
                    if isinstance(row, pd.DataFrame):
                        row = row.iloc[0]
                    patch[0, dr + 1, dc + 1] = float(np.log1p(row["lag_crash_1"]))
                    patch[1, dr + 1, dc + 1] = float(np.log1p(row["rolling_crash_4"]))
                    patch[2, dr + 1, dc + 1] = float(row["hist_cell_crash_rate"])
        return patch

    def predict_single(
        self,
        cell_id: str,
        target_time: pd.Timestamp,
        overrides: Dict[str, float] | None = None,
        mc_samples: int = 20,
    ) -> Dict[str, Any]:
        """Run actual trained CNN-LSTM-Attention + MC Dropout + XGBoost for a cell & timestamp."""
        panel_cell = self.panel[self.panel["cell_id"] == cell_id]
        patch = self._build_spatial_patch(cell_id, target_time)
        x_seq, x_sp = build_single_sample_tensors(
            panel_cell, target_time, patch, self.feature_cols, self.scaler, seq_len=self.seq_len, feature_overrides=overrides
        )

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.cfg["project"]["seed"]))
            mc_out = self.dl_model.predict_proba_mc(
                torch.from_numpy(x_seq),
                torch.from_numpy(x_sp),
                n_samples=mc_samples,
            )
        raw_prob = float(mc_out["mean_prob"][0])
        mc_std = float(mc_out["std_prob"][0])
        mc_logit_std = float(mc_out["std_logit"][0])
        mc_mi = float(mc_out["mutual_info"][0])
        mc_entropy = float(mc_out["pred_entropy"][0])
        risk_score = self._calibrate(raw_prob)
        risk_level = classify_risk_level(
            risk_score,
            float(self.thresholds["risk_low_threshold"]),
            float(self.thresholds["risk_high_threshold"]),
        )

        # XGBoost prediction on latest timestep for transparent cross-model check
        xgb_prob = float(self.xgb_model.predict_proba(x_seq[0, -1:, :])[0, 1])

        cell_info = self.cell_meta[self.cell_meta["cell_id"] == cell_id].iloc[0]
        train_cnt = float(cell_info.get("train_crash_count", 0))
        unc_meta = summarize_uncertainty(
            mc_std=mc_std,
            mc_logit_std=mc_logit_std,
            mc_mutual_info=mc_mi,
            train_count=train_cnt,
            min_hist=float(self.cfg["risk"]["min_history_for_high_conf"]),
        )

        return {
            "cell_id": cell_id,
            "road_name": str(cell_info["road_name"]),
            "time_bucket": str(target_time),
            "dl_prob_raw": raw_prob,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "mc_std": mc_std,
            "mc_logit_std": mc_logit_std,
            "mc_mutual_info": mc_mi,
            "mc_pred_entropy": mc_entropy,
            "ci_low": self._calibrate(float(mc_out["p05"][0])),
            "ci_high": self._calibrate(float(mc_out["p95"][0])),
            "xgb_prob": xgb_prob,
            "data_coverage": unc_meta["data_coverage"],
            "uncertainty_note": unc_meta["uncertainty_note"],
            "attention_weights": mc_out["attention_weights"][0].tolist(),
            "x_seq": x_seq,
            "x_sp": x_sp,
            "train_crash_count": int(train_cnt),
        }

    def explain_single(
        self,
        cell_id: str,
        target_time: pd.Timestamp,
        overrides: Dict[str, float] | None = None,
        compute_ig: bool = True,
        ig_steps: int = 20,
    ) -> Dict[str, Any]:
        """Return SHAP, Integrated Gradients, and Permanent vs Temporary decomposition for one prediction."""
        pred = self.predict_single(cell_id, target_time, overrides=overrides, mc_samples=20)
        x_last = pred["x_seq"][0, -1:, :]

        # SHAP (exact TreeExplainer on XGBoost)
        sv = self.shap_explainer.shap_values(x_last)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv[0], dtype=np.float32)

        raw_row = self.panel[(self.panel["cell_id"] == cell_id) & (self.panel["time_bucket"] == target_time)].iloc[0].copy()
        if overrides:
            for k, v in overrides.items():
                if k in raw_row.index:
                    raw_row[k] = v

        def _group_label(fname: str) -> str:
            if fname in self.perm_features:
                return "Permanent"
            if fname in self.prior_features:
                return "Spatio-Temporal Prior"
            return "Temporary"

        shap_df = pd.DataFrame(
            {
                "feature": self.feature_cols,
                "label": [FEATURE_LABELS.get(f, f) for f in self.feature_cols],
                "group": [_group_label(f) for f in self.feature_cols],
                "raw_value": [float(raw_row[f]) if f in raw_row.index else 0.0 for f in self.feature_cols],
                "shap_value": sv,
                "abs_shap": np.abs(sv),
            }
        ).sort_values("abs_shap", ascending=False).reset_index(drop=True)

        decomp_shap = decompose_risk_groups(sv, self.feature_cols, self.perm_features, self.prior_features, self.temp_features, is_signed=True)

        result: Dict[str, Any] = {
            "prediction": {k: v for k, v in pred.items() if k not in {"x_seq", "x_sp"}},
            "shap_table": shap_df,
            "shap_model_label": "XGBoost Surrogate (TreeExplainer — not CNN-LSTM)",
            "decomposition_shap": decomp_shap,
            "raw_context": raw_row.to_dict(),
        }

        if compute_ig:
            ig_feat, ig_time = compute_integrated_gradients_single(
                self.dl_model, pred["x_seq"], pred["x_sp"], steps=ig_steps, device="cpu"
            )
            ig_df = pd.DataFrame(
                {
                    "feature": self.feature_cols,
                    "label": [FEATURE_LABELS.get(f, f) for f in self.feature_cols],
                    "group": [_group_label(f) for f in self.feature_cols],
                    "ig_value": ig_feat,
                    "abs_ig": np.abs(ig_feat),
                }
            ).sort_values("abs_ig", ascending=False).reset_index(drop=True)
            result["ig_table"] = ig_df
            result["ig_time_matrix"] = ig_time
            result["decomposition_ig"] = decompose_risk_groups(ig_feat, self.feature_cols, self.perm_features, self.prior_features, self.temp_features, is_signed=True)

        return result

    def run_what_if(
        self,
        cell_id: str,
        target_time: pd.Timestamp,
        rain_mm: float,
        visibility_m: float,
        temperature_c: float,
        wind_speed_kmh: float,
        hour: int,
        dow: int,
    ) -> Dict[str, Any]:
        """Run actual trained CNN-LSTM-Attention before & after environmental/temporal changes (F-02 fixed)."""
        base_pred = self.predict_single(cell_id, target_time, overrides=None, mc_samples=20)
        raw_row = self.panel[(self.panel["cell_id"] == cell_id) & (self.panel["time_bucket"] == target_time)].iloc[0]

        # Snap simulated hour to the training 3-hour bucket (e.g., 0, 3, 6, 9, 12, 15, 18, 21)
        bucket_hour = (int(hour) // self.bucket_h) * self.bucket_h
        base_hour = int(raw_row["hour"])
        base_dow = int(raw_row["dow"])

        overrides: Dict[str, float] = {}

        # Only override environmental features that actually differ from baseline (preserves exact delta=0.0 on unchanged inputs)
        rain_changed = not np.isclose(float(rain_mm), float(raw_row["rain_mm"]), atol=1e-4)
        temp_changed = not np.isclose(float(temperature_c), float(raw_row["temperature_c"]), atol=1e-4)
        vis_changed = not np.isclose(float(visibility_m), float(raw_row["visibility_m"]), atol=1e-3)
        wind_changed = not np.isclose(float(wind_speed_kmh), float(raw_row["wind_speed_kmh"]), atol=1e-4)

        if rain_changed:
            overrides["rain_mm"] = float(rain_mm)
        if temp_changed:
            overrides["temperature_c"] = float(temperature_c)
            overrides["is_freezing"] = 1.0 if temperature_c <= 0.5 else 0.0
        if vis_changed:
            overrides["visibility_m"] = float(visibility_m)
        if wind_changed:
            overrides["wind_speed_kmh"] = float(wind_speed_kmh)
        if rain_changed or temp_changed:
            snow_est = max(0.0, float(rain_mm) * 0.6) if float(temperature_c) <= 0.5 else 0.0
            overrides["snowfall_cm"] = float(snow_est)
            overrides["is_wet_or_icy"] = 1.0 if (float(rain_mm) > 0.2 or snow_est > 0.05) else 0.0

        # F-02 FIX: Update ALL temporal encodings AND training-only hist_cell_hour_rate consistently!
        if bucket_hour != base_hour:
            month = int(target_time.month)
            sunrise = [7.3, 6.8, 7.0, 6.2, 5.5, 5.3, 5.5, 6.0, 6.5, 7.1, 6.7, 7.2][month - 1]
            sunset = [16.8, 17.4, 18.9, 19.6, 20.1, 20.5, 20.4, 19.8, 19.0, 18.1, 16.6, 16.4][month - 1]
            fallback_rate = float(raw_row["hist_cell_crash_rate"])
            updated_prior = float(self.cell_hour_priors.get((str(cell_id), bucket_hour), fallback_rate))
            overrides["hour_sin"] = float(np.sin(2.0 * np.pi * bucket_hour / 24.0))
            overrides["hour_cos"] = float(np.cos(2.0 * np.pi * bucket_hour / 24.0))
            overrides["is_dark"] = 1.0 if (bucket_hour < sunrise or bucket_hour >= sunset) else 0.0
            overrides["hist_cell_hour_rate"] = updated_prior

        if int(dow) != base_dow:
            overrides["dow_sin"] = float(np.sin(2.0 * np.pi * int(dow) / 7.0))
            overrides["dow_cos"] = float(np.cos(2.0 * np.pi * int(dow) / 7.0))
            overrides["is_weekend"] = 1.0 if int(dow) >= 5 else 0.0

        if bucket_hour != base_hour or int(dow) != base_dow:
            overrides["is_rush_hour"] = 1.0 if (bucket_hour in (6, 9, 15, 18) and int(dow) < 5) else 0.0

        sim_pred = self.predict_single(cell_id, target_time, overrides=(overrides if overrides else None), mc_samples=20)
        sim_env = {
            "rain_mm": float(overrides.get("rain_mm", raw_row["rain_mm"])),
            "snowfall_cm": float(overrides.get("snowfall_cm", raw_row["snowfall_cm"])),
            "visibility_m": float(overrides.get("visibility_m", raw_row["visibility_m"])),
            "temperature_c": float(overrides.get("temperature_c", raw_row["temperature_c"])),
            "wind_speed_kmh": float(overrides.get("wind_speed_kmh", raw_row["wind_speed_kmh"])),
            "is_freezing": float(overrides.get("is_freezing", raw_row["is_freezing"])),
            "is_wet_or_icy": float(overrides.get("is_wet_or_icy", raw_row["is_wet_or_icy"])),
            "is_dark": float(overrides.get("is_dark", raw_row["is_dark"])),
            "is_weekend": float(overrides.get("is_weekend", raw_row["is_weekend"])),
            "is_rush_hour": float(overrides.get("is_rush_hour", raw_row["is_rush_hour"])),
            "hist_cell_hour_rate": float(overrides.get("hist_cell_hour_rate", raw_row["hist_cell_hour_rate"])),
            "bucket_hour": bucket_hour,
            "dow": int(dow),
        }
        return {
            "baseline": {k: v for k, v in base_pred.items() if k not in {"x_seq", "x_sp"}},
            "simulated": {k: v for k, v in sim_pred.items() if k not in {"x_seq", "x_sp"}},
            "delta_score": float(sim_pred["risk_score"] - base_pred["risk_score"]),
            "delta_raw_prob": float(sim_pred["dl_prob_raw"] - base_pred["dl_prob_raw"]),
            "delta_xgb_prob": float(sim_pred["xgb_prob"] - base_pred["xgb_prob"]),
            "baseline_env": {
                "rain_mm": float(raw_row["rain_mm"]),
                "visibility_m": float(raw_row["visibility_m"]),
                "temperature_c": float(raw_row["temperature_c"]),
                "wind_speed_kmh": float(raw_row["wind_speed_kmh"]),
                "hour": base_hour,
                "dow": base_dow,
                "is_dark": float(raw_row["is_dark"]),
                "hist_cell_hour_rate": float(raw_row["hist_cell_hour_rate"]),
            },
            "simulated_env": sim_env,
            "applied_overrides": overrides,
        }

    def compare_routes(
        self,
        origin_cell: str,
        dest_cell: str,
        target_time: pd.Timestamp,
        risk_weight: float = 3.0,
    ) -> Dict[str, Any] | None:
        """Optional advanced module: compare fastest vs risk-aware route on real OSMnx drive graph."""
        if not self.graph_path.exists():
            return None
        import networkx as nx
        import osmnx as ox

        if self._graph_cache is None:
            self._graph_cache = ox.load_graphml(self.graph_path)
        G = self._graph_cache

        orig_row = self.cell_meta[self.cell_meta["cell_id"] == origin_cell].iloc[0]
        dest_row = self.cell_meta[self.cell_meta["cell_id"] == dest_cell].iloc[0]
        orig_node = ox.distance.nearest_nodes(G, float(orig_row["lon_center"]), float(orig_row["lat_center"]))
        dest_node = ox.distance.nearest_nodes(G, float(dest_row["lon_center"]), float(dest_row["lat_center"]))
        if orig_node == dest_node:
            return None

        # Lookup predicted risk per grid cell at target_time
        snap = self.test_preds[self.test_preds["time_bucket"] == target_time]
        risk_map = snap.set_index("cell_id")["dl_risk_score"].to_dict()
        bbox = self.cfg["data"]["bbox"]
        lat_s = float(self.cfg["data"]["grid_lat_step"])
        lon_s = float(self.cfg["data"]["grid_lon_step"])
        default_risk = float(np.mean(list(risk_map.values()))) if risk_map else 0.1

        # Compute travel time and risk-penalized cost per edge
        for u, v, k, data in G.edges(keys=True, data=True):
            length_m = float(data.get("length", 50.0))
            travel_s = length_m / 11.1  # ~40 km/h urban arterial baseline
            nu = G.nodes[u]
            r = int(np.floor((float(nu["y"]) - bbox["lat_min"]) / lat_s))
            c = int(np.floor((float(nu["x"]) - bbox["lon_min"]) / lon_s))
            cid = f"{r}_{c}"
            cell_risk = float(risk_map.get(cid, default_risk))
            data["travel_time_s"] = travel_s
            data["edge_risk"] = cell_risk
            data["risk_cost"] = travel_s * (1.0 + risk_weight * cell_risk)

        try:
            fast_path = nx.shortest_path(G, orig_node, dest_node, weight="travel_time_s")
            safe_path = nx.shortest_path(G, orig_node, dest_node, weight="risk_cost")
        except nx.NetworkXNoPath:
            return None

        def _summarize_path(path: List[Any]) -> Dict[str, Any]:
            coords = [(float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in path]
            total_len = 0.0
            total_time = 0.0
            risk_sum = 0.0
            for a, b in zip(path[:-1], path[1:]):
                edata = min(G.get_edge_data(a, b).values(), key=lambda d: d.get("travel_time_s", 1e9))
                ln = float(edata.get("length", 0.0))
                total_len += ln
                total_time += float(edata.get("travel_time_s", 0.0))
                risk_sum += float(edata.get("edge_risk", default_risk)) * ln
            return {
                "coords": coords,
                "distance_km": round(total_len / 1000.0, 2),
                "travel_min": round(total_time / 60.0, 1),
                "avg_risk": round(risk_sum / max(total_len, 1.0), 4),
            }

        return {
            "fastest": _summarize_path(fast_path),
            "safest": _summarize_path(safe_path),
            "origin_name": str(orig_row["road_name"]),
            "dest_name": str(dest_row["road_name"]),
        }
