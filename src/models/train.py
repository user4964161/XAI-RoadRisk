"""End-to-end training, chronological evaluation, MC Dropout inference, and ablation pipeline.

Trains and compares all 5 required models on identical chronological splits:
1. Historical Accident Frequency (empirical prior)
2. Logistic Regression
3. Random Forest
4. XGBoost
5. CNN-LSTM with Temporal Attention (+ 2D Spatial Neighbor CNN)

Also runs systematic ablation experiments:
- Full CNN-LSTM-Attn (Spatial + Temporal Attn + All Features)
- w/o Spatial 2D CNN
- w/o Temporal Attention
- w/o Weather Features
- w/o Road Topology Features

Zero test-set tuning: classification thresholds and early stopping use VALIDATION only.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features.sequences import build_spatiotemporal_tensors
from src.models.baselines import (
    HistoricalFrequencyBaseline,
    build_logistic_regression,
    build_random_forest,
    build_xgboost,
)
from src.models.cnn_lstm_attn import SpatioTemporalCNNLSTMAttention
from src.models.metrics import (
    compute_classification_metrics,
    compute_pr_curve_points,
    evaluate_uncertainty_metric,
    find_best_f1_threshold,
)
from src.utils.config import get_device, load_config, resolve_path
from src.utils.logger import get_logger

LOGGER = get_logger(__name__)


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch RNGs and configure deterministic cuDNN where supported (F-12)."""
    import os

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_seeded_loader(dataset: TensorDataset, batch_size: int, shuffle: bool, seed: int = 42) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=gen if shuffle else None,
        worker_init_fn=_seed_worker,
    )


def _train_torch_model(
    model: SpatioTemporalCNNLSTMAttention,
    X_seq_tr: np.ndarray,
    X_sp_tr: np.ndarray,
    y_tr: np.ndarray,
    X_seq_va: np.ndarray,
    X_sp_va: np.ndarray,
    y_va: np.ndarray,
    cfg_m: Dict[str, Any],
    device: str,
    max_epochs: int | None = None,
    use_spatial: bool = True,
    seed: int = 42,
) -> Tuple[SpatioTemporalCNNLSTMAttention, Dict[str, List[float]], float]:
    """Train PyTorch model with weighted BCE loss, AdamW, cosine LR, and validation PR-AUC early stopping."""
    model = model.to(device)
    batch_size = int(cfg_m["batch_size"])
    epochs = int(max_epochs or cfg_m["epochs"])
    lr = float(cfg_m["learning_rate"])
    wd = float(cfg_m["weight_decay"])
    patience = int(cfg_m["patience"])
    pos_rate = float(np.clip(y_tr.mean(), 1e-4, 0.999))
    pos_w = min(float((1.0 - pos_rate) / pos_rate), float(cfg_m.get("pos_weight_cap", 12.0)))

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    train_ds = TensorDataset(
        torch.from_numpy(X_seq_tr),
        torch.from_numpy(X_sp_tr),
        torch.from_numpy(y_tr),
    )
    train_loader = _make_seeded_loader(train_ds, batch_size=batch_size, shuffle=True, seed=seed)

    val_ds = TensorDataset(
        torch.from_numpy(X_seq_va),
        torch.from_numpy(X_sp_va),
        torch.from_numpy(y_va),
    )
    val_loader = _make_seeded_loader(val_ds, batch_size=batch_size * 2, shuffle=False, seed=seed)

    from sklearn.metrics import average_precision_score

    best_pr_auc = -1.0
    best_state = None
    no_improve = 0
    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_pr_auc": []}

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        n_tr = 0
        for bx, bsp, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            bsp = bsp.to(device, non_blocking=True) if use_spatial else None
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx, bsp)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * len(by)
            n_tr += len(by)
        scheduler.step()

        model.eval()
        va_loss_sum = 0.0
        n_va = 0
        va_probs = []
        with torch.no_grad():
            for bx, bsp, by in val_loader:
                bx = bx.to(device, non_blocking=True)
                bsp = bsp.to(device, non_blocking=True) if use_spatial else None
                by = by.to(device, non_blocking=True)
                logits = model(bx, bsp)
                loss = criterion(logits, by)
                va_loss_sum += float(loss.item()) * len(by)
                n_va += len(by)
                va_probs.append(torch.sigmoid(logits).cpu().numpy())

        va_prob_arr = np.concatenate(va_probs)
        va_pr_auc = float(average_precision_score(y_va, va_prob_arr))
        tr_loss = tr_loss_sum / max(n_tr, 1)
        va_loss = va_loss_sum / max(n_va, 1)
        history["train_loss"].append(round(tr_loss, 5))
        history["val_loss"].append(round(va_loss, 5))
        history["val_pr_auc"].append(round(va_pr_auc, 5))

        LOGGER.info(
            "  Epoch %02d/%02d | tr_loss=%.4f | va_loss=%.4f | va_PR-AUC=%.4f | %.1fs",
            ep, epochs, tr_loss, va_loss, va_pr_auc, time.time() - t0,
        )

        if va_pr_auc > best_pr_auc + 1e-4:
            best_pr_auc = va_pr_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                LOGGER.info("  Early stopping triggered at epoch %d (best val PR-AUC=%.4f)", ep, best_pr_auc)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, best_pr_auc


def _predict_torch_batched(
    model: SpatioTemporalCNNLSTMAttention,
    X_seq: np.ndarray,
    X_sp: np.ndarray,
    device: str,
    batch_size: int = 1024,
    mc_samples: int = 0,
    use_spatial: bool = True,
) -> Dict[str, np.ndarray]:
    """Batched inference supporting deterministic or MC Dropout uncertainty estimation."""
    model.eval()
    n = len(X_seq)
    means, stds, l_stds, entropies, mis, attns = [], [], [], [], [], []
    for i in range(0, n, batch_size):
        bx = torch.from_numpy(X_seq[i : i + batch_size]).to(device)
        bsp = torch.from_numpy(X_sp[i : i + batch_size]).to(device) if use_spatial else None
        if mc_samples > 1:
            out = model.predict_proba_mc(bx, bsp, n_samples=mc_samples)
            means.append(out["mean_prob"])
            stds.append(out["std_prob"])
            l_stds.append(out["std_logit"])
            entropies.append(out["pred_entropy"])
            mis.append(out["mutual_info"])
            attns.append(out["attention_weights"])
        else:
            with torch.no_grad():
                logits, aw = model(bx, bsp, return_attention=True)
                p = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            means.append(p)
            zeros = np.zeros_like(p)
            stds.append(zeros)
            l_stds.append(zeros)
            entropies.append(zeros)
            mis.append(zeros)
            attns.append(aw.cpu().numpy().astype(np.float32))
    return {
        "mean_prob": np.concatenate(means),
        "std_prob": np.concatenate(stds),
        "std_logit": np.concatenate(l_stds),
        "pred_entropy": np.concatenate(entropies),
        "mutual_info": np.concatenate(mis),
        "attention_weights": np.concatenate(attns),
    }


def _calibrate_probs_platt(val_probs: np.ndarray, y_val: np.ndarray, test_probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Any]:
    """Isotonic/Platt probability calibration fit on validation logits only for meaningful risk scores."""
    from sklearn.linear_model import LogisticRegression

    def _logit(p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, 1e-5, 1.0 - 1e-5)
        return np.log(pc / (1.0 - pc)).reshape(-1, 1)

    cal = LogisticRegression(C=1.0)
    cal.fit(_logit(val_probs), y_val.astype(int))
    val_cal = cal.predict_proba(_logit(val_probs))[:, 1].astype(np.float32)
    test_cal = cal.predict_proba(_logit(test_probs))[:, 1].astype(np.float32)
    return val_cal, test_cal, cal


def run_training(cfg: Dict[str, Any] | None = None, run_ablation: bool = True) -> Dict[str, Any]:
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)
    device = get_device()
    LOGGER.info("Training device: %s", device)

    proc_dir = resolve_path(cfg, "processed_dir")
    models_dir = resolve_path(cfg, "models_dir")
    metrics_dir = resolve_path(cfg, "metrics_dir")

    panel = pd.read_parquet(proc_dir / "panel_dataset.parquet")
    cell_meta = pd.read_parquet(proc_dir / "cell_metadata.parquet")
    scaler_bundle = joblib.load(models_dir / "scaler.joblib")
    scaler = scaler_bundle["scaler"]
    feature_cols: List[str] = scaler_bundle["feature_cols"]
    seq_len = int(cfg["sequence"]["seq_len"])

    LOGGER.info("Building spatiotemporal sequence & 3x3 spatial patch tensors...")
    tensors = build_spatiotemporal_tensors(panel, cell_meta, feature_cols, scaler, seq_len=seq_len)

    tr_mask = tensors.split == "train"
    va_mask = tensors.split == "val"
    te_mask = tensors.split == "test"
    LOGGER.info("Split sizes: train=%d | val=%d | test=%d | pos_rate_te=%.4f", tr_mask.sum(), va_mask.sum(), te_mask.sum(), tensors.y[te_mask].mean())

    # Align panel rows matching valid sequence windows for Historical Frequency baseline
    te_df_align = pd.DataFrame({"cell_id": tensors.cell_ids[te_mask], "time_bucket": pd.to_datetime(tensors.timestamps[te_mask])})
    va_df_align = pd.DataFrame({"cell_id": tensors.cell_ids[va_mask], "time_bucket": pd.to_datetime(tensors.timestamps[va_mask])})
    tr_df_align = panel[panel["split"] == "train"][["cell_id", "time_bucket", "target"]].copy()

    pos_rate_tr = float(tensors.y[tr_mask].mean())
    pos_weight = min((1.0 - pos_rate_tr) / max(pos_rate_tr, 1e-4), float(cfg["model"]["cnn_lstm_attn"]["pos_weight_cap"]))

    all_metrics: List[Dict[str, Any]] = []
    pr_curves: Dict[str, Dict[str, List[float]]] = {}
    val_preds: Dict[str, np.ndarray] = {}
    test_preds: Dict[str, np.ndarray] = {}

    def _record_model(
        name: str,
        val_p: np.ndarray,
        test_p: np.ndarray,
        extra: Dict[str, Any] | None = None,
        save_calibrator_path: Any = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # F-08: Validation-only Platt calibration for EVERY model so Brier & ECE are apples-to-apples!
        val_cal_m, test_cal_m, cal_m = _calibrate_probs_platt(val_p, tensors.y[va_mask], test_p)
        if save_calibrator_path is not None:
            joblib.dump(cal_m, save_calibrator_path)

        # Discrimination & threshold metrics (val-only threshold selection on raw probabilities)
        thresh = find_best_f1_threshold(tensors.y[va_mask], val_p)
        m_val = compute_classification_metrics(tensors.y[va_mask], val_p, threshold=thresh)
        m_test = compute_classification_metrics(tensors.y[te_mask], test_p, threshold=thresh)

        # Fair calibrated metrics (val-only Platt scaling; val-only threshold on calibrated probabilities)
        cal_thresh = find_best_f1_threshold(tensors.y[va_mask], val_cal_m)
        m_test_cal = compute_classification_metrics(tensors.y[te_mask], test_cal_m, threshold=cal_thresh)

        rec = {
            "model": name,
            "val_pr_auc": m_val["pr_auc"],
            "val_roc_auc": m_val["roc_auc"],
            **m_test,
            "brier_raw": m_test["brier_score"],
            "ece_raw": m_test["ece"],
            "mean_pred_raw": m_test["mean_pred"],
            "brier_cal": m_test_cal["brier_score"],
            "ece_cal": m_test_cal["ece"],
            "mean_pred_cal": m_test_cal["mean_pred"],
            "cal_threshold": m_test_cal["threshold"],
        }
        if extra:
            rec.update(extra)
        all_metrics.append(rec)
        rec_c, prec_c = compute_pr_curve_points(tensors.y[te_mask], test_p)
        pr_curves[name] = {"recall": [round(float(x), 4) for x in rec_c], "precision": [round(float(x), 4) for x in prec_c]}
        val_preds[name] = val_p.astype(np.float32)
        test_preds[name] = test_p.astype(np.float32)
        LOGGER.info(
            "[%s] TEST | PR-AUC=%.4f | ROC-AUC=%.4f | F1=%.4f | Prec=%.4f | Rec=%.4f | FAR=%.4f | Brier(raw/cal)=%.4f/%.4f | ECE(raw/cal)=%.4f/%.4f",
            name, m_test["pr_auc"], m_test["roc_auc"], m_test["f1"], m_test["precision"], m_test["recall"],
            m_test["false_alarm_rate"], m_test["brier_score"], m_test_cal["brier_score"], m_test["ece"], m_test_cal["ece"],
        )
        return val_cal_m, test_cal_m

    # 1. Historical Accident Frequency Baseline
    LOGGER.info("Training 1/5: Historical Accident Frequency Baseline...")
    hist_model = HistoricalFrequencyBaseline().fit(tr_df_align)
    joblib.dump(hist_model, models_dir / "historical_baseline.joblib")
    _record_model(
        "Historical Frequency",
        hist_model.predict_proba(va_df_align),
        hist_model.predict_proba(te_df_align),
    )

    # 2. Logistic Regression
    LOGGER.info("Training 2/5: Logistic Regression...")
    lr_model = build_logistic_regression(cfg, seed=seed)
    lr_model.fit(tensors.flat_X[tr_mask], tensors.y[tr_mask])
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib")
    _record_model(
        "Logistic Regression",
        lr_model.predict_proba(tensors.flat_X[va_mask])[:, 1],
        lr_model.predict_proba(tensors.flat_X[te_mask])[:, 1],
    )

    # 3. Random Forest
    LOGGER.info("Training 3/5: Random Forest...")
    rf_model = build_random_forest(cfg, seed=seed)
    rf_model.fit(tensors.flat_X[tr_mask], tensors.y[tr_mask])
    joblib.dump(rf_model, models_dir / "random_forest.joblib")
    _record_model(
        "Random Forest",
        rf_model.predict_proba(tensors.flat_X[va_mask])[:, 1],
        rf_model.predict_proba(tensors.flat_X[te_mask])[:, 1],
    )

    # 4. XGBoost
    LOGGER.info("Training 4/5: XGBoost...")
    xgb_model = build_xgboost(cfg, pos_weight=pos_weight, seed=seed, use_gpu=False)
    xgb_model.fit(
        tensors.flat_X[tr_mask],
        tensors.y[tr_mask],
        eval_set=[(tensors.flat_X[va_mask], tensors.y[va_mask])],
        verbose=False,
    )
    joblib.dump(xgb_model, models_dir / "xgboost.joblib")
    _record_model(
        "XGBoost",
        xgb_model.predict_proba(tensors.flat_X[va_mask])[:, 1],
        xgb_model.predict_proba(tensors.flat_X[te_mask])[:, 1],
    )

    # 5. Main Deep Learning Model: CNN-LSTM with Temporal Attention + Spatial 2D CNN
    LOGGER.info("Training 5/5: CNN-LSTM with Temporal Attention (PyTorch on %s)...", device)
    cfg_dl = cfg["model"]["cnn_lstm_attn"]
    dl_model = SpatioTemporalCNNLSTMAttention(
        num_features=len(feature_cols),
        spatial_channels=tensors.X_spatial.shape[1],
        cnn_channels=int(cfg_dl["cnn_channels"]),
        lstm_hidden=int(cfg_dl["lstm_hidden"]),
        lstm_layers=int(cfg_dl["lstm_layers"]),
        attn_dim=int(cfg_dl["attn_dim"]),
        dropout=float(cfg_dl["dropout"]),
        use_spatial_cnn=True,
        use_attention=True,
    )
    dl_model, dl_history, _ = _train_torch_model(
        dl_model,
        tensors.X_seq[tr_mask], tensors.X_spatial[tr_mask], tensors.y[tr_mask],
        tensors.X_seq[va_mask], tensors.X_spatial[va_mask], tensors.y[va_mask],
        cfg_dl,
        device=device,
        seed=seed,
    )

    # Save checkpoint with architecture hyperparameters
    ckpt = {
        "state_dict": dl_model.state_dict(),
        "model_kwargs": {
            "num_features": len(feature_cols),
            "spatial_channels": int(tensors.X_spatial.shape[1]),
            "cnn_channels": int(cfg_dl["cnn_channels"]),
            "lstm_hidden": int(cfg_dl["lstm_hidden"]),
            "lstm_layers": int(cfg_dl["lstm_layers"]),
            "attn_dim": int(cfg_dl["attn_dim"]),
            "dropout": float(cfg_dl["dropout"]),
            "use_spatial_cnn": True,
            "use_attention": True,
        },
        "feature_cols": feature_cols,
        "seq_len": seq_len,
        "history": dl_history,
        "device_trained": device,
    }
    torch.save(ckpt, models_dir / "cnn_lstm_attn.pt")

    # MC Dropout inference on validation & test sets
    mc_n = int(cfg_dl.get("mc_dropout_samples", 20))
    LOGGER.info("Running MC Dropout inference (%d stochastic passes) on val/test...", mc_n)
    va_dl_out = _predict_torch_batched(dl_model, tensors.X_seq[va_mask], tensors.X_spatial[va_mask], device=device, mc_samples=mc_n)
    te_dl_out = _predict_torch_batched(dl_model, tensors.X_seq[te_mask], tensors.X_spatial[te_mask], device=device, mc_samples=mc_n)

    # Calibrate & record DL model (saves dl_calibrator.joblib via validation-only Platt scaling)
    va_cal, te_cal = _record_model(
        "CNN-LSTM-Attention",
        va_dl_out["mean_prob"],
        te_dl_out["mean_prob"],
        extra={"mean_mc_std": round(float(te_dl_out["std_prob"].mean()), 5)},
        save_calibrator_path=models_dir / "dl_calibrator.joblib",
    )

    # Save training history
    with open(metrics_dir / "dl_training_history.json", "w", encoding="utf-8") as fh:
        json.dump(dl_history, fh, indent=2)

    # Save test-period prediction table (for dashboard live replay, surge detection, history, routing)
    risk_cfg = cfg["risk"]
    te_probs_cal = te_cal
    te_probs_raw = te_dl_out["mean_prob"]
    te_std = te_dl_out["std_prob"]
    te_logit_std = te_dl_out["std_logit"]
    te_entropy = te_dl_out["pred_entropy"]
    te_mi = te_dl_out["mutual_info"]
    te_y = tensors.y[te_mask].astype(int)

    # F-03: Rigorous evaluation of ALL MC Dropout uncertainty signals vs. simple aleatoric baseline p*(1-p)
    aleatoric_var = te_probs_cal * (1.0 - te_probs_cal)
    dl_cal_thr = find_best_f1_threshold(tensors.y[va_mask], va_cal)
    unc_eval = {
        "calibrated_brier": round(float(np.mean((te_y - te_probs_cal) ** 2)), 5),
        "raw_brier": round(float(np.mean((te_y - te_probs_raw) ** 2)), 5),
        "dl_cal_val_threshold": round(float(dl_cal_thr), 4),
        "metrics": {
            "mc_std_prob": evaluate_uncertainty_metric(te_y, te_probs_cal, te_std, cls_threshold=dl_cal_thr),
            "mc_std_logit": evaluate_uncertainty_metric(te_y, te_probs_cal, te_logit_std, cls_threshold=dl_cal_thr),
            "mc_mutual_info": evaluate_uncertainty_metric(te_y, te_probs_cal, te_mi, cls_threshold=dl_cal_thr),
            "mc_pred_entropy": evaluate_uncertainty_metric(te_y, te_probs_cal, te_entropy, cls_threshold=dl_cal_thr),
            "baseline_aleatoric_p1mp": evaluate_uncertainty_metric(te_y, te_probs_cal, aleatoric_var, cls_threshold=dl_cal_thr),
        },
    }
    # Determine empirically whether ANY pure epistemic MC Dropout signal meaningfully tracks error
    best_epistemic_name = max(
        ["mc_std_prob", "mc_std_logit", "mc_mutual_info"],
        key=lambda k: unc_eval["metrics"][k]["auroc_high_sq_err"],
    )
    best_epi = unc_eval["metrics"][best_epistemic_name]
    base_ale = unc_eval["metrics"]["baseline_aleatoric_p1mp"]
    epistemic_reliable = bool(
        best_epi["spearman_sq_err"] > 0.15
        and best_epi["auroc_high_sq_err"] >= 0.60
        and best_epi["aurc_brier"] < unc_eval["calibrated_brier"]
    )
    unc_eval["best_epistemic_signal"] = best_epistemic_name
    unc_eval["epistemic_reliable_for_confidence_labels"] = epistemic_reliable
    unc_eval["interpretation_note"] = (
        "MC Dropout epistemic dispersion passed empirical error-correlation checks."
        if epistemic_reliable
        else (
            f"No MC Dropout epistemic signal reliably predicts calibrated error better than aleatoric baseline "
            f"(best={best_epistemic_name}: spearman_sq_err={best_epi['spearman_sq_err']}, "
            f"auroc_high_sq_err={best_epi['auroc_high_sq_err']}, aurc={best_epi['aurc_brier']} vs "
            f"aleatoric baseline aurc={base_ale['aurc_brier']}). "
            "UI presents raw MC dispersion & data-history coverage instead of HIGH/MEDIUM/LOW confidence labels."
        )
    )
    with open(metrics_dir / "uncertainty_evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(unc_eval, fh, indent=2)
    LOGGER.info("F-03 Uncertainty Evaluation: best=%s | reliable=%s | note=%s", best_epistemic_name, epistemic_reliable, unc_eval["interpretation_note"])

    # Calibrated thresholds mapped from quantiles/config so LOW/MEDIUM/HIGH are meaningful & non-empty
    q_low = float(np.quantile(va_cal, 0.50))
    q_high = float(np.quantile(va_cal, 0.85))
    risk_low_t = round(max(q_low, 0.08), 4)
    risk_high_t = round(max(q_high, risk_low_t + 0.08), 4)

    pred_df = pd.DataFrame(
        {
            "cell_id": tensors.cell_ids[te_mask],
            "time_bucket": pd.to_datetime(tensors.timestamps[te_mask]),
            "y_true": te_y,
            "dl_prob_raw": te_probs_raw,
            "dl_risk_score": te_probs_cal,
            "mc_std": te_std,
            "mc_logit_std": te_logit_std,
            "mc_mutual_info": te_mi,
            "mc_pred_entropy": te_entropy,
            "xgb_prob": test_preds["XGBoost"],
            "rf_prob": test_preds["Random Forest"],
            "lr_prob": test_preds["Logistic Regression"],
            "hist_prob": test_preds["Historical Frequency"],
        }
    )
    # Save mean attention weights across timesteps
    for ti in range(seq_len):
        pred_df[f"attn_t{ti}"] = te_dl_out["attention_weights"][:, ti]

    pred_df = pred_df.sort_values(["cell_id", "time_bucket"]).reset_index(drop=True)
    pred_df["prev_risk_score"] = pred_df.groupby("cell_id")["dl_risk_score"].shift(1)
    pred_df["risk_delta"] = (pred_df["dl_risk_score"] - pred_df["prev_risk_score"]).fillna(0.0)
    pred_df["risk_ratio"] = np.where(
        pred_df["prev_risk_score"].fillna(0.0) > 0.02,
        pred_df["dl_risk_score"] / np.maximum(pred_df["prev_risk_score"].fillna(0.02), 0.02),
        1.0,
    )
    pred_df["risk_level"] = np.where(
        pred_df["dl_risk_score"] >= risk_high_t,
        "HIGH",
        np.where(pred_df["dl_risk_score"] >= risk_low_t, "MEDIUM", "LOW"),
    )
    # Surge flag: significant jump relative to cell history
    delta_thr = float(max(0.08, (risk_high_t - risk_low_t) * 0.70))
    ratio_thr = float(risk_cfg["surge_ratio_threshold"])
    pred_df["is_surge"] = ((pred_df["risk_delta"] >= delta_thr) & (pred_df["risk_ratio"] >= ratio_thr))

    # F-03: Replace misleading confidence badges with transparent history-coverage flag + raw MC dispersion
    train_counts = cell_meta.set_index("cell_id")["train_crash_count"].to_dict()
    pred_df["train_crash_count"] = pred_df["cell_id"].map(train_counts).fillna(0)
    min_hist = float(risk_cfg["min_history_for_high_conf"])
    pred_df["data_coverage"] = np.where(pred_df["train_crash_count"] >= min_hist, "ADEQUATE", "LIMITED")
    std_q33 = float(np.quantile(te_std, 0.40))
    std_q66 = float(np.quantile(te_std, 0.80))
    # Keep `uncertainty_note` column instead of mislabeling MC std as calibrated confidence
    pred_df["mc_dispersion_band"] = np.where(
        pred_df["mc_std"] <= std_q33,
        "LOWER",
        np.where(pred_df["mc_std"] <= std_q66, "MODERATE", "HIGHER"),
    )

    # Merge essential contextual columns for fast dashboard rendering
    ctx_cols = [
        "cell_id", "time_bucket", "crash_count", "temperature_c", "rain_mm", "snowfall_cm",
        "visibility_m", "wind_speed_kmh", "humidity_pct", "is_dark", "is_freezing",
        "is_wet_or_icy", "lag_crash_1", "rolling_crash_4", "neighbor_lag_crash_1",
        "hist_cell_crash_rate", "hour", "dow", "is_weekend", "is_rush_hour",
    ]
    pred_df = pred_df.merge(panel[ctx_cols], on=["cell_id", "time_bucket"], how="left")
    pred_df.to_parquet(proc_dir / "test_predictions.parquet", index=False)

    # Save calibrated thresholds for live inference & What-If
    thresholds_meta = {
        "risk_low_threshold": risk_low_t,
        "risk_high_threshold": risk_high_t,
        "surge_delta_threshold": round(delta_thr, 4),
        "surge_ratio_threshold": ratio_thr,
        "mc_std_lower_max": round(std_q33, 5),
        "mc_std_moderate_max": round(std_q66, 5),
        "epistemic_reliable_for_confidence_labels": epistemic_reliable,
    }
    with open(metrics_dir / "thresholds.json", "w", encoding="utf-8") as fh:
        json.dump(thresholds_meta, fh, indent=2)

    # F-09: Genuine input-channel-drop multi-seed ablation study (identical budget across ALL variants)
    ablation_results: List[Dict[str, Any]] = []
    ablation_per_seed: List[Dict[str, Any]] = []
    if run_ablation:
        abl_seeds = [42, 102, 202]
        abl_cfg = dict(cfg_dl)
        abl_cfg["batch_size"] = 512  # Identical batch size & fast GPU throughput across all variants
        abl_epochs = 12
        LOGGER.info("Running F-09 genuine channel-drop ablations (%d seeds x 5 variants, %d max epochs, batch=%d)...", len(abl_seeds), abl_epochs, abl_cfg["batch_size"])

        weather_feats = {"rain_mm", "snowfall_cm", "visibility_m", "temperature_c", "wind_speed_kmh", "humidity_pct", "cloud_cover_pct", "is_freezing", "is_wet_or_icy"}
        topo_feats = {"road_density", "intersection_count", "traffic_signal_count", "avg_speed_limit", "major_road_ratio", "is_arterial_hub"}

        abl_configs = [
            ("Full CNN-LSTM-Attention", True, True, set()),
            ("w/o Spatial 2D CNN", False, True, set()),
            ("w/o Temporal Attention", True, False, set()),
            ("w/o Weather Features", True, True, weather_feats),
            ("w/o OSM Road Topology", True, True, topo_feats),
        ]

        for label, use_sp, use_at, drop_set in abl_configs:
            keep_idx = [fi for fi, fname in enumerate(feature_cols) if fname not in drop_set]
            # TRUE channel removal: slice input tensor width so Conv1d/LSTM parameters shrink genuinely!
            X_tr_a = tensors.X_seq[tr_mask][:, :, keep_idx]
            X_va_a = tensors.X_seq[va_mask][:, :, keep_idx]
            X_te_a = tensors.X_seq[te_mask][:, :, keep_idx]
            n_feat_a = len(keep_idx)

            seed_rows: List[Dict[str, Any]] = []
            for sd in abl_seeds:
                LOGGER.info("  Ablation [%s] | seed=%d | num_features=%d | spatial=%s | attn=%s", label, sd, n_feat_a, use_sp, use_at)
                set_seed(sd)
                m_abl = SpatioTemporalCNNLSTMAttention(
                    num_features=n_feat_a,
                    spatial_channels=tensors.X_spatial.shape[1],
                    cnn_channels=int(abl_cfg["cnn_channels"]),
                    lstm_hidden=int(abl_cfg["lstm_hidden"]),
                    lstm_layers=int(abl_cfg["lstm_layers"]),
                    attn_dim=int(abl_cfg["attn_dim"]),
                    dropout=float(abl_cfg["dropout"]),
                    use_spatial_cnn=use_sp,
                    use_attention=use_at,
                )
                n_params = int(sum(p.numel() for p in m_abl.parameters()))
                m_abl, _, _ = _train_torch_model(
                    m_abl,
                    X_tr_a, tensors.X_spatial[tr_mask], tensors.y[tr_mask],
                    X_va_a, tensors.X_spatial[va_mask], tensors.y[va_mask],
                    abl_cfg,
                    device=device,
                    max_epochs=abl_epochs,
                    use_spatial=use_sp,
                    seed=sd,
                )
                va_o = _predict_torch_batched(m_abl, X_va_a, tensors.X_spatial[va_mask], device=device, use_spatial=use_sp)
                te_o = _predict_torch_batched(m_abl, X_te_a, tensors.X_spatial[te_mask], device=device, use_spatial=use_sp)
                _, te_cal_a, _ = _calibrate_probs_platt(va_o["mean_prob"], tensors.y[va_mask], te_o["mean_prob"])
                th = find_best_f1_threshold(tensors.y[va_mask], va_o["mean_prob"])
                mt = compute_classification_metrics(tensors.y[te_mask], te_o["mean_prob"], threshold=th)
                mt_cal = compute_classification_metrics(tensors.y[te_mask], te_cal_a, threshold=find_best_f1_threshold(tensors.y[va_mask], _calibrate_probs_platt(va_o["mean_prob"], tensors.y[va_mask], va_o["mean_prob"])[0]))
                sr = {
                    "variant": label,
                    "seed": sd,
                    "num_features": n_feat_a,
                    "num_params": n_params,
                    "pr_auc": mt["pr_auc"],
                    "roc_auc": mt["roc_auc"],
                    "f1": mt["f1"],
                    "false_alarm_rate": mt["false_alarm_rate"],
                    "brier_raw": mt["brier_score"],
                    "brier_cal": mt_cal["brier_score"],
                    "ece_cal": mt_cal["ece"],
                }
                seed_rows.append(sr)
                ablation_per_seed.append(sr)

            def _ms(key: str) -> Tuple[float, float]:
                vals = [r[key] for r in seed_rows]
                return round(float(np.mean(vals)), 4), round(float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0), 4)

            pr_m, pr_s = _ms("pr_auc")
            roc_m, roc_s = _ms("roc_auc")
            f1_m, f1_s = _ms("f1")
            far_m, far_s = _ms("false_alarm_rate")
            bc_m, bc_s = _ms("brier_cal")
            ec_m, ec_s = _ms("ece_cal")
            ablation_results.append({
                "variant": label,
                "n_seeds": len(abl_seeds),
                "num_features": n_feat_a,
                "num_params": seed_rows[0]["num_params"],
                "pr_auc": pr_m,
                "pr_auc_std": pr_s,
                "roc_auc": roc_m,
                "roc_auc_std": roc_s,
                "f1": f1_m,
                "f1_std": f1_s,
                "false_alarm_rate": far_m,
                "false_alarm_rate_std": far_s,
                "brier_cal": bc_m,
                "brier_cal_std": bc_s,
                "ece_cal": ec_m,
                "ece_cal_std": ec_s,
            })

    # Persist all metrics & curves
    metrics_df = pd.DataFrame(all_metrics).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(metrics_dir / "model_comparison.csv", index=False)
    with open(metrics_dir / "model_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(metrics_df.to_dict(orient="records"), fh, indent=2)
    with open(metrics_dir / "pr_curves.json", "w", encoding="utf-8") as fh:
        json.dump(pr_curves, fh, indent=2)
    if ablation_results:
        pd.DataFrame(ablation_results).to_csv(metrics_dir / "ablation_results.csv", index=False)
        with open(metrics_dir / "ablation_results.json", "w", encoding="utf-8") as fh:
            json.dump(ablation_results, fh, indent=2)
        pd.DataFrame(ablation_per_seed).to_csv(metrics_dir / "ablation_per_seed.csv", index=False)

    LOGGER.info(
        "=== MODEL COMPARISON (Chronological Test Set) ===\n%s",
        metrics_df[["model", "pr_auc", "roc_auc", "f1", "false_alarm_rate", "brier_raw", "brier_cal", "ece_raw", "ece_cal"]].to_string(index=False),
    )
    return {"metrics": metrics_df.to_dict(orient="records"), "ablation": ablation_results, "thresholds": thresholds_meta}


if __name__ == "__main__":
    run_training()
