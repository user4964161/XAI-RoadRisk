"""Evaluation metrics suited for imbalanced spatiotemporal accident-risk prediction."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Choose classification threshold maximizing F1 on the VALIDATION split only."""
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-8)
    best_idx = int(np.argmax(f1s))
    return float(np.clip(thresh[best_idx], 0.05, 0.95))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using equal-width probability bins."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y), 1)
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return round(float(ece), 5)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float | int]:
    """Compute Precision, Recall, F1, PR-AUC, ROC-AUC, False Alarm Rate, Brier, ECE, and Confusion Matrix."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_pred = (y_prob >= threshold).astype(np.int32)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    far = float(fp / max(fp + tn, 1))  # False Positive / False Alarm Rate

    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "false_alarm_rate": round(far, 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "ece": compute_ece(y_true, y_prob, n_bins=10),
        "mean_pred": round(float(y_prob.mean()), 5),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "support_pos": int(y_true.sum()),
        "support_total": int(len(y_true)),
    }


def compute_pr_curve_points(y_true: np.ndarray, y_prob: np.ndarray, max_points: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    """Subsample precision-recall curve cleanly for lightweight dashboard plotting."""
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    if len(prec) > max_points:
        idx = np.linspace(0, len(prec) - 1, max_points).astype(int)
        return rec[idx], prec[idx]
    return rec, prec


def evaluate_uncertainty_metric(
    y_true: np.ndarray,
    prob_cal: np.ndarray,
    uncertainty: np.ndarray,
    cls_threshold: float | None = None,
    coverages: Tuple[float, ...] = (1.0, 0.8, 0.6, 0.4, 0.2),
) -> Dict[str, Any]:
    """Evaluate whether an uncertainty score reliably predicts actual calibrated prediction error.

    Reports:
    - Spearman correlation with absolute error `|y - p_cal|` and squared error `(y - p_cal)^2`.
    - AUROC-error: ability of higher uncertainty to flag misclassifications (at `cls_threshold`)
      and above-median squared errors.
    - Risk-coverage curve (mean Brier at lowest-uncertainty coverage slices) and AURC.
    """
    from scipy.stats import spearmanr

    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(prob_cal, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    u = np.asarray(uncertainty, dtype=np.float64)

    abs_err = np.abs(y - p)
    sq_err = (y - p) ** 2

    sp_abs = float(spearmanr(u, abs_err).statistic)
    sp_sq = float(spearmanr(u, sq_err).statistic)
    if not np.isfinite(sp_abs):
        sp_abs = 0.0
    if not np.isfinite(sp_sq):
        sp_sq = 0.0

    # AUROC detecting misclassifications (or above-median squared error)
    thr = float(cls_threshold if cls_threshold is not None else 0.5)
    miscls = ((p >= thr).astype(int) != y.astype(int)).astype(int)
    auroc_miscls = float(roc_auc_score(miscls, u)) if 0 < miscls.sum() < len(miscls) else 0.5

    med_sq = float(np.median(sq_err))
    high_err = (sq_err > med_sq).astype(int)
    auroc_sq_err = float(roc_auc_score(high_err, u)) if 0 < high_err.sum() < len(high_err) else 0.5

    # Risk-coverage curve sorted from LOWEST uncertainty to HIGHEST uncertainty
    order = np.argsort(u)
    sq_sorted = sq_err[order]
    n = len(u)
    rc_curve: Dict[str, float] = {}
    for cov in coverages:
        k = max(1, int(round(cov * n)))
        rc_curve[f"brier_at_{int(cov * 100)}pct"] = round(float(sq_sorted[:k].mean()), 5)

    # Area Under Risk-Coverage curve (lower is better; random/constant equals full Brier)
    cum_risk = np.cumsum(sq_sorted) / np.arange(1, n + 1)
    aurc = float(cum_risk.mean())

    return {
        "spearman_abs_err": round(sp_abs, 4),
        "spearman_sq_err": round(sp_sq, 4),
        "auroc_misclassification": round(auroc_miscls, 4),
        "auroc_high_sq_err": round(auroc_sq_err, 4),
        "aurc_brier": round(aurc, 5),
        "full_brier": round(float(sq_err.mean()), 5),
        "risk_coverage": rc_curve,
    }
