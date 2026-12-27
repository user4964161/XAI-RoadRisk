"""Evaluation metrics suited for imbalanced spatiotemporal accident-risk prediction."""

from __future__ import annotations

from typing import Dict, Tuple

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


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float | int]:
    """Compute Precision, Recall, F1, PR-AUC, ROC-AUC, False Alarm Rate, Brier, and Confusion Matrix."""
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
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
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
