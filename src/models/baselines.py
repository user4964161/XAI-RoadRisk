"""Baseline prediction models for rigorous benchmark comparison.

Models:
1. HistoricalAccidentFrequency: empirical cell x hour crash rate from TRAINING split only.
2. LogisticRegression: regularized linear classifier with balanced class weights.
3. RandomForestClassifier: bagged ensemble with balanced subsample weights.
4. XGBoostClassifier: gradient boosted decision trees with scale_pos_weight.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


class HistoricalFrequencyBaseline:
    """Non-ML baseline using training-split empirical probability P(crash | cell_id, hour)."""

    def __init__(self) -> None:
        self.global_rate_: float = 0.05
        self.cell_rate_: Dict[str, float] = {}
        self.cell_hour_rate_: Dict[tuple[str, int], float] = {}

    def fit(self, df_train: pd.DataFrame) -> "HistoricalFrequencyBaseline":
        self.global_rate_ = float(df_train["target"].mean())
        self.cell_rate_ = df_train.groupby("cell_id")["target"].mean().to_dict()
        hours = df_train["time_bucket"].dt.hour
        self.cell_hour_rate_ = df_train.assign(_h=hours).groupby(["cell_id", "_h"])["target"].mean().to_dict()
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        hours = df["time_bucket"].dt.hour.to_numpy()
        cells = df["cell_id"].to_numpy()
        out = np.empty(len(df), dtype=np.float32)
        for i in range(len(df)):
            c = str(cells[i])
            h = int(hours[i])
            out[i] = float(self.cell_hour_rate_.get((c, h), self.cell_rate_.get(c, self.global_rate_)))
        return out


def build_logistic_regression(cfg: Dict[str, Any], seed: int = 42) -> LogisticRegression:
    m = cfg["model"]["logistic_regression"]
    return LogisticRegression(
        C=float(m["C"]),
        max_iter=int(m["max_iter"]),
        class_weight=m.get("class_weight", "balanced"),
        random_state=seed,
    )


def build_random_forest(cfg: Dict[str, Any], seed: int = 42) -> RandomForestClassifier:
    m = cfg["model"]["random_forest"]
    return RandomForestClassifier(
        n_estimators=int(m["n_estimators"]),
        max_depth=int(m["max_depth"]),
        min_samples_leaf=int(m["min_samples_leaf"]),
        class_weight=m.get("class_weight", "balanced_subsample"),
        n_jobs=int(m.get("n_jobs", -1)),
        random_state=seed,
    )


def build_xgboost(cfg: Dict[str, Any], pos_weight: float, seed: int = 42, use_gpu: bool = False) -> XGBClassifier:
    m = cfg["model"]["xgboost"]
    params: Dict[str, Any] = dict(
        n_estimators=int(m["n_estimators"]),
        max_depth=int(m["max_depth"]),
        learning_rate=float(m["learning_rate"]),
        subsample=float(m["subsample"]),
        colsample_bytree=float(m["colsample_bytree"]),
        scale_pos_weight=float(pos_weight),
        eval_metric="aucpr",
        random_state=seed,
        tree_method="hist",
        n_jobs=4,
    )
    if use_gpu:
        params["device"] = "cuda"
    return XGBClassifier(**params)
