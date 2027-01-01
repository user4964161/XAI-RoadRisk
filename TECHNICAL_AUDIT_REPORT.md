# Independent Technical Audit Report — XAI-RoadRisk

- **Audit Date:** `2026-12-27 19:22 IST`
- **Repository Baseline Commit:** `54ed200` (`main`)
- **Audit Mode:** Strict read-only inspection (no source code, config, datasets, models, or dashboard files were modified or retrained).
- **Overall Assessment:** **Functionally sound research prototype with solid chronological splitting, strong Platt calibration, and real neural inference, BUT containing 3 High-severity and 7 Medium-severity methodological/implementation issues** that should be corrected before thesis submission or real-world deployment claims.

---

## Executive Summary of Findings

| ID | Area | Severity | Summary |
| :--- | :--- | :---: | :--- |
| **F-01** | Prediction Target / Temporal | **HIGH** | Same-window contemporaneous weather aggregation (`[t, t+1h, t+2h]`) leaks intra-window weather into predictions for `[t, t+3h)`. |
| **F-02** | What-If Simulator | **HIGH** | `run_what_if()` updates `hour_sin`/`hour_cos`/`is_dark`/`is_rush_hour`, but leaves `hist_cell_hour_rate` (#1 SHAP feature, `44%` of mass) stale when `hour` changes. |
| **F-03** | Uncertainty (MC Dropout) | **HIGH** | Raw MC Dropout `mc_std` is **negatively correlated** with actual error (`ρ = -0.1969` vs `|y - p_raw|`, `ρ = -0.1822` vs Brier) and is misleadingly presented as "Prediction Confidence." |
| **F-04** | Explainability (SHAP vs DL) | **MEDIUM** | Dashboard shows SHAP beside CNN-LSTM-Attention predictions, but `shap.TreeExplainer` explains **XGBoost**, not the PyTorch deep learning model (`SHAP ↔ IG` rank `ρ = 0.4176`). |
| **F-05** | Explainability (Perm vs Temp) | **MEDIUM** | Permanent/Temporary attribution is **correlational** (not causal), unnormalized by group size (`10` vs `24` features), mixes dynamic `hist_cell_hour_rate` into "Permanent," and stores `mean_abs` in `permanent_signed` / `temporary_signed`. |
| **F-06** | Spatial / Cell Selection | **MEDIUM** | Full-period `min_cell_crashes >= 25` includes 1 cell (`3_9`: `17` train / `25` full) that failed threshold on train only; `7/92` cells missing OSM speed fall back to full-period crash speed limits. |
| **F-07** | Spatial Generalization | **MEDIUM** | Identical `91` grid cells appear in train/val/test (`overlap = 91/91`). Evaluation tests **temporal forecasting only**, not generalization to unseen corridors or cities (e.g., Jammu & Kashmir). |
| **F-08** | Model Evaluation / Calibration | **MEDIUM** | Raw weighted-loss DL probabilities are severely miscalibrated (`mean = 0.4186` vs `0.1045`, `ECE = 0.3141`, `Brier = 0.2051`); Platt calibration fixes this (`mean = 0.1089`, `ECE = 0.0044`, `Brier = 0.0858`), but `model_comparison.csv` compares raw DL Brier to calibrated Historical Frequency. |
| **F-09** | Ablation Studies | **MEDIUM** | Feature ablations zero-out scaled columns in-memory (keeping capacity/params unchanged), cap epochs at `14` vs `25`, and use a **single random seed (`42`)** — small PR-AUC deltas (`0.0005–0.0030`) may be within seed noise. |
| **F-10** | Risk-Aware Routing | **MEDIUM** | `compare_routes()` uses hardcoded `40 km/h` edge speed, assigns risk from origin node `u` only, uses network-mean fallback for edge/uncovered cells, mutates cached graph in-place, and only reads `test_preds` timestamps. |
| **F-11** | Explainability (IG Baseline) | **LOW** | Captum Integrated Gradients holds `x_spatial` fixed (`3×3` Spatial CNN gets zero attribution) and uses training-mean baseline (`0` in scaled space) instead of a physically neutral baseline. |
| **F-12** | Reproducibility | **LOW** | `requirements.txt` uses loose `>=` ranges (not locked `pip freeze`), `DataLoader(shuffle=True)` lacks a seeded generator, `cudnn.deterministic` is unset, and `float32` Parquet saves introduce `±0.0001` metric rounding diffs. |
| **F-13** | Pre-warmup / Doc Alignment | **LOW** | `hist_cell_crash_rate` includes `2024-01-01` pre-warmup rows (still strictly train-only; `0.00068` diff vs post-warmup mean). `dataset_summary.json` lists `train_rows = 371,735`, while sequence tensors use `371,098` (`91 × 7 = 637` initial window rows skipped). |
| **F-14** | Test Coverage | **LOW** | `pytest` covers `8/8` unit tests, but lacks automated tests for `run_what_if()`, `compare_routes()`, same-window weather leakage, and calibration/uncertainty checks. |

---

## Detailed Findings by Audit Area

### 1. Temporal Leakage

- **Global Timestamp Separation — PASS**
  - **File & Function:** `src/data/preprocess.py` → `build_dataset()`; `src/data/validate.py` → `audit_no_leakage()`.
  - **Current Behavior:** Computes `all_times` globally across the study period and assigns `train` (`70%`), `val` (`15%`), `test` (`15%`) by global timestamp cutoffs.
  - **Evidence (verified on `data/processed/panel_dataset.parquet`):**
    - `train`: `371,735` rows, `2024-01-02 00:00` → `2025-05-26 12:00` (`pos_rate = 0.10817`)
    - `val`: `79,807` rows, `2025-05-26 15:00` → `2025-09-13 03:00` (`pos_rate = 0.12062`)
    - `test`: `79,898` rows, `2025-09-13 06:00` → `2025-12-31 21:00` (`pos_rate = 0.10453`)
    - Global strict disjointness: `train_max < val_min` (`True`), `val_max < test_min` (`True`).
- **Scaler & Historical Priors — PASS (with minor pre-warmup note F-13)**
  - **Evidence:** `scaler.mean_` differs from full panel by `90.197`, confirming train-only fit. `max abs diff` vs train panel is `0.0040` (tiny `float32` / sequence check). `hist_cell_crash_rate` diff vs post-warmup train mean is `0.000687` (caused solely by including `2024-01-01` warmup rows inside `train_mask` — strictly inside training data).
- **Lags & Rolling Windows — PASS**
  - **Evidence:** `lag_crash_1` mismatches vs true cell-wise `shift(1)`: **`0`**. All `37` differences when recomputing `rolling_crash_4` on the saved panel occurred strictly on `2024-01-02 00:00–06:00` because `rolling_crash_4` legitimately included `2024-01-01` crashes before warmup rows were dropped (correct causal behavior).
- **Same-Window Weather — FAIL (see F-01 below).**

### 2. Prediction Target & Same-Window Leakage

- **[F-01] HIGH — Same-Window Weather Aggregation Inside Outcome Interval**
  - **File & Function:** `src/data/preprocess.py` → `build_dataset()` (weather aggregation block).
  - **Current Behavior:** Target `target = (crash_count >= 1)` counts crashes occurring anywhere in `[t, t+3h)`. Simultaneously, `weather_agg` floors hourly weather timestamps `[t, t+1h, t+2h]` to bucket `t` and merges `sum(rain_mm)`, `sum(snowfall_cm)`, `min(visibility_m)`, `max(wind_speed_kmh)`, `mean(temperature_c)` directly into row `t`.
  - **Why Incorrect:** At prediction time `t`, realized weather observations at `t+1h` and `t+2h` have not occurred yet. While Open-Meteo `historical-forecast-api` represents *forecasted* values, the pipeline does not record forecast issue time or lead time, making this **contemporaneous same-window exposure** rather than strict causal forecasting.
  - **Evidence:** Raw crash timestamps span `00:00`, `00:01`, `00:06`, ..., `02:59` inside bucket `00:00`; `min(visibility_m)` at `00:00` takes the minimum across `00:00`, `01:00`, and `02:00`. `is_dark` uses start-of-bucket hour `t.hour` only (acceptable at `t`, though twilight transitions can happen mid-bucket).
  - **Recommended Correction:** Either (a) lag observed weather by 1 bucket (`shift(1)`, predicting `[t, t+3h)` from weather observed at `[t-3h, t)`), or (b) explicitly source/document time-stamped pre-`t` numerical weather forecasts and rename the current task accurately as *nowcasting with contemporaneous weather*.

- **Post-Accident Column Exclusion — PASS**
  - `src/data/validate.py` → `FORBIDDEN_LEAKAGE_COLUMNS` successfully excludes `injuries_*`, `damage`, `crash_type`, `hit_and_run_i`, `prim_contributory_cause`, etc. None of the `34` model features contain post-accident columns.

### 3. Spatial Leakage & Generalization

- **[F-06] MEDIUM — Full-Period Lookahead in Active Cell Filtering & Speed-Limit Fallback**
  - **File & Function:** `src/data/preprocess.py` → `build_dataset()`.
  - **Current Behavior:** Filters `active_cells` via `min_cell_crashes >= 25` over the *entire* 2024–2025 crash table. Uses full-period `posted_speed_limit` from crash reports as fallback for cells lacking OSM `maxspeed`.
  - **Why Incorrect:** Future val/test crashes influence cell inclusion and fallback road speed attributes.
  - **Evidence:**
    - Cell `3_9` has `25` crashes across full 2024–2025, but only **`17` crashes in train** (1 of 91 cells).
    - **`7/92`** OSM cells are missing `osm_avg_speed_kmh` and fall back to full-period `crash_avg_speed_kmh`.
    - `road_name` is also derived from full crashes, but is display-only (not a model feature).
  - **Recommended Correction:** Compute `active_cells`, `crash_avg_speed_kmh`, and `road_name` strictly from `crash_date <= train_end_ts`.

- **[F-07] MEDIUM — Fixed-Network Temporal Split (No Spatial Transfer Evaluation)**
  - **File & Function:** `src/data/preprocess.py` → `build_dataset()`.
  - **Current Behavior:** Identical `91` grid cells appear in `train`, `val`, and `test` (`train ∩ val = 91`, `train ∩ test = 91`).
  - **Why This Matters:** This is **correct for same-city temporal forecasting** on a monitored ITS corridor, but does **not** validate zero-shot spatial generalization to unseen road segments or another region (such as Jammu & Kashmir).
  - **Recommended Correction:** Document clearly as *"fixed-network temporal forecasting"* (and optionally add a leave-one-zone-out spatial holdout experiment without `hist_cell_crash_rate` for cross-region transfer claims).

### 4. Feature Engineering & Preprocessing

- **Permanent vs. Temporary Feature Audit — PASS (with taxonomy caveat in F-05)**
  - `10` permanent features + `24` temporary features = `34` features, zero NaNs, zero Infs.
  - `Open-Meteo` hourly timestamps: **`0` duplicates**, uniformly `1 hour` apart (`17,543` diffs of `0 days 01:00:00`).
  - Rare NWP convective rainfall spike (`129.2 mm/hr`) properly clipped to `35.0 mm/3h` (`6` clipped bucket timestamps).
  - `X_spatial` (`src/features/sequences.py` → `build_spatiotemporal_tensors()`) uses `[log1p(lag_crash_1), log1p(rolling_crash_4), hist_cell_crash_rate]` — all strictly causal/train-only.

### 5. Model Evaluation, Calibration & Class Imbalance

- **Metric Reproduction from Saved Predictions — PASS (with minor `float32` rounding)**
  - **Files:** `data/processed/test_predictions.parquet` vs `outputs/metrics/model_comparison.csv`.
  - **Evidence (`79,898` test rows, `8,352` positive):**
    - `CNN-LSTM-Attention`: `PR-AUC=0.2683` (exact), `ROC-AUC=0.7371` (exact), `F1=0.3082` (exact), `FAR=0.1327` (CSV `0.1326`, ±0.0001 `float32` rounding), `Brier=0.2051` (exact).
    - `XGBoost`: `PR-AUC=0.2679` (exact), `ROC-AUC=0.7374` (exact), `F1=0.3095` (CSV `0.3094`), `FAR=0.1505` (exact), `Brier=0.2039` (exact).
    - `Random Forest`: `PR-AUC=0.2663` (exact), `ROC-AUC=0.7363` (exact), `F1=0.3073` (CSV `0.3072`), `FAR=0.1649` (exact), `Brier=0.1902` (exact).
    - `Logistic Regression`: `PR-AUC=0.2583` (exact), `ROC-AUC=0.7255` (exact), `F1=0.2976` (exact), `FAR=0.1739` (CSV `0.1738`), `Brier=0.2075` (exact).
    - `Historical Frequency`: `PR-AUC=0.2527`, `ROC-AUC=0.7239`, `F1=0.3022`, `FAR=0.2068`, `Brier=0.0866` (all **exact**).
  - Threshold selection (`find_best_f1_threshold`) uses validation split only (`src/models/train.py` → `_record_model()`).

- **[F-08] MEDIUM — Apples-to-Oranges Raw vs. Calibrated Brier Comparison**
  - **File & Function:** `src/models/train.py` → `run_training()` & `_calibrate_probs_platt()`.
  - **Current Behavior:** Logs uncalibrated weighted-loss DL probabilities (`mean = 0.4186`, `Brier = 0.2051`, `ECE = 0.3141`) in `model_comparison.csv` alongside naturally calibrated `Historical Frequency` (`mean = 0.1083`, `Brier = 0.0866`, `ECE = 0.0047`).
  - **Evidence (verified Platt calibration on test set):**
    - `DL raw`: `mean = 0.4186`, `Brier = 0.2051`, `ECE(10) = 0.3141`
    - `DL Platt-calibrated`: `mean = 0.1089` (actual `0.1045`), **`Brier = 0.0858`** (better than Historical Frequency's `0.0866`!), **`ECE(10) = 0.0044`**, `PR-AUC = 0.2683`
    - Risk bands are well calibrated: `LOW` (`4.66%` pred vs `4.58%` actual), `MEDIUM` (`14.32%` pred vs `13.70%` actual), `HIGH` (`30.59%` pred vs `28.96%` actual).
  - **Recommended Correction:** Calibrate **all** class-weighted models (`LR`, `RF`, `XGB`, `CNN-LSTM-Attention`) on validation only and report calibrated Brier + ECE alongside PR-AUC/F1.

### 6. Ablation Studies

- **[F-09] MEDIUM — Zero-Masking Capacity Bias, Epoch Cap & Single-Seed Variance**
  - **File & Function:** `src/models/train.py` → `run_training()` (`_mask_features`, `abl_epochs`).
  - **Current Behavior:**
    - `w/o Weather Features` and `w/o OSM Road Topology` zero-out scaled columns in-memory rather than removing input channels, leaving Conv1d/LSTM input width and parameter count unchanged.
    - `abl_epochs = min(14, 25) = 14` vs. full DL `epochs = 25` (full DL peaked at epoch 9 and stopped at epoch 15, so minor practical impact here).
    - Single seed (`seed = 42`) with no multi-seed mean ± std.
  - **Evidence:** `w/o Weather Features` scored higher `ROC-AUC` (`0.7383` vs `0.7371`) and `F1` (`0.3137` vs `0.3082`), while PR-AUC gaps across variants are only `0.0005–0.0030`.
  - **Recommended Correction:** Truly slice out ablated feature columns (rebuilding model input width) and run `3–5` seeds per variant reporting `mean ± std` and paired significance tests.

### 7. Explainability (SHAP, Integrated Gradients & Perm/Temp Split)

- **[F-04] MEDIUM — SHAP Explains XGBoost, Not the Deep Learning Model**
  - **File & Function:** `src/explainability/xai.py` → `run_explainability_pipeline()`; `src/risk/engine.py` → `explain_single()`.
  - **Current Behavior:** `shap.TreeExplainer` runs on `xgboost.joblib` (`flat_X`), while predictions/risk scores in the dashboard come from `cnn_lstm_attn.pt`.
  - **Evidence:** Top SHAP features (`hist_cell_hour_rate`, `is_rush_hour`, `temperature_c`) diverge substantially from top DL Integrated Gradients features (`hour_sin`, `hist_cell_crash_rate`, `dow_sin`, `is_weekend`), with cross-model rank correlation **`ρ = 0.4176`**.
  - **Recommended Correction:** Explicitly label SHAP plots as *"XGBoost Surrogate SHAP"* (not DL explanations) and/or apply `captum.attr.GradientShap` / `KernelShap` directly on `cnn_lstm_attn.pt`.

- **[F-05] MEDIUM — Unnormalized, Non-Causal Permanent vs. Temporary Decomposition & Misnamed Fields**
  - **File & Function:** `src/explainability/xai.py` → `decompose_permanent_vs_temporary()`.
  - **Current Behavior:**
    - Passes `mean_abs` (already strictly non-negative) into `decompose_permanent_vs_temporary()` for global decomposition, causing `permanent_signed == permanent_abs` (`0.74444`) and `temporary_signed == temporary_abs` (`0.69405`).
    - Sums `10` permanent vs `24` temporary features without normalizing by group size (`0.07444` vs `0.02892` per feature — **2.57× larger per permanent feature**).
    - Classifies `hist_cell_hour_rate` as "Permanent" despite it varying dynamically with hour of day.
    - Presents correlational attribution shares without strong enough distinction from causal risk contributions.
  - **Recommended Correction:** Pass signed attributions (or remove `*_signed` from global `mean_abs` output), report both total share **and** per-feature mean attribution, separate `hist_cell_hour_rate` into a *"Spatio-Temporal Prior"* group, and label charts explicitly as *"Model Attribution Share (Non-Causal)"*.

- **[F-11] LOW — Integrated Gradients Omits 2D Spatial CNN & Uses Mean Baseline**
  - **File & Function:** `src/explainability/xai.py` → `compute_integrated_gradients_single()`.
  - **Current Behavior:** Holds `x_spatial` constant during IG backward pass (zero attribution for the `3×3` neighbor patch branch) and uses `zeros_like(x_t)` (= training mean in `StandardScaler` space).
  - **Recommended Correction:** Attribute jointly over `(x_seq, x_spatial)` using Captum tuple inputs and test sensitivity against a physically neutral baseline.

### 8. Uncertainty (Monte Carlo Dropout)

- **[F-03] HIGH — Raw MC Dropout `mc_std` Is Negatively Correlated With Actual Error**
  - **File & Function:** `src/models/cnn_lstm_attn.py` → `predict_proba_mc()`; `src/models/train.py` → `run_training()`; `src/risk/engine.py` → `classify_confidence()`.
  - **Current Behavior:** Computes `std` across `20` MC Dropout passes in **raw weighted-loss probability space** and maps quantiles (`≤ 0.03022` → `HIGH`, `≤ 0.04149` → `MEDIUM`, else `LOW`) to "Prediction Confidence."
  - **Why Incorrect:** On the chronological test set (`79,898` rows), higher `mc_std` did **not** indicate higher error:
    - `Spearman(mc_std, |y - dl_prob_raw|) = -0.1969`
    - `Spearman(mc_std, (y - dl_cal)^2) = -0.1822`
    - `Spearman(mc_std, dl_prob_raw) = -0.1886`
    - `Spearman(mc_std, p*(1-p)) = -0.3590`
    - **`HIGH` confidence:** `mean_mc_std = 0.0244`, `actual_rate = 0.1160`, **`brier_cal = 0.0959` (worst!)**
    - **`MEDIUM` confidence:** `mean_mc_std = 0.0351`, `actual_rate = 0.1021`, `brier_cal = 0.0827`
    - **`LOW` confidence:** `mean_mc_std = 0.0492`, `actual_rate = 0.0870`, **`brier_cal = 0.0721` (best!)**
    - Also, `80,000`-row evaluation buckets are dominated by aleatoric class variance; `LOW`-risk rows (`p < 0.2`) actually exhibited *higher* `mean_mc_std` (`0.0355`) than high-risk rows (`p >= 0.6`, `0.0335`).
  - **Recommended Correction:** Do **not** label raw `mc_std` quantiles as "Prediction Confidence." Compute epistemic uncertainty in **logit or mutual-information space**, evaluate with **risk-coverage / selective-prediction curves & AUROC-error**, or adopt a small **Deep Ensemble** (`5` seeds) + data-density OOD flags.

### 9. What-If Simulator

- **Real Model Inference — PASS**
  - **File & Function:** `src/risk/engine.py` → `run_what_if()`.
  - Confirmed it constructs real sequence tensors via `build_single_sample_tensors()`, applies overrides, and executes the trained PyTorch `CNN-LSTM-Attention` model (`predict_proba_mc`) + XGBoost. Zero hardcoded risk adjustment formulas.
- **[F-02] HIGH — `hist_cell_hour_rate` Not Updated When `hour` Slider Changes**
  - **File & Function:** `src/risk/engine.py` → `run_what_if()`.
  - **Current Behavior:** Changing `hour` updates `hour_sin`, `hour_cos`, `is_dark`, and `is_rush_hour`, **leaving `hist_cell_hour_rate` unchanged** at the baseline reference timestamp's hour!
  - **Why Incorrect:** `hist_cell_hour_rate` is the **#1 feature in XGBoost (`0.630`, ~44% of total `|SHAP|`)** and a primary baseline driver. Keeping it frozen causes misleading temporal What-If outputs.
  - **Evidence (Sector `5_7` @ `2025-12-30 18:00`):**
    - `Baseline` (`cal = 0.4660`, `xgb = 0.9014`)
    - `Heavy Rain 20mm` → `cal = 0.4858` (`Δ = +0.0383`), `xgb = 0.9115` (`Δ = +0.0100`)
    - `Freeze+Fog 200m` → `cal = 0.4803` (`Δ = +0.0257`), `xgb = 0.8903` (`Δ = -0.0111`)
    - `Night 3AM Weekend` → `cal = 0.4797` (**`Δ = +0.0080`!** Still carries the 18:00 rush-hour `hist_cell_hour_rate`!)
    - `Rush Hour Fri 18h` → `cal = 0.4514` (`Δ = -0.0111`) vs `xgb = 0.9205` (`Δ = +0.0190`).
  - **Recommended Correction:** Store the training-only `(cell_id, hour) → hist_cell_hour_rate` lookup table in `cell_metadata` / artifact JSON and update `hist_cell_hour_rate` (snapped to the nearest 3-hour bucket) whenever the user adjusts the `hour` slider.

### 10. Risk-Aware Routing

- **Functional Verification — PASS**
  - **File & Function:** `src/risk/engine.py` → `compare_routes()`.
  - Confirmed Dijkstra minimizes `travel_time_s * (1.0 + risk_weight * cell_risk)` on the real `7,021`-node OSMnx drive graph. **`4/4` sampled OD pairs** yielded a distinct risk-aware path at both `risk_weight = 3.0` and `10.0`.
- **[F-10] MEDIUM — Simplifications, Fallback Risk & In-Place Graph Mutation**
  - Uses constant `11.1 m/s` (`40 km/h`) on every road edge instead of OSM `maxspeed` / road class.
  - Maps edge risk using origin node `u` only instead of edge midpoint / mean of `(u, v)`.
  - Assigns `default_risk = mean(active_cells)` to uncovered edge cells instead of a conservative low/distance-weighted prior.
  - Mutates `self._graph_cache` edge attributes in-place (not thread-safe under concurrent Streamlit users).
  - Restricts lookup to `test_preds` timestamps only (silently uses `default_risk` outside test range).
  - **Recommended Correction:** Copy or maintain a local edge-cost dict instead of mutating cached `G`, parse OSM `maxspeed` per road class, sample edge midpoints, and surface a warning when timestamps fall outside predicted coverage.

### 11. Reproducibility & Test Coverage

- **[F-12] LOW — Loose Dependencies & Partial Determinism**
  - **Installed versions verified:** `torch 2.16.0+cu132`, `scikit-learn 1.10.0`, `xgboost 3.5.0`, `numpy 2.0.2`, `pandas 2.2.3`, `osmnx 2.2.0`, `shap 0.54.1`, `captum 0.9.0`, `streamlit 1.69.0`, `folium 1.0.0`, `plotly 7.3.0`.
  - `requirements.txt` uses `>=` bounds instead of a pinned lockfile (`requirements-lock.txt`).
  - `DataLoader(shuffle=True)` lacks a seeded `torch.Generator`; `torch.backends.cudnn.deterministic = True` is not set.
  - Open-Meteo `historical-forecast-api` is a live evolving endpoint (data reproducibility relies on retaining the local snapshot hash/manifest).
- **[F-13] LOW — Pre-Warmup Priors & Summary Row Count Mismatch**
  - `dataset_summary.json` reports `train_rows = 371,735`, while `train.py` uses `371,098` valid sequences (`637 = 91 × 7` initial rows consumed by `seq_len = 8`). Not a bug, just worth clarifying in docs.
- **[F-14] LOW — Test Suite Gap**
  - Fresh audit run: `.venv/bin/pytest -v` → **`8/8 passed` in `2.64s`**.
  - Missing targeted tests: `run_what_if()` consistency across `hour` changes, `compare_routes()`, same-window weather leakage assertion, and calibration/uncertainty diagnostics.

---

## Prioritized Remediation Roadmap (For Future Approved Changes)

1. **P0 (Before Thesis Claims):** Fix **F-01** (lag observed weather by 1 bucket or reframe explicitly as forecast-conditioned nowcasting), fix **F-02** (update `hist_cell_hour_rate` in `run_what_if()`), and fix **F-03** (re-evaluate uncertainty in logit/mutual-info space or replace misleading "confidence" label).
2. **P1 (Research Rigor):** Fix **F-06** (train-only cell selection & speed fallback), **F-08** (calibrate all 5 models for fair Brier/ECE table), **F-04** (label XGBoost SHAP vs. DL IG clearly / run GradientShap on DL), **F-05** (fix `*_signed`, normalize by group size, add non-causal disclaimer), and **F-09** (true feature-drop ablations across ≥3 seeds).
3. **P2 (Engineering Polish):** Fix **F-10** (thread-safe routing with OSM speeds + midpoints), **F-11** (joint `(x_seq, x_spatial)` IG), **F-12** (pinned lockfile + seeded DataLoader), and **F-14** (expanded pytest coverage).
