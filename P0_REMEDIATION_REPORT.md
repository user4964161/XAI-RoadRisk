# P0 Critical Remediation Report — XAI-RoadRisk

- **Date:** `2026-12-27 19:42 IST`
- **Branch:** `fix/p0-research-validity` (branched safely from `main` @ `54ed200`; nothing pushed)
- **Scope:** Controlled remediation of the three High-severity findings from `TECHNICAL_AUDIT_REPORT.md` (**F-01**, **F-02**, **F-03**) plus targeted regression tests. No dashboard redesign or P1/P2 refactors performed.

---

## Summary of P0 Corrections

| Finding | Status | Files Modified | Verification |
| :--- | :---: | :--- | :--- |
| **F-01:** Same-window weather leakage | **FIXED & RETRAINED** | `src/data/preprocess.py` | `100%` of `531,440` rows satisfy `weather_obs_max_ts < time_bucket` (`min_gap_h = 1.0`, `max_gap_h = 1.0`). Regression tests pass. |
| **F-02:** Stale `hist_cell_hour_rate` in What-If Simulator | **FIXED** | `src/risk/engine.py`, `src/data/preprocess.py` | Unchanged baseline returns `Δ = +0.0000`; hour change snaps to 3h bucket and updates `hist_cell_hour_rate` from training-only `cell_hour_priors.parquet`. |
| **F-03:** Misleading MC Dropout confidence labels | **FIXED & EVALUATED** | `src/models/cnn_lstm_attn.py`, `src/models/metrics.py`, `src/models/train.py`, `src/risk/engine.py`, `dashboard/` | Evaluated `mc_std_prob`, `mc_std_logit`, `mc_mutual_info`, `mc_pred_entropy` vs `p*(1-p)` baseline; confirmed epistemic signals do **not** beat baseline and removed `HIGH/MEDIUM/LOW` confidence labels across UI & predictions. |

---

## F-01 — Same-Window Weather Leakage

### Before
- `weather_agg` floored hourly weather timestamps `[t, t+1h, t+2h]` directly to bucket `t`, merging `sum(rain)`, `min(visibility)`, `max(wind)` from inside the outcome window `[t, t+3h)`.
- Used `.ffill().bfill()` on weather columns.

### After
- Aggregated weather by `obs_bucket`, recorded `weather_obs_max_ts = max(timestamp)`, and shifted `time_bucket = obs_bucket + 3h`.
- Dropped `.bfill()` (forward-fill only after warm-up drop).
- Added strict runtime guard asserting `weather_obs_max_ts < time_bucket` on every row (raises `RuntimeError` if violated).
- Kept `crash_count` and `target` strictly untouched at `t` (verified against raw Chicago crashes in `test_f01_target_not_shifted_against_raw_crashes`).
- Rebuilt `data/processed/panel_dataset.parquet`, saved `data/processed/cell_hour_priors.parquet` (`728` rows = `91` cells × `8` buckets, train-only), and **retrained all 5 models + 4 ablations + XAI**.

### Impact on Model Comparison (Chronological Test Set, `79,898` rows)

| Model | Pre-P0 PR-AUC | **Post-P0 PR-AUC** | Δ PR-AUC | Pre-P0 ROC-AUC | **Post-P0 ROC-AUC** | Pre-P0 F1 | **Post-P0 F1** | Pre-P0 FAR | **Post-P0 FAR** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | 0.2679 | **0.2683** | +0.0004 | 0.7374 | **0.7381** | 0.3094 | 0.3090 | 0.1505 | **0.1444** |
| **Random Forest** | 0.2663 | 0.2655 | -0.0008 | 0.7363 | 0.7358 | 0.3072 | **0.3095** | 0.1649 | 0.1733 |
| **CNN-LSTM-Attention** | **0.2683** | 0.2642 | -0.0041 | 0.7371 | 0.7348 | 0.3082 | 0.3080 | **0.1326** | 0.1635 |
| **Logistic Regression** | 0.2583 | 0.2582 | -0.0001 | 0.7255 | 0.7251 | 0.2976 | 0.2984 | 0.1738 | 0.1835 |
| **Historical Frequency** | 0.2527 | 0.2527 | 0.0000 | 0.7239 | 0.7239 | 0.3022 | 0.3022 | 0.2068 | 0.2068 |

> **Scientific Takeaway:** After removing contemporaneous same-window weather, **XGBoost** now leads PR-AUC (`0.2683`) and ROC-AUC (`0.7381`), and **Random Forest** leads F1 (`0.3095`). `CNN-LSTM-Attention` moved from `0.2683 → 0.2642` (note: single-seed neural training variance also applies — see P1 **F-09**).

### Impact on Ablation Study (Post-P0, Single Seed = 42)

| Variant | Pre-P0 PR-AUC | **Post-P0 PR-AUC** | **Post-P0 ROC-AUC** | **Post-P0 F1** | **Post-P0 FAR** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full CNN-LSTM-Attention | **0.2683** | 0.2642 | 0.7348 | 0.3080 | 0.1635 |
| w/o Spatial 2D CNN | 0.2653 | 0.2665 | 0.7365 | 0.3068 | 0.1428 |
| w/o Temporal Attention | 0.2672 | **0.2685** | 0.7368 | 0.3100 | 0.1577 |
| w/o Weather Features | 0.2678 | 0.2678 | **0.7383** | **0.3149** | 0.1543 |
| w/o OSM Road Topology | 0.2657 | 0.2645 | 0.7341 | 0.3080 | **0.1408** |

### Impact on XAI Validation (`outputs/metrics/xai_validation.json`)
- **Global Attribution Split (XGBoost SHAP):** `51.75% / 48.25%` → **`52.8% / 47.2%`** (Permanent / Temporary).
- **SHAP Faithfulness Ratio:** `6.95×` → **`7.05×`**.
- **IG Faithfulness Ratio:** `3.02×` → **`4.10×`**.
- **SHAP Stability (Spearman, σ=0.05):** `0.8044` → **`0.7996 ± 0.1258`**.
- **SHAP ↔ IG Rank Agreement:** `0.4176` → **`0.3323`**.

---

## F-02 — What-If Temporal Feature Consistency

### Before
- `run_what_if()` updated `hour_sin`, `hour_cos`, `is_dark`, and `is_rush_hour`, leaving `hist_cell_hour_rate` (#1 SHAP feature) frozen at the baseline reference hour.
- Always overrode the last 3 env steps even on unchanged baseline inputs, and used unseeded MC Dropout draws (producing non-zero noise on unchanged inputs).

### After
- Loads training-only `data/processed/cell_hour_priors.parquet` (`(cell_id, bucket_hour) → hist_cell_hour_rate`).
- Snaps user `hour` (`0–23`) to its 3-hour training bucket (`0, 3, 6, 9, 12, 15, 18, 21`) and updates `hist_cell_hour_rate`, `hour_sin`, `hour_cos`, `is_dark`, and `is_rush_hour` together.
- Applies overrides only for inputs that actually differ from baseline, and wraps MC Dropout inference in `torch.random.fork_rng(devices=[])` + fixed seed (common random numbers).

### Verification (`Sector 5_7 @ 2025-12-30 18:00`, base hour `18`, base prior `0.5675`)

| Scenario | Applied `hist_cell_hour_rate` | DL Calibrated Score (Δ) | XGBoost Prob (Δ) |
| :--- | :---: | :---: | :---: |
| Unchanged Baseline | `0.5675` | `0.4099` (**`+0.0000`**) | `0.8905` (**`+0.0000`**) |
| Night 3 AM Same Day | **`0.1855`** | `0.4220` (`+0.0120`) | **`0.5198` (`-0.3707`)** |
| Sunday 3 AM | **`0.1855`** | `0.4203` (`+0.0104`) | **`0.6786` (`-0.2119`)** |
| Heavy Rain 20 mm | `0.5675` | `0.3899` (`-0.0201`) | `0.7988` (`-0.0916`) |

> *Observed nuance (not masked):* When shifting only the final step `t` inside the 24-hour sequence window to `3 AM`, XGBoost drops sharply (`-0.3707`), whereas `CNN-LSTM-Attention` barely shifts (`+0.0120`) because the preceding 7 lookback steps still carry daytime history and the DL model relies less directly on `hist_cell_hour_rate` than XGBoost.

---

## F-03 — Uncertainty Evaluation & Label Honesty

### Investigation Results (`outputs/metrics/uncertainty_evaluation.json`, post-P0 test set `79,898` rows, calibrated Brier = `0.08605`)

| Signal | Spearman `|err|` | Spearman `sq_err` | AUROC (high sq_err) | AUROC (miscls) | AURC (Brier) | Brier @ 20% cov | Brier @ 100% cov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mc_std_prob` (epistemic) | -0.2219 | -0.2219 | 0.2785 | 0.4894 | 0.09098 | 0.09146 | 0.08605 |
| `mc_std_logit` (epistemic) | -0.5992 | -0.5992 | 0.1596 | 0.4148 | 0.10194 | 0.10305 | 0.08605 |
| `mc_mutual_info` (BALD) | -0.5402 | -0.5402 | 0.1689 | 0.4161 | 0.10140 | 0.10341 | 0.08605 |
| `mc_pred_entropy` (total) | +0.5244 | +0.5244 | 0.7987 | 0.5079 | 0.05979 | 0.03148 | 0.08605 |
| **`baseline_aleatoric_p1mp`** | **+0.9115** | **+0.9115** | **0.9847** | **0.8734** | **0.04180** | **0.01895** | 0.08605 |

### Why Negative Correlation Occurred
1. On sparse urban accident data (`~10.5%` positive rate, well-sampled grid cells with median `440` training crashes), **aleatoric Bernoulli variance `p(1-p)` overwhelmingly dominates epistemic dropout variance**.
2. Neither `std_prob`, `std_logit`, nor BALD `mutual_info` achieved positive error correlation or lower AURC than the full-set Brier (`0.08605`).

### Action Taken
- Removed misleading `confidence_level` / `HIGH|MEDIUM|LOW Prediction Confidence` labels from `test_predictions.parquet`, `src/risk/engine.py`, `dashboard/components/charts.py`, and all dashboard pages (`monitoring.py`, `analysis_sim.py`, `xai_recs_hist.py`).
- Replaced with transparent **`data_coverage`** (`ADEQUATE` / `LIMITED` based on training crash count) and raw **MC dispersion (`prob σ`, `logit σ`, `BALD MI`)** with an explicit disclaimer that dispersion is **not** calibrated prediction confidence.
- Added the full **Uncertainty Evaluation** diagnostic table to the `Model Performance` dashboard page (`dashboard/pages_views/perf_about.py`).
- Confirmed via `grep` that zero leftover `confidence_level` / `Prediction Confidence` labels remain in `src/`, `dashboard/`, or `config.yaml`.

---

## Verification Results

- **Pytest Suite (`.venv/bin/pytest -v`):** **`13/13 passed` in `3.96s`** (`8` existing + `5` new P0 regression tests in `tests/test_p0_remediation.py`).
- **Streamlit `AppTest` Sweep:** **`9/9` dashboard pages passed with `0` exceptions**.
- **Artifact Provenance:** All updated processed/model/metric/XAI artifacts were regenerated cleanly from the strictly lagged F-01 dataset; `outputs/metrics/thresholds.json` synced to the new schema (`mc_std_lower_max`, `mc_std_moderate_max`, `epistemic_reliable_for_confidence_labels: false`).

---

## Remaining Issues (Deferred to P1 / P2 — Not Modified Here)

- **P1:** **F-04** (SHAP explains XGBoost rather than DL), **F-05** (Permanent/Temporary decomposition unnormalized, misnamed `*_signed`, dynamic `hist_cell_hour_rate` in Permanent, correlational caveat), **F-06** (train-only cell filtering & speed-limit fallback), **F-08** (calibrate all 5 models for apples-to-apples Brier/ECE), **F-09** (multi-seed, true feature-drop ablations — important given post-P0 single-seed ablation noise!).
- **P2:** **F-10** (thread-safe routing with OSM speeds + midpoints), **F-11** (joint `(x_seq, x_spatial)` IG), **F-12** (locked dependencies + seeded `DataLoader` + `cudnn.deterministic`).
- **What-If Sequence Nuance:** Consider offering an optional "apply simulated hour to full 24h profile" vs. "current-step shift" mode for `CNN-LSTM-Attention`.
