# Project Changes Report — XAI-RoadRisk

> **Append-Only Log Policy:** This report records every user request, what changed (**Before → After**), files added/modified, bugs fixed, and verification results. **Previous entries must never be overwritten or deleted** — every completed task is appended as a new numbered entry at the bottom of this file.

---

## Entry #001 — Initial Complete Implementation of XAI-RoadRisk

- **Timestamp:** `2026-12-27 04:35 – 05:31 IST`
- **User Prompt Summary:** Build the complete final year project *"Explainable Deep Learning Framework for Dynamic Road Accident Risk Assessment in Intelligent Transportation Systems"* — modular architecture, real data pipeline (evaluate India / J&K first), 5 models (incl. CNN-LSTM with Temporal Attention), SHAP + Integrated Gradients, Permanent vs. Temporary risk, What-If Simulator, MC Dropout confidence, Risk Surge Detection, Safety Recommendations, Risk History, optional Risk-Aware Route Comparison, 9-page Streamlit dashboard, automated tests, and documentation.

### Before
- Workspace `/home/rohit/Desktop/S8_Project` was completely empty (0 files, no virtual environment, no datasets, no models, no dashboard, no tests).

### After
Built a complete, modular, tested, end-to-end research platform powered by real public data and PyTorch CUDA (`torch 2.16.0+cu132`, **NVIDIA GeForce RTX 3050 Laptop GPU**):

#### 1. Environment & Configuration
- Created `.venv` (Python 3.12.3) and installed compatible ML, CUDA PyTorch, Captum, SHAP, XGBoost, GeoPandas, OSMnx, Folium, Plotly, Streamlit, and Pytest packages.
- Created [config.yaml](file:///home/rohit/Desktop/S8_Project/config.yaml), [requirements.txt](file:///home/rohit/Desktop/S8_Project/requirements.txt), [pytest.ini](file:///home/rohit/Desktop/S8_Project/pytest.ini), and [README.md](file:///home/rohit/Desktop/S8_Project/README.md).
- Created utilities: [src/utils/config.py](file:///home/rohit/Desktop/S8_Project/src/utils/config.py), [src/utils/logger.py](file:///home/rohit/Desktop/S8_Project/src/utils/logger.py).

#### 2. Real Data Collection, Validation & Preprocessing
- **India / Jammu & Kashmir Evaluation:** MoRTH e-DAR / iRAD GPS microdata is restricted to government agencies, and publicly available Indian datasets (`data.gov.in`, NCRB, J&K Traffic Police) only provide aggregate tables without GPS coordinates or hourly timestamps.
- **Real Study Area Selected:** Central Chicago arterial corridor (`lat 41.83–41.94`, `lon -87.72–-87.60`, `2024-01-01` to `2025-12-31`). Added a generic CSV/TSV/Parquet adapter (`load_custom_accident_dataset`) for future drop-in India / J&K microdata.
- Files created:
  - [src/data/download.py](file:///home/rohit/Desktop/S8_Project/src/data/download.py) — Downloaded `67,547` real Chicago crashes (`85ca-t3if`), `17,544` hourly Open-Meteo weather observations (including real `visibility_m`), and `7,021` nodes / `17,948` edges from OpenStreetMap via OSMnx (`data/external/chicago_drive.graphml`). Wrote provenance manifest `data/raw/data_manifest.json`.
  - [src/data/validate.py](file:///home/rohit/Desktop/S8_Project/src/data/validate.py) — Schema, coordinate bounds, duplicate ID, monotonicity, NaN/Inf, and forbidden post-accident leakage column audits.
  - [src/data/preprocess.py](file:///home/rohit/Desktop/S8_Project/src/data/preprocess.py) — Built dense 3-hour spatiotemporal panel (`531,440` rows, `91` active arterial cells, `5,840` timesteps, `34` features: `10` permanent + `24` temporary). Strict chronological split (`train`: `371,735`, `val`: `79,807`, `test`: `79,898`; test positive rate `10.45%`). Training-only `StandardScaler` and historical priors.
  - [src/features/sequences.py](file:///home/rohit/Desktop/S8_Project/src/features/sequences.py) — Causal lookback sequences `(T=8, F=34)` and `3×3` geographic neighbor spatial patches `(C=3, 3, 3)`.

#### 3. Models, Training, Calibration & Ablation Studies
- Files created:
  - [src/models/baselines.py](file:///home/rohit/Desktop/S8_Project/src/models/baselines.py) — Historical Frequency, Logistic Regression, Random Forest, XGBoost.
  - [src/models/cnn_lstm_attn.py](file:///home/rohit/Desktop/S8_Project/src/models/cnn_lstm_attn.py) — Multi-scale 1D Temporal CNN + 2-layer LSTM + Bahdanau Temporal Attention + compact 2D Spatial Neighbor CNN + Monte Carlo Dropout inference (`20` stochastic passes).
  - [src/models/metrics.py](file:///home/rohit/Desktop/S8_Project/src/models/metrics.py) — PR-AUC, ROC-AUC, F1, Precision, Recall, False Alarm Rate, Brier Score, validation-only F1 threshold selection.
  - [src/models/train.py](file:///home/rohit/Desktop/S8_Project/src/models/train.py) — End-to-end training, Platt calibration on validation logits, surge flagging, confidence scoring, and 4 systematic ablation studies.
  - [scripts/run_pipeline.py](file:///home/rohit/Desktop/S8_Project/scripts/run_pipeline.py) — One-command orchestrator (`download → preprocess → train → xai`).

**Verified Chronological Test-Set Metrics (`79,898` rows, `8,352` positive):**

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | False Alarm Rate | Brier Score | Val Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| CNN-LSTM-Attention | **0.2683** | 0.7371 | 0.3082 | **0.2551** | 0.3891 | **0.1326** | 0.2051 | 0.6495 |
| XGBoost | 0.2679 | **0.7374** | **0.3094** | 0.2453 | 0.4191 | 0.1505 | 0.2039 | 0.6219 |
| Random Forest | 0.2663 | 0.7363 | 0.3072 | 0.2366 | 0.4379 | 0.1649 | 0.1902 | 0.5887 |
| Logistic Regression | 0.2583 | 0.7255 | 0.2976 | 0.2261 | 0.4351 | 0.1738 | 0.2075 | 0.5919 |
| Historical Frequency | 0.2527 | 0.7239 | 0.3022 | 0.2178 | **0.4934** | 0.2068 | **0.0866** | 0.1487 |

**Verified Ablation Study (`outputs/metrics/ablation_results.csv`):**

| Variant | PR-AUC | ROC-AUC | F1 | False Alarm Rate | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full CNN-LSTM-Attention (Baseline DL) | **0.2683** | 0.7371 | 0.3082 | **0.1326** | 0.2051 |
| w/o Spatial 2D CNN | 0.2653 | 0.7361 | 0.3081 | 0.1414 | 0.1975 |
| w/o Temporal Attention | 0.2672 | 0.7373 | 0.3072 | 0.1420 | 0.2100 |
| w/o Weather Features | 0.2678 | 0.7383 | 0.3137 | 0.1495 | 0.1991 |
| w/o OSM Road Topology | 0.2657 | 0.7342 | 0.3084 | 0.1515 | 0.1957 |

**Calibrated Risk & Confidence Thresholds (`outputs/metrics/thresholds.json`):**
- `risk_low_threshold`: `0.098`, `risk_high_threshold`: `0.2095`
- `surge_delta_threshold`: `0.08`, `surge_ratio_threshold`: `1.75`
- `mc_std_high_conf_max`: `0.03022`, `mc_std_med_conf_max`: `0.04149`
- Test prediction distribution (`79,898` rows): `LOW = 43,082`, `MEDIUM = 28,076`, `HIGH = 8,740`; `confidence`: `HIGH = 31,247`, `MEDIUM = 32,671`, `LOW = 15,980`; `3,629` surge alerts.

#### 4. Explainable AI, Risk Engine & Recommendations
- Files created:
  - [src/explainability/xai.py](file:///home/rohit/Desktop/S8_Project/src/explainability/xai.py) — SHAP (`TreeExplainer` on XGBoost), Captum Integrated Gradients on PyTorch `CNN-LSTM-Attention`, Permanent vs. Temporary risk decomposition, Faithfulness & Stability audits.
    - **Global Permanent / Temporary split:** `51.75%` Permanent / `48.25%` Temporary.
    - **SHAP Faithfulness Ratio:** `6.95×` (`0.1632` top-5 deletion shift vs. `0.0235` random).
    - **IG Faithfulness Ratio:** `3.02×` (`0.1554` top-5 deletion shift vs. `0.0515` random).
    - **SHAP Stability (Spearman, σ=0.05):** `0.8044 ± 0.1041`.
    - **SHAP ↔ IG Global Rank Agreement:** `0.4176`.
  - [src/risk/engine.py](file:///home/rohit/Desktop/S8_Project/src/risk/engine.py) — Unified runtime engine (`predict_single`, `explain_single`, `run_what_if` using the real trained neural network + MC Dropout, `compare_routes` using OSMnx + Dijkstra).
  - [src/recommendations/rules.py](file:///home/rohit/Desktop/S8_Project/src/recommendations/rules.py) — Transparent rule-based recommendation engine (surge, ice/snow, frost, rain/wet road, fog/low visibility, wind, darkness, incident spillover, peak-hour signals, permanent road-safety audit).

#### 5. 9-Page Interactive Dashboard
- Files created:
  - [dashboard/app.py](file:///home/rohit/Desktop/S8_Project/dashboard/app.py) (Dark/Light theme switcher, sidebar readiness indicators, 9 pages).
  - [dashboard/components/ui.py](file:///home/rohit/Desktop/S8_Project/dashboard/components/ui.py), [dashboard/components/charts.py](file:///home/rohit/Desktop/S8_Project/dashboard/components/charts.py).
  - [dashboard/pages_views/monitoring.py](file:///home/rohit/Desktop/S8_Project/dashboard/pages_views/monitoring.py) (Overview + Live-Style Risk Monitoring + OSMnx Route Comparison).
  - [dashboard/pages_views/analysis_sim.py](file:///home/rohit/Desktop/S8_Project/dashboard/pages_views/analysis_sim.py) (Accident Risk Analysis "Why This Road?" + What-If Simulator).
  - [dashboard/pages_views/xai_recs_hist.py](file:///home/rohit/Desktop/S8_Project/dashboard/pages_views/xai_recs_hist.py) (Explainable AI Dashboard + Safety Recommendations + Risk History).
  - [dashboard/pages_views/perf_about.py](file:///home/rohit/Desktop/S8_Project/dashboard/pages_views/perf_about.py) (Model Performance & Ablations + About Project).

#### 6. Bugs Caught & Fixed During Build
| Issue | Before | After |
| :--- | :--- | :--- |
| Cross-cell rolling leakage risk in `preprocess.py` | `grp.shift(1).rolling(4).sum()` rolled across cell boundaries | Changed to `panel.groupby("cell_id")["lag_crash_1"].transform(lambda s: s.rolling(...).sum())` |
| Open-Meteo `archive` API timed out on `visibility` | Used `archive-api.open-meteo.com` (hung/no visibility) | Switched to `historical-forecast-api.open-meteo.com/v1/forecast` returning real `visibility_m` in `America/Chicago` time |
| Extreme NWP convective rainfall spike (`129.2 mm/hr`) | Unclipped precipitation spikes distorted scaling & gradients | Clipped `rain_mm` / `precipitation_mm` to `[0.0, 35.0]` mm/3h |
| Slow pip resolution with `--extra-index-url cu124` | Single combined install stalled at 235 MB after 5 min | Split installation: core packages first, then `torch` + `captum` (`2.16.0+cu132`, CUDA working) |
| `pytest` `ModuleNotFoundError: No module named 'src'` | No `pytest.ini` path configuration | Added `pytest.ini` with `pythonpath = .` → `8/8 passed` |
| `CartoDB` tile API-key warning in Folium 1.0 | `CartoDB positron` / `dark_matter` tiles | Switched to free `OpenStreetMap` tiles in `dashboard/components/charts.py` |
| Streamlit `use_container_width` deprecation warning | `use_container_width=True` in `pages_views/*.py` | Replaced with `width="stretch"` |
| Minor code hygiene | Missing `Any` import in `sequences.py`, unused variable in `train.py` and `xai_recs_hist.py`, dead `go.Figure()` line in `charts.py`, geographic `.centroid` warning in `download.py` | Cleaned up all 5 items |

#### 7. Verification
- `.venv/bin/pytest -v` → **`8/8 passed`** ([tests/test_core.py](file:///home/rohit/Desktop/S8_Project/tests/test_core.py)).
- Full `RiskAssessmentEngine` smoke test passed (`explain_single`, `run_what_if`, `compare_routes`).
- Streamlit `AppTest` sweep → **`9/9` pages passed with `0` exceptions**.
- Streamlit server started on `http://127.0.0.1:8501` (`HTTP 200`, health check `HTTP 200`). *(Note: stopped later due to server restart; relaunch with `.venv/bin/streamlit run dashboard/app.py`.)*

---

## Entry #002 — Created Append-Only Project Changes Report

- **Timestamp:** `2026-12-27 18:54 IST`
- **User Prompt Summary:** Requested a report of everything done so far and asked to create a persistent report named `project changes report` that tracks every prompt/request, **Before → After** details, and **appends** new completed tasks without ever overwriting previous entries.

### Before
- No dedicated `PROJECT_CHANGES_REPORT.md` changelog existed in the project root.

### After
- Created [PROJECT_CHANGES_REPORT.md](file:///home/rohit/Desktop/S8_Project/PROJECT_CHANGES_REPORT.md) with a strict append-only policy.
- Verified exact on-disk workspace files, metrics (`model_comparison.csv`, `ablation_results.csv`, `xai_validation.json`, `thresholds.json`), `data_manifest.json`, and `dataset_summary.json` before recording them in Entry #001.
- Noted server restart stopped the background Streamlit daemon (`task-127`).

### Files Added / Modified
- Added: [PROJECT_CHANGES_REPORT.md](file:///home/rohit/Desktop/S8_Project/PROJECT_CHANGES_REPORT.md)

---

## Entry #003 — Initial Git & GitHub Version Control Setup

- **Timestamp:** `2026-12-27 19:03 IST`
- **User Prompt Summary:** Set up professional Git & GitHub version control workflow for XAI-RoadRisk: inspect repo/secrets, initialize safely on `main`, create `.gitignore`, `.env.example`, `CONTRIBUTING.md`, update `README.md`, leave `LICENSE` until confirmed, do not invent a remote URL, verify tests/diff, and require explicit approval before every commit/push.

### Before
- Project directory `/home/rohit/Desktop/S8_Project` was **not** a Git repository (`fatal: not a git repository`).
- No `.gitignore`, `.env.example`, or `CONTRIBUTING.md` existed.
- Global Git identity was already configured (`Rohit Kangotra <rohitkangotra11@gmail.com>`).
- Workspace contained large generated artifacts (`.venv/` `6.6G`, `cache/` `12M`, `data/` `31M`, `outputs/models/random_forest.joblib` `80M`).

### After
- Initialized Git safely on branch `main` (`git init -b main`) — no existing history overwritten.
- Performed secret & `.env` scan across source, dashboard, scripts, config, and docs: **no secrets, API keys, passwords, tokens, or `.env` files found**.
- Created professional `.gitignore` excluding `.venv/`, caches, logs, `.env`, secrets, raw/processed Parquet files, OSMnx GraphML (`9.7M`), and model binaries (`outputs/models/*`, incl. `80M` `random_forest.joblib`), while keeping lightweight provenance JSONs (`data/raw/data_manifest.json`, `data/processed/dataset_summary.json`), evaluation metrics (`outputs/metrics/*`), and XAI summaries (`outputs/shap/*`) tracked.
- **Git LFS decision:** Not needed (`git-lfs` not installed, and total tracked repository size is only **`460K`** across `54` files since large data/models reproduce via `scripts/run_pipeline.py`).
- Created `.env.example` with optional blank placeholders (no real secrets).
- Created `CONTRIBUTING.md` documenting branch strategy, Conventional Commits, leakage/integrity checklist, and local verification steps.
- Updated `README.md` with a **Version Control & Contributing** section.
- Intentionally **did not** create `LICENSE` or add a GitHub remote URL pending user confirmation.
- **Commit status:** Uncommitted / awaiting explicit user approval before committing and pushing.

### Files Added / Modified
- Added: `.gitignore`, `.env.example`, `CONTRIBUTING.md`
- Modified: `README.md`, `PROJECT_CHANGES_REPORT.md` (appended Entry #003)

### Tests & Verification
- `.venv/bin/pytest -v` → **`8/8 passed`** in `4.46s`.
- `git status -uall --short` → verified `54` clean files totaling **`460K`** (no `.venv/`, no `cache/`, no `.parquet`, no `.joblib`/`.pt`, no secrets).
- `git remote -v` → none configured yet (awaiting GitHub repository URL).
- Git commit hash: *pending approval*.

---

## Entry #004 — Configured GitHub Remote `origin` & Inspected `origin/main`

- **Timestamp:** `2026-12-27 19:09 IST`
- **User Prompt Summary:** Provided GitHub repository URL `https://github.com/user4964161/XAI-RoadRisk.git`.

### Before
- No Git remote configured.
- Remote repository state unknown.

### After
- Added remote `origin` → `https://github.com/user4964161/XAI-RoadRisk.git`.
- Verified connectivity via `git ls-remote origin` and ran a non-destructive `git fetch origin`.
- Discovered existing commit `50ebc21` (`Initial commit`) on `origin/main` containing only a 2-line stub `README.md` (no `LICENSE` file).
- Local files were **not** modified, overwritten, committed, or pushed. When approved, local commits will be cleanly stacked on top of `50ebc21` (no force-push, preserving remote history).

### Files Added / Modified
- Modified: `PROJECT_CHANGES_REPORT.md` (appended Entry #004)
- Git config: added `remote.origin.url = https://github.com/user4964161/XAI-RoadRisk.git`

### Tests & Verification
- `git remote -v` → confirmed `origin` fetch/push URLs.
- `git fetch origin` → succeeded (`50ebc21 Initial commit` fetched to `origin/main`).
- Git commit hash: *pending explicit approval*.

---

## Entry #005 — Independent Read-Only Technical Audit

- **Timestamp:** `2026-12-27 19:22 IST`
- **User Prompt Summary:** Perform a strict independent technical audit across 11 areas (temporal leakage, target definition, spatial leakage, feature engineering, model evaluation, ablation studies, explainability, uncertainty, What-If simulator, risk-aware routing, reproducibility), save report as `TECHNICAL_AUDIT_REPORT.md`, preserve `PROJECT_CHANGES_REPORT.md`, and do **not** modify existing project code.

### Before
- No independent technical audit report existed; earlier build report summarized happy-path checks without checking same-window weather, What-If `hist_cell_hour_rate` staleness, MC Dropout error correlation, or apples-to-apples calibration.

### After
- Executed comprehensive read-only verification scripts against actual saved Parquet datasets, scaler, model predictions, SHAP/IG artifacts, What-If engine, and OSMnx router.
- Saved full evidence-backed audit to [TECHNICAL_AUDIT_REPORT.md](file:///home/rohit/Desktop/S8_Project/TECHNICAL_AUDIT_REPORT.md) documenting **`14` concrete findings**: `3 High` (**F-01** same-window weather, **F-02** stale `hist_cell_hour_rate` in `run_what_if()`, **F-03** negative MC Dropout error correlation), `7 Medium` (**F-04**–**F-10**), and `4 Low` (**F-11**–**F-14**).
- Confirmed **zero existing source code, config, dataset, model, or dashboard files were modified**.

### Files Added / Modified
- Added: [TECHNICAL_AUDIT_REPORT.md](file:///home/rohit/Desktop/S8_Project/TECHNICAL_AUDIT_REPORT.md)
- Modified: `PROJECT_CHANGES_REPORT.md` (appended Entry #005 only; all previous entries preserved)

### Tests & Verification
- `.venv/bin/pytest -v` → **`8/8 passed`** in `2.64s`.
- Verified metric reproduction from `data/processed/test_predictions.parquet` (exact match to 4 decimals on PR-AUC/ROC-AUC/Brier; `±0.0001` `float32` rounding diffs noted on F1/FAR).
- Git commit status: *uncommitted / pending user approval*.

---

## Entry #006 — P0 Critical Remediation (F-01, F-02, F-03) on `fix/p0-research-validity`

- **Timestamp:** `2026-12-27 19:42 IST`
- **User Prompt Summary:** Implement the three P0 High-severity audit findings (**F-01** same-window weather leakage, **F-02** stale `hist_cell_hour_rate` in What-If Simulator, **F-03** misleading MC Dropout confidence labels) on branch `fix/p0-research-validity`, add regression tests, retrain & regenerate artifacts, update dashboard labels, update `README.md`, and write `P0_REMEDIATION_REPORT.md`. Do not push or start P1 without approval.

### Before
- Weather at bucket `t` used contemporaneous hours `[t, t+1h, t+2h]` inside the outcome window (with `.bfill()`).
- `run_what_if()` froze `hist_cell_hour_rate` at the baseline hour and used unseeded MC Dropout draws.
- Raw MC Dropout `mc_std` was negatively correlated with error (`ρ = -0.1969`) yet labeled `HIGH/MEDIUM/LOW Prediction Confidence`.
- Pre-P0 headline PR-AUC: `CNN-LSTM-Attention = 0.2683`, `XGBoost = 0.2679`, `Random Forest = 0.2663`.

### After
- **F-01:** Shifted weather aggregation forward by `+3h` (`weather_obs_max_ts < time_bucket`, `min_gap_h = 1.0`, `max_gap_h = 1.0` across all `531,440` rows; dropped `.bfill()`). Saved training-only `data/processed/cell_hour_priors.parquet` (`728` rows). Retrained all 5 models + 4 ablations + XAI.
  - **Post-P0 test PR-AUC:** **XGBoost `0.2683`** (ROC-AUC **`0.7381`**), Random Forest `0.2655` (**F1 `0.3095`**), CNN-LSTM-Attention `0.2642` (ROC-AUC `0.7348`, F1 `0.3080`, FAR `0.1635`, calibrated Brier `0.08605`), Logistic Regression `0.2582`, Historical Frequency `0.2527`.
  - **Post-P0 XAI:** SHAP faithfulness **`7.05×`**, IG faithfulness **`4.10×`**, SHAP stability **`0.7996 ± 0.1258`**, SHAP↔IG agreement **`0.3323`**.
- **F-02:** `run_what_if()` loads `cell_hour_priors.parquet`, snaps `hour` to 3-hour bucket, updates `hist_cell_hour_rate` consistently, overrides changed inputs only, and uses `torch.random.fork_rng(devices=[])` + fixed seed (`Unchanged Baseline`: `Δ = +0.0000`; `Night 3AM`: prior `0.5675 → 0.1855`, `xgb Δ = -0.3707`).
- **F-03:** Added `std_logit`, `pred_entropy`, and `mutual_info` (BALD) plus `evaluate_uncertainty_metric()` (`outputs/metrics/uncertainty_evaluation.json`). Confirmed all epistemic MC Dropout signals correlate negatively with squared error (`ρ = -0.2219` to `-0.5992`, `AURC = 0.09098–0.10194`) vs aleatoric baseline `p*(1-p)` (`ρ = +0.9115`, `AURC = 0.04180`). Removed misleading `confidence_level` / `Prediction Confidence` labels from predictions and dashboard; replaced with transparent `data_coverage` + raw MC dispersion (`prob σ`, `logit σ`, `BALD MI`).

### Bugs Fixed
- Replaced `torch.fork_rng` (non-existent attribute in `torch 2.16.0`) with `torch.random.fork_rng` in `src/risk/engine.py`.
- Synced `outputs/metrics/thresholds.json` keys (`mc_std_lower_max`, `mc_std_moderate_max`, `epistemic_reliable_for_confidence_labels`) with updated `src/models/train.py`.

### Files Added / Modified
- Added: `tests/test_p0_remediation.py`, `P0_REMEDIATION_REPORT.md`, `outputs/metrics/uncertainty_evaluation.json` (plus untracked local `data/processed/cell_hour_priors.parquet`)
- Modified: `src/data/preprocess.py`, `src/models/cnn_lstm_attn.py`, `src/models/metrics.py`, `src/models/train.py`, `src/risk/engine.py`, `dashboard/components/charts.py`, `dashboard/components/ui.py`, `dashboard/pages_views/monitoring.py`, `dashboard/pages_views/analysis_sim.py`, `dashboard/pages_views/xai_recs_hist.py`, `dashboard/pages_views/perf_about.py`, `outputs/metrics/*`, `outputs/shap/*`, `data/processed/dataset_summary.json`, `README.md`, `PROJECT_CHANGES_REPORT.md` (appended Entry #006)

### Tests & Verification
- `.venv/bin/pytest -v` → **`13/13 passed`** in `3.96s`.
- Streamlit `AppTest` sweep → **`9/9` dashboard pages passed (`0` exceptions)**.
- Git commit status: *uncommitted on branch `fix/p0-research-validity`; pending user approval (do not push without approval)*.

---

## Entry #007 — P1 Methodology Validity Remediation (F-06, F-08, F-05, F-04, F-09) on `fix/p1-methodology-validity`

- **Timestamp:** `2026-12-27 20:21 IST`
- **User Prompt Summary:** Remediate all five P1 findings on branch `fix/p1-methodology-validity` branched from P0 commit `13067ba`: **F-06** (train-only cell selection & metadata fallbacks), **F-08** (fair validation-only calibration across all 5 models), **F-05** (3-group attribution taxonomy, remove fake `*_signed`, per-feature averages, non-causal framing), **F-04** (separate XGBoost Surrogate SHAP vs direct CNN-LSTM IG + IG stability), and **F-09** (true channel-drop multi-seed ablations). Stop before pushing, merging, or starting P2.

### Before
- Active cells (`91`) and crash-speed/name fallbacks used full 2024–2025 crashes (cell `3_9` admitted with `17` train crashes).
- Only `CNN-LSTM-Attention` was Platt-calibrated; `model_comparison.csv` compared raw weighted-loss Brier (`~0.20`) against calibrated `Historical Frequency` (`0.0866`).
- `hist_cell_crash_rate` & `hist_cell_hour_rate` were grouped inside "Permanent" (claiming `52.8%` Permanent); global `mean_abs` stored under `*_signed`; no per-feature normalization; SHAP not explicitly labeled as XGBoost surrogate; no IG stability test.
- Ablations used zero-masking (unchanged parameters), mismatched epoch cap (`14` vs `25`), and single seed (`42`).

### After
- **F-06:** Derived active cells (`90` cells; `3_9` excluded; min train crashes = `42`), fallback speeds, road names, and crash totals strictly from train period (`525,600` panel rows, `67,517` crashes retained, F-01 weather lag intact).
- **F-08:** Added `compute_ece()` and applied val-only Platt scaling to **all 5 models** (`test`: `79,020` rows, `pos_rate = 10.57%`):
  - `XGBoost`: PR-AUC **`0.2687`**, ROC-AUC **`0.7342`**, F1 **`0.3092`**, FAR **`0.1439`**, Brier `0.20350 →` **`0.08672`**, ECE `0.31421 → 0.00427`.
  - `Random Forest`: PR-AUC `0.2652`, ROC-AUC `0.7328`, F1 `0.3087`, FAR `0.1860`, Brier `0.19032 → 0.08699`, ECE `0.29758 → 0.00827`.
  - `CNN-LSTM-Attention`: PR-AUC `0.2642`, ROC-AUC `0.7328`, F1 **`0.3092`**, FAR `0.1504`, Brier `0.21651 → 0.08685`, ECE `0.33712 →` **`0.00390`**.
  - `Logistic Regression`: PR-AUC `0.2585`, ROC-AUC `0.7220`, F1 `0.2990`, FAR `0.1925`, Brier `0.20831 → 0.08763`, ECE `0.32991 → 0.00780`.
  - `Historical Frequency`: PR-AUC `0.2527`, ROC-AUC `0.7205`, F1 `0.3022`, FAR `0.2094`, Brier `0.08757 → 0.08800`, ECE `0.00482 → 0.01647`.
- **F-05 & F-04:** 3-group associational attribution (`Permanent` `8`, `Spatio-Temporal Priors` `2`, `Temporary` `24`), zero fake `*_signed` on `mean_abs`, per-feature averages reported:
  - XGBoost Surrogate SHAP: Perm `3.94%` (`0.0073`/feat), Prior **`48.85%` (`0.3610`/feat)**, Temp `47.22%` (`0.0291`/feat) | Faithfulness **`4.41×`** | Stability **`0.8279 ± 0.1344`**.
  - CNN-LSTM Direct IG: Perm `11.99%` (`0.1184`/feat), Prior `18.67%` (**`0.7371`/feat**), Temp **`69.34%` (`0.2282`/feat)** | Faithfulness `2.51×` | Stability **`0.9942 ± 0.0036`**.
  - Cross-model rank agreement: **`0.5089`**.
- **F-09:** Genuine channel-drop `3`-seed ablation (`15` GPU runs, `12` max epochs, `batch=512`, saved `ablation_per_seed.csv`):
  - Full (`34` feats, `84,757` params): `0.2654 ± 0.0011`
  - w/o Spatial 2D CNN (`80,869` params): `0.2649 ± 0.0011`
  - w/o Temporal Attention (`82,645` params): **`0.2685 ± 0.0004`**
  - w/o Weather (`25` feats, `81,355` params): **`0.2679 ± 0.0006`** (best ROC-AUC `0.7355`, F1 `0.3104`, Cal Brier `0.0866`, Cal ECE `0.0026`)
  - w/o OSM Road Topology (`28` feats, `82,489` params): `0.2650 ± 0.0007`

### Files Added / Modified
- Added: `tests/test_p1_remediation.py`, `P1_REMEDIATION_REPORT.md`, `outputs/metrics/ablation_per_seed.csv`
- Modified: `config.yaml`, `src/data/preprocess.py`, `src/models/metrics.py`, `src/models/train.py`, `src/explainability/xai.py`, `src/risk/engine.py`, `dashboard/components/charts.py`, `dashboard/pages_views/{analysis_sim,xai_recs_hist,perf_about}.py`, `data/processed/dataset_summary.json`, `outputs/metrics/*`, `outputs/shap/*`, `README.md`, `PROJECT_CHANGES_REPORT.md` (appended Entry #007)

### Tests & Verification
- `.venv/bin/pytest -v` → **`18/18 passed`** in `3.82s`.
- Streamlit `AppTest` sweep → **`9/9` dashboard pages passed (`0` exceptions)**.
- Git status: *uncommitted on `fix/p1-methodology-validity`; awaiting user review and explicit approval before committing/pushing or starting P2*.

---

## Entry #008 — P2 Reproducibility, Routing, Joint IG & Documentation (F-10–F-14) on `fix/p2-reproducibility-routing`

- **Timestamp:** `2026-12-27 20:30 IST`
- **User Prompt Summary:** Implement P2 findings on `fix/p2-reproducibility-routing` branched from P1 commit `fce21bb`: **F-10** (hardened non-mutating routing with OSM speeds & midpoints), **F-11** (joint `(x_seq, x_spatial)` IG with convergence delta & 3 baselines), **F-12** (pinned lockfile + seeded DataLoader + deterministic cuDNN + repeatability check), **F-13** (explain `630`/`637` skipped sequence windows & warmup), and **F-14** (targeted regression tests). Stop before pushing, merging, or starting additional features.

### Before
- `compare_routes()` used constant `40 km/h`, origin-node-only risk, network-mean fallback, mutated cached `G` in-place, and gave no warning on out-of-coverage timestamps.
- Integrated Gradients held `x_spatial` fixed (zero spatial attribution) and only tested a `train_mean` baseline without convergence delta.
- No pinned lockfile, unseeded `DataLoader` shuffle, and cuDNN determinism unset.
- Initial `630`/`637` sequence window offset and warmup details were under-documented.

### After
- **F-10 (`src/risk/engine.py`, `dashboard/pages_views/monitoring.py`):** Added `_parse_edge_speed_kmh()` (`2,269/17,948` explicit OSM `maxspeed`, `15,679` highway-class fallback), edge-midpoint mapping, local non-mutating `nx.DiGraph`, `25th`-percentile fallback (`5` uncovered edges), and explicit out-of-coverage warnings (`5_7→6_8`: `-14.8%` risk for `+0.1 min`; `5_8→7_5`: `-23.3%` risk for `+0.3 min`).
- **F-11 (`src/explainability/xai.py`, `outputs/metrics/ig_joint_audit.json`):** Added `compute_joint_integrated_gradients()` and `run_joint_ig_baseline_audit()` across `train_mean`, `zero_hazard` (`mean |Δ| = 0.00007`, stability `ρ = 0.9908 ± 0.0066`, `96.79%` seq / `3.21%` spatial), and `low_risk_p05` (`mean |Δ| = 0.00080`, `95.82%` / `4.18%`).
- **F-12 (`requirements-lock.txt`, `src/models/train.py`, `outputs/metrics/reproducibility_check.json`):** Generated `92`-package lockfile; seeded RNGs + `DataLoader` generators/workers + deterministic cuDNN (`warn_only=True`). Controlled 2-run GPU test matched exactly (`max_abs_train_loss_diff = 0.0`, `max_abs_val_pr_auc_diff = 0.0`).
- **F-13 (`README.md`, `P2_REMEDIATION_REPORT.md`):** Documented `24h` warmup drop and `90 × 7 = 630` (post-P1) / `91 × 7 = 637` (pre-P1) initial sequence window skips.
- **F-14 (`tests/test_p2_remediation.py`):** Added `5` targeted P2 regression tests (total suite: `23` tests).

### Files Added / Modified
- Added: `requirements-lock.txt`, `tests/test_p2_remediation.py`, `P2_REMEDIATION_REPORT.md`, `outputs/metrics/ig_joint_audit.json`, `outputs/metrics/reproducibility_check.json`
- Modified: `src/risk/engine.py`, `src/explainability/xai.py`, `src/models/train.py`, `dashboard/pages_views/monitoring.py`, `README.md`, `PROJECT_CHANGES_REPORT.md` (appended Entry #008)

### Tests & Verification
- Full `pytest -v` (`23` tests) and `9/9` Streamlit `AppTest` sweep run immediately prior to local commit.
- Git status: *committed locally on `fix/p2-reproducibility-routing` only; not pushed or merged*.

---

## Entry #009 — F-10 Uncovered-Edge Fallback Correction (`p25 → p75` Prior & No Silent Zero Risk)

- **Timestamp:** `2026-12-27 20:37 IST`
- **User Prompt Summary:** Correct the F-10 uncovered-edge risk fallback from optimistic `p25` to conservative upper-quartile **`p75`** risk prior (not measured risk), handle empty/out-of-coverage timestamps explicitly without silently assigning `0.0` risk, add 4 targeted regression tests, verify the 5 Chicago OD pairs, update docs, run full pytest + 9-page AppTests, and **do not commit or push** yet (preserving commit `6df9b05`).

### Before
- `compare_routes()` assigned `p25` (`quantile(..., 0.25)`) to uncovered edges — an **optimistic** low-risk bias when higher `dl_risk_score` means higher accident risk.
- Out-of-coverage timestamps silently assigned `fallback_risk = 0.0` and returned a `safest` path with `avg_risk = 0.0`.

### After
- Changed in-coverage uncovered-edge fallback to **`p75` (`quantile(..., 0.75)`)**, explicitly documented as a conservative upper-quartile risk prior for unmodeled edges (not measured risk), and exposed `fallback_risk_method = "p75_upper_quartile_prior"`.
- Changed out-of-coverage/empty timestamps to `fallback_risk_used = None`, `fallback_risk_method = "unavailable_no_coverage"`, `safest = None`, `fastest["avg_risk"] = None`, with an explicit warning — zero risk is never silently assigned. Updated dashboard map/KPI card to handle `safest = None` cleanly.
- Verified synthetic graph shortcut test (unmodeled 200 m shortcut receives `p75` and does not beat modeled 220 m low-risk path) and full-coverage graph test (`uncovered_edges == 0`).
- Verified all 5 existing Chicago OD pairs (`5_7→6_8`, `4_7→7_3`, `5_8→7_5`, `3_8→4_8`, `5_7→3_8`) produced **0 path changes** (`uncov_edges = 0` on all 5, expected since the 5 uncovered edges are a dead-end Museum Campus loop).

### Files Modified
- `src/risk/engine.py`, `dashboard/components/charts.py`, `dashboard/pages_views/monitoring.py`, `tests/test_p2_remediation.py`, `README.md`, `P2_REMEDIATION_REPORT.md`, `PROJECT_CHANGES_REPORT.md` (appended Entry #009 only; all prior entries preserved)

### Tests & Verification
- Full `pytest -v` (`24` tests) and `9/9` dashboard `AppTest` sweep executed; commit `6df9b05` preserved untouched; changes left uncommitted for review.

---

## Entry #010 — R3-09: Production Joint Spatial-Temporal Integrated Gradients (`09dcf34`)

- **Branch / Commit:** `fix/r3-09-production-joint-ig` — `09dcf3438cef7507066b79a9bfe800fe7cec105c` (parent `49aba37`).
- **Objective & Motivation:** The Phase 3 independent research audit found that `compute_joint_integrated_gradients()` existed only inside the standalone audit helper while production callers (`RiskAssessmentEngine.explain_single()` and `run_explainability_pipeline()`) still called legacy sequence-only IG with the `train_mean` baseline, holding `x_spatial` fixed.
- **Implementation Changes:** Integrated `compute_joint_integrated_gradients()` with the shared `build_zero_hazard_baselines()` helper into both `explain_single()` and `run_explainability_pipeline()` (`src/explainability/xai.py`, `src/risk/engine.py`), regenerated `outputs/metrics/xai_validation.json` and `outputs/shap/*` (adding `ig_spatial_channels.csv` and `ig_spatial_mean_abs.npy`), updated the dashboard (`dashboard/pages_views/xai_recs_hist.py`) to display both attribution branches with non-causal labels, added documentation notes explaining branch-share aggregation asymmetry (`sum_T` before `abs` for temporal vs voxelwise `abs` for spatial), and added `tests/test_r3_09_production_joint_ig.py`. XGBoost SHAP remained independent and explicitly labeled as surrogate tabular explanations.
- **Validation & Test Evidence:** `28/28` pytest passed (`9.41s`); `9/9` Streamlit `AppTest` pages passed (`0` exceptions); production `zero_hazard` IG verified non-zero spatial gradients (`mean |Δ| = 0.00049`, `max |Δ| = 0.00313`).
- **Important Findings:** Production joint IG reports **`96.76%` sequence / `3.24%` spatial** mean branch share, spatial channel mean `|attr|` `[0.03896, 0.04122, 0.02219]`, `SHAP↔IG` rank agreement `0.6779`, XGBoost SHAP stability `0.8068 ± 0.1223`, and IG stability `0.9851 ± 0.0131` (subsequently flagged as small/skewed `n=15` sample in R3-10).
- **Known Limitations:** Single-split `2025-09..12` test window; `zero_hazard` baseline still kept `hist_cell_crash_rate` at training mean (`0.1093`) in sequence while spatial channel 2 used `0.0` (addressed in R3-10); `ig_steps` defaults differ across callers (`20` in `engine.py`, `24` in `xai.py`/`config.yaml`).

---

## Entry #011 — R3-02: Expanding-Window CY2025 Seasonal Evaluation (`27db3f0`)

- **Branch / Commit:** `fix/r3-02-seasonal-validation` — `27db3f04277c7fb9bec94d23304bd21f7d78f0ca` (parent `09dcf34`).
- **Objective & Motivation:** Under the single 70/15/15 split, validation was summer-only (`2025-05-26..2025-09-13`, `0.0%` freezing) while test was autumn/winter (`24.6%` freezing), and the same validation split was reused for early stopping, Platt calibration, and F1 threshold selection (R3-06).
- **Implementation Changes:** Added standalone `src/models/seasonal_cv.py` (4 expanding-window folds `F1`–`F4` covering all 12 months of CY2025 out-of-time with zero-bucket purge, `3h` touch gaps, causal historical context preserved, fold-local active-cell selection, fold-local scaling/priors/metadata, strict 5-role separation `Train → Val → Cal-fit → Thr-sel → Test`, sequence-aligned `skip-7` training rows for all 5 models including `Historical Frequency`, and `XGBoost` early stopping `early_stopping_rounds=30` on `Val` `aucpr`). Saved isolated artifacts to `outputs/metrics/seasonal_cv_*.{csv,json}` and gitignored `data/processed/seasonal_cv_oot_predictions.parquet`. Added `tests/test_r3_02_seasonal_cv.py`. Preserved all `18/18` original 70/15/15 production artifact SHA-256 hashes untouched.
- **Validation & Test Evidence:** `32/32` pytest passed (`15.13s`); independent audit confirmed `0 / 262,080` label mismatches vs `panel_dataset.parquet`, `0` duplicate `(cell_id, time_bucket)` keys, `2,920/2,920` CY2025 timestamps covered, `XGBoost` default `predict_proba` matches `best_iteration` to `0.00e+00`, and metric recalculation matches saved CSV/JSON within `4.96e-05`.
- **Important Findings:** Pooled CY2025 (`262,080` rows, `28,927` positives, `11.04%`): **XGBoost** leads PR-AUC (`0.2807`), ROC-AUC (`0.7369`), Brier_cal (`0.08969`), ECE_cal (`0.00221`), and snow slice (`0.2533`); **CNN-LSTM-Attention** leads pooled F1 (`0.3206`) and macro F1 (`0.3191 ± 0.0229`), ranking 3rd on PR-AUC (`0.2757`) behind RF (`0.2771`). Opposite-signed seasonal calibration bias cancels in pooled means: **`F2` (winter → spring) under-predicts** (`−0.01264` to `−0.02250`), while **`F4` (late summer → autumn/winter) over-predicts** (`+0.00453` to `+0.01629`).
- **Known Limitations:** `F1` trains on 9 months (`89` cells, excl. `1_9`); transitional 22–23 day `Cal-fit`/`Thr-sel` blocks still cross seasonal boundaries; macro SD across 4 quarters is descriptive (not a CI); `OSM` snapshot (`2026-12-26 UTC`) applied retroactively to `2024–2025`; 6 clipped rain spikes (`>35 mm/3h`, max `131.0 mm`); ran on `cpu` (`1,440.42s`) post-restart; Platt scaling worsens already-calibrated `Historical Frequency` in `F2`/`F4`.

---

## Entry #012 — R3-10: Rigorous Seasonal Joint IG Faithfulness & Robustness (`492797c`)

- **Branch / Commit:** `fix/r3-10-ig-faithfulness` — `492797cebb00dbe239bb386674821d87b6e7ee00` (parent `27db3f0`).
- **Objective & Motivation:** Audits of R3-09 revealed skewed small subsets (`IG n=40` was `67.5%` positive; `Faithfulness n=30` and `Stability n=15` were `80.0%` positive with `0` snow), contradictory single-feature zero-masking (breaking trig unit circles, binary flags, and thermal consistency), unsigned `abs()` faithfulness metrics, ignoring `x_spatial` during masking, adding Gaussian noise to binary/cyclic/non-negative channels, and cross-branch baseline mismatch.
- **Implementation Changes:** Added isolated `src/explainability/ig_eval.py` (Option B: trained and saved 4 fold-specific CNN-LSTM-Attention checkpoints + preprocessing contexts under gitignored `outputs/models/ig_r3_10/fold_{1..4}/` with bitwise parity `max|Δraw| = 0.0`, `ρ = 1.0` vs R3-02). Implemented mutually exclusive partition (`G1`–`G8` covering all `34` sequence features + all `27` spatial voxels with `G7` center `(1,1)` vs `G8` ring separated), real physically valid `train` baselines (primary low-risk + conditional same-season/darkness, all 8 timesteps verified), `n=400` unique two-stage stratified CY2025 OOT samples (`100/quarter`, `89/90` cells, `12/12` months, `24` snow, `47` fog, `79` rain, `74` freezing) with exact inclusion probabilities and Hájek ratio weights, `1,000`-resample day-cluster bootstrap CIs, separated **Experiment A (`signed-attribution descending ordering`: IG, Grad×Input, 5-seed Random)** and **Experiment B (unsigned `|IG|`, `|GxI|`, `|x−b|`, 5-seed Random with distance-to-original curves)** stratified by `above_baseline` (`n=282`) / `below_baseline` (`n=118`) / `at_baseline` (`n=0`), `E1/E2/E3` branch masking, and `R1–R4` robustness tests. Saved `outputs/metrics/ig_r3_10_validation.json`, `outputs/metrics/ig_r3_10_curves.csv`, and `outputs/shap/ig_r3_10_bundle.npz`. Added `tests/test_r3_10_ig_faithfulness.py` (`7` tests). Followed by minimal doc-only wording correction replacing `"signed risk-increasing ordering"` with `"signed-attribution descending ordering"`.
- **Validation & Test Evidence:** `39/39` pytest passed (`19.89s` in final integration audit); `9/9` Streamlit `AppTest` pages passed; `26/26` original production/R3-02/XAI hashes and `9/9` R3-10 checkpoint/context/bundle hashes verified `OK`; independent trapezoid recalculation across `63` curves matched JSON within `6.88e-06`.
- **Important Findings:** Hájek-weighted `ρ_faith(E3 joint) = +0.7735 [+0.7415, +0.8014]`, `Comp⁺ k=1/2 = +0.5755 / +0.8095`, `Comp⁻ k=1/2 = −0.7365 / −0.8563`, `E2` full spatial mask `Δz = +0.0256 [+0.0087, +0.0414]`. In Experiment B, `ins_DIST` is strictly monotonic across all strata (`|IG|=0.2506 < |GxI|=0.3092 < |x−b|=0.4624 < Rnd=0.5891`). Weather perturbation stability `ρ = 0.9953` (`Top-5 Jacc = 0.9890`); adjacent-step (`n=88`) `ρ = 0.7293`; step convergence `|Δ|` drops `0.0088 → 0.0008 → 0.0000` (`24 → 48 → 96` steps). Substantial baseline sensitivity observed (`ρ = 0.2301`, `Top-5 Jacc = 0.3340`; full-sample spatial voxelwise share shifts **`1.87%` primary → `4.78%` conditional**).
- **Known Limitations:** Hájek ratio estimates carry finite-sample ratio bias (`Kish ESS = 135.56 / 400`, `33.89%`, `weight CV = 1.3967`, `raw HT sum = 267,137.96` vs `N = 262,080`); Experiment A raw negative `del_AUC` reflects overshoot below `z(b)` and leaves negative drivers last on `below_baseline` samples; Experiment B `del_DIST` is non-monotonic and `|x−b|` sums heterogeneous unnormalized scales across unequal group sizes (`|x−b|` beats `|IG|` on `below_baseline` `del_DIST`); per-quarter/hazard-slice diagnostics lack separate CIs; interventional group masking breaks inter-group correlations (non-causal).
