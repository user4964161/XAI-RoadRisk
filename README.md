# XAI-RoadRisk: Explainable Deep Learning Framework for Dynamic Road Accident Risk Assessment in Intelligent Transportation Systems

A complete, research-oriented, end-to-end Intelligent Transportation Systems (ITS) platform that dynamically predicts road accident risk at 3-hour spatiotemporal grid resolution, explains **why** each corridor is risky using **SHAP** and **Captum Integrated Gradients**, estimates epistemic uncertainty via **Monte Carlo Dropout**, enables interactive **What-If simulations** using the actual trained deep learning model, detects **risk surges**, recommends transparent safety interventions, and compares **fastest vs. risk-aware routes** on a real OpenStreetMap road network.

---

## Study Area & Data Integrity (Zero Fabricated Records)

### Evaluation of Indian / Jammu & Kashmir Datasets
During project scoping, public Indian and Jammu & Kashmir road accident sources were systematically evaluated:
- **MoRTH e-DAR / iRAD**: Captures exact GPS coordinates and timestamps internally, but raw event-level microdata is restricted to government agencies and authorized researchers.
- **data.gov.in / NCRB / J&K Traffic Police Portal**: Publicly available releases are annual/monthly state- or district-level aggregate tables/PDFs without GPS coordinates or hourly timestamps.

### Selected Real-World Study Area
To maintain **100% real, leakage-free experimental rigor** with zero fabricated accident data, the primary validated deployment uses:
1. **City of Chicago Open Data Portal — Traffic Crashes (`85ca-t3if`)**: Real GPS-tagged historical crashes with exact local timestamps (`2024-01-01` to `2025-12-31`, central arterial corridor ~12 km × 10 km).
2. **Open-Meteo Historical Forecast API**: Real hourly weather (`temperature_2m`, `precipitation`, `rain`, `snowfall`, `visibility`, `wind_speed_10m`, `cloud_cover`, `relative_humidity_2m`, `weather_code`) aligned to `America/Chicago` time.
3. **OpenStreetMap via OSMnx**: Real drivable road network graph aggregated per grid cell (`road_density`, `intersection_count`, `traffic_signal_count`, `major_road_ratio`, `avg_speed_limit`) plus live Dijkstra route comparison.

> **Drop-in India / J&K Adapter:** `src/data/download.py` includes `load_custom_accident_dataset()` supporting CSV, TSV, and Parquet inputs so authorized Jammu & Kashmir / e-DAR microdata can be integrated without changing downstream modeling or dashboard code.

---

## Project Architecture

```text
S8_Project/
├── config.yaml                    # Central configuration (study area, grid, splits, hyperparams)
├── requirements.txt               # Compatible library dependencies (Ubuntu + RTX 3050 4GB)
├── scripts/
│   └── run_pipeline.py            # One-command pipeline: download -> preprocess -> train -> xai
├── src/
│   ├── data/
│   │   ├── download.py            # Real API collectors (Chicago, Open-Meteo, OSMnx) + custom adapter
│   │   ├── validate.py            # Schema, bounds, duplicate & forbidden-leakage column audits
│   │   └── preprocess.py          # Leakage-free spatiotemporal panel & feature engineering
│   ├── features/
│   │   └── sequences.py           # Causal (T=8, F) sequences & (3, 3, 3) neighbor patches
│   ├── models/
│   │   ├── baselines.py           # Historical Freq, Logistic Reg, Random Forest, XGBoost
│   │   ├── cnn_lstm_attn.py       # 1D-CNN + 2D-Spatial-CNN + LSTM + Temporal Attention + MC Dropout
│   │   ├── metrics.py             # PR-AUC, ROC-AUC, F1, Precision, Recall, FAR, Brier
│   │   └── train.py               # Chronological training, calibration & ablation study
│   ├── explainability/
│   │   └── xai.py                 # SHAP, Captum IG, Perm/Temp split, Faithfulness & Stability tests
│   ├── risk/
│   │   └── engine.py              # Live inference, MC Dropout CI, What-If simulator, OSMnx routing
│   ├── recommendations/
│   │   └── rules.py               # Transparent rule-based safety recommendation engine
│   └── utils/
│       ├── config.py              # YAML loader & CUDA/CPU device detection
│       └── logger.py              # Structured logging
├── dashboard/
│   ├── app.py                     # 9-page Streamlit ITS platform (Dark & Light themes)
│   ├── components/                # Shared CSS, KPI cards, Folium maps, Plotly charts
│   └── pages_views/               # Modular view implementations
└── tests/
    └── test_core.py               # Automated pytest suite
```

---

## Quick Start (Ubuntu Linux + RTX 3050 4 GB)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies (exact verified lockfile recommended)
pip install -r requirements-lock.txt
# Or flexible ranges: pip install -r requirements.txt

# 3. Run complete end-to-end real-data pipeline
python scripts/run_pipeline.py

# 4. Run automated unit & leakage tests
pytest -v

# 5. Launch the interactive 9-page dashboard
streamlit run dashboard/app.py
```

---

## Verified Experimental Results (Post-P1 Real Data — Fixed-Network Temporal Forecasting)

> **Scope Statement:** All `90` train-selected Chicago grid cells overlap across train, validation, and test splits. These results validate **temporal forecasting on a fixed monitored urban network** only — they do **not** establish spatial transfer to unseen corridors, India, or Jammu & Kashmir.

Dataset: **67,547 raw real Chicago crashes** (`2024-01-01` – `2025-12-31`), **17,544 hourly Open-Meteo weather rows** (incl. real visibility, **lagged by 1 full 3-hour bucket** so `weather_obs_max_ts < time_bucket` for 100% of rows), **7,021 OSM nodes / 17,948 edges**.  
Panel (**F-06 train-only cell selection**, cell `3_9` excluded): **525,600 rows** across **90 active arterial cells** (`min train crashes = 42`, `67,517` crashes retained) at 3-hour resolution (`train`: `367,020` seq rows | `val`: `78,930` | `test`: `79,020`, test positive rate `10.57%`).

### Model Comparison — Discrimination & Fair Calibration (Validation-Only Platt & Thresholds)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | FAR | Brier (raw → cal) | ECE (raw → cal) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.2687** | **0.7342** | **0.3092** | **0.2498** | 0.4056 | **0.1439** | `0.20350 →` **`0.08672`** | `0.31421 → 0.00427` |
| **Random Forest** | 0.2652 | 0.7328 | 0.3087 | 0.2299 | 0.4699 | 0.1860 | `0.19032 → 0.08699` | `0.29758 → 0.00827` |
| **CNN-LSTM-Attention** | 0.2642 | 0.7328 | **0.3092** | 0.2378 | 0.4369 | 0.1504 | `0.21651 → 0.08685` | `0.33712 →` **`0.00390`** |
| **Logistic Regression** | 0.2585 | 0.7220 | 0.2990 | 0.2210 | 0.4621 | 0.1925 | `0.20831 → 0.08763` | `0.32991 → 0.00780` |
| **Historical Frequency** | 0.2527 | 0.7205 | 0.3022 | 0.2178 | **0.4935** | 0.2094 | **`0.08757`** `→ 0.08800` | `0.00482 → 0.01647` |

### Channel-Drop Ablation Study (F-09, `n=3` Seeds: `[42, 102, 202]`, `12` Max Epochs, `batch=512`)

| Variant | Features | Params | PR-AUC (Mean ± SD) | ROC-AUC (Mean ± SD) | F1 (Mean ± SD) | FAR (Mean ± SD) | Cal Brier | Cal ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full CNN-LSTM-Attention | 34 | 84,757 | `0.2654 ± 0.0011` | `0.7323 ± 0.0008` | `0.3066 ± 0.0029` | `0.1474 ± 0.0064` | `0.0868` | `0.0035` |
| w/o Spatial 2D CNN | 34 | 80,869 | `0.2649 ± 0.0011` | `0.7319 ± 0.0010` | `0.3072 ± 0.0015` | `0.1391 ± 0.0048` | `0.0869` | `0.0045` |
| w/o Temporal Attention | 34 | 82,645 | **`0.2685 ± 0.0004`** | `0.7342 ± 0.0003` | `0.3092 ± 0.0032` | `0.1581 ± 0.0133` | `0.0867` | `0.0042` |
| w/o Weather Features | 25 | 81,355 | `0.2679 ± 0.0006` | **`0.7355 ± 0.0004`** | **`0.3104 ± 0.0027`** | **`0.1364 ± 0.0185`** | **`0.0866`** | **`0.0026`** |
| w/o OSM Road Topology | 28 | 82,489 | `0.2650 ± 0.0007` | `0.7318 ± 0.0007` | `0.3082 ± 0.0015` | `0.1529 ± 0.0046` | `0.0869` | `0.0029` |

> *Honest Research Note:* Removing Temporal Attention (`0.2685 ± 0.0004`) and lagged citywide Weather features (`0.2679 ± 0.0006`) matched or slightly outperformed the full architecture on this dataset. No formal statistical significance test is claimed from `n=3` seeds.  
> *Config Note (`0.2654` vs `0.2642`):* The main benchmark `CNN-LSTM-Attention` (`0.2642`) uses `batch_size=256`, `max_epochs=25`, `seed=42`, whereas all 5 ablation variants share an identical `batch_size=512`, `max_epochs=12` budget across 3 seeds (`[42: 0.2645, 102: 0.2666, 202: 0.2651]`).

### Dataset Construction, Warm-Up & Sequence Window Accounting (F-13)

1. **Historical-Prior & Lag Warm-Up Drop:** The first `seq_len = 8` three-hour buckets (`2024-01-01 00:00–21:00`, `24h`) are dropped from the final panel so every retained row starting `2024-01-02 00:00` has valid lagged crashes (`lag_crash_1..8`) and strictly past weather (`weather_obs_max_ts < time_bucket`). Training-only priors (`hist_cell_crash_rate`, `hist_cell_hour_rate`) are computed on `time_bucket <= train_end_ts` including `2024-01-01` (still strictly inside training — zero val/test leakage; `0.00069` difference vs. post-warmup train mean).
2. **Initial Sequence Window Offset (`630` / `637` rows):** Because `CNN-LSTM-Attention` consumes causal lookback sequences of length `seq_len = 8`, the first `seq_len - 1 = 7` timestamps of each cell in the processed panel cannot form a complete sequence and are skipped inside `train`:
   - **Pre-P1 (`91` cells):** `91 × 7 = 637` rows skipped (`371,735` panel train rows → `371,098` sequence train rows).
   - **Post-P1 (`90` train-selected cells):** `90 × 7 = 630` rows skipped (`367,650` panel train rows → `367,020` sequence train rows).
   - Validation (`78,930`) and test (`79,020`) counts are unchanged because their lookback windows cross backward into the preceding split cleanly.

### Routing, Joint IG & Reproducibility Controls (P2 — F-10, F-11, F-12)

- **Risk-Aware Routing (`src/risk/engine.py`):** Parses explicit OSM `maxspeed` (`2,269 / 17,948` edges) with highway-class fallbacks (`15,679` edges), maps risk at edge midpoints (using a conservative upper-quartile **`p75` risk prior** — *not* measured risk — for any unmodeled endpoint: `0` missing endpoints → modeled risk; `1` missing → `0.5 × (known + p75)`; `2` missing → `p75`), avoids mutating cached graphs, and explicitly disables risk-aware routing (`safest = None`, warning shown; zero risk never silently assigned) for out-of-coverage timestamps. Graph-wide coverage gap: **`7 / 17,948` uncovered/boundary edges** (`5` fully uncovered + `2` partially uncovered on `East Solidarity Drive` / `South Linn White Drive`); **`0`** uncovered edges were traversed by the 5 tested OD routes.
- **Joint `(x_seq, x_spatial)` Integrated Gradients (`outputs/metrics/ig_joint_audit.json`):** `zero_hazard` baseline achieved `mean |Δ| = 0.00007` convergence error (stability `ρ = 0.9908 ± 0.0066`), showing `96.79%` sequence-branch vs `3.21%` `3×3` spatial-branch model sensitivity (associational, non-causal).
- **Reproducibility:** Exact versions pinned in [requirements-lock.txt](requirements-lock.txt) (`92` packages), RNGs + `DataLoader` generators/workers + deterministic cuDNN configured in `src/models/train.py`. Controlled 2-run GPU repeatability check (`seed=42`, `batch=512`, `2` epochs) produced exact match (`Δ loss = 0.0`, `Δ PR-AUC = 0.0`). *Limitation:* Certain CUDA atomic operations (`warn_only=True`) and evolving Open-Meteo API snapshots can still introduce drift across different hardware/dates; export `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launching Python for strictest CUDA determinism.

### Explainability & Uncertainty Validation (F-03, F-04, F-05 — Associational, Non-Causal)

- **XGBoost Surrogate SHAP (`TreeExplainer`, NOT CNN-LSTM):**
  - Permanent (`8` static road/location feats): **`3.94%`** (`0.0073`/feat)
  - Spatio-Temporal Priors (`2` hist/hour feats): **`48.85%`** (`0.3610`/feat)
  - Temporary (`24` lagged weather/time/recent feats): **`47.22%`** (`0.0291`/feat)
  - Faithfulness Ratio: **`4.41×`** | Noise Stability (Spearman, σ=0.05): **`0.8279 ± 0.1344`**
- **Direct CNN-LSTM-Attention Integrated Gradients (Captum):**
  - Permanent (`8` feats): `11.99%` (`0.1184`/feat) | Priors (`2` feats): `18.67%` (`0.7371`/feat) | Temporary (`24` feats): **`69.34%`** (`0.2282`/feat)
  - Faithfulness Ratio: **`2.51×`** | Noise Stability (Spearman, σ=0.05): **`0.9942 ± 0.0036`**
- **Cross-Model Rank Agreement (XGBoost SHAP ↔ CNN-LSTM IG):** **`0.5089`**.
- **MC Dropout Uncertainty (F-03):** Epistemic MC Dropout signals (`mc_std_prob`, `mc_std_logit`, `mc_mutual_info`) correlate **negatively** with calibrated squared error (`ρ = -0.2357` to `-0.4073`, `AURC = 0.09275–0.09502`) vs. the aleatoric baseline `p*(1-p)` (`ρ = +0.9092`, `AURC = 0.04279`). UI displays raw MC dispersion and training-history coverage (`ADEQUATE`/`LIMITED`) rather than misleading confidence badges.

---

## Dashboard Pages

1. **Overview Dashboard** — Monitored sectors, risk distribution, high-risk corridors, interactive Folium heatmap, daily trend.
2. **Live-Style Risk Monitoring** — Historical 3-hour timeline replay, dynamic risk surge alerts, and optional **OSMnx Risk-Aware Route Comparison**.
3. **Accident Risk Analysis ("Why This Road?")** — Individual risk score, MC Dropout confidence badge, SHAP & Integrated Gradients attributions, Temporal Attention weights.
4. **What-If Simulator** — Interactive sliders (rain, visibility, temperature, wind, hour, weekday) re-running the **actual trained PyTorch CNN-LSTM-Attention model**.
5. **Explainable AI Dashboard** — SHAP summary beeswarm, global importance, Permanent vs Temporary breakdown, IG temporal saliency map, Faithfulness & Stability scores.
6. **Safety Recommendations** — Rule-based interventions with transparent triggers, severity badges, and rationale.
7. **Risk History** — Historical risk trajectories, surge events, hourly risk profile, and environmental condition shifts.
8. **Model Performance** — 5-model chronological benchmark table, PR curves, confusion matrices, training curves, and systematic ablation study.
9. **About Project** — Architecture, real data provenance manifest, India/J&K evaluation, leakage guarantees, and limitations.

---

## Version Control & Contributing

- See [CONTRIBUTING.md](CONTRIBUTING.md) for branch strategy (`main` stable branch + feature branches), Conventional Commits conventions, and data-leakage review checks.
- Copy `.env.example` to `.env` if you need optional overrides (never commit `.env` or real tokens).
- Large generated artifacts (`.venv/`, `cache/`, raw/processed Parquet files, OSMnx GraphML, and `outputs/models/*` binaries including the 80 MB `random_forest.joblib`) are excluded via `.gitignore` and reproduced locally with `python scripts/run_pipeline.py`. Lightweight JSON/CSV provenance summaries, benchmark metrics, and XAI summaries are kept tracked. **Git LFS is not required** under this policy.
- Change history is maintained in append-only format inside [PROJECT_CHANGES_REPORT.md](PROJECT_CHANGES_REPORT.md).
