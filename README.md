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

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run complete end-to-end real-data pipeline
python scripts/run_pipeline.py

# 4. Run automated unit & leakage tests
pytest -v

# 5. Launch the interactive 9-page dashboard
streamlit run dashboard/app.py
```

---

## Verified Experimental Results (Real Data, Chronological Test Set)

Dataset: **67,547 real Chicago crashes** (`2024-01-01` – `2025-12-31`), **17,544 hourly Open-Meteo weather rows** (incl. real visibility), **7,021 OSM nodes / 17,948 edges**.  
Panel: **531,440 rows** across **91 active arterial cells** at 3-hour resolution (`train`: 371,098 | `val`: 79,807 | `test`: 79,898, test positive rate `10.45%`).

### Model Comparison (Zero Test-Set Tuning; Validation-Only Thresholds)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | False Alarm Rate | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CNN-LSTM-Attention** | **0.2683** | 0.7371 | 0.3082 | **0.2551** | 0.3891 | **0.1326** | 0.2051 |
| **XGBoost** | 0.2679 | **0.7374** | **0.3094** | 0.2453 | 0.4191 | 0.1505 | 0.2039 |
| **Random Forest** | 0.2663 | 0.7363 | 0.3072 | 0.2366 | 0.4379 | 0.1649 | 0.1902 |
| **Logistic Regression** | 0.2583 | 0.7255 | 0.2976 | 0.2261 | 0.4351 | 0.1738 | 0.2075 |
| **Historical Frequency** | 0.2527 | 0.7239 | 0.3022 | 0.2178 | **0.4934** | 0.2068 | **0.0866** |

### Ablation Study (CNN-LSTM-Attention)

| Variant | PR-AUC | ROC-AUC | F1 | False Alarm Rate |
| :--- | :---: | :---: | :---: | :---: |
| **Full CNN-LSTM-Attention** | **0.2683** | 0.7371 | 0.3082 | **0.1326** |
| w/o Spatial 2D CNN | 0.2653 | 0.7361 | 0.3081 | 0.1414 |
| w/o Temporal Attention | 0.2672 | 0.7373 | 0.3072 | 0.1420 |
| w/o Weather Features | 0.2678 | 0.7383 | 0.3137 | 0.1495 |
| w/o OSM Road Topology | 0.2657 | 0.7342 | 0.3084 | 0.1515 |

### Explainability Validation

- **Global Attribution Split**: `51.8%` Permanent (road topology & historical priors) vs `48.2%` Temporary (weather, time & recent spillover).
- **SHAP Faithfulness Ratio**: `6.95×` (top-5 deletion shift `0.1632` vs random `0.0235`).
- **Integrated Gradients Faithfulness Ratio**: `3.02×` (top-5 deletion shift `0.1554` vs random `0.0515`).
- **SHAP Stability (Spearman under noise σ=0.05)**: `0.8044 ± 0.1041`.
- **SHAP ↔ IG Global Rank Agreement**: `0.4176`.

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
