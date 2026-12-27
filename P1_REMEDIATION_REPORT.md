# P1 Methodology Validity Remediation Report — XAI-RoadRisk

- **Date:** `2026-12-27 20:21 IST`
- **Branch:** `fix/p1-methodology-validity` (branched safely from verified P0 commit `13067ba`; nothing pushed or merged)
- **Scope:** Controlled remediation of all five P1 findings (**F-06**, **F-08**, **F-05**, **F-04**, **F-09**) from `TECHNICAL_AUDIT_REPORT.md`, preserving P0 fixes (**F-01** strictly lagged weather, **F-02** training-only What-If priors, **F-03** transparent MC dispersion).
- **Deployment Scope:** Fixed-network temporal forecasting on **`90` train-selected Chicago grid cells** only — **no spatial transfer claim to unseen corridors, India, or Jammu & Kashmir.**

---

## Summary of P1 Corrections

| Finding | Status | Files Modified | Key Verification |
| :--- | :---: | :--- | :--- |
| **F-06:** Train-only cell selection & fallbacks | **FIXED & REBUILT** | `src/data/preprocess.py` | Cell `3_9` (`17` train crashes) excluded; **`90` active cells** (`min train = 42`), speed fallback, road names, and metadata crash totals derived strictly from `time_bucket <= train_end_ts`. |
| **F-08:** Fair calibration across all 5 models | **FIXED & RETRAINED** | `src/models/metrics.py`, `src/models/train.py`, `dashboard/pages_views/perf_about.py` | All 5 models Platt-calibrated on validation only; raw & calibrated Brier and ECE reported separately. All 4 ML/DL models beat Historical Frequency on calibrated Brier (`0.08672–0.08763` vs `0.08800`). |
| **F-05:** Attribution taxonomy & correctness | **FIXED** | `config.yaml`, `src/explainability/xai.py`, `src/risk/engine.py`, `dashboard/` | Split into `8` Permanent, `2` Spatio-Temporal Priors, `24` Temporary; removed misleading `*_signed` from `mean_abs` global output; added per-feature normalized `mean_abs_per_feature`; labeled associational (non-causal). |
| **F-04:** Explainability / model alignment | **FIXED** | `src/explainability/xai.py`, `dashboard/pages_views/{analysis_sim,xai_recs_hist}.py` | Explicitly labeled XGBoost Surrogate SHAP vs. direct `CNN-LSTM-Attention` Integrated Gradients; added IG noise stability (**`0.9942 ± 0.0036`**). |
| **F-09:** Genuine channel-drop multi-seed ablation | **FIXED & RUN** | `src/models/train.py`, `dashboard/pages_views/perf_about.py` | Replaced zero-masking with true tensor-width slicing (`params` shrink genuinely); identical `12`-epoch / `batch=512` budget across all 5 variants × `3` seeds (`[42, 102, 202]`), reporting `mean ± SD` without overclaiming significance. |

---

## F-06 — Train-Only Cell Selection & Metadata Fallbacks

- **Before:** Active cell filtering (`min_cell_crashes >= 25`) ran over full 2024–2025 crashes (admitting cell `3_9` with only `17` train crashes). `crash_avg_speed_kmh` fallback (`7/92` OSM cells missing `maxspeed`), `road_name`, and summary crash totals used full-period crashes.
- **After:** Chronological cutoffs computed first from `config.yaml` dates; `train_crashes = crashes[crashes["time_bucket"] <= train_end_ts]` drives cell selection (`90` cells, min train crashes = `42`, `525,600` panel rows, `67,517` total crashes retained), fallback speed limits, road names, and metadata crash totals.
- **P0 Integrity Preserved:** `100%` of `525,600` rows retain `weather_obs_max_ts < time_bucket` (**F-01**).

---

## F-08 — Fair Validation-Only Calibration (Post-P1 Test Set: `79,020` rows, `pos_rate = 10.57%`)

| Model | PR-AUC | ROC-AUC | F1 | Precision | Recall | FAR | Brier (raw) | **Brier (cal)** | ECE (raw) | **ECE (cal)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **0.2687** | **0.7342** | **0.3092** | **0.2498** | 0.4056 | **0.1439** | 0.20350 | **0.08672** | 0.31421 | 0.00427 |
| **Random Forest** | 0.2652 | 0.7328 | 0.3087 | 0.2299 | 0.4699 | 0.1860 | 0.19032 | 0.08699 | 0.29758 | 0.00827 |
| **CNN-LSTM-Attention** | 0.2642 | 0.7328 | **0.3092** | 0.2378 | 0.4369 | 0.1504 | 0.21651 | 0.08685 | 0.33712 | **0.00390** |
| **Logistic Regression** | 0.2585 | 0.7220 | 0.2990 | 0.2210 | 0.4621 | 0.1925 | 0.20831 | 0.08763 | 0.32991 | 0.00780 |
| **Historical Frequency** | 0.2527 | 0.7205 | 0.3022 | 0.2178 | **0.4935** | 0.2094 | **0.08757** | 0.08800 | **0.00482** | 0.01647 |

- **Pre-P1 (P0, `91` cells) → Post-P1 (`90` cells) PR-AUC:** `XGBoost 0.2683 → 0.2687`, `Random Forest 0.2655 → 0.2652`, `CNN-LSTM-Attention 0.2642 → 0.2642`, `Logistic Regression 0.2582 → 0.2585`, `Historical Frequency 0.2527 → 0.2527`.
- **Key Insight:** Once fairly calibrated with validation-only Platt scaling, every class-weighted ML/DL model achieves **lower calibrated Brier score** than Historical Frequency, and `CNN-LSTM-Attention` attains the **lowest calibrated ECE (`0.00390`)**.

---

## F-05 & F-04 — Attribution Taxonomy, Correctness & Model Alignment

All outputs are explicitly labeled as **associational model reliance (non-causal)**, and `XGBoost Surrogate SHAP` is cleanly separated from `CNN-LSTM-Attention Direct Integrated Gradients`:

| Model / Explainer | Permanent (`8` feats) | Spatio-Temporal Priors (`2` feats) | Temporary (`24` feats) | Faithfulness Ratio | Noise Stability (`ρ`, σ=0.05) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Surrogate SHAP** | `3.94%` (`0.0073`/feat) | **`48.85%` (`0.3610`/feat)** | `47.22%` (`0.0291`/feat) | **`4.41×`** | `0.8279 ± 0.1344` |
| **CNN-LSTM Direct IG** | `11.99%` (`0.1184`/feat) | `18.67%` (**`0.7371`/feat**) | **`69.34%` (`0.2282`/feat)** | `2.51×` | **`0.9942 ± 0.0036`** |

- **Cross-Model Rank Agreement (`XGBoost SHAP ↔ CNN-LSTM IG`):** **`0.5089`** (up from `0.3323` on P0).
- **Crucial finding:** Moving `hist_cell_crash_rate` & `hist_cell_hour_rate` out of "Permanent" revealed that **static road geometry alone contributes only `3.94%` of XGBoost SHAP mass** (`11.99%` of DL IG mass), while those `2` spatio-temporal prior features account for `48.85%` of XGBoost SHAP (`50×` stronger per feature than static geometry!).

---

## F-09 — Genuine Channel-Drop Multi-Seed Ablation Study (`n=3` seeds: `[42, 102, 202]`, `12` max epochs, `batch=512`)

| Variant | Features | Params | PR-AUC (Mean ± SD) | ROC-AUC (Mean ± SD) | F1 (Mean ± SD) | FAR (Mean ± SD) | Cal Brier ± SD | Cal ECE ± SD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full CNN-LSTM-Attention | 34 | 84,757 | `0.2654 ± 0.0011` | `0.7323 ± 0.0008` | `0.3066 ± 0.0029` | `0.1474 ± 0.0064` | `0.0868 ± 0.0001` | `0.0035 ± 0.0006` |
| w/o Spatial 2D CNN | 34 | 80,869 | `0.2649 ± 0.0011` | `0.7319 ± 0.0010` | `0.3072 ± 0.0015` | `0.1391 ± 0.0048` | `0.0869 ± 0.0002` | `0.0045 ± 0.0018` |
| **w/o Temporal Attention** | 34 | 82,645 | **`0.2685 ± 0.0004`** | `0.7342 ± 0.0003` | `0.3092 ± 0.0032` | `0.1581 ± 0.0133` | `0.0867 ± 0.0000` | `0.0042 ± 0.0018` |
| **w/o Weather Features** | **25** | **81,355** | **`0.2679 ± 0.0006`** | **`0.7355 ± 0.0004`** | **`0.3104 ± 0.0027`** | **`0.1364 ± 0.0185`** | **`0.0866 ± 0.0000`** | **`0.0026 ± 0.0005`** |
| w/o OSM Road Topology | **28** | **82,489** | `0.2650 ± 0.0007` | `0.7318 ± 0.0007` | `0.3082 ± 0.0015` | `0.1529 ± 0.0046` | `0.0869 ± 0.0000` | `0.0029 ± 0.0013` |

- **Honest Scientific Conclusion:** Both `w/o Temporal Attention` (`0.2685 ± 0.0004`) and `w/o Weather Features` (`0.2679 ± 0.0006`) slightly **outperformed** the full model across all 3 seeds, while `Spatial 2D CNN` (`+0.0005`) and `OSM Road Topology` (`+0.0004`) showed negligible differences within seed SD. The simplified model (without temporal attention and noisy citywide lagged weather) warrants strong consideration for thesis discussion and future work. **No formal statistical significance test is claimed from `n=3` seeds.**
- **Why Ablation Full (`0.2654`) Differs from Main CNN-LSTM (`0.2642`):** The **main** model in `model_comparison.csv` trained with `batch_size=256`, `max_epochs=25` (`CosineAnnealingLR T_max=25`), `seed=42` (early-stopped at epoch `10`, best val epoch `4` → `0.2642`), whereas the **ablation** suite trained all 5 variants identically with `batch_size=512`, `max_epochs=12` (`T_max=12`), averaged over seeds `[42: 0.2645, 102: 0.2666, 202: 0.2651]` → `0.2654 ± 0.0011`. Note seed `42` is nearly identical (`0.2642` vs `0.2645`, Δ = `0.0003`).
- **Bypass Verification:** Confirmed in `eval()` mode that `w/o Spatial 2D CNN` has `spatial_cnn is None` (`80,869` vs `84,757` params, `-3,888`) and produces bitwise-identical outputs regardless of `x_spatial` perturbation or `x_spatial=None`.
- **F-03 Uncertainty Confirmed (Post-P1):** `mc_std_prob` (`ρ_sq = -0.2357`, `AURC = 0.09275`), `mc_std_logit` (`-0.4073`), `mc_mutual_info` (`-0.3731`) remain negatively correlated vs. aleatoric baseline `p*(1-p)` (`ρ_sq = +0.9092`, `AURC = 0.04279`).

---

## Verification

- **`.venv/bin/pytest -v`:** **`18/18 passed` in `3.82s`** (`8` core + `5` P0 + `5` P1 regression tests in `tests/test_p1_remediation.py`).
- **Streamlit `AppTest` sweep:** **`9/9` dashboard pages passed with `0` exceptions**.
- **Per-seed results saved:** `outputs/metrics/ablation_per_seed.csv` (`15` complete GPU runs).

---

## Unresolved Issues & Computational Limitations

- **P2 Items (not modified here):** **F-10** (thread-safe OSMnx routing with road speeds/midpoints), **F-11** (joint `(x_seq, x_spatial)` IG with physical baseline), **F-12** (pinned `requirements-lock.txt` + seeded `DataLoader` + `cudnn.deterministic`).
- **Computational Limit:** Multi-seed ablation used `n=3` seeds (`~27 min` total runtime on RTX 3050 Laptop 4 GB GPU); `n=5–10` seeds would enable formal paired statistical testing.
- **Note on Historical Frequency Platt Scaling:** Applying Platt scaling to `Historical Frequency` (which is already naturally calibrated) slightly increased its ECE (`0.00482 → 0.01647`), confirming raw `Historical Frequency` is well-calibrated on its own.
- **Note on What-If Sequence Shift:** `run_what_if()` still shifts only the latest timestep `t` inside the 24h sequence for temporal overrides.
