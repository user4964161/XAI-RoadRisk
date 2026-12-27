# P2 Reproducibility, Routing & Joint IG Remediation Report — XAI-RoadRisk

- **Date:** `2026-12-27 20:30 IST`
- **Branch:** `fix/p2-reproducibility-routing` (branched safely from verified P1 commit `fce21bb`; nothing pushed or merged)
- **Scope:** Completed all P2 findings (**F-10**, **F-11**, **F-12**, **F-13**, **F-14**) while preserving all P0/P1 fixes and benchmark results intact.
- **Deployment Scope:** Fixed-network temporal forecasting on **`90` train-selected Chicago grid cells** only — **no spatial transfer claim to unseen corridors, India, or Jammu & Kashmir.**

---

## Summary of P2 Corrections

| Finding | Status | Files Added / Modified | Verification |
| :--- | :---: | :--- | :--- |
| **F-10:** Risk-aware routing hardening | **FIXED** | `src/risk/engine.py`, `dashboard/pages_views/monitoring.py`, `dashboard/components/charts.py` | OSM `maxspeed` parsing + highway-class fallbacks, edge-midpoint risk mapping, zero in-place mutation of cached graph `G`, conservative **`p75` upper-quartile risk prior** (not measured risk) for uncovered edges, and explicit `safest = None` handling (no silent zero-risk fallback) for out-of-coverage timestamps. |
| **F-11:** Joint `(x_seq, x_spatial)` IG | **FIXED & AUDITED** | `src/explainability/xai.py`, `outputs/metrics/ig_joint_audit.json` | Captum joint tuple IG with exact convergence delta across `train_mean`, `zero_hazard`, and `low_risk_p05` baselines + noise stability. |
| **F-12:** Reproducibility controls | **FIXED & VERIFIED** | `requirements-lock.txt`, `src/models/train.py`, `outputs/metrics/reproducibility_check.json` | Pinned `92`-package lockfile; full RNG seeding, deterministic cuDNN, seeded `DataLoader` generators/workers; controlled 2-run GPU test achieved `Δ loss = 0.0`, `Δ PR-AUC = 0.0`. |
| **F-13:** Warm-up & window-offset docs | **DOCUMENTED** | `README.md`, `P2_REMEDIATION_REPORT.md` | Explicitly explained `24h` (`8`-bucket) warm-up drop and `630` (post-P1 `90×7`) / `637` (pre-P1 `91×7`) initial sequence-window offset. |
| **F-14:** Targeted regression tests | **ADDED** | `tests/test_p2_remediation.py` | Added `5` new P2 tests covering routing, joint IG completeness, lockfile/DataLoader repeatability, and weather/calibration/uncertainty invariants. |

---

## F-10 — Risk-Aware Routing Verification

- **Non-mutation:** Verified cached `self._graph_cache` contains no added `travel_time_s`, `edge_risk`, or `risk_cost` attributes after calling `compare_routes()`. Routing builds a lightweight local `nx.DiGraph` per request.
- **OSM Speed Coverage:** `2,269 / 17,948` edges (`12.6%`) use explicit OSM `maxspeed`; `15,679` (`87.4%`) use documented highway-class fallbacks (`motorway=88`, `trunk=72`, `primary=56`, `secondary=48`, `tertiary=40`, `residential=32 km/h`).
- **Graph-Wide Coverage Gaps & Fallback (`p25 → p75` corrected):** **`7 / 17,948` uncovered/boundary edges = `5` fully uncovered + `2` partially uncovered** (all dead-end lakefront museum-campus drives on `East Solidarity Drive` & `South Linn White Drive` involving cells `3_9`/`2_9`). Because higher `dl_risk_score` means higher predicted accident risk, the earlier `25th`-percentile fallback was **optimistic** and has been replaced with the **conservative upper-quartile (`p75`) risk prior** (explicitly a prior for unmodeled endpoints, *not* measured risk):
  - **0 missing endpoints:** exact modeled risk (`risk_map[mid_cid]`, or mean of modeled endpoints).
  - **1 missing endpoint (`2` partially uncovered boundary edges, `3_8 ↔ 3_9`):** `0.5 × (known + p75)` (`0.5 × (0.1849 + 0.1606) = 0.1727` at `2025-12-31 09:00`).
  - **2 missing endpoints (`5` fully uncovered edges in `3_9`/`2_9`):** `p75` (`0.1606` at `2025-12-31 09:00`).
  - **Empty / out-of-coverage timestamps:** `fallback_risk_used = None`, `fallback_risk_method = "unavailable_no_coverage"`, `safest = None`, `fastest["avg_risk"] = None` (zero risk is **never** silently assigned).
- **Sampled OD Pairs (`risk_weight = 5.0`, `@ 2025-12-31 09:00`, `p75 = 0.1606`):**
  - *Graph-wide vs. route-traversed coverage:* `uncovered_edges = 7` reports **graph-wide** coverage gaps (`5` fully + `2` partially uncovered); **`0` uncovered edges were traversed** by any of the 5 OD routes below (which explains why `p25 → p75` produced zero path changes).
  - *Units:* distance in **km**, travel time in **minutes (`min`)**, and **length-weighted mean predicted risk score** (`dl_risk_score`, `0–1`).

| OD Pair | Fastest (km / min / risk score) | Risk-Aware (km / min / risk score) | Graph-Wide Gaps | Route Uncovered Edges | Path Changed? |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `5_7 → 6_8` | `1.87 km / 2.5 min / 0.4174` | `1.89 km / 2.6 min / 0.3557` (`-14.8%`) | `7` (`5 + 2`) | `0` | No |
| `4_7 → 7_3` | `6.63 km / 6.4 min / 0.2314` | `6.63 km / 6.4 min / 0.2314` | `7` (`5 + 2`) | `0` | No |
| `5_8 → 7_5` | `4.73 km / 6.1 min / 0.2748` | `5.97 km / 6.4 min / 0.2109` (`-23.3%`) | `7` (`5 + 2`) | `0` | No |
| `3_8 → 4_8` | `1.32 km / 1.2 min / 0.1830` | `1.32 km / 1.2 min / 0.1830` | `7` (`5 + 2`) | `0` | No |
| `5_7 → 3_8` | `3.62 km / 4.0 min / 0.3368` | `3.62 km / 4.1 min / 0.2983` (`-11.4%`) | `7` (`5 + 2`) | `0` | No |

- **Out-of-Coverage Check:** `2020-01-01 00:00` returned `timestamp_in_coverage = False`, `fallback_risk_used = None`, `safest = None`, `fastest["avg_risk"] = None`, and an explicit warning message.

---

## F-11 — Joint `(x_seq, x_spatial)` Integrated Gradients Baseline Audit (`n=20`, `steps=32`)

*(All attributions are associational model sensitivity — **not** causal effects.)*

| Baseline | Mean `|Δ|` Convergence | Max `|Δ|` | Seq Branch Share | 3×3 Spatial Share | Stability (`ρ`, σ=0.05) | Top-5 Features |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `train_mean` | `0.03878` | `0.23952` | `97.45%` | `2.55%` | `0.9958 ± 0.0025` | `hist_cell_crash_rate`, `hour_sin`, `dow_cos`, `dow_sin`, `hour_cos` |
| **`zero_hazard`** | **`0.00007`** | **`0.00078`** | `96.79%` | `3.21%` | `0.9908 ± 0.0066` | `hist_cell_crash_rate`, `hour_sin`, `is_rush_hour`, `dow_sin`, `hour_cos` |
| **`low_risk_p05`** | **`0.00080`** | `0.01000` | `95.82%` | `4.18%` | `0.9903 ± 0.0094` | `hist_cell_crash_rate`, `hour_cos`, `hour_sin`, `road_density`, `is_rush_hour` |

- **Baseline Rank Agreement (Spearman):** `train_mean vs zero_hazard = 0.8484`, `train_mean vs low_risk_p05 = 0.7772`, `zero_hazard vs low_risk_p05 = 0.7473`.
- **Key Insight:** Switching from `train_mean` to the physically neutral `zero_hazard` baseline reduced mean completeness delta **`554×`** (`0.03878 → 0.00007`), and confirmed the `3×3` spatial branch accounts for only `2.55%–4.18%` of total sensitivity — consistent with the P1 ablation result (`w/o Spatial 2D CNN` Δ PR-AUC = `-0.0005`).

---

## F-12 — Reproducibility Verification

- **Lockfile:** `requirements-lock.txt` (`92` exact pinned packages via `pip freeze`).
- **Seeding Controls:** `PYTHONHASHSEED`, `random.seed`, `np.random.seed`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, `cudnn.deterministic = True`, `cudnn.benchmark = False`, `use_deterministic_algorithms(True, warn_only=True)`, and `_make_seeded_loader()` (`torch.Generator` + `_seed_worker`).
- **Controlled 2-Run Experiment** (`cuda`, **RTX 3050**, `seed=42`, `batch=512`, `2` epochs):
  - **Run 1 (`20.4s`):** `tr_loss = [1.10035, 1.07424]`, `va_PR-AUC = [0.30479, 0.30646]`
  - **Run 2 (`15.9s`):** `tr_loss = [1.10035, 1.07424]`, `va_PR-AUC = [0.30479, 0.30646]`
  - **Difference:** `max_abs_train_loss_diff = 0.0`, `max_abs_val_pr_auc_diff = 0.0` (`exact_bitwise_repeat = True`).
- **Remaining Nondeterminism Limits:** Certain CUDA atomic operations use `warn_only=True` unless `CUBLAS_WORKSPACE_CONFIG=:4096:8` is exported before process launch; cross-GPU/driver versions and evolving Open-Meteo API snapshots can introduce minor drift.

---

## F-13 — Dataset Warm-Up & Sequence Window Accounting

- **Warm-Up Drop:** First `8` three-hour buckets (`2024-01-01`, `24h`) are dropped after computing lags and weather shifts so every row from `2024-01-02 00:00` onward has full lagged crashes and strictly past weather (`weather_obs_max_ts < time_bucket`). Training priors include `2024-01-01` (still strictly inside `train`, zero val/test leakage; `0.00069` diff vs post-warmup mean).
- **Initial Sequence Windows Skipped:** `CNN-LSTM-Attention` requires `seq_len = 8` timesteps, so the first `7` rows per cell inside `train` are skipped:
  - Pre-P1 (`91` cells): `91 × 7 = 637` rows (`371,735 → 371,098`)
  - Post-P1 (`90` cells): `90 × 7 = 630` rows (`367,650 → 367,020`)

---

## Verification

- **Full Pytest Suite:** *executed below* (`23` total tests across `test_core.py`, `test_p0_remediation.py`, `test_p1_remediation.py`, `test_p2_remediation.py`).
- **Dashboard Smoke Test:** *executed below* (`9/9` pages via Streamlit `AppTest`).
- **Note:** All P0/P1 benchmark metrics (`model_comparison.csv`, `ablation_results.csv`, `xai_validation.json`, `uncertainty_evaluation.json`) remain untouched and valid — P2 did not modify preprocessing, targets, splits, or model architecture.
