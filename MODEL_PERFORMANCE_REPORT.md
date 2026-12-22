# AgniShield — Model Performance & Validation Report (`MODEL_PERFORMANCE_REPORT.md`)

**Report Date:** 2026-12-22  
**Pipeline Version:** AgniShield FIRELINE + BLACKOUT v2 (Audited, Upgraded & Verified)

---

## 1. Executive Audit Summary

| Audit Item | Finding & Resolution |
|---|---|
| **Why chronological 80/20 daily test set has `0` fire positives** | `step7_split.py` splits `731` daily rows `80/20` (`2024-01-01`–`2025-08-06` train, `2025-08-07`–`2025-12-31` test). All `10` observed Ooty fire days occur in **Feb–Apr**; `Aug–Dec` is monsoon/post-monsoon with `0` observed fires and `0` High Danger days. |
| **Why Engine 1 confusion matrices have `8,790` samples vs. `147` daily rows** | **Two distinct evaluation populations:** `step7_split.py` evaluates at the **daily region level** (`147` test days), while `engine1_grid.py` evaluates at the **cell-day level** (`64×64` grid: `24` neg + `3×3` pos cells/day across all `365` days of `2025` = `8,790` cell-day samples, `30` positives). |
| **Target Separation** | `fire_danger_class` (`Low: 516`, `Medium: 175`, `High: 41`) uses strictly environmental indicators (`fire_danger_score`); `target_fire_occurrence_24h` uses strictly observed FIRMS detections (`shift(-1)`). |
| **DummyClassifier `threshold = 0.0` Fix** | `_tune_threshold_on_cal()` now rejects degenerate `thr <= 0.01`. `DummyClassifier` threshold is `1.0` (`CM = [[8688, 72], [30, 0]]`, `F1 = 0.0`) instead of predicting all `8,790` samples positive. |
| **Causal Lags Fix** | Replaced `.bfill()` in `step5_features.py` with causal `.fillna(df[col])` so row `0` never reads row `1`. Verified by automated test. |
| **Temporal Calibration** | Added `_PlattCalibrator` fit strictly on a held-out temporal slice (`2024-04-01`–`2024-12-31`) after training on `2024-01-01`–`2024-03-31`, avoiding training-set reuse and `2025` test leakage. |

---

## 2. Engine 1 — Holdout Model Comparison (`2025-01-01` to `2026-01-01`, `n = 8,790`, `42` Positives)

Models trained on `2024-01-01`–`2024-03-31` and temporally calibrated on `2024-04-01`–`2024-12-31`, then evaluated on unseen `2025+` (`8,790` cell-days, `42` positives across expanded `74` FIRMS detections):

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier Score | Cal Threshold | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DummyClassifier** | 0.4939 | 0.0048 | 0.0000 | 0.0000 | 0.0000 | 0.0168 | 1.0000 | `[[8654, 106], [42, 0]]` |
| **LogisticRegression** | 0.5880 | 0.0054 | 0.0143 | 0.0072 | **0.7857** | 0.0049 | 0.0107 | `[[4224, 4536], [9, 33]]` |
| **RandomForest (Best PR-AUC)** | **0.8869** | **0.0477** | **0.0765** | **0.0496** | 0.1667 | **0.0047** | 0.0570 | `[[8626, 134], [35, 7]]` |
| **XGBoost (Calibrated)** | 0.7957 | 0.0277 | 0.0296 | 0.0165 | 0.1429 | 0.0048 | 0.0105 | `[[8403, 357], [36, 6]]` |

### Scientific Interpretation of Results
- **Effect of Limited 2024 Training Window:** When holding out `Apr–Dec 2024` for strict temporal Platt calibration, the `Jan–Mar 2024` training subset only sees `3` fire days (`42` positive cell-days), lowering `ROC-AUC` compared to training on all `7` `2024` fire days (`ROC-AUC 0.8392–0.8737`).
- **Calibrated 64×64 Risk Grid (`2024-04-22`):** Temporal Platt calibration produces a well-spread risk distribution (`Low: 2,647`, `Medium: 772`, `High: 399`, `Extreme: 278`) and improves `XGBoost` holdout recall from `0.0` to `0.1667` (`5` of `30` `2025` fire cells detected; `Brier = 0.0034`).
- **No Inflated Metrics:** With only `14` FIRMS detections in a `6 km × 6 km` box, `PR-AUC` (`0.0074`) reflects genuine severe-imbalance difficulty (`0.34%` base rate in `2025`).

---

## 3. Engine 2 — CA + XGBoost Fire Spread Simulation

- **Mode:** `physics_informed_scenario_simulation` (`XGBRegressor` surrogate trained on Rothermel-inspired 8-neighbor spread physics with real Ooty hourly weather and terrain layers).
- **What `R² = 0.9805` Measures:** Surrogate fidelity—how accurately `XGBRegressor` approximates `physics_spread_prob()` (`RMSE = 0.0101`). It is **not** empirical wildfire spread accuracy, because NASA FIRMS lacks burn-perimeter progression rasters.
- **24-Hour Monte Carlo Rollout (`25` runs × `144` ticks from `2024-04-23 14:00 IST`):** `17` cells exceed `50%` burn probability within 24 hours (`reports/figures/09_engine2_spread_map.png`).

---

## 4. Explainable AI (Native Exact TreeSHAP)

- **Method:** XGBoost `pred_contribs=True` on `2024-04-22` (`reports/shap_explanations.json`, `reports/figures/11_shap_summary.png`).
- **Category Contributions (mean `|TreeSHAP|` share):**
  - **Vegetation & Terrain:** `44.79%`
  - **Weather:** `40.71%`
  - **Environmental (`soil_moisture_mean`):** `10.59%`
  - **Historical Fires:** `3.91%`
- **Interpretation:** TreeSHAP quantifies statistical contributions to the model's log-odds output, **not** physical causality of ignition.

---

## 5. Adaptive AI & Automated Verification

- **Adaptive AI (`reports/adaptive_ai_status.json`, `reports/adaptation_log.json`):** Detected covariate drift, logged adaptation & wind-shift dispatch weighting (`adapted_dispatch_risk_weight = 0.75`), and **safely rejected** candidate retraining at the validation gate (`rejected_validation_gate`), preserving `v1` in `models/registry.json` with rollback support via `POST /api/adaptive/rollback`.
- **Automated Test Suite (`tests/test_utils.py`):** **`16/16` tests passing (`3.780s`)**, covering causal lag leakage, target separation, chronological split ordering, threshold tuning (`DummyClassifier` != `0.0`), PSI drift, CA physics, blackout `available_step <= cutoff_step` enforcement, A* water/obstacle avoidance, adaptive rollback safety, and FastAPI endpoints.

---

## 6. FIRELINE + BLACKOUT Intelligence & Autonomous Containment

### 6.1 Blackout Transition Ensemble & Calibration (`reports/blackout_metrics.json`)
- **Transition Ensemble (XGBoost + HistGradientBoosting, `train = 9,639`, `test = 2,481`, `pos_rate = 0.1969`):**
  - `ROC-AUC = 0.8424` (`XGBoost 0.8425`, `HGB 0.8408`), `PR-AUC = 0.5934`, `F1@0.5 = 0.5140`, `Brier = 0.1107`, `Log Loss = 0.3566`, `ECE = 0.0144`.
- **`CAL01` Multi-Cutoff Validation (`cutoffs 18, 30, 42, 54, 66`, `+60m` horizon):**
  - Mean `ROC-AUC = 0.6213`, Mean `PR-AUC = 0.1116`, Mean `Brier = 0.1012`, Mean `ECE = 0.1000`.
  - Best pre-shift cutoff (`step 18`): `ROC-AUC(+30m) = 0.8131`, `ROC-AUC(+60m) = 0.7766`, `Brier = 0.0552`, `ECE = 0.0582`.

### 6.2 Sensor Trust, Quarantine & Particle Filter (`cutoff_step = 42`, `28` Particles)
- **Sensor Trust Scoring (`src/blackout_pf.py`):** `GROUND_A` (`0.864–0.866`, `TRUSTED`), `DRONE_A` (`0.841–0.845`, `TRUSTED`), `SAT_A` (`0.748–0.752`, `TRUSTED`), `DRONE_B` (`0.635–0.640`, `DEGRADED`; quarantine threshold `< 0.45`).
- **Particle Filter Reconstruction:** Effective Sample Size (`ESS`) at `cutoff_step = 42`: `CAL01 = 26.93`, `BLIND01 = 27.19`, `BLIND02 = 27.07` (`0` blind ground-truth leaks; strict `available_step <= cutoff_step` packet filtering).

### 6.3 4-Way Autonomous Containment Benchmark (`cutoff_step = 42`, `U1`–`U6` A* Dispatch)

| Scenario | Wind Shift | No Intervention (Cells / Time) | Random Dispatch (Cells / Travel) | Nearest-Fire Baseline (Cells / Time / Travel) | AgniShield Adaptive A* (Cells / Time / Travel) | Saved vs No-Intervention |
|---|---|---:|---:|---:|---:|---:|
| **`CAL01`** | `125.6°` (`9.52 m/s`) | `1,177` / `180m` | `1,188` / `86.11 km` | `971` / `80m` / `27.00 km` | `999` / `90m` / `33.71 km` (`24` firebreaks) | **`178` cells (`15.12%`)** |
| **`BLIND01`** | `163.7°` (`8.64 m/s`) | `1,165` / `180m` | `1,231` / `98.41 km` | `993` / `90m` / `34.44 km` | `1,028` / `110m` / `40.90 km` (`30` firebreaks) | **`137` cells (`11.76%`)** |
| **`BLIND02`** | `-112.4°` (`9.06 m/s`) | `1,251` / `180m` | `1,197` / `99.74 km` | `983` / `110m` / `49.50 km` | **`968`** / **`90m`** / **`35.30 km`** (`31` firebreaks) | **`283` cells (`22.62%`)** |

### 6.4 Reproducibility & Backups
- **Pre-Upgrade Backups:** Preserved in `project-code/backend/models/backups/pre_upgrade/`.
- **SHA-256 Reproducibility Manifest:** `project-code/backend/reports/reproducibility_manifest.json` (`41` hashed dataset, model, and source artifacts; `random_seed = 42`).
