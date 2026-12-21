# AgniShield — Model Performance & Validation Report (`MODEL_PERFORMANCE_REPORT.md`)

**Report Date:** 2026-12-21  
**Pipeline Version:** AgniShield v1 (Audited & Verified)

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

## 2. Engine 1 — Holdout Model Comparison (`2025-01-01` to `2026-01-01`, `n = 8,790`, `30` Positives)

Models trained on `2024-01-01`–`2024-03-31` (`2,193` cell-days, `42` positives) and temporally calibrated on `2024-04-01`–`2024-12-31` (`6,677` cell-days, `44` positives), then evaluated on unseen `2025+` (`8,790` cell-days, `30` positives):

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier Score | Cal Threshold | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **DummyClassifier** | 0.4959 | 0.0034 | 0.0000 | 0.0000 | 0.0000 | 0.0116 | 1.0000 | `[[8688, 72], [30, 0]]` |
| **LogisticRegression** | 0.4767 | 0.0032 | 0.0000 | 0.0000 | 0.0000 | 0.0034 | 0.5000 | `[[8760, 0], [30, 0]]` |
| **RandomForest (Best PR-AUC)** | **0.6480** | **0.0074** | 0.0000 | 0.0000 | 0.0000 | 0.0035 | 0.0346 | `[[8496, 264], [30, 0]]` |
| **XGBoost (Calibrated)** | 0.4161 | 0.0058 | **0.0198** | **0.0105** | **0.1667** | **0.0034** | 0.0121 | `[[8291, 469], [25, 5]]` |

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
  - **Vegetation & Terrain:** `43.80%`
  - **Weather:** `41.95%`
  - **Environmental (`soil_moisture_mean`):** `12.39%`
  - **Historical Fires:** `1.86%`
- **Interpretation:** TreeSHAP quantifies statistical contributions to the model's log-odds output, **not** physical causality of ignition.

---

## 5. Adaptive AI & Automated Verification

- **Adaptive AI (`reports/adaptive_ai_status.json`):** Detected covariate drift (`5/6` features, `temp_max_c` `PSI = 0.8256`), ran candidate retrain, and **safely rejected** the candidate at the validation gate (`rejected_validation_gate`), preserving `v1` in `models/registry.json`.
- **Automated Test Suite (`tests/test_utils.py`):** **`13/13` tests passing (`0.847s`)**, covering causal lag leakage, target separation, chronological split ordering, threshold tuning (`DummyClassifier` != `0.0`), PSI drift, CA physics, and FastAPI endpoints.
