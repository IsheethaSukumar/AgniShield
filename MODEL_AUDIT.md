# AgniShield — Complete Project & Model Audit (`MODEL_AUDIT.md`)

**Audit Date:** 2026-12-21  
**Scope:** Full inspection of `project-code/backend/`, `project-code/frontend/`, `Simulation/`, `Dataset/raw/`, and `Dataset/processed/` prior to Phase 2–10 improvements.

---

## 1. Existing Architecture & Data Flow

```text
Dataset/raw/
 ├── firms_modis_c61_ooty_866818.csv       (1 row, Aqua/MODIS)
 ├── firms_viirs_noaa20_375m_866819.csv    (4 rows, N21 — filename swapped)
 ├── firms_viirs_noaa21_375m_866820.csv    (9 rows, N20 — filename swapped)
 └── weather_dataset.csv                   (17,568 hourly rows, 2024-01-01 to 2026-01-01 IST)
        │
        ▼  step1_clean_firms.py + step2_clean_weather.py
Dataset/processed/cleaned/
 ├── firms_cleaned.csv                     (14 rows, UTC -> Asia/Kolkata IST)
 └── weather_cleaned.csv                   (17,568 rows, 0 gaps)
        │
        ▼  step3_integrate.py + step4_unify.py
Dataset/processed/integrated/ + unified_wildfire_dataset.csv (732 × 59)
        │
        ▼  step5_features.py + step7_split.py
Dataset/processed/wildfire_features.csv (732 × 36) + model_ready/ (80/20 splits)
        │
        ├──► Engine 1 (engine1_grid.py + engine1_xgboost.py) -> 64×64 next-24h XGBoost
        └──► Engine 2 (engine2_ca_physics.py + engine2_spread_ml.py) -> CA + XGBoost spread
```

- **Frontend (`project-code/frontend/`):** Currently empty (only `.gitkeep`); no API server or interactive dashboard exists yet.
- **Simulation (`Simulation/fireline_baseline.py`):** Standalone 38-line 4-neighbor baseline script (`p = 0.45`, 30 ticks).

---

## 2. Dataset Quality & Limitations

| Dataset | Rows × Cols | Nulls | Exact Dups | Key Findings |
|---|---:|---:|---:|---|
| `firms_modis_c61_ooty_866818.csv` | 1 × 15 | 0 | 0 | Single Aqua MODIS detection (`2024-04-23`, confidence `35`) |
| `firms_viirs_noaa20_375m_866819.csv` | 4 × 15 | 0 | 0 | **Filename mismatch:** contains `satellite = N21` |
| `firms_viirs_noaa21_375m_866820.csv` | 9 × 15 | 0 | 0 | **Filename mismatch:** contains `satellite = N20` |
| `weather_dataset.csv` | 17,568 × 8 | 0 | 0 | Continuous hourly IST (`11.42355°N, 76.684494°E`, `2235 m`), `0` gaps |
| `unified_wildfire_dataset.csv` | 732 × 59 | 1 | 0 | Single null in `target_next_day_fire` on final day (`2026-01-01`) |
| `wildfire_features.csv` | 732 × 36 | 0 | 0 | Clean daily table, but mixes synthetic risk labels with real detections |

### Why Only 14 FIRMS Detections Exist
1. **Very narrow spatial bounding box (~6 km × 6 km):** All 14 detections fall within `11.3834°–11.43788°N`, `76.67107°–76.71491°E` (central Ooty town/hills), excluding surrounding high-fire-activity Nilgiris/Mudumalai/Bandipur forest corridors.
2. **Short temporal window:** Only `2024-03-09` to `2025-04-08` (13 months of detections).
3. **Cloud cover & overpass gaps:** Ooty experiences heavy cloud cover during SW/NE monsoons (May–Nov); days without FIRMS detections are currently labeled as certain non-fires (`0`), even though satellite non-detection can reflect cloud obscuration or sub-375 m fires rather than true absence of fire.
4. **Missing auxiliary rasters:** `NDVI`, `Land Cover`, and `DEM` (`elevation`, `slope`, `aspect`) are not present in `Dataset/raw/`. Currently `engine1_grid.py` uses deterministic sinusoidal proxies, and `weather_dataset.csv` is a single station point applied uniformly across all `4,096` cells.
5. **VIIRS saturation:** Detection `F008` (`2024-04-23`) hits the `367.0 K` I-4 saturation ceiling.

---

## 3. Target-Label Problems

1. **Synthetic weather-threshold labels in `wildfire_features.csv`:**
   - `wildfire_risk_class` (`Low: 516`, `Medium: 168`, `High: 48`) is defined by `fire_occurred == 1` OR `composite_fire_risk_score >= 0.65` (and `>= 0.42` for Medium).
   - Because `composite_fire_risk_score` is a linear combination of weather features (`temp`, `rh`, `wind`, `rain`, `soil_moisture`), training a model to predict `wildfire_risk_class` largely reverse-engineers a deterministic formula rather than predicting real wildfire occurrence.
2. **Conflated objectives:** Fire **occurrence** (observed satellite detection), fire **danger** (environmental dryness index), and fire **spread** (neighboring cell propagation) are not cleanly separated.
3. **Zero High-Risk examples in chronological test set:**
   - The `80/20` chronological split places `2025-08-08` to `2026-01-01` in `y_test.csv`, which falls entirely outside Ooty's Feb–Apr fire season (`138 Low, 9 Medium, 0 High`), making High-Risk recall/precision impossible to evaluate on that holdout.

---

## 4. Feature Engineering & Data Leakage Audit

1. **Global Min-Max Normalization Leakage (`step5_features.py`):**
   - `_minmax_01()` computes `min` and `max` across all `732` days (`2024–2026`) before splitting into train/test, leaking future test-set extrema into training features.
2. **Missing Temporal & Rolling Features:**
   - No explicit `1-day`, `3-day`, `7-day` weather lags, `3/7/30-day` rolling weather means/stds, or consecutive dry-day streaks (`precip < 1.0 mm`).
3. **Threshold-Tuning Leakage in Engine 1 (`engine1_xgboost.py`):**
   - `CalibratedClassifierCV(base_xgb, cv=3)` is fit on `X_tr` (the exact same data `base_xgb` was already fit on, causing overconfident calibration).
   - The decision threshold (`best_thr`) is chosen by maximizing F1 directly on `val_probs` (`X_val`), leaking validation labels into threshold selection.

---

## 5. Model & Evaluation Weaknesses

### Engine 1 (`XGBoostClassifier`, 64×64 grid)
- **Current metrics:** `val_roc_auc = 0.8746`, `val_pr_auc = 0.0151`, `val_f1 = 0.0358`, `val_precision = 0.0185`, `val_recall = 0.5333`.
- **Weaknesses:**
  - `CalibratedClassifierCV` fit on already-fitted `base_xgb` instead of proper out-of-fold / pre-split calibration.
  - Threshold tuned on `X_val` rather than an internal chronological validation fold.
  - No baseline comparisons (`DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`).
  - No spatial neighborhood features beyond `hist_fire_freq_30d/all` (e.g., distance to nearest historical fire cell).

### Engine 2 (`XGBoost_CA_Transition` + CA)
- **Current metrics:** `test_roc_auc = 0.5849`, `test_f1 = 0.0179`, `test_brier_score = 0.1081`.
- **Why ROC-AUC is near random (`0.5849`):**
  - `generate_transition_dataset()` samples `caught_fire = rng.random() < p` where `p` averages `0.1224`. Training an `XGBClassifier` on single-draw Bernoulli coin flips of `p` yields noisy binary labels and poor discrimination, and evaluating `f1` at `0.5` threshold collapses because most true probabilities are `< 0.5`.
  - **Scientific honesty:** FIRMS point detections lack burn-perimeter progression rasters; therefore Engine 2 must be clearly labeled as a **physics-informed scenario simulation** (probabilistic CA guided by terrain, wind, fuel, moisture), not an empirically validated real-world perimeter forecast.

### Missing Capabilities
- **No Adaptive AI pipeline** (no drift detection, performance monitoring, safe model registry/versioning, or validation-gated retraining).
- **No Explainable AI** (no SHAP / feature-attribution breakdown per grid cell or prediction).
- **No Dashboard API / UI** (`frontend/` is empty).

---

## 6. Recommended Action Plan (Phases 2–10)

1. **Phase 2 (Data Quality):** Add modular ingestion scripts (`src/ingest_data.py` supporting live/offline NASA FIRMS API & Open-Meteo), add `observation_certainty` / cloud-monsoon uncertainty weighting instead of treating all non-detections as certain negatives, and write `DATA_QUALITY_REPORT.md`.
2. **Phase 3 (Target Labels):** Separate **Target A (`fire_occurrence_24h`: observed FIRMS)**, **Target B (`fire_danger_index`: environmental danger score/tier)**, and **Target C (spread scenario)**. Use a chronological train/val/test split that includes a dry-season test window (or clearly reports when a split has 0 high-risk/positive events).
3. **Phase 4 (Feature Engineering):** Fix `_minmax_01` leakage (fit scalers strictly on train), add 1/3/7-day lags, 3/7/30-day rolling weather stats, consecutive dry days, wind vector components, and grid distance to nearest past fire.
4. **Phase 5 (Engine 1):** Benchmark `DummyClassifier`, `LogisticRegression`, `RandomForestClassifier`, and `XGBClassifier` with proper chronological train/val/test splits, internal-validation threshold calibration, PR-AUC/ROC-AUC/F1/Brier metrics, and versioned model saving (`joblib` + JSON).
5. **Phase 6 (Engine 2):** Replace noisy coin-flip training with smooth physics-consistent transition probability modeling (or regression/soft-label calibration on Rothermel spread factors) + improved 8-neighbor CA with fuel depletion, wind-shift support, and clear scenario-simulation labeling.
6. **Phase 7 (Adaptive AI):** Implement `src/adaptive_ai.py` with PSI/KS feature-drift detection, prediction-error monitoring, new-observation ingestion, versioned model registry (`models/registry.json`), and validation-gated promotion (never replace production if new model degrades).
7. **Phase 8 (Explainable AI):** Implement exact **TreeSHAP** (`pred_contribs=True` in XGBoost) in `src/explainability.py` to output global and per-cell weather/terrain/vegetation/history contributions + confidence/uncertainty intervals.
8. **Phase 9 (Dashboard):** Build a **FastAPI** backend (`backend/api.py`) + interactive **HTML/Leaflet/Chart.js** dashboard in `project-code/frontend/` serving risk maps, 24h forecast, live spread simulation, SHAP explanations, early-warning alerts, and Adaptive AI status.
9. **Phase 10 (Testing & Report):** Run end-to-end tests, verify zero leakage, and generate `MODEL_PERFORMANCE_REPORT.md` with honest before/after comparisons.

---

## 7. Senior ML Engineer Critical Audit (Post-Pipeline Run)

After inspecting the latest execution (`14` FIRMS detections, `732` days, `63` features) and the source modules (`step5_features.py`, `step7_split.py`, `engine1_grid.py`, `engine1_xgboost.py`, `engine2_ca_physics.py`, `engine2_spread_ml.py`, `adaptive_ai.py`, `explainability.py`):

### 7.1 Why the Chronological 80/20 Daily Test Set Has Zero Fire Positives
- All `10` observed IST fire days occur during Ooty's dry season (`2024-03-10`–`2024-04-30` and `2025-02-05`–`2025-04-08`), meaning `target_fire_occurrence_24h == 1` ends on `2025-04-07`.
- `step7_split.py` splits the `731` valid daily rows chronologically `80/20`, placing `2024-01-01`–`2025-08-06` (`584` rows) in train and `2025-08-07`–`2025-12-31` (`147` rows) in test.
- Because `Aug–Dec` is Ooty's monsoon/post-monsoon period, the chronological daily test set contains `0` observed fires and `0` High Danger days. This is **expected real-world seasonality**, not a bug—and cannot be "fixed" by dropping monsoon rows or fabricating detections.

### 7.2 Why Benchmark Confusion Matrices Have 8,790 Samples vs. 147 Daily Rows
These are **two different evaluation populations**:
1. **Daily Region Population (`step7_split.py`):** `1` row per day (`731` valid days → `584` train, `147` test).
2. **Spatial-Temporal Cell-Day Population (`engine1_grid.py` + `engine1_xgboost.py`):** Each day samples `24` negative cells + all `3×3` positive cells (`~24.08` cells/day) from the `64 × 64` grid (`4,096` cells). The `2025+` holdout spans the **entire 2025 calendar year** (`2025-01-01` to `2025-12-31` = `365` days × `24` neg + `30` pos cell-days = **`8,790` cell-day samples** with `30` positives).

### 7.3 Target Separation Verification
- `fire_danger_class` / `fire_danger_label` (`Low: 516`, `Medium: 175`, `High: 41`) is derived strictly from environmental thresholds (`fire_danger_score` computed from train-fitted weather/fuel indicators) and does **not** use `fire_occurred`.
- `target_fire_occurrence_24h` (and `target_next_24h_fire` in Engine 1) is derived strictly from observed NASA FIRMS detections (`shift(-1)`). The two targets are cleanly separated.

### 7.4 Threshold Tuning & DummyClassifier `threshold = 0.0` Issue
- `DummyClassifier(strategy="stratified")` outputs hard binary probabilities (`0.0` or `1.0`). When `precision_recall_curve` evaluates `{0.0, 1.0}`, the lowest threshold `0.0` achieves `recall = 1.0` and `f1 = 0.0068`, slightly higher than `thr = 1.0` (`f1 ~ 0.003`), so `_tune_threshold_on_cal` picks `0.0`—predicting **all 8,790 samples positive** (`CM = [[0, 8760], [0, 30]]`).
- Meanwhile, `XGBoost` (`scale_pos_weight = 15.0`) and `RandomForest` (`class_weight="balanced"`) produce inflated `2024` out-of-fold probabilities (`tuned_threshold_on_cv = 0.8373` and `0.8766`), which miss all `30` cooler-day `2025` positives (`F1 = 0.0`) despite strong ranking (`ROC-AUC = 0.8392` and `0.8737`).
- Furthermore, `engine1_xgboost.py` uses `StratifiedKFold(shuffle=True)` on `2024` (mixing adjacent days in CV) instead of **temporal/group CV**, and hardcodes `XGBoost` as winner even though `LogisticRegression` achieved higher `PR-AUC` (`0.0332` vs `0.0120`) and `F1` (`0.0896` vs `0.0`).

### 7.5 Minor Temporal Leakage Found in `step5_features.py`
- Line `64–68` uses `df[col].shift(1).bfill()` for `1d/3d/7d` lags on row `0` (`2024-01-01`), which copies row `1` (`2024-01-02`) backward into row `0`. Replacing `.bfill()` with `.fillna(df[col])` makes lags 100% causal.

### 7.6 Engine 2 `R² = 0.9805` Interpretation
- Engine 2's `test_r2_vs_physics = 0.9805` measures **surrogate fidelity**—how closely `XGBRegressor` reproduces the deterministic Rothermel-inspired `physics_spread_prob()` formula on synthetic weather-terrain draws. It is **not** empirical wildfire spread accuracy, because NASA FIRMS lacks burn-perimeter progression data.

### 7.7 Required Remediation Plan
1. Replace `.bfill()` in `step5_features.py` with causal `.fillna(df[col])`.
2. In `engine1_xgboost.py`: use **TimeSeriesSplit** (temporal CV on `2024`) for out-of-fold calibration/thresholding, exclude degenerate `thr <= 0.0` for `DummyClassifier`, add `F2`/PR-AUC-aware threshold selection on calibrated probabilities, and select the best model by **PR-AUC** (while retaining XGBoost artifact + comparison).
3. In `explainability.py`: explain the selected model (TreeSHAP for tree models, linear contributions for LogisticRegression) with explicit non-causal caveats and prediction entropy/uncertainty.
4. Expand `tests/test_utils.py` with automated tests for causal lag leakage, target separation, chronological split ordering, and threshold sanity.

