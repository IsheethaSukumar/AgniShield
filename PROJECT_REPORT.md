# AgniShield — FIRELINE + BLACKOUT Adaptive Wildfire Intelligence Platform
**Complete Technical & Hackathon Project Report (Ooty Hacks 2026)**

---

## 1. Executive Summary
**AgniShield** is an end-to-end autonomous wildfire intelligence, spread-simulation, and containment platform built for **Ooty (Nilgiris)** and the **FIRELINE + THE BLACKOUT (`WIND_SHIFT`)** operational challenge. It combines:
1. **Predictive AI (Engine 1):** Calibrated `64×64` cell-day wildfire occurrence prediction (`RandomForest`, `XGBoost`, `LogisticRegression`, `DummyClassifier`) with exact `TreeSHAP` attributions.
2. **Physics-Informed Fire Spread Simulation (Engine 2):** `64×64` (`100 m` resolution, `10-min` step) stochastic cellular automaton + `XGBRegressor` surrogate modeling wind, terrain slope, elevation, vegetation, and fuel moisture.
3. **BLACKOUT Intelligence (`available_step <= cutoff_step`):** Particle-filter hidden state reconstruction (`28` particles), sensor trust scoring & quarantine (`trust_score < 0.45`), and calibrated `+30m` / `+60m` spread probabilities (`ROC-AUC`, `PR-AUC`, `Brier`, `Log Loss`, `ECE`) with zero blind ground-truth leakage.
4. **Autonomous Multi-Agent Containment:** Terrain- and obstacle-aware **A\* pathfinding** for firefighting units `U1`–`U6` under speed (`60–100 m/min`), capacity (`6–14` cells), and cooldown (`25–50 min`) constraints, benchmarked against `no_intervention`, `random_dispatch`, and `baseline` (nearest-fire).
5. **Safe Adaptive AI:** Covariate drift and wind-shift detection with online dispatch risk-weight adaptation (`adapted_dispatch_risk_weight = 0.75`), an automated validation gate (`rejected_validation_gate` protecting `v1`), and one-click rollback.
6. **Adaption Labs Specialist LLM (`AgniShield_Adapted_Model`):** `Qwen/Qwen3.5-2B` LoRA SFT model trained on verified Core + invented/expanded BLACKOUT instruction data (`58.2%` Base-vs-Adapted win rate), exported locally (`84.67 MB`) with a live Operator Q&A Interface.

---

## 2. Repository & System Architecture

| Layer | Key Files | Responsibility |
|---|---|---|
| **Data & Features** | `project-code/backend/src/step5_features.py`, `step7_split.py`, `blackout_clean.py` | Causal lags, VPD, dry streaks, IST alignment, `available_step <= cutoff_step` packet gating |
| **Engine 1 (Risk)** | `project-code/backend/src/engine1_grid.py` | `64×64` occurrence prediction, temporal Platt calibration, threshold tuning |
| **Engine 2 (Spread)** | `project-code/backend/src/engine2_spread.py` | Physics-informed CA + `XGBRegressor` surrogate & 24h Monte Carlo rollout |
| **BLACKOUT & PF** | `project-code/backend/src/blackout_pf.py`, `blackout_engine.py` | Sensor trust/quarantine, 28-particle filter, XGB+HGB transition ensemble |
| **Containment** | `project-code/backend/src/containment.py` | A\* routing, `U1`–`U6` dispatch, 4-way benchmark, firebreaks & decision logs |
| **Adaptive & XAI** | `project-code/backend/src/adaptive_ai.py`, `shap_explainer.py` | Drift detection, validation gate, rollback, exact `TreeSHAP` explanations |
| **API & Frontend** | `project-code/backend/api.py`, `project-code/frontend/index.html` | FastAPI endpoints + Sage/Forest-Green/Off-White 5-tab Command Center |
| **Adaption Labs** | `ADAPTION_EVIDENCE/` | Stage 1–10 datasets, `EXP-01`/`EXP-02` metrics, exported LoRA `.tgz` weights |

---

## 3. Data Intelligence & Anti-Leakage Design
- **Ooty Historical Dataset:** `732` daily records (`2024-01-01` to `2026-01-01`), `74` NASA FIRMS detections (`VIIRS` + `MODIS`), `63` leak-free engineered features.
- **Chronological 80/20 Split:** `584` training rows (`2024-01-01`–`2025-08-06`, `14` fire days) and `147` test rows (`2025-08-07`–`2025-12-31`, monsoon/post-monsoon with `0` observed fires). Dry-season occurrence is evaluated separately in Engine 1 on all `2025+` cell-days (`8,790` samples, `42` positives).
- **Target Separation:** `fire_danger_class` (`Low: 516`, `Medium: 175`, `High: 41`) uses environmental thresholds; `target_fire_occurrence_24h` uses strictly observed FIRMS detections (`shift(-1)`).
- **BLACKOUT Strict Causality:** Packets in `CAL01`, `BLIND01`, and `BLIND02` are filtered by `available_step <= cutoff_step`; `BLIND01`/`BLIND02` ground truth is never accessed for training or inference.

---

## 4. Predictive AI & Spread Simulation Results

### 4.1 Engine 1 — `2025+` Holdout (`n = 8,790` cell-days, `42` positives)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Brier Score | Cal Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DummyClassifier** | 0.4939 | 0.0048 | 0.0000 | 0.0000 | 0.0000 | 0.0168 | 1.0000 |
| **LogisticRegression** | 0.5880 | 0.0054 | 0.0143 | 0.0072 | **0.7857** | 0.0049 | 0.0107 |
| **RandomForest (Best PR-AUC)** | **0.8869** | **0.0477** | **0.0765** | **0.0496** | 0.1667 | **0.0047** | 0.0570 |
| **XGBoost (Calibrated)** | 0.7957 | 0.0277 | 0.0296 | 0.0165 | 0.1429 | 0.0048 | 0.0105 |

### 4.2 Engine 2 — CA + XGBoost Spread Simulation
- **Surrogate Fidelity:** `R² = 0.9805`, `RMSE = 0.0101` against Rothermel-inspired 8-neighbour physics (`17` cells exceed `50%` 24h burn probability in scenario rollout). Reported honestly as a physics-informed scenario simulation, not empirical perimeter validation.

### 4.3 Explainable AI (Native Exact TreeSHAP)
- **Feature Group Shares (mean `|TreeSHAP|`):** Vegetation & Terrain `44.79%`, Weather `40.71%`, Environmental (`soil_moisture_mean`) `10.59%`, Historical Fires `3.91%` (statistical model attributions, not causal claims).

---

## 5. BLACKOUT Intelligence & Autonomous Containment

### 5.1 Transition Ensemble & `CAL01` Multi-Cutoff Validation
- **Transition Ensemble (`XGBoost + HistGradientBoosting`, `train = 9,639`, `test = 2,481`, `pos_rate = 0.1969`):**
  - `ROC-AUC = 0.8424`, `PR-AUC = 0.5934`, `F1@0.5 = 0.5140`, `Brier = 0.1107`, `Log Loss = 0.3566`, `ECE = 0.0144`.
- **`CAL01` Mean (`+60m` across cutoffs `18, 30, 42, 54, 66`):** `ROC-AUC = 0.6213`, `PR-AUC = 0.1116`, `Brier = 0.1012`, `ECE = 0.1000` (pre-shift cutoff `step 18` achieves `+30m ROC-AUC = 0.8131`, `+60m ROC-AUC = 0.7766`).

### 5.2 Sensor Trust & Particle Filter (`cutoff_step = 42`, `28` Particles)
- **Sensor Trust Scores:** `GROUND_A` (`0.864–0.866`, `TRUSTED`), `DRONE_A` (`0.841–0.845`, `TRUSTED`), `SAT_A` (`0.748–0.752`, `TRUSTED`), `DRONE_B` (`0.635–0.640`, `DEGRADED`; quarantine threshold `< 0.45`).
- **Particle Filter ESS:** `CAL01 = 26.93`, `BLIND01 = 27.19`, `BLIND02 = 27.07`.

### 5.3 4-Way Autonomous Containment Benchmark (`cutoff_step = 42`, `U1`–`U6` A\*)

| Scenario | Wind Shift | No Intervention | Random Dispatch | Nearest-Fire Baseline | AgniShield Adaptive A\* | Saved vs No-Intervention |
|---|---|---:|---:|---:|---:|---:|
| **`CAL01`** | `125.6°` (`9.52 m/s`) | `1,177` cells / `180m` | `1,188` cells / `86.11 km` | `971` cells / `80m` / `27.00 km` | `999` cells / `90m` / `33.71 km` (`24` firebreaks) | **`178` cells (`15.12%`)** |
| **`BLIND01`** | `163.7°` (`8.64 m/s`) | `1,165` cells / `180m` | `1,231` cells / `98.41 km` | `993` cells / `90m` / `34.44 km` | `1,028` cells / `110m` / `40.90 km` (`30` firebreaks) | **`137` cells (`11.76%`)** |
| **`BLIND02`** | `-112.4°` (`9.06 m/s`) | `1,251` cells / `180m` | `1,197` cells / `99.74 km` | `983` cells / `110m` / `49.50 km` | **`968`** cells / **`90m`** / **`35.30 km`** (`31` firebreaks) | **`283` cells (`22.62%`)** (`+15` vs baseline) |

---

## 6. Adaption Labs Integration (`ADAPTION_EVIDENCE/`)
Completed all **10 stages** on Adaption Labs (`32` of `1,000` credits used, **`968` remaining**):
- **Stage 1–5 (Datasets):** Built `AgniShield_Core.csv` (`34` rows), `AgniShield_Blackout.csv` (`11` rows), and held-out `AgniShield_WindShift_Eval.csv` (`7` rows). Improved `ooty_wildfire_danger_assessments` (`8.0 → 8.4`, `+5.0%`), invented `agnishield_blackout_instruct` (`100` rows, Quality Score **`9.4` Grade A**), and expanded to **`150` rows**.
- **Stage 6–8 (AutoScientist `Qwen/Qwen3.5-2B` LoRA SFT):**
  - `EXP-01` (Core, `1,034` rows): Val Loss `0.9114 → 0.8928`, **Adapted Win Rate `51.5%`** (`34` vs `31` base wins, `33` ties).
  - `EXP-02` (BLACKOUT, `1,000` rows — **Winner**): Val Loss `1.0132 → 0.9697`, **Adapted Win Rate `58.2%`** (`45` vs `28` base wins, `31` ties).
- **Stage 9–10 (Export & Live Interface):**
  - Exported LoRA weight archives (`84.67 MB` `EXP-02` + `84.70 MB` `EXP-01`) verified in `ADAPTION_EVIDENCE/05_model_export/`.
  - Hosted Q&A Interface: `https://adaptionlabs.ai/app/chat/37745840-530c-4438-9004-61b4d0885a80/interface/74ffc399-4b8f-4f1c-86a3-3328eb49bb1a`.

---

## 7. Verification, Reproducibility & How to Run
- **Pipeline Run:** `python -B main.py --skip-eda` exited with code `0` (`[1/11]`–`[12/12]`).
- **Automated Tests:** `16/16` unit & integration tests passed in `3.780s` (`project-code/backend/tests/test_utils.py`).
- **Reproducibility:** Pre-upgrade backups in `models/backups/pre_upgrade/` and SHA-256 manifest in `project-code/backend/reports/reproducibility_manifest.json` (`41` hashed files, `random_seed = 42`).

### Quick Start for Live Demo
```powershell
cd "D:\Ooty Hacks\AgniShield\project-code\backend"
python -m uvicorn api:app --reload --port 8000
```
Open `http://127.0.0.1:8000` for the AgniShield Command Center, and `https://adaptionlabs.ai/app/chat/37745840-530c-4438-9004-61b4d0885a80/interface/74ffc399-4b8f-4f1c-86a3-3328eb49bb1a` for the Adaption Labs BLACKOUT Q&A Console.
