# AgniShield — FIRELINE + BLACKOUT Adaptive Wildfire Intelligence Platform

**Ooty Hacks 2026** | Autonomous Wildfire Risk Prediction, Partial-Observability State Reconstruction, Physics-Informed Spread Simulation & Multi-Agent Containment

---

## Key Capabilities

1. **Engine 1 — `64×64` Wildfire Occurrence Prediction (`100 m` grid)**
   - Integrates `74` NASA FIRMS detections, `732` daily Open-Meteo weather records, NDVI vegetation, and terrain slope/elevation into `63` leak-free features.
   - Benchmarked on unseen `2025+` holdout (`8,790` cell-days, `42` positives): `RandomForest` (`ROC-AUC = 0.8869`, `PR-AUC = 0.0477`, `Brier = 0.0047`), `XGBoost` (`ROC-AUC = 0.7957`, `Brier = 0.0048`), `LogisticRegression`, and `DummyClassifier`.
   - Exact `TreeSHAP` feature attributions (`Vegetation & Terrain: 44.79%`, `Weather: 40.71%`, `Environmental: 10.59%`, `Historical Fires: 3.91%`).

2. **Engine 2 — Physics-Informed Spread Simulation (`64×64`, `100 m`, `10-min` step)**
   - Rothermel-inspired 8-neighbour cellular automaton + `XGBRegressor` surrogate (`R² = 0.9805`, `RMSE = 0.0101` vs physics reference).

3. **BLACKOUT Intelligence (`available_step <= cutoff_step` Strict Causality)**
   - **Sensor Trust & Quarantine:** Scores `GROUND_A` (`0.864–0.866`), `DRONE_A` (`0.841–0.845`), `SAT_A` (`0.748–0.752`), and flags `DRONE_B` (`0.635–0.640`, `DEGRADED`; quarantine threshold `< 0.45`).
   - **Particle Filter Reconstruction (`28` particles):** Outputs cell-level burning probability, cumulative affected probability, `+30m`/`+60m` spread forecasts, and spatial uncertainty without accessing `BLIND01`/`BLIND02` ground truth.
   - **Transition Ensemble (`XGBoost + HistGradientBoosting`):** `ROC-AUC = 0.8424`, `PR-AUC = 0.5934`, `Brier = 0.1107`, `Log Loss = 0.3566`, `ECE = 0.0144`.

4. **Autonomous A\* Containment (`U1`–`U6` Dispatch)**
   - Terrain- and obstacle-aware A\* routing around water and active fire within unit speed (`60–100 m/min`), capacity (`6–14` cells), and cooldown (`25–50 min`) limits.
   - **4-Way Benchmark (`BLIND02`, `cutoff_step = 42`, `-112.4°` wind shift):** Reduces burned cells (`968` vs `1,251` uncontrolled — **`22.62%` saved**; vs `983` nearest-fire baseline), cuts containment time (`80–90 min` vs `110 min` baseline), and reduces unit travel (`33.58–35.30 km` vs `49.50 km` baseline).

5. **Safe Adaptive AI & Rollback**
   - Detects covariate drift & sudden wind shifts (`125.6°` `CAL01`, `163.7°` `BLIND01`, `-112.4°` `BLIND02`), adjusts dispatch risk weighting (`0.75`), enforces an automated validation gate (`rejected_validation_gate` protecting `v1`), and supports one-click rollback (`POST /api/adaptive/rollback`).

6. **Adaption Labs Specialist Model (`AgniShield_Adapted_Model`)**
   - Fine-tuned `Qwen/Qwen3.5-2B` (LoRA SFT) on verified Core + invented/expanded BLACKOUT instruction datasets (`EXP-02`: **`58.2%` win rate** over base model, `4/4` pass on live held-out BLACKOUT Q&A).
   - Hosted Q&A Interface: [AgniShield BLACKOUT Operator Console](https://adaptionlabs.ai/app/chat/37745840-530c-4438-9004-61b4d0885a80/interface/74ffc399-4b8f-4f1c-86a3-3328eb49bb1a)

---

## Quick Start

### 1. Run the Full Pipeline & Automated Tests
```powershell
cd project-code\backend
python -B main.py --skip-eda
python -B -m unittest discover -s tests -t . -v
```
*(Verified: `main.py --skip-eda` exits `0`; `16/16` tests in `tests/test_utils.py` pass.)*

### 2. Launch the Live Command Center Dashboard
```powershell
cd project-code\backend
python -m uvicorn api:app --reload --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.

---

## Project Structure

```text
AgniShield/
├── PROJECT_REPORT.md                 # Complete technical & hackathon report
├── MODEL_PERFORMANCE_REPORT.md       # Audited Engine 1, Engine 2 & BLACKOUT metrics
├── DATA_QUALITY_AUDIT.md             # FIRMS & feature pipeline audit
├── TARGET_GENERATION_AUDIT.md        # Target separation & anti-leakage audit
├── ADAPTION_EVIDENCE/                # Adaption Labs datasets, EXP-01/02 metrics & LoRA .tgz exports
└── project-code/
    ├── Dataset/                      # Raw, processed, core_reference & WIND_SHIFT scenarios
    ├── backend/
    │   ├── api.py                    # FastAPI server
    │   ├── main.py                   # End-to-end 12-stage orchestrator
    │   ├── src/                      # Engine 1, Engine 2, BLACKOUT PF, A* containment, Adaptive AI, SHAP
    │   ├── models/                   # Versioned models + backups/pre_upgrade/
    │   ├── reports/                  # JSON metrics, adaptation_log.json & SHA-256 manifest
    │   └── tests/test_utils.py       # 16 automated anti-leakage & integration tests
    └── frontend/index.html           # 5-tab Command Center UI
```
