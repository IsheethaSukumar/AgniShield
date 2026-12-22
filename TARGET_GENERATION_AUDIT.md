# AgniShield — Target Generation Audit & Top 3 Recommendations (`TARGET_GENERATION_AUDIT.md`)

**Audit Date:** 2026-12-21  
**Branch:** `exp/fire-detection-investigation`

---

## 1. How the 64×64 Grid Is Constructed (`src/engine1_grid.py`)

- **Dimensions:** `64 × 64 = 4,096` cells at `100 m × 100 m` resolution (`6.4 km × 6.4 km` total).
- **Center:** `11.4106°N, 76.6930°E` (covering `11.38275°–11.43935°N`, `76.66367°–76.72141°E`).
- **Mapping (`latlon_to_cell`):** Maps all `14` FIRMS hotspots inside the grid (`row` `2`–`62`, `col` `8`–`56`), with `0` out-of-bounds detections.

---

## 2. Audit of the 3×3 Positive-Cell Labelling Strategy

Every FIRMS detection maps to `(rr, cc)` and expands to a `3 × 3` neighborhood (`9` cells = `300 m × 300 m`, approximating VIIRS's `375 m` pixel footprint):

| Date (`IST`) | Detections | Mapped Centers | Positive Cells Generated | Why `30` in 2025? |
|---|---:|---|---:|---|
| `2024-03-10` | 1 | `(48,19)` | 9 | Single `3×3` block |
| `2024-03-18` | 1 | `(42,12)` | 9 | Single `3×3` block |
| `2024-03-25` | 3 | `(41,10)`, `(40,13)`, `(42,12)` | 20 | Overlapping `3×3` blocks |
| `2024-04-06` | 1 | `(12,9)` | 9 | Single `3×3` block |
| `2024-04-14` | 1 | `(2,39)` | 9 | Single `3×3` block |
| `2024-04-23` | 2 | `(3,18)`, `(4,13)` | 18 | Two disjoint `3×3` blocks |
| `2024-04-30` | 1 | `(2,17)` | 9 | Single `3×3` block |
| **`2025-02-05`** | 2 | `(27,10)`, `(27,9)` | **12** | Overlapping `3×4` block |
| **`2025-02-12`** | 1 | `(62,56)` | **9** | Single `3×3` block |
| **`2025-04-08`** | 1 | `(42,8)` | **9** | Single `3×3` block |
| **Total** | **14** | — | **`86` (2024) + `30` (2025)** | **Only 3 distinct fire days in 2025** |

### Identified Target-Generation Problems & Label Noise
1. **Severe Temporal & Spatial Sparsity (`3` fire days in 2025):** Even with `3×3` expansion, `2025` has only `30` positive cell-days out of `8,790` (`0.341%`), making `PR-AUC` ultra-sensitive to a handful of false positives.
2. **MODIS vs. VIIRS Footprint Mismatch:** `F009` (`MODIS-Aqua`, `1 km` native pixel) is given the same `3×3` (`300 m`) buffer as `VIIRS` (`375 m`), while `3×3` treats all 8 edge cells identically to the center cell (label noise on perimeter cells).
3. **Uniform Daily Negative Sampling (`24` random cells/day):** Because all `4,096` cells share identical weather on a given day, negative cells sampled on `2024-04-22` or `2025-02-04` have the **exact same weather vector** as the positive cells—forcing tree models to split heavily on **proxy terrain (`elevation_m`, `aspect_deg`)** and `2024` hotspot coordinates rather than weather.
4. **Unobserved Fire Days Treated as Negatives:** Days with `precip_sum_mm >= 2.0` or `rh_mean_pct >= 85%` have `observation_certainty = 0.5`, yet `2025` holdout evaluation scores them as `y = 0`.
5. **Two-Month Training Starvation from Temporal Split:** Holding out `Apr–Dec 2024` for Platt calibration leaves `tr_sub` (`Jan–Mar 2024`) with only `3` fire days (`42` positive cells) and **zero April fire examples**, severely degrading `XGBoost` (`ROC-AUC` dropped from `0.8392` on full-2024 to `0.4161` on Q1-2024).

---

## 3. Top 3 Highest-Priority Recommendations (Evidence-Backed)

### Priority 1 — Expand Historical FIRMS Window & Nilgiris Bounding Box (Data Volume)
- **Evidence:** `14` detections across `10` days in a `6.4 km × 6.4 km` box yields a `0.341%` positive rate (`30` cells in `2025`), capping `PR-AUC` at `0.0074` (`RandomForest`) and `0.0058` (`XGBoost`).
- **Action:** Pull **2018–2025 NASA FIRMS (VIIRS + MODIS)** over the wider Nilgiris/Mudumalai/Bandipur forest corridor (`76.3,11.1,77.1,11.7`) via `ingest_data.py` (`FIRMS_MAP_KEY`). Increasing positives from `10` fire days to `100+` fire days will stabilize both training and calibration.

### Priority 2 — Replace Proxy Terrain/NDVI with Real SRTM DEM + Sentinel-2 NDVI & Decouple Weather/Spatial Modeling
- **Evidence:** Because weather is uniform across all `4,096` cells each day, TreeSHAP shows `43.80%` of Engine 1's decisions come from **deterministic proxy terrain/vegetation** (`elevation_m`, `aspect_deg`, `slope_deg`), causing overfitting to `2024` elevation bands (`2164 m` vs `2121 m` in `2025`).
- **Action:**
  1. Ingest real **SRTM 30m DEM** and **Sentinel-2 NDVI** rasters for the `64 × 64` grid.
  2. Train a **two-stage / decoupled architecture**: (a) a **daily temporal ignition model** using `wildfire_features.csv` (`rh_min_pct = 29.8%` vs `57.6%`, `vpd_max_kpa = 1.70` vs `0.95`—which generalized cleanly from `2024` to `2025`), combined with (b) a **spatial susceptibility layer** (real DEM + NDVI + past fire density).

### Priority 3 — Train on Full 2024 + Expanding-Window Temporal CV Instead of Q1-Only Split
- **Evidence:** Splitting `2024` into `Q1` (`Jan–Mar`, `42` pos) for training and `Q2–Q4` for calibration dropped `XGBoost` holdout `ROC-AUC` from **`0.8392`** (full-2024) down to **`0.4161`**, because all `4` April `2024` fire days (`44` pos) were withheld from tree training.
- **Action:** Use **full-year `2024` with expanding-window temporal CV (`TimeSeriesSplit` / monthly rolling folds)** for out-of-fold probability calibration and threshold selection (`rh_min_pct` + `vpd_max_kpa` focused), rather than starving the base learner of April fire days.
