# AgniShield — Data Quality Audit (`DATA_QUALITY_AUDIT.md`)

**Audit Date:** 2026-12-21  
**Branch:** `exp/fire-detection-investigation` (read-only investigation; existing models & test labels untouched)  
**Machine-Readable Report:** `project-code/backend/reports/data_quality_report.json`

---

## 1. Original NASA FIRMS & Weather Dataset Audit

| Source File | Rows | Nulls | Exact Dups | Unique Lat/Lon | Date Range | Findings |
|---|---:|---:|---:|---:|---|---|
| `firms_modis_c61_ooty_866818.csv` | 1 | 0 | 0 | 1 | `2024-04-23` (UTC) | `Aqua / MODIS`, confidence `35` |
| `firms_viirs_noaa20_375m_866819.csv` | 4 | 0 | 0 | 4 | `2024-03-25`–`2025-02-05` (UTC) | **Swapped filename:** holds `satellite = N21` |
| `firms_viirs_noaa21_375m_866820.csv` | 9 | 0 | 0 | 9 | `2024-03-09`–`2025-04-08` (UTC) | **Swapped filename:** holds `satellite = N20` |
| `weather_dataset.csv` | 17,568 | 0 | 0 | 1 station | `2024-01-01`–`2026-01-01` (IST) | Hourly, `0` gaps (`11.42355°N, 76.684494°E, 2235 m`) |

- **Unique Fire Detections:** `14` (all unique lat/lon coordinates; `0` duplicate detections).
- **Unique IST Fire Dates:** `10` (`2024`: 7 days; `2025`: 3 days; `2026`: 0 days).
- **Unique Spatiotemporal Clusters (Episodes, `1.5 km / 6 h`):** `10`.
- **Saturated Pixels:** `1` (`F008` on `2024-04-23`, `brightness = 367.0 K` VIIRS I-4 ceiling).

---

## 2. Positive Sample Tracking Funnel (Stage-by-Stage)

| Stage | Dataset / Script | Total Rows | Positive Count | Positive Rate |
|---|---|---:|---:|---:|
| **Raw FIRMS** | `Dataset/raw/firms_*.csv` | 14 | 14 detections | — |
| **Cleaned FIRMS** | `cleaned/firms_cleaned.csv` | 14 | 14 detections (`10` IST dates) | — |
| **Daily Integrated** | `integrated/daily_fire_risk.csv` | 732 | 10 fire days | `1.366%` |
| **Wildfire Features (Next-24h)** | `wildfire_features.csv` | 732 | 10 fire days | `1.366%` |
| **Engine 1 Grid Samples (2024)** | `engine1_grid_samples.csv` | 8,870 | 86 cell-days | `0.970%` (`1:102.1`) |
| **Engine 1 Grid Samples (2025+)** | `engine1_grid_samples.csv` | 8,790 | 30 cell-days | `0.341%` (`1:292.0`) |

---

## 3. Spatial & Temporal Matching Verification

- **Timezone Alignment:** FIRMS `UTC` timestamps are cleanly converted to `Asia/Kolkata` (`IST`), matching `weather_dataset.csv` (`UTC+05:30`). For example, `2024-03-09 20:50 UTC` becomes `2024-03-10 02:20 IST`.
- **Weather-to-Grid Spatial Limitation:** `weather_dataset.csv` comes from **a single station** (`11.42355°N, 76.684494°E`). Every cell in the `64 × 64` grid (`4,096` cells) receives identical daily weather values on a given day.
- **Terrain & Vegetation Proxy Limitation:** Real `SRTM DEM`, `Sentinel-2 NDVI`, and `Land Cover` rasters are absent from `Dataset/raw/`. In `engine1_grid.py`, `elevation_m`, `slope_deg`, `aspect_deg`, `vegetation_density`, `ndvi_proxy`, and `land_cover_code` are deterministic mathematical proxies—so spatial variation across the 64×64 grid is synthetic, not satellite-observed.
- **Future Information Leakage Check:**
  - `step5_features.py`: `1d/3d/7d` lags use causal `.fillna(...)`, rolling windows look backward only, and `_train_fitted_minmax` fits only on the training window.
  - `engine1_grid.py`: `hist_fire_freq_30d`, `hist_fire_freq_all`, and `dist_nearest_hist_fire_km` filter strictly `firms["date_ist"] < cur_date`. **No future leakage found.**

---

## 4. Positive vs. Negative Distribution Audit

Visualizations saved in:
- `project-code/backend/reports/figures/12_pos_neg_spatial_distribution.png`
- `project-code/backend/reports/figures/13_pos_neg_feature_distributions.png`

| Feature | 2024 Pos Mean (SD) | 2024 Neg Mean (SD) | 2025+ Pos Mean (SD) | 2025+ Neg Mean (SD) |
|---|---:|---:|---:|---:|
| `temp_max_c` (°C) | `23.437` (`1.067`) | `19.960` (`2.240`) | **`20.680`** (`0.508`) | `19.085` (`1.702`) |
| `rh_min_pct` (%) | `30.640` (`6.567`) | `58.995` (`18.062`) | `29.800` (`6.805`) | `57.573` (`18.023`) |
| `vpd_max_kpa` (kPa) | `1.984` (`0.228`) | `1.003` (`0.562`) | `1.701` (`0.114`) | `0.954` (`0.472`) |
| `soil_moisture_mean` | `0.182` (`0.020`) | `0.335` (`0.085`) | `0.228` (`0.065`) | `0.309` (`0.095`) |
| `hist_fire_freq_30d` | `0.407` (`0.561`) | `0.011` (`0.130`) | **`0.000`** (`0.000`) | `0.005` (`0.084`) |
| `elevation_m` (m) | `2164.1` (`46.4`) | `2235.2` (`86.4`) | `2121.6` (`64.0`) | `2233.7` (`86.0`) |

### Key Finding from Distributions
In `2025+`, **dryness features still separate fires from non-fires strongly** (`rh_min_pct = 29.8%` vs `57.6%`; `vpd_max_kpa = 1.70` vs `0.95 kPa`), **but `temp_max_c` dropped by `-2.76°C`** (`23.44°C` → `20.68°C`) and **`hist_fire_freq_30d` dropped to `0.000`** because the 2025 fires occurred in new grid cells (`G_27_10`, `G_62_56`, `G_42_08`) with no prior 30-day fires.
