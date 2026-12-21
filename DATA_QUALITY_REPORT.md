# AgniShield — Data Quality Report (`DATA_QUALITY_REPORT.md`)

**Generated:** 2026-12-21  
**Raw Data Source:** `project-code/Dataset/raw/`

---

## 1. Raw Dataset Inventory & Integrity Checks

| File | Records | Missing Cells | Exact Duplicates | Timezone | Notes |
|---|---:|---:|---:|---|---|
| `firms_modis_c61_ooty_866818.csv` | 1 | 0 | 0 | UTC | Aqua MODIS (`2024-04-23`), confidence `35` (`nominal`) |
| `firms_viirs_noaa20_375m_866819.csv` | 4 | 0 | 0 | UTC | Filename says `noaa20`, actual `satellite` column = `N21` |
| `firms_viirs_noaa21_375m_866820.csv` | 9 | 0 | 0 | UTC | Filename says `noaa21`, actual `satellite` column = `N20` |
| `weather_dataset.csv` | 17,568 | 0 | 0 | IST (`UTC+05:30`) | Hourly `2024-01-01 00:00` to `2026-01-01 23:00`, `0` gaps |

---

## 2. Why Only 14 FIRMS Detections Were Obtained

1. **Narrow Spatial Bounding Box:** All 14 detections lie within `11.3834°–11.43788°N`, `76.67107°–76.71491°E` (~6 km × 6 km around Ooty town), excluding the broader Nilgiris/Mudumalai forest belt.
2. **Short Date Window:** Detections span `2024-03-09` to `2025-04-08` UTC (`10` distinct IST fire days out of `732` days = `1.37%` positive rate).
3. **Cloud Obscuration & Overpass Timing:** Heavy SW/NE monsoon cloud cover (`May–Nov`) blocks thermal IR sensors; short-lived surface fires between satellite overpasses can go undetected.
4. **VIIRS Saturation:** Detection `F008` (`2024-04-23`) reached `367.0 K` (VIIRS I-4 saturation ceiling, flagged with `is_saturated = True`).

---

## 3. Data Quality Improvements Implemented

1. **Swapped Filename Handling:** `step1_clean_firms.py` trusts the `satellite` column (`N20`/`N21`/`Aqua`) rather than the filename and logs mismatches.
2. **Strict UTC → IST Alignment:** All FIRMS `acq_date` + `acq_time` timestamps are converted from UTC to `Asia/Kolkata` (`IST`) before joining with Open-Meteo hourly weather.
3. **Satellite Observation Uncertainty (`observation_certainty`):** Instead of assuming every non-detection day is a certain non-fire, `step3_integrate.py` assigns `observation_certainty`:
   - `1.0` for observed fire days,
   - `0.9` for clear/dry non-detection days,
   - `0.5` for wet/high-humidity days (`precip_sum_mm >= 2.0` or `rh_mean_pct >= 85%`) where cloud cover may obscure satellite detections.
   This weighting is used during model training (`sample_weight`).
4. **Modular Ingestion (`src/ingest_data.py`):** Supports live Open-Meteo weather refresh and NASA FIRMS NRT ingestion (`FIRMS_MAP_KEY` env var) over an expanded Nilgiris bounding box (`76.55,11.25,76.85,11.55`), while remaining 100% functional offline.

---

## 4. Missing External Data & Credentials Needed for Full Regional Coverage

To expand beyond the 14 local detections without fabricating observations:
- **NASA FIRMS Archive / NRT API:** Set `FIRMS_MAP_KEY` and pull 2018–2026 VIIRS + MODIS over the Nilgiris district (`76.3,11.1,77.1,11.7`).
- **SRTM 30m DEM & Sentinel-2 NDVI:** Download GeoTIFFs for `11.25°–11.55°N, 76.55°–76.85°E` (no synthetic fabrication; current `64×64` terrain/NDVI layers are clearly marked as deterministic proxies).
