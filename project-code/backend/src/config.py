"""Central paths, constants, and feature configuration for AgniShield."""

from __future__ import annotations

import os
from pathlib import Path

# Backend root: d:\Ooty Hacks\AgniShield\project-code\backend
BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_CODE_ROOT = BACKEND_ROOT.parent

# Dataset folders: d:\Ooty Hacks\AgniShield\project-code\Dataset
DATASET_DIR = PROJECT_CODE_ROOT / "Dataset"
RAW_DIR = Path(os.environ.get("AGNISHIELD_DATA_DIR", DATASET_DIR / "raw"))
PROCESSED_DIR = DATASET_DIR / "processed"

CLEAN_DIR = PROCESSED_DIR / "cleaned"
INTEGRATED_DIR = PROCESSED_DIR / "integrated"
MODEL_READY_DIR = PROCESSED_DIR / "model_ready"
UNIFIED_DATASET_PATH = PROCESSED_DIR / "unified_wildfire_dataset.csv"
UNIFIED_SCHEMA_PATH = PROCESSED_DIR / "unified_dataset_schema.json"
WILDFIRE_FEATURES_PATH = PROCESSED_DIR / "wildfire_features.csv"
ENGINE1_SAMPLES_PATH = PROCESSED_DIR / "engine1_grid_samples.csv"
ENGINE1_PREDICTIONS_PATH = PROCESSED_DIR / "engine1_grid_predictions.csv"
ENGINE1_MODEL_PATH = BACKEND_ROOT / "models" / "engine1_xgboost.json"
ENGINE1_METRICS_PATH = BACKEND_ROOT / "reports" / "engine1_metrics.json"
ENGINE2_MODEL_PATH = BACKEND_ROOT / "models" / "engine2_spread_xgb.json"
ENGINE2_METRICS_PATH = BACKEND_ROOT / "reports" / "engine2_metrics.json"
ENGINE2_PREDICTIONS_PATH = PROCESSED_DIR / "engine2_spread_predictions.csv"

# Alias kept for summary logging
DATA_DIR = PROCESSED_DIR

# EDA & reporting folders (under backend/reports)
REPORTS_DIR = BACKEND_ROOT / "reports"
FEATURE_CORRELATIONS_PATH = REPORTS_DIR / "feature_correlations.json"
FIGURES_DIR = REPORTS_DIR / "figures"
MAPS_DIR = REPORTS_DIR / "maps"

# Trained models folder (under backend/models)
MODELS_DIR = BACKEND_ROOT / "models"

# Input datasets
FIRMS_FILES: list[str] = [
    "firms_modis_c61_ooty_866818.csv",
    "firms_viirs_noaa20_375m_866819.csv",
    "firms_viirs_noaa21_375m_866820.csv",
    "firms_viirs_noaa20_ooty_2019_2026.csv",
    "firms_viirs_noaa21_ooty_2023_2026.csv",
    "firms_modis_c61_ooty_2019_2026.csv",
    "firms_viirs_snpp_ooty_2016_2026.csv",
]
WEATHER_FILE_CANDIDATES: list[str] = [
    "weather_dataset.csv",
    "open-meteo-11.42N76.68E2235m.csv",
]

# Geographic & physical validation parameters (Ooty / Nilgiris)
LAT_BOUNDS = (10.5, 12.5)
LON_BOUNDS = (75.5, 78.0)

IST_TZ = "Asia/Kolkata"
VIIRS_SATURATION_K = 367.0
EPISODE_RADIUS_KM = 1.5
EPISODE_WINDOW_HOURS = 6.0

# Model preparation defaults
RANDOM_STATE = 42
TEST_SPLIT_RATIO = 0.20
TRAIN_SPLIT_RATIO = 0.80

WILDFIRE_MODEL_FEATURES: list[str] = [
    "latitude", "longitude",
    "temp_mean_c", "temp_max_c", "rh_mean_pct", "rh_min_pct",
    "wind_speed_max_kmh", "wind_gust_max_kmh", "wind_dir_sin_mean", "wind_dir_cos_mean",
    "precip_sum_mm", "soil_moisture_mean", "vpd_max_kpa",
    "temp_max_lag1", "temp_max_lag3", "temp_max_lag7",
    "rh_min_lag1", "rh_min_lag3", "rh_min_lag7",
    "vpd_max_lag1", "soil_moisture_lag1", "soil_moisture_lag7",
    "temp_max_3d_mean", "temp_max_7d_mean", "temp_max_30d_mean",
    "rh_min_3d_mean", "rh_min_7d_mean", "vpd_max_3d_mean", "vpd_max_7d_mean",
    "wind_speed_3d_mean", "rain_prev_3d_mm", "rain_prev_7d_mm", "rain_prev_30d_mm",
    "soil_moisture_7d_mean", "soil_moisture_30d_mean",
    "consecutive_dry_days", "days_since_prev_fire",
    "temp_risk_indicator", "humidity_dryness_indicator",
    "wind_risk_indicator", "rainfall_dryness_indicator",
    "vegetation_dryness_indicator", "fire_danger_score",
    "month", "day", "day_of_year", "season_code",
    "doy_sin", "doy_cos", "is_dry_season",
    "dist_prev_fire_km", "nearby_hist_fires_30d", "nearby_hist_fires_all",
]
TARGET_COLUMN = "target_fire_occurrence_24h"
DANGER_TARGET_COLUMN = "fire_danger_class"


def ensure_dirs() -> None:
    """Create all project output directories if missing."""
    for directory in (
        RAW_DIR,
        CLEAN_DIR,
        INTEGRATED_DIR,
        MODEL_READY_DIR,
        FIGURES_DIR,
        MAPS_DIR,
        MODELS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def resolve_weather_file(raw_dir: Path = RAW_DIR) -> Path:
    """Locate the Open-Meteo weather CSV regardless of filename."""
    for name in WEATHER_FILE_CANDIDATES:
        candidate = raw_dir / name
        if candidate.exists():
            return candidate
    matches = sorted(raw_dir.glob("open-meteo-*.csv")) + sorted(raw_dir.glob("*weather*.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"No weather CSV found in {raw_dir}")
