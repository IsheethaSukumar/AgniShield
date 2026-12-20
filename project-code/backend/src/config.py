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

# Alias kept for summary logging
DATA_DIR = PROCESSED_DIR

# EDA & reporting folders (under backend/reports)
REPORTS_DIR = BACKEND_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MAPS_DIR = REPORTS_DIR / "maps"

# Trained models folder (under backend/models)
MODELS_DIR = BACKEND_ROOT / "models"

# Input datasets
FIRMS_FILES: list[str] = [
    "firms_modis_c61_ooty_866818.csv",
    "firms_viirs_noaa20_375m_866819.csv",
    "firms_viirs_noaa21_375m_866820.csv",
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
STRATIFIED_TEST_SIZE = 0.25
TRAIN_YEAR = 2024
TEST_START_YEAR = 2025

FEATURE_COLUMNS: list[str] = [
    "temp_mean_c", "temp_max_c", "temp_min_c", "temp_range_c",
    "rh_mean_pct", "rh_min_pct",
    "vpd_mean_kpa", "vpd_max_kpa",
    "wind_speed_mean_kmh", "wind_speed_max_kmh", "wind_gust_max_kmh",
    "precip_sum_mm", "rain_prev_7d_mm", "rain_prev_14d_mm", "rain_prev_30d_mm",
    "days_since_rain_1mm",
    "soil_moisture_mean", "soil_moisture_min", "soil_moisture_7d_mean",
    "soil_moisture_change_7d",
    "temp_max_7d_mean", "rh_min_7d_mean",
    "fire_danger_proxy_max",
    "doy_sin", "doy_cos", "is_dry_season",
]
TARGET_COLUMN = "fire_occurred"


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
