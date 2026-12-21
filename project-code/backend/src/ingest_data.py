"""Modular data ingestion for NASA FIRMS (VIIRS/MODIS) and Open-Meteo weather.

Never fabricates observations. Supports offline mode and optional live API refresh
when FIRMS_MAP_KEY is provided via environment variable.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd

from .config import RAW_DIR

logger = logging.getLogger(__name__)

OOTY_BBOX = "76.55,11.25,76.85,11.55"  # Expanded Nilgiris/Ooty corridor (~33 km x 33 km)
DEFAULT_LAT = 11.42355
DEFAULT_LON = 76.684494


def fetch_open_meteo_forecast(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    days: int = 2,
    timeout_s: int = 10,
) -> pd.DataFrame:
    """Fetch hourly Open-Meteo forecast for Ooty (returns empty DataFrame if offline)."""
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&hourly=temperature_2m,relative_humidity_2m,wind_gusts_10m,wind_speed_10m,"
        "wind_direction_10m,precipitation,soil_moisture_0_to_7cm"
        f"&timezone=Asia%2FKolkata&forecast_days={days}"
    )
    try:
        with urlopen(url, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        hourly = payload.get("hourly", {})
        if not hourly or "time" not in hourly:
            return pd.DataFrame()
        df = pd.DataFrame({
            "datetime_ist": pd.to_datetime(hourly["time"]),
            "temp_c": hourly["temperature_2m"],
            "rh_pct": hourly["relative_humidity_2m"],
            "wind_gust_kmh": hourly["wind_gusts_10m"],
            "wind_speed_kmh": hourly["wind_speed_10m"],
            "wind_dir_deg": hourly["wind_direction_10m"],
            "precip_mm": hourly["precipitation"],
            "soil_moisture": hourly["soil_moisture_0_to_7cm"],
        })
        df["date_ist"] = df["datetime_ist"].dt.strftime("%Y-%m-%d")
        df["hour_of_day"] = df["datetime_ist"].dt.hour
        return df
    except (URLError, TimeoutError, OSError, KeyError, ValueError) as exc:
        logger.warning("Open-Meteo live fetch skipped (offline/unavailable): %s", exc)
        return pd.DataFrame()


def fetch_firms_nrt(
    source: str = "VIIRS_NOAA20_NRT",
    bbox: str = OOTY_BBOX,
    day_range: int = 5,
    map_key: str | None = None,
    timeout_s: int = 15,
) -> pd.DataFrame:
    """Fetch near-real-time FIRMS detections if FIRMS_MAP_KEY is configured."""
    key = map_key or os.environ.get("FIRMS_MAP_KEY", "").strip()
    if not key:
        logger.info("FIRMS_MAP_KEY not set; using local archived FIRMS CSVs.")
        return pd.DataFrame()
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{source}/{bbox}/{day_range}"
    try:
        return pd.read_csv(url)
    except Exception as exc:
        logger.warning("FIRMS NRT fetch failed (%s): %s", source, exc)
        return pd.DataFrame()


def ingest_local_or_live(raw_dir: Path = RAW_DIR) -> dict:
    """Summarize local raw assets and check optional live ingestion availability."""
    raw_files = sorted(p.name for p in raw_dir.glob("*.csv")) if raw_dir.exists() else []
    has_firms_key = bool(os.environ.get("FIRMS_MAP_KEY", "").strip())
    return {
        "raw_dir": str(raw_dir),
        "local_csv_files": raw_files,
        "firms_api_key_configured": has_firms_key,
        "expanded_bbox_recommended": OOTY_BBOX,
        "optional_sources": ["NASA FIRMS VIIRS/MODIS", "Open-Meteo", "ERA5", "Sentinel-2 NDVI", "SRTM DEM", "NASA GPM"],
    }
