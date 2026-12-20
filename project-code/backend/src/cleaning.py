"""Steps 1 & 2: Inspect, validate, and clean FIRMS & weather datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import (
    CLEAN_DIR,
    FIRMS_FILES,
    IST_TZ,
    LAT_BOUNDS,
    LON_BOUNDS,
    RAW_DIR,
    VIIRS_SATURATION_K,
    resolve_weather_file,
)
from .utils import harmonize_confidence


def clean_firms(raw_dir: Path = RAW_DIR, out_dir: Path = CLEAN_DIR) -> tuple[pd.DataFrame, dict]:
    """Load, validate, UTC->IST align, and harmonize NASA FIRMS CSV files."""
    frames: list[pd.DataFrame] = []
    file_reports: dict[str, dict] = {}
    filename_mismatches: list[str] = []

    for fname in FIRMS_FILES:
        df = pd.read_csv(raw_dir / fname)
        sats = sorted(df["satellite"].astype(str).unique().tolist())

        lower = fname.lower()
        if "noaa20" in lower and "N21" in sats:
            filename_mismatches.append(f"{fname} contains satellite={sats} (expected N20)")
        elif "noaa21" in lower and "N20" in sats:
            filename_mismatches.append(f"{fname} contains satellite={sats} (expected N21)")

        df["source_file"] = fname
        frames.append(df)
        file_reports[fname] = {
            "rows": int(len(df)),
            "columns": list(df.columns[:-1]),
            "null_cells": int(df.isna().sum().sum()),
            "exact_duplicates": int(df.duplicated().sum()),
            "satellites": sats,
            "instruments": sorted(df["instrument"].astype(str).unique().tolist()),
            "date_range_utc": [str(df["acq_date"].min()), str(df["acq_date"].max())],
        }

    firms = pd.concat(frames, ignore_index=True)
    raw_total = len(firms)

    for col in ("satellite", "instrument", "daynight", "confidence", "acq_date"):
        firms[col] = firms[col].astype(str).str.strip()
    firms["confidence_raw"] = firms["confidence"]
    firms["acq_time_str"] = firms["acq_time"].astype(int).astype(str).str.zfill(4)

    for col in ("latitude", "longitude", "brightness", "scan", "track", "version", "bright_t31", "frp", "type"):
        firms[col] = pd.to_numeric(firms[col], errors="coerce")

    dt_utc = pd.to_datetime(
        firms["acq_date"] + " " + firms["acq_time_str"].str[:2] + ":" + firms["acq_time_str"].str[2:],
        format="%Y-%m-%d %H:%M",
        utc=True,
    )
    firms["datetime_utc"] = dt_utc.dt.tz_convert("UTC").dt.tz_localize(None)
    firms["datetime_ist"] = dt_utc.dt.tz_convert(IST_TZ).dt.tz_localize(None)
    firms["date_ist"] = firms["datetime_ist"].dt.strftime("%Y-%m-%d")
    firms["hour_ist"] = firms["datetime_ist"].dt.floor("h")

    before_na = len(firms)
    firms = firms.dropna(subset=["latitude", "longitude", "brightness", "bright_t31", "frp", "datetime_utc"]).copy()
    dropped_na = before_na - len(firms)

    dedup_subset = [
        "latitude", "longitude", "acq_date", "acq_time_str",
        "satellite", "instrument", "brightness", "bright_t31", "frp",
    ]
    before_dup = len(firms)
    firms = firms.drop_duplicates(subset=dedup_subset).copy()
    dropped_dup = before_dup - len(firms)

    valid_mask = (
        firms["latitude"].between(*LAT_BOUNDS)
        & firms["longitude"].between(*LON_BOUNDS)
        & firms["brightness"].between(200, 500, inclusive="neither")
        & firms["bright_t31"].between(200, 400, inclusive="neither")
        & (firms["frp"] >= 0)
        & (firms["scan"] > 0)
        & (firms["track"] > 0)
    )
    dropped_invalid = int((~valid_mask).sum())
    firms = firms[valid_mask].copy()

    conf_pairs = [
        harmonize_confidence(inst, val)
        for inst, val in zip(firms["instrument"], firms["confidence_raw"])
    ]
    firms["confidence_level"] = [p[0] for p in conf_pairs]
    firms["confidence_score"] = [p[1] for p in conf_pairs]

    type_map = {
        0: "presumed_vegetation_fire",
        1: "active_volcano",
        2: "other_static_land_source",
        3: "offshore",
    }
    firms["fire_type_label"] = firms["type"].astype(int).map(type_map).fillna("unknown")

    sat_name_map = {"N20": "VIIRS-NOAA20", "N21": "VIIRS-NOAA21", "Aqua": "MODIS-Aqua", "Terra": "MODIS-Terra"}
    firms["sensor_label"] = firms["satellite"].map(sat_name_map).fillna(firms["instrument"] + "-" + firms["satellite"])
    firms["is_saturated"] = (firms["instrument"].str.upper() == "VIIRS") & (firms["brightness"] >= VIIRS_SATURATION_K)

    firms = firms.sort_values(["datetime_utc", "satellite", "latitude"]).reset_index(drop=True)
    firms.insert(0, "detection_id", [f"F{i:03d}" for i in range(1, len(firms) + 1)])

    out_dir.mkdir(parents=True, exist_ok=True)
    firms.to_csv(out_dir / "firms_cleaned.csv", index=False)

    report = {
        "files": file_reports,
        "raw_total_rows": raw_total,
        "dropped_missing": dropped_na,
        "dropped_duplicates": dropped_dup,
        "dropped_invalid": dropped_invalid,
        "cleaned_total_rows": len(firms),
        "filename_mismatches": filename_mismatches,
        "saturated_detections": int(firms["is_saturated"].sum()),
    }
    return firms, report


def clean_weather(raw_dir: Path = RAW_DIR, out_dir: Path = CLEAN_DIR) -> tuple[pd.DataFrame, dict, dict]:
    """Load, validate, and clean the hourly Open-Meteo weather CSV (IST)."""
    path = resolve_weather_file(raw_dir)
    station_meta = pd.read_csv(path, nrows=1).iloc[0].to_dict()

    w = pd.read_csv(path, skiprows=3)
    raw_rows = len(w)
    nulls_before = int(w.isna().sum().sum())
    dups_before = int(w.duplicated().sum())

    rename_map = {
        "time": "datetime_ist",
        "temperature_2m (°C)": "temp_c",
        "relative_humidity_2m (%)": "rh_pct",
        "wind_gusts_10m (km/h)": "wind_gust_kmh",
        "wind_speed_10m (km/h)": "wind_speed_kmh",
        "wind_direction_10m (°)": "wind_dir_deg",
        "precipitation (mm)": "precip_mm",
        "soil_moisture_0_to_7cm (m³/m³)": "soil_moisture",
    }
    w = w.rename(columns=rename_map)
    w["datetime_ist"] = pd.to_datetime(w["datetime_ist"])
    w = w.sort_values("datetime_ist").drop_duplicates(subset=["datetime_ist"]).reset_index(drop=True)

    invalid_mask = (
        ~w["rh_pct"].between(0, 100)
        | (w["precip_mm"] < 0)
        | (w["wind_speed_kmh"] < 0)
        | (w["wind_gust_kmh"] < 0)
        | ~w["wind_dir_deg"].between(0, 360)
        | ~w["soil_moisture"].between(0, 1)
        | (w["wind_gust_kmh"] < w["wind_speed_kmh"])
    )
    invalid_count = int(invalid_mask.sum())
    w = w[~invalid_mask].copy()

    gap_count = int((w["datetime_ist"].diff().dropna() != pd.Timedelta(hours=1)).sum())

    outlier_counts: dict[str, int] = {}
    for col in ("temp_c", "rh_pct", "wind_speed_kmh", "wind_gust_kmh", "precip_mm", "soil_moisture"):
        q1, q3 = w[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outlier_counts[col] = int(((w[col] < q1 - 1.5 * iqr) | (w[col] > q3 + 1.5 * iqr)).sum())

    w["date_ist"] = w["datetime_ist"].dt.strftime("%Y-%m-%d")
    w["hour_of_day"] = w["datetime_ist"].dt.hour

    out_dir.mkdir(parents=True, exist_ok=True)
    w.to_csv(out_dir / "weather_cleaned.csv", index=False)

    report = {
        "file": path.name,
        "station_metadata": station_meta,
        "raw_rows": raw_rows,
        "null_cells": nulls_before,
        "exact_duplicates": dups_before,
        "invalid_rows_removed": invalid_count,
        "cleaned_rows": len(w),
        "hourly_gaps": gap_count,
        "time_range_ist": [str(w["datetime_ist"].min()), str(w["datetime_ist"].max())],
        "iqr_extreme_values_retained": outlier_counts,
    }
    return w, station_meta, report
