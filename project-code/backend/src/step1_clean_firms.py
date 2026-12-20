"""Step 1: Clean and validate NASA FIRMS satellite hotspot CSVs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import CLEAN_DIR, FIRMS_FILES, IST_TZ, LAT_BOUNDS, LON_BOUNDS, RAW_DIR, VIIRS_SATURATION_K
from .utils import harmonize_confidence


def clean_firms(raw_dir: Path = RAW_DIR, out_dir: Path = CLEAN_DIR) -> tuple[pd.DataFrame, dict]:
    frames = []
    file_reports = {}
    mismatches = []

    for fname in FIRMS_FILES:
        df = pd.read_csv(raw_dir / fname)
        sats = sorted(df["satellite"].astype(str).unique().tolist())

        if "noaa20" in fname.lower() and "N21" in sats:
            mismatches.append(f"{fname} contains satellite={sats} (expected N20)")
        elif "noaa21" in fname.lower() and "N20" in sats:
            mismatches.append(f"{fname} contains satellite={sats} (expected N21)")

        df["source_file"] = fname
        frames.append(df)
        file_reports[fname] = {
            "rows": int(len(df)),
            "null_cells": int(df.isna().sum().sum()),
            "exact_duplicates": int(df.duplicated().sum()),
            "satellites": sats,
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

    # Convert UTC acquisition time to IST (Asia/Kolkata)
    dt_utc = pd.to_datetime(
        firms["acq_date"] + " " + firms["acq_time_str"].str[:2] + ":" + firms["acq_time_str"].str[2:],
        format="%Y-%m-%d %H:%M",
        utc=True,
    )
    firms["datetime_utc"] = dt_utc.dt.tz_convert("UTC").dt.tz_localize(None)
    firms["datetime_ist"] = dt_utc.dt.tz_convert(IST_TZ).dt.tz_localize(None)
    firms["date_ist"] = firms["datetime_ist"].dt.strftime("%Y-%m-%d")
    firms["hour_ist"] = firms["datetime_ist"].dt.floor("h")

    # Drop missing and duplicate rows
    firms = firms.dropna(subset=["latitude", "longitude", "brightness", "bright_t31", "frp", "datetime_utc"]).copy()
    dedup_cols = ["latitude", "longitude", "acq_date", "acq_time_str", "satellite", "instrument", "brightness", "bright_t31", "frp"]
    firms = firms.drop_duplicates(subset=dedup_cols).copy()

    # Keep only valid Ooty coordinates and physical sensor ranges
    valid = (
        firms["latitude"].between(*LAT_BOUNDS)
        & firms["longitude"].between(*LON_BOUNDS)
        & firms["brightness"].between(200, 500, inclusive="neither")
        & firms["bright_t31"].between(200, 400, inclusive="neither")
        & (firms["frp"] >= 0) & (firms["scan"] > 0) & (firms["track"] > 0)
    )
    firms = firms[valid].copy()

    # Harmonize MODIS & VIIRS confidence values
    conf = [harmonize_confidence(i, v) for i, v in zip(firms["instrument"], firms["confidence_raw"])]
    firms["confidence_level"] = [c[0] for c in conf]
    firms["confidence_score"] = [c[1] for c in conf]

    sat_names = {"N20": "VIIRS-NOAA20", "N21": "VIIRS-NOAA21", "Aqua": "MODIS-Aqua", "Terra": "MODIS-Terra"}
    firms["sensor_label"] = firms["satellite"].map(sat_names).fillna(firms["instrument"] + "-" + firms["satellite"])
    firms["is_saturated"] = (firms["instrument"].str.upper() == "VIIRS") & (firms["brightness"] >= VIIRS_SATURATION_K)

    firms = firms.sort_values(["datetime_utc", "satellite", "latitude"]).reset_index(drop=True)
    firms.insert(0, "detection_id", [f"F{i:03d}" for i in range(1, len(firms) + 1)])

    out_dir.mkdir(parents=True, exist_ok=True)
    firms.to_csv(out_dir / "firms_cleaned.csv", index=False)

    report = {
        "files": file_reports,
        "raw_total_rows": raw_total,
        "cleaned_total_rows": len(firms),
        "filename_mismatches": mismatches,
        "saturated_detections": int(firms["is_saturated"].sum()),
    }
    return firms, report
