"""Step 2: Clean and validate the hourly Open-Meteo weather CSV (IST)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import CLEAN_DIR, RAW_DIR, resolve_weather_file


def clean_weather(raw_dir: Path = RAW_DIR, out_dir: Path = CLEAN_DIR) -> tuple[pd.DataFrame, dict, dict]:
    path = resolve_weather_file(raw_dir)
    station_meta = pd.read_csv(path, nrows=1).iloc[0].to_dict()

    w = pd.read_csv(path, skiprows=3)
    raw_rows = len(w)

    w = w.rename(columns={
        "time": "datetime_ist",
        "temperature_2m (°C)": "temp_c",
        "relative_humidity_2m (%)": "rh_pct",
        "wind_gusts_10m (km/h)": "wind_gust_kmh",
        "wind_speed_10m (km/h)": "wind_speed_kmh",
        "wind_direction_10m (°)": "wind_dir_deg",
        "precipitation (mm)": "precip_mm",
        "soil_moisture_0_to_7cm (m³/m³)": "soil_moisture",
    })
    w["datetime_ist"] = pd.to_datetime(w["datetime_ist"])
    w = w.sort_values("datetime_ist").drop_duplicates(subset=["datetime_ist"]).reset_index(drop=True)

    # Remove physically impossible records
    invalid = (
        ~w["rh_pct"].between(0, 100)
        | (w["precip_mm"] < 0)
        | (w["wind_speed_kmh"] < 0)
        | (w["wind_gust_kmh"] < 0)
        | ~w["wind_dir_deg"].between(0, 360)
        | ~w["soil_moisture"].between(0, 1)
        | (w["wind_gust_kmh"] < w["wind_speed_kmh"])
    )
    w = w[~invalid].copy()

    w["date_ist"] = w["datetime_ist"].dt.strftime("%Y-%m-%d")
    w["hour_of_day"] = w["datetime_ist"].dt.hour

    out_dir.mkdir(parents=True, exist_ok=True)
    w.to_csv(out_dir / "weather_cleaned.csv", index=False)

    report = {
        "file": path.name,
        "station_metadata": station_meta,
        "raw_rows": raw_rows,
        "cleaned_rows": len(w),
        "invalid_rows_removed": int(invalid.sum()),
        "hourly_gaps": int((w["datetime_ist"].diff().dropna() != pd.Timedelta(hours=1)).sum()),
        "time_range_ist": [str(w["datetime_ist"].min()), str(w["datetime_ist"].max())],
    }
    return w, station_meta, report
