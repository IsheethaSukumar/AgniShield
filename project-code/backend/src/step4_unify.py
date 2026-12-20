"""Step 4: Combine integrated hourly, daily, and satellite datasets into one unified table."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .config import UNIFIED_DATASET_PATH, UNIFIED_SCHEMA_PATH


def _compute_days_since_prev_fire(fire_occurred: pd.Series) -> pd.Series:
    """Strictly lagged days since the last fire day (999 before first fire)."""
    prev_fire = fire_occurred.shift(1).fillna(0).to_numpy()
    out = np.zeros(len(prev_fire), dtype=int)
    days = 999
    for i, had_fire in enumerate(prev_fire):
        if had_fire > 0:
            days = 1
        elif days < 999:
            days += 1
        out[i] = days
    return pd.Series(out, index=fire_occurred.index)


def build_unified_dataset(
    ev_integ: pd.DataFrame,
    hourly: pd.DataFrame,
    daily: pd.DataFrame,
    out_path: Path = UNIFIED_DATASET_PATH,
    schema_path: Path = UNIFIED_SCHEMA_PATH,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hr_daily = hourly.groupby("date_ist").agg(
        wind_dir_sin_mean=("wind_dir_sin", "mean"),
        wind_dir_cos_mean=("wind_dir_cos", "mean"),
        gust_factor_max=("gust_factor", "max"),
        max_dry_hours_streak=("dry_hours_streak", "max"),
        hours_with_fire=("fire_occurred", "sum"),
    ).reset_index()

    ev_daily = ev_integ.groupby("date_ist").agg(
        mean_frp_density_mw_km2=("frp_density_mw_km2", "mean"),
        mean_brightness_k=("brightness", "mean"),
        max_brightness_k=("brightness", "max"),
        mean_brightness_diff_k=("brightness_diff_k", "mean"),
        max_brightness_diff_k=("brightness_diff_k", "max"),
        mean_dist_to_station_km=("dist_to_station_km", "mean"),
        min_dist_to_station_km=("dist_to_station_km", "min"),
        max_hotspot_density_1km_30d=("hotspot_density_1km_30d", "max"),
        max_hotspot_density_2km_all=("hotspot_density_2km_all", "max"),
        has_saturated_pixel=("is_saturated", "max"),
        n_sensors_detected=("sensor_label", "nunique"),
        sensors_detected=("sensor_label", lambda s: "|".join(sorted(s.unique()))),
        daynight_modes=("daynight", lambda s: "|".join(sorted(s.unique()))),
    ).reset_index()

    unified = (
        daily.merge(hr_daily, on="date_ist", how="left")
        .merge(ev_daily, on="date_ist", how="left")
        .sort_values("date")
        .reset_index(drop=True)
    )

    zero_floats = [
        "mean_frp_density_mw_km2", "mean_brightness_k", "max_brightness_k",
        "mean_brightness_diff_k", "max_brightness_diff_k",
        "mean_dist_to_station_km", "min_dist_to_station_km",
    ]
    zero_ints = [
        "max_hotspot_density_1km_30d", "max_hotspot_density_2km_all",
        "has_saturated_pixel", "n_sensors_detected", "hours_with_fire",
    ]
    for c in zero_floats:
        unified[c] = unified[c].fillna(0.0).round(4)
    for c in zero_ints:
        unified[c] = unified[c].fillna(0).astype(int)

    unified["sensors_detected"] = unified["sensors_detected"].fillna("none")
    unified["daynight_modes"] = unified["daynight_modes"].fillna("none")
    unified["vpd_soil_ratio"] = (unified["vpd_max_kpa"] / (unified["soil_moisture_mean"] + 0.05)).round(4)
    unified["days_since_prev_fire"] = _compute_days_since_prev_fire(unified["fire_occurred"])
    unified["target_next_day_fire"] = unified["fire_occurred"].shift(-1).astype("Int64")
    unified["fire_severity_class"] = np.where(
        unified["fire_occurred"] == 0, 0,
        np.where((unified["max_frp"] >= 10.0) | (unified["fire_count"] > 1), 2, 1),
    )

    float_cols = unified.select_dtypes(include=["float64", "float32"]).columns
    unified[float_cols] = unified[float_cols].round(5)
    unified.to_csv(out_path, index=False)

    num_df = unified.select_dtypes(include=[np.number])
    corrs = num_df.corr()["fire_occurred"].drop("fire_occurred", errors="ignore").dropna().sort_values(key=lambda s: s.abs(), ascending=False)
    schema = {
        "path": str(out_path),
        "rows": int(len(unified)),
        "columns": int(len(unified.columns)),
        "date_range_ist": [str(unified["date_ist"].min()), str(unified["date_ist"].max())],
        "fire_days": int(unified["fire_occurred"].sum()),
        "non_fire_days": int((unified["fire_occurred"] == 0).sum()),
        "top_correlations_with_fire_occurred": {str(k): round(float(v), 4) for k, v in corrs.head(20).items()},
        "column_names": list(unified.columns),
    }
    schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    return unified
