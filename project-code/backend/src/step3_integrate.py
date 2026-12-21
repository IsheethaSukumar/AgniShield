"""Step 3: Integrate FIRMS fire detections with hourly/daily weather on IST time."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .config import INTEGRATED_DIR
from .utils import (
    assign_fire_episodes,
    compute_consecutive_dry_hours,
    compute_days_since_rain,
    compute_vpd_kpa,
    haversine_km,
)


def engineer_hourly_weather(weather: pd.DataFrame) -> pd.DataFrame:
    df = weather.sort_values("datetime_ist").reset_index(drop=True).copy()
    df["vpd_kpa"] = compute_vpd_kpa(df["temp_c"], df["rh_pct"])

    rad = np.deg2rad(df["wind_dir_deg"])
    df["wind_dir_sin"] = np.sin(rad)
    df["wind_dir_cos"] = np.cos(rad)
    df["gust_factor"] = df["wind_gust_kmh"] - df["wind_speed_kmh"]

    df["rain_prev_24h_mm"] = df["precip_mm"].rolling(24, min_periods=1).sum()
    df["rain_prev_7d_mm"] = df["precip_mm"].rolling(24 * 7, min_periods=1).sum()
    df["temp_prev_24h_mean"] = df["temp_c"].rolling(24, min_periods=1).mean()
    df["temp_prev_24h_max"] = df["temp_c"].rolling(24, min_periods=1).max()
    df["rh_prev_24h_min"] = df["rh_pct"].rolling(24, min_periods=1).min()
    df["vpd_prev_24h_max"] = df["vpd_kpa"].rolling(24, min_periods=1).max()
    df["soil_moisture_prev_7d_mean"] = df["soil_moisture"].rolling(24 * 7, min_periods=1).mean()
    df["dry_hours_streak"] = compute_consecutive_dry_hours(df["precip_mm"], threshold_mm=0.1)

    df["fire_danger_proxy"] = (
        (df["temp_c"].clip(lower=0) / df["rh_pct"].clip(lower=1))
        * (1.0 + df["wind_speed_kmh"] / 20.0)
        / (df["soil_moisture"] + 0.05)
    )
    return df


def build_integrated_datasets(
    firms: pd.DataFrame,
    weather_hr: pd.DataFrame,
    station_meta: dict,
    out_dir: Path = INTEGRATED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    st_lat, st_lon = float(station_meta["latitude"]), float(station_meta["longitude"])

    # 1. Fire-event-level integration
    ev = firms.copy()
    ev["brightness_diff_k"] = (ev["brightness"] - ev["bright_t31"]).round(3)
    ev["pixel_area_km2"] = (ev["scan"] * ev["track"]).round(4)
    ev["frp_density_mw_km2"] = (ev["frp"] / ev["pixel_area_km2"]).round(3)
    ev["dist_to_station_km"] = [round(haversine_km(la, lo, st_lat, st_lon), 3) for la, lo in zip(ev["latitude"], ev["longitude"])]
    ev["fire_episode_id"] = assign_fire_episodes(ev)

    lats, lons = ev["latitude"].to_numpy(), ev["longitude"].to_numpy()
    days = (ev["datetime_utc"] - ev["datetime_utc"].min()).dt.total_seconds().to_numpy() / 86400.0
    dens_1km, dens_2km, nearest_km = [], [], []
    for i in range(len(ev)):
        dists = np.array([haversine_km(lats[i], lons[i], lats[j], lons[j]) for j in range(len(ev))])
        tdiff = np.abs(days - days[i])
        dens_1km.append(int(((dists <= 1.0) & (tdiff <= 30.0)).sum()))
        dens_2km.append(int((dists <= 2.0).sum()))
        other = np.delete(dists, i)
        nearest_km.append(round(float(other.min()), 3) if len(other) else 0.0)

    ev["hotspot_density_1km_30d"] = dens_1km
    ev["hotspot_density_2km_all"] = dens_2km
    ev["nearest_hotspot_km"] = nearest_km

    join_cols = [
        "datetime_ist", "temp_c", "rh_pct", "wind_speed_kmh", "wind_gust_kmh",
        "wind_dir_deg", "precip_mm", "soil_moisture", "vpd_kpa",
        "rain_prev_24h_mm", "rain_prev_7d_mm", "dry_hours_streak", "fire_danger_proxy",
    ]
    ev_integ = ev.merge(weather_hr[join_cols], left_on="hour_ist", right_on="datetime_ist", how="left", suffixes=("", "_w")).drop(columns=["datetime_ist_w"])
    ev_integ.to_csv(out_dir / "fire_events_integrated.csv", index=False)

    # 2. Hourly dataset
    hr_agg = ev.groupby("hour_ist").agg(
        fire_count=("detection_id", "count"),
        total_frp=("frp", "sum"),
        max_frp=("frp", "max"),
        unique_episodes=("fire_episode_id", "nunique"),
        max_confidence_score=("confidence_score", "max"),
    ).reset_index().rename(columns={"hour_ist": "datetime_ist"})

    hourly = weather_hr.merge(hr_agg, on="datetime_ist", how="left")
    for c in ("fire_count", "unique_episodes", "max_confidence_score"):
        hourly[c] = hourly[c].fillna(0).astype(int)
    for c in ("total_frp", "max_frp"):
        hourly[c] = hourly[c].fillna(0.0)
    hourly["fire_occurred"] = (hourly["fire_count"] > 0).astype(int)
    hourly.to_csv(out_dir / "hourly_fire_risk.csv", index=False)

    # 3. Daily dataset
    daily_w = weather_hr.groupby("date_ist").agg(
        temp_mean_c=("temp_c", "mean"), temp_max_c=("temp_c", "max"), temp_min_c=("temp_c", "min"),
        rh_mean_pct=("rh_pct", "mean"), rh_min_pct=("rh_pct", "min"),
        vpd_mean_kpa=("vpd_kpa", "mean"), vpd_max_kpa=("vpd_kpa", "max"),
        wind_speed_mean_kmh=("wind_speed_kmh", "mean"), wind_speed_max_kmh=("wind_speed_kmh", "max"),
        wind_gust_max_kmh=("wind_gust_kmh", "max"), precip_sum_mm=("precip_mm", "sum"),
        soil_moisture_mean=("soil_moisture", "mean"), soil_moisture_min=("soil_moisture", "min"),
        fire_danger_proxy_max=("fire_danger_proxy", "max"), fire_danger_proxy_mean=("fire_danger_proxy", "mean"),
    ).reset_index()

    daily_w["date"] = pd.to_datetime(daily_w["date_ist"])
    daily_w = daily_w.sort_values("date").reset_index(drop=True)
    daily_w["temp_range_c"] = daily_w["temp_max_c"] - daily_w["temp_min_c"]
    daily_w["rain_prev_7d_mm"] = daily_w["precip_sum_mm"].rolling(7, min_periods=1).sum()
    daily_w["rain_prev_14d_mm"] = daily_w["precip_sum_mm"].rolling(14, min_periods=1).sum()
    daily_w["rain_prev_30d_mm"] = daily_w["precip_sum_mm"].rolling(30, min_periods=1).sum()
    daily_w["days_since_rain_1mm"] = compute_days_since_rain(daily_w["precip_sum_mm"], threshold_mm=1.0)
    daily_w["year"] = daily_w["date"].dt.year
    daily_w["month"] = daily_w["date"].dt.month
    daily_w["day_of_year"] = daily_w["date"].dt.dayofyear
    daily_w["doy_sin"] = np.sin(2 * np.pi * daily_w["day_of_year"] / 365.25)
    daily_w["doy_cos"] = np.cos(2 * np.pi * daily_w["day_of_year"] / 365.25)
    daily_w["is_dry_season"] = daily_w["month"].isin([1, 2, 3, 4]).astype(int)

    day_agg = ev.groupby("date_ist").agg(
        fire_count=("detection_id", "count"),
        total_frp=("frp", "sum"), max_frp=("frp", "max"), mean_frp=("frp", "mean"),
        unique_episodes=("fire_episode_id", "nunique"),
        max_confidence_score=("confidence_score", "max"),
    ).reset_index()

    daily = daily_w.merge(day_agg, on="date_ist", how="left")
    for c in ("fire_count", "unique_episodes", "max_confidence_score"):
        daily[c] = daily[c].fillna(0).astype(int)
    for c in ("total_frp", "max_frp", "mean_frp"):
        daily[c] = daily[c].fillna(0.0)
    daily["fire_occurred"] = (daily["fire_count"] > 0).astype(int)
    # Days without detections during heavy cloud/monsoon rain have lower observation certainty
    cloudy_or_wet = (daily["precip_sum_mm"] >= 2.0) | (daily["rh_mean_pct"] >= 85.0)
    daily["observation_certainty"] = np.where(
        daily["fire_occurred"] == 1, 1.0,
        np.where(cloudy_or_wet, 0.5, 0.9),
    )
    daily["fire_count_prev_7d"] = daily["fire_count"].shift(1).rolling(7, min_periods=1).sum().fillna(0).astype(int)
    daily["fire_count_prev_30d"] = daily["fire_count"].shift(1).rolling(30, min_periods=1).sum().fillna(0).astype(int)

    daily.to_csv(out_dir / "daily_fire_risk.csv", index=False)
    return ev_integ, hourly, daily
