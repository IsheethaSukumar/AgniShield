"""Shared geospatial, meteorological, and clustering utilities."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import EPISODE_RADIUS_KM, EPISODE_WINDOW_HOURS


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points in kilometers."""
    radius_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * radius_km * math.asin(math.sqrt(a))


def compute_vpd_kpa(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """Compute Vapor Pressure Deficit (kPa) via the Tetens formula."""
    sat_vp = 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    return (sat_vp * (1.0 - np.clip(rh_pct, 0.0, 100.0) / 100.0)).clip(lower=0.0)


def harmonize_confidence(instrument: str, val: object) -> tuple[str, int]:
    """Map MODIS (0-100) and VIIRS ('l'/'n'/'h') to unified (level, score)."""
    if str(instrument).upper() == "MODIS":
        num = float(val)
        if num < 30:
            return "low", 1
        if num < 80:
            return "nominal", 2
        return "high", 3
    key = str(val).strip().lower()
    mapping = {"l": ("low", 1), "n": ("nominal", 2), "h": ("high", 3)}
    return mapping.get(key, ("unknown", 0))


def assign_fire_episodes(
    df: pd.DataFrame,
    radius_km: float = EPISODE_RADIUS_KM,
    window_hours: float = EPISODE_WINDOW_HOURS,
) -> pd.Series:
    """Connected-component clustering of detections within radius & time window."""
    if df.empty:
        return pd.Series([], index=df.index, dtype=int, name="fire_episode_id")

    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    lats = df["latitude"].to_numpy()
    lons = df["longitude"].to_numpy()
    times_hr = (
        (df["datetime_utc"] - df["datetime_utc"].min()).dt.total_seconds().to_numpy() / 3600.0
    )

    for i in range(n):
        for j in range(i + 1, n):
            if abs(times_hr[i] - times_hr[j]) <= window_hours:
                if haversine_km(lats[i], lons[i], lats[j], lons[j]) <= radius_km:
                    union(i, j)

    roots: dict[int, int] = {}
    episode_ids: list[int] = []
    next_id = 1
    for i in range(n):
        root = find(i)
        if root not in roots:
            roots[root] = next_id
            next_id += 1
        episode_ids.append(roots[root])
    return pd.Series(episode_ids, index=df.index, name="fire_episode_id")


def compute_consecutive_dry_hours(precip: pd.Series, threshold_mm: float = 0.1) -> pd.Series:
    """Consecutive hours (inclusive of current) with precipitation < threshold_mm."""
    is_wet = (precip >= threshold_mm).to_numpy()
    streak = np.zeros(len(is_wet), dtype=int)
    run = 0
    for i, wet in enumerate(is_wet):
        run = 0 if wet else run + 1
        streak[i] = run
    return pd.Series(streak, index=precip.index)


def compute_days_since_rain(precip_daily: pd.Series, threshold_mm: float = 1.0) -> pd.Series:
    """Days since last daily precipitation >= threshold_mm."""
    is_rain = (precip_daily >= threshold_mm).to_numpy()
    out = np.zeros(len(is_rain), dtype=int)
    days = 0
    for i, rain in enumerate(is_rain):
        days = 0 if rain else days + 1
        out[i] = days
    return pd.Series(out, index=precip_daily.index)
