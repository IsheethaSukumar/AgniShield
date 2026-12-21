"""Step 5: Leak-free feature engineering & separated targets -> wildfire_features.csv."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FEATURE_CORRELATIONS_PATH, FIGURES_DIR, TRAIN_SPLIT_RATIO, WILDFIRE_FEATURES_PATH
from .utils import haversine_km


def _month_to_season(month: int) -> tuple[str, int]:
    if month in (12, 1, 2):
        return "winter", 0
    if month in (3, 4, 5):
        return "summer_dry", 1
    if month in (6, 7, 8, 9):
        return "sw_monsoon", 2
    return "ne_monsoon", 3


def _train_fitted_minmax(series: pd.Series, train_end: int) -> pd.Series:
    """Scale 0..1 using ONLY training window min/max to prevent future-data leakage."""
    lo = float(series.iloc[:train_end].min())
    hi = float(series.iloc[:train_end].max())
    if hi <= lo:
        return pd.Series(0.0, index=series.index)
    return ((series - lo) / (hi - lo)).clip(0.0, 1.0)


def build_wildfire_features(
    unified: pd.DataFrame,
    ev_integ: pd.DataFrame,
    station_meta: dict,
    out_path: Path = WILDFIRE_FEATURES_PATH,
    corr_path: Path = FEATURE_CORRELATIONS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corr_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = unified.sort_values("date_ist").reset_index(drop=True).copy()
    train_end = int(len(df) * TRAIN_SPLIT_RATIO)
    st_lat, st_lon = float(station_meta["latitude"]), float(station_meta["longitude"])

    # 1. Geographic coordinates (strictly past/current day; no future coordinates)
    ev_coords = ev_integ.groupby("date_ist").agg(latitude=("latitude", "mean"), longitude=("longitude", "mean")).reset_index()
    df = df.merge(ev_coords, on="date_ist", how="left")
    df["latitude"] = df["latitude"].fillna(st_lat).round(5)
    df["longitude"] = df["longitude"].fillna(st_lon).round(5)

    # 2. Temporal lags (1, 3, 7 days) & rolling windows (3, 7, 30 days) — strictly causal
    for col, prefix in [
        ("temp_max_c", "temp_max"),
        ("rh_min_pct", "rh_min"),
        ("vpd_max_kpa", "vpd_max"),
        ("soil_moisture_mean", "soil_moisture"),
    ]:
        df[f"{prefix}_lag1"] = df[col].shift(1).fillna(df[col])
        if prefix in ("temp_max", "rh_min"):
            df[f"{prefix}_lag3"] = df[col].shift(3).fillna(df[f"{prefix}_lag1"])
            df[f"{prefix}_lag7"] = df[col].shift(7).fillna(df[f"{prefix}_lag3"])
        elif prefix == "soil_moisture":
            df["soil_moisture_lag7"] = df[col].shift(7).fillna(df[f"{prefix}_lag1"])

    df["temp_max_3d_mean"] = df["temp_max_c"].rolling(3, min_periods=1).mean()
    df["temp_max_7d_mean"] = df["temp_max_c"].rolling(7, min_periods=1).mean()
    df["temp_max_30d_mean"] = df["temp_max_c"].rolling(30, min_periods=1).mean()
    df["rh_min_3d_mean"] = df["rh_min_pct"].rolling(3, min_periods=1).mean()
    df["rh_min_7d_mean"] = df["rh_min_pct"].rolling(7, min_periods=1).mean()
    df["vpd_max_3d_mean"] = df["vpd_max_kpa"].rolling(3, min_periods=1).mean()
    df["vpd_max_7d_mean"] = df["vpd_max_kpa"].rolling(7, min_periods=1).mean()
    df["wind_speed_3d_mean"] = df["wind_speed_max_kmh"].rolling(3, min_periods=1).mean()
    df["rain_prev_3d_mm"] = df["precip_sum_mm"].rolling(3, min_periods=1).sum()
    df["soil_moisture_7d_mean"] = df["soil_moisture_mean"].rolling(7, min_periods=1).mean()
    df["soil_moisture_30d_mean"] = df["soil_moisture_mean"].rolling(30, min_periods=1).mean()
    df["consecutive_dry_days"] = df["days_since_rain_1mm"]

    # 3. Leak-free risk & dryness indicators (scaled using train-only min/max)
    df["temp_risk_indicator"] = _train_fitted_minmax(df["temp_max_c"], train_end).round(4)
    df["humidity_dryness_indicator"] = (1.0 - df["rh_min_pct"] / 100.0).clip(0.0, 1.0).round(4)
    df["wind_risk_indicator"] = (
        0.5 * _train_fitted_minmax(df["wind_speed_max_kmh"], train_end)
        + 0.5 * _train_fitted_minmax(df["wind_gust_max_kmh"], train_end)
    ).round(4)
    df["rainfall_dryness_indicator"] = (
        0.6 * _train_fitted_minmax(df["days_since_rain_1mm"], train_end)
        + 0.4 * (1.0 - _train_fitted_minmax(df["rain_prev_7d_mm"], train_end))
    ).clip(0.0, 1.0).round(4)
    sm_dry = 1.0 - _train_fitted_minmax(df["soil_moisture_mean"], train_end)
    vpd_dry = _train_fitted_minmax(df["vpd_max_kpa"], train_end)
    df["vegetation_dryness_indicator"] = (0.65 * sm_dry + 0.35 * vpd_dry).clip(0.0, 1.0).round(4)

    # Objective B: Environmental Fire Danger Score (purely weather/fuel, independent of fire labels)
    df["fire_danger_score"] = (
        0.25 * df["temp_risk_indicator"] + 0.25 * df["humidity_dryness_indicator"]
        + 0.15 * df["wind_risk_indicator"] + 0.15 * df["rainfall_dryness_indicator"]
        + 0.20 * df["vegetation_dryness_indicator"]
    ).round(4)
    df["fire_danger_class"] = np.where(df["fire_danger_score"] >= 0.65, 2, np.where(df["fire_danger_score"] >= 0.42, 1, 0))
    df["fire_danger_label"] = df["fire_danger_class"].map({0: "Low", 1: "Medium", 2: "High"})

    # 4. Time-based features
    dt = pd.to_datetime(df["date_ist"])
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    seasons = [_month_to_season(int(m)) for m in df["month"]]
    df["season"] = [s[0] for s in seasons]
    df["season_code"] = [s[1] for s in seasons]

    # 5. Strictly past historical fire features (< current date)
    ev_sorted = ev_integ.sort_values("date_ist")
    ev_dates = pd.to_datetime(ev_sorted["date_ist"]).to_numpy()
    ev_lats, ev_lons = ev_sorted["latitude"].to_numpy(), ev_sorted["longitude"].to_numpy()

    dist_prev, nearby_30d, nearby_all = [], [], []
    for cur_date, cur_lat, cur_lon in zip(dt, df["latitude"], df["longitude"]):
        past = ev_dates < np.datetime64(cur_date)
        if not np.any(past):
            dist_prev.append(999.0); nearby_30d.append(0); nearby_all.append(0)
            continue
        last_idx = np.where(past)[0][-1]
        dist_prev.append(round(haversine_km(cur_lat, cur_lon, float(ev_lats[last_idx]), float(ev_lons[last_idx])), 3))
        past_dists = np.array([haversine_km(cur_lat, cur_lon, float(la), float(lo)) for la, lo in zip(ev_lats[past], ev_lons[past])])
        days_ago = (np.datetime64(cur_date) - ev_dates[past]).astype("timedelta64[D]").astype(int)
        nearby_all.append(int((past_dists <= 5.0).sum()))
        nearby_30d.append(int(((past_dists <= 5.0) & (days_ago <= 30)).sum()))

    df["dist_prev_fire_km"] = dist_prev
    df["nearby_hist_fires_30d"] = nearby_30d
    df["nearby_hist_fires_all"] = nearby_all

    # 6. Objective A: Pure Observed Next-24h Fire Occurrence Target (no synthetic threshold mixing!)
    df["target_fire_occurrence_24h"] = df["fire_occurred"].shift(-1).fillna(0).astype(int)

    keep_cols = [
        "date_ist", "latitude", "longitude",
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
        "temp_risk_indicator", "humidity_dryness_indicator", "wind_risk_indicator",
        "rainfall_dryness_indicator", "vegetation_dryness_indicator", "fire_danger_score",
        "month", "day", "day_of_year", "season", "season_code", "doy_sin", "doy_cos", "is_dry_season",
        "dist_prev_fire_km", "nearby_hist_fires_30d", "nearby_hist_fires_all",
        "observation_certainty", "fire_occurred", "fire_count", "total_frp", "max_frp",
        "fire_danger_class", "fire_danger_label", "target_fire_occurrence_24h",
    ]
    out_df = df[keep_cols].copy()
    num_cols = out_df.select_dtypes(include=[np.number]).columns
    out_df[num_cols] = out_df[num_cols].fillna(0.0)
    out_df.to_csv(out_path, index=False)

    corr_cols = [
        "temp_max_c", "rh_min_pct", "vpd_max_kpa", "soil_moisture_mean",
        "temp_max_7d_mean", "rain_prev_7d_mm", "consecutive_dry_days",
        "fire_danger_score", "nearby_hist_fires_30d", "target_fire_occurrence_24h",
    ]
    corr_matrix = out_df[corr_cols].corr()
    corr_path.write_text(json.dumps({
        "rows": int(len(out_df)),
        "columns": int(len(out_df.columns)),
        "missing_values": int(out_df.isna().sum().sum()),
        "observed_next_24h_fire_days": int(out_df["target_fire_occurrence_24h"].sum()),
        "fire_danger_counts": {str(k): int(v) for k, v in out_df["fire_danger_label"].value_counts().items()},
        "corr_with_target_fire_occurrence_24h": {
            str(k): round(float(v), 4)
            for k, v in corr_matrix["target_fire_occurrence_24h"].drop("target_fire_occurrence_24h").sort_values(key=lambda s: s.abs(), ascending=False).items()
        },
    }, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax, annot_kws={"size": 8})
    ax.set_title("Leak-Free Wildfire Features Correlation Matrix", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "07_wildfire_features_correlation.png", dpi=150)
    plt.close(fig)
    return out_df
