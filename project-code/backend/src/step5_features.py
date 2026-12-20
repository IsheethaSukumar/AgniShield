"""Step 5: Feature engineering -> wildfire_features.csv + correlation check."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FEATURE_CORRELATIONS_PATH, FIGURES_DIR, WILDFIRE_FEATURES_PATH
from .utils import haversine_km


def _month_to_season(month: int) -> tuple[str, int]:
    if month in (12, 1, 2):
        return "winter", 0
    if month in (3, 4, 5):
        return "summer_dry", 1
    if month in (6, 7, 8, 9):
        return "sw_monsoon", 2
    return "ne_monsoon", 3


def _minmax_01(series: pd.Series) -> pd.Series:
    lo, hi = float(series.min()), float(series.max())
    return pd.Series(0.0, index=series.index) if hi <= lo else ((series - lo) / (hi - lo)).clip(0.0, 1.0)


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
    st_lat, st_lon = float(station_meta["latitude"]), float(station_meta["longitude"])

    # 1. Geographic coordinates (fire day = hotspot mean; non-fire day = station)
    ev_coords = ev_integ.groupby("date_ist").agg(latitude=("latitude", "mean"), longitude=("longitude", "mean")).reset_index()
    df = df.merge(ev_coords, on="date_ist", how="left")
    df["latitude"] = df["latitude"].fillna(st_lat).round(5)
    df["longitude"] = df["longitude"].fillna(st_lon).round(5)

    # 2. Risk & dryness indicators (0..1)
    df["temp_risk_indicator"] = _minmax_01(df["temp_max_c"]).round(4)
    df["humidity_dryness_indicator"] = (1.0 - df["rh_min_pct"] / 100.0).clip(0.0, 1.0).round(4)
    df["wind_risk_indicator"] = (0.5 * _minmax_01(df["wind_speed_max_kmh"]) + 0.5 * _minmax_01(df["wind_gust_max_kmh"])).round(4)
    df["rainfall_dryness_indicator"] = (0.6 * _minmax_01(df["days_since_rain_1mm"]) + 0.4 * (1.0 - _minmax_01(df["rain_prev_7d_mm"]))).clip(0.0, 1.0).round(4)

    # 3. Time-based features
    dt = pd.to_datetime(df["date_ist"])
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    seasons = [_month_to_season(int(m)) for m in df["month"]]
    df["season"] = [s[0] for s in seasons]
    df["season_code"] = [s[1] for s in seasons]

    # 4. Vegetation dryness indicator (soil moisture + VPD proxy; NDVI absent in raw data)
    sm_dry = 1.0 - _minmax_01(df["soil_moisture_mean"])
    vpd_dry = _minmax_01(df["vpd_max_kpa"])
    df["vegetation_dryness_indicator"] = (0.65 * sm_dry + 0.35 * vpd_dry).clip(0.0, 1.0).round(4)

    df["composite_fire_risk_score"] = (
        0.25 * df["temp_risk_indicator"] + 0.25 * df["humidity_dryness_indicator"]
        + 0.15 * df["wind_risk_indicator"] + 0.15 * df["rainfall_dryness_indicator"]
        + 0.20 * df["vegetation_dryness_indicator"]
    ).round(4)

    # 5. Historical fire features (strictly past fires -> zero leakage)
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

    # 6. Wildfire risk labels
    high = (df["fire_occurred"] == 1) | (df["composite_fire_risk_score"] >= 0.65)
    med = (~high) & (df["composite_fire_risk_score"] >= 0.42)
    df["wildfire_risk_class"] = np.where(high, 2, np.where(med, 1, 0))
    df["wildfire_risk_label"] = df["wildfire_risk_class"].map({0: "Low Risk", 1: "Medium Risk", 2: "High Risk"})

    # 7 & 8. Keep clean columns and fill any missing numbers
    keep_cols = [
        "date_ist", "latitude", "longitude",
        "temp_mean_c", "temp_max_c", "rh_mean_pct", "rh_min_pct",
        "wind_speed_max_kmh", "wind_gust_max_kmh", "precip_sum_mm", "soil_moisture_mean", "vpd_max_kpa",
        "temp_risk_indicator", "humidity_dryness_indicator", "wind_risk_indicator",
        "rainfall_dryness_indicator", "vegetation_dryness_indicator", "composite_fire_risk_score",
        "month", "day", "day_of_year", "season", "season_code", "doy_sin", "doy_cos", "is_dry_season",
        "dist_prev_fire_km", "nearby_hist_fires_30d", "nearby_hist_fires_all", "days_since_prev_fire",
        "fire_occurred", "fire_count", "total_frp", "max_frp", "wildfire_risk_class", "wildfire_risk_label",
    ]
    out_df = df[keep_cols].copy()
    num_cols = out_df.select_dtypes(include=[np.number]).columns
    out_df[num_cols] = out_df[num_cols].fillna(0.0)
    out_df.to_csv(out_path, index=False)

    # 9. Check feature correlations
    corr_cols = [
        "temp_risk_indicator", "humidity_dryness_indicator", "wind_risk_indicator",
        "rainfall_dryness_indicator", "vegetation_dryness_indicator", "composite_fire_risk_score",
        "dist_prev_fire_km", "nearby_hist_fires_30d", "days_since_prev_fire",
        "fire_occurred", "wildfire_risk_class",
    ]
    corr_matrix = out_df[corr_cols].corr()
    corr_path.write_text(json.dumps({
        "rows": int(len(out_df)),
        "columns": int(len(out_df.columns)),
        "missing_values": int(out_df.isna().sum().sum()),
        "risk_label_counts": {str(k): int(v) for k, v in out_df["wildfire_risk_label"].value_counts().items()},
        "corr_with_fire_occurred": {str(k): round(float(v), 4) for k, v in corr_matrix["fire_occurred"].drop("fire_occurred").sort_values(key=lambda s: s.abs(), ascending=False).items()},
        "corr_with_wildfire_risk_class": {str(k): round(float(v), 4) for k, v in corr_matrix["wildfire_risk_class"].drop("wildfire_risk_class").sort_values(key=lambda s: s.abs(), ascending=False).items()},
    }, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax, annot_kws={"size": 8})
    ax.set_title("Engineered Wildfire Features Correlation Matrix", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "07_wildfire_features_correlation.png", dpi=150)
    plt.close(fig)
    return out_df
