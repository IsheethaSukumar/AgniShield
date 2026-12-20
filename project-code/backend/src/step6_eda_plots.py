"""Step 6a: Generate EDA charts (saved as PNGs under reports/figures)."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="notebook")
MARKERS = {"VIIRS-NOAA20": "o", "VIIRS-NOAA21": "s", "MODIS-Aqua": "^"}
CONF_COLORS = {"low": "#fecc5c", "nominal": "#fd8d3c", "high": "#bd0026"}
EP_OFFSETS = {1: (8, -6), 2: (14, 18), 3: (18, -14), 4: (8, 4), 5: (8, -14), 6: (10, -14), 7: (-62, 10), 8: (14, 4), 9: (-64, 8), 10: (-66, -12)}


def generate_eda_plots(ev: pd.DataFrame, daily: pd.DataFrame, station_meta: dict, figures_dir: Path = FIGURES_DIR) -> pd.DataFrame:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fire_days = daily[daily["fire_occurred"] == 1]

    # 1. Timeline
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    for ax, col, color, label in [
        (axes[0], "temp_max_c", "#d95f02", "Daily Max Temp (°C)"),
        (axes[1], "rh_min_pct", "#1b9e77", "Daily Min RH (%)"),
        (axes[2], "soil_moisture_mean", "#7570b3", "Soil Moisture (0–7 cm)"),
    ]:
        ax.plot(daily["date"], daily[col], color=color, lw=1.1, label=label)
        ax.scatter(fire_days["date"], fire_days[col], color="crimson", s=45, zorder=5, label="Fire Day")
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_title("AgniShield — Ooty Weather & Satellite Fire Detections (2024–2025, IST)", fontsize=13, fontweight="bold")
    axes[3].bar(daily["date"], daily["precip_sum_mm"], width=1.2, color="#2b8cbe", alpha=0.8, label="Daily Precip (mm)")
    for d in fire_days["date"]:
        axes[3].axvline(d, color="crimson", alpha=0.35, lw=1.1, ls="--")
    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[3].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "01_fire_weather_timeline.png", dpi=160)
    plt.close(fig)

    # 2. Spatial map
    fig, ax = plt.subplots(figsize=(9, 7.5))
    norm = plt.Normalize(vmin=ev["brightness_diff_k"].min(), vmax=ev["brightness_diff_k"].max())
    for label, grp in ev.groupby("sensor_label"):
        ax.scatter(grp["longitude"], grp["latitude"], s=grp["frp"] * 22 + 50, c=grp["brightness_diff_k"], cmap=plt.cm.YlOrRd, norm=norm, marker=MARKERS.get(label, "o"), edgecolors="black", lw=0.8, label=label, zorder=4)
    ax.scatter([station_meta["longitude"]], [station_meta["latitude"]], s=180, marker="*", c="#08519c", edgecolors="white", label="Open-Meteo Station", zorder=6)
    for ep_id, r in ev.groupby("fire_episode_id").agg(lat=("latitude", "mean"), lon=("longitude", "mean"), date=("date_ist", "min")).iterrows():
        ax.annotate(f"E{ep_id} ({r['date'][5:]})", (r["lon"], r["lat"]), xytext=EP_OFFSETS.get(int(ep_id), (8, 4)), textcoords="offset points", fontsize=7.5, arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6), bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#ccc", alpha=0.9), zorder=7)
    sm = plt.cm.ScalarMappable(cmap=plt.cm.YlOrRd, norm=norm); sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label("Brightness − T31 (K)")
    ax.set_title("Ooty Fire Hotspots by Sensor, FRP & Thermal Anomaly", fontsize=11.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8, markerscale=0.7)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_hotspot_spatial_map.png", dpi=160)
    plt.close(fig)

    # 3. Fire vs Non-Fire boxplots
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    plot_df = daily.assign(day_type=np.where(daily["fire_occurred"] == 1, "Fire Day", "No Fire"))
    for ax, (col, title) in zip(axes.flat, [("temp_max_c", "Daily Max Temp (°C)"), ("rh_min_pct", "Daily Min RH (%)"), ("vpd_max_kpa", "Daily Max VPD (kPa)"), ("soil_moisture_mean", "Mean Soil Moisture"), ("rain_prev_7d_mm", "7-Day Prior Rain (mm)"), ("days_since_rain_1mm", "Days Since Rain ≥1 mm")]):
        sns.boxplot(data=plot_df, x="day_type", y=col, hue="day_type", palette={"No Fire": "#4575b4", "Fire Day": "#d73027"}, legend=False, ax=ax, width=0.55)
        sns.stripplot(data=plot_df[plot_df["day_type"] == "Fire Day"], x="day_type", y=col, color="black", size=4.5, ax=ax)
        ax.set_title(title, fontsize=10, fontweight="bold"); ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle("Weather Conditions: Fire Days vs Non-Fire Days", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_weather_distributions_fire_vs_nofire.png", dpi=160)
    plt.close(fig)

    # 4. Daily correlation heatmap
    corr_cols = ["temp_max_c", "rh_min_pct", "vpd_max_kpa", "wind_speed_max_kmh", "wind_gust_max_kmh", "precip_sum_mm", "rain_prev_7d_mm", "rain_prev_30d_mm", "days_since_rain_1mm", "soil_moisture_mean", "fire_danger_proxy_max", "fire_occurred", "fire_count", "total_frp"]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(daily[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, ax=ax, annot_kws={"size": 7.5})
    ax.set_title("Daily Weather & Fire-Risk Correlation Matrix", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "04_correlation_heatmap.png", dpi=160)
    plt.close(fig)

    # 5. Monthly seasonality
    monthly = daily.groupby("month").agg(fire_detections=("fire_count", "sum"), temp_max_mean=("temp_max_c", "mean"), rh_min_mean=("rh_min_pct", "mean")).reset_index()
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    ax1.bar(monthly["month"], monthly["fire_detections"], color="#e34a33", alpha=0.85, label="Fire Detections")
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["temp_max_mean"], color="#fd8d3c", marker="o", label="Avg Max Temp (°C)")
    ax2.plot(monthly["month"], monthly["rh_min_mean"], color="#2b8cbe", marker="s", label="Avg Min RH (%)")
    ax1.set_title("Monthly Wildfire Seasonality (Ooty, 2024–2025)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_monthly_seasonality.png", dpi=160)
    plt.close(fig)

    # 6. FRP & Thermal Anomaly
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ev_p = ev.sort_values("datetime_ist").copy()
    ev_p["label"] = ev_p["detection_id"] + " (" + ev_p["date_ist"].str[5:] + ")"
    axes[0].barh(ev_p["label"], ev_p["frp"], color=[CONF_COLORS.get(c, "#888") for c in ev_p["confidence_level"]], edgecolor="black", lw=0.5)
    axes[0].set_title("FRP by Detection", fontsize=10.5, fontweight="bold")
    axes[0].legend(handles=[Patch(color=v, label=k.title()) for k, v in CONF_COLORS.items()], loc="lower right", fontsize=8)
    for label, grp in ev_p.groupby("sensor_label"):
        axes[1].scatter(grp["brightness_diff_k"], grp["frp"], s=80, marker=MARKERS.get(label, "o"), label=label, edgecolor="black", lw=0.6)
    axes[1].set_title("FRP vs Thermal Anomaly", fontsize=10.5, fontweight="bold"); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_frp_brightness_analysis.png", dpi=160)
    plt.close(fig)
    return monthly
