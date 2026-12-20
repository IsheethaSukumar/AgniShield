"""Step 5: Exploratory Data Analysis (figures, interactive map, JSON summary)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR, MAPS_DIR, REPORTS_DIR

sns.set_theme(style="whitegrid", context="notebook")

MARKER_MAP = {"VIIRS-NOAA20": "o", "VIIRS-NOAA21": "s", "MODIS-Aqua": "^"}
CONF_COLORS = {"low": "#fecc5c", "nominal": "#fd8d3c", "high": "#bd0026"}
EPISODE_LABEL_OFFSETS = {
    1: (8, -6),
    2: (14, 18),
    3: (18, -14),
    4: (8, 4),
    5: (8, -14),
    6: (10, -14),
    7: (-62, 10),
    8: (14, 4),
    9: (-64, 8),
    10: (-66, -12),
}


def _plot_timeline(daily: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    fire_days = daily[daily["fire_occurred"] == 1]

    axes[0].plot(daily["date"], daily["temp_max_c"], color="#d95f02", lw=1.0, label="Daily Max Temp (°C)")
    axes[0].scatter(fire_days["date"], fire_days["temp_max_c"], color="crimson", s=45, zorder=5, label="Fire Day")
    axes[0].set_ylabel("Temp (°C)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title("AgniShield — Ooty Weather & Satellite Fire Detections (2024–2025, IST)", fontsize=13, fontweight="bold")

    axes[1].plot(daily["date"], daily["rh_min_pct"], color="#1b9e77", lw=1.0, label="Daily Min RH (%)")
    axes[1].scatter(fire_days["date"], fire_days["rh_min_pct"], color="crimson", s=45, zorder=5, label="Fire Day")
    axes[1].set_ylabel("Min RH (%)")
    axes[1].legend(loc="lower right", fontsize=8)

    axes[2].plot(daily["date"], daily["soil_moisture_mean"], color="#7570b3", lw=1.2, label="Soil Moisture (0–7 cm)")
    axes[2].scatter(fire_days["date"], fire_days["soil_moisture_mean"], color="crimson", s=45, zorder=5, label="Fire Day")
    axes[2].set_ylabel("Soil Moist (m³/m³)")
    axes[2].legend(loc="lower right", fontsize=8)

    axes[3].bar(daily["date"], daily["precip_sum_mm"], width=1.2, color="#2b8cbe", alpha=0.8, label="Daily Precip (mm)")
    for d_val in fire_days["date"]:
        axes[3].axvline(d_val, color="crimson", alpha=0.35, lw=1.1, ls="--")
    axes[3].set_ylabel("Precip (mm)")
    axes[3].set_xlabel("Date (IST)")
    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[3].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "01_fire_weather_timeline.png", dpi=160)
    plt.close(fig)


def _plot_spatial_map(ev: pd.DataFrame, station_meta: dict, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    cmap = plt.cm.YlOrRd
    norm = plt.Normalize(vmin=ev["brightness_diff_k"].min(), vmax=ev["brightness_diff_k"].max())

    for label, grp in ev.groupby("sensor_label"):
        ax.scatter(
            grp["longitude"], grp["latitude"],
            s=grp["frp"] * 22 + 50,
            c=grp["brightness_diff_k"],
            cmap=cmap, norm=norm,
            marker=MARKER_MAP.get(label, "o"),
            edgecolors="black", linewidths=0.8, alpha=0.9,
            label=label, zorder=4,
        )
    ax.scatter(
        [station_meta["longitude"]], [station_meta["latitude"]],
        s=180, marker="*", c="#08519c", edgecolors="white", linewidths=1.0,
        label="Open-Meteo Station (2235 m)", zorder=6,
    )

    ep_centers = ev.groupby("fire_episode_id").agg(
        lat=("latitude", "mean"), lon=("longitude", "mean"),
        date=("date_ist", "min"), n=("detection_id", "count"),
    )
    for ep_id, row in ep_centers.iterrows():
        ox, oy = EPISODE_LABEL_OFFSETS.get(int(ep_id), (8, 4))
        ax.annotate(
            f"E{ep_id} ({row['date'][5:]})",
            (row["lon"], row["lat"]),
            xytext=(ox, oy), textcoords="offset points",
            fontsize=7.5, color="#222222",
            arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6, shrinkA=0, shrinkB=4),
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", lw=0.5, alpha=0.9),
            zorder=7,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, pad=0.02).set_label("Brightness − T31 (K)")

    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("Ooty Fire Hotspots by Sensor, FRP (size) & Thermal Anomaly (color)", fontsize=11.5, fontweight="bold")
    ax.legend(loc="center right", fontsize=8, frameon=True, markerscale=0.7, labelspacing=0.9, borderpad=0.8)
    ax.set_xlim(ev["longitude"].min() - 0.010, ev["longitude"].max() + 0.008)
    ax.set_ylim(ev["latitude"].min() - 0.005, ev["latitude"].max() + 0.006)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(figures_dir / "02_hotspot_spatial_map.png", dpi=160)
    plt.close(fig)


def _plot_distributions(daily: pd.DataFrame, figures_dir: Path) -> None:
    compare_cols = [
        ("temp_max_c", "Daily Max Temp (°C)"),
        ("rh_min_pct", "Daily Min RH (%)"),
        ("vpd_max_kpa", "Daily Max VPD (kPa)"),
        ("soil_moisture_mean", "Mean Soil Moisture (m³/m³)"),
        ("rain_prev_7d_mm", "7-Day Prior Rain (mm)"),
        ("days_since_rain_1mm", "Days Since Rain ≥1 mm"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    plot_df = daily.copy()
    plot_df["day_type"] = np.where(plot_df["fire_occurred"] == 1, "Fire Day", "No Fire")
    palette = {"No Fire": "#4575b4", "Fire Day": "#d73027"}

    for ax, (col, title) in zip(axes.flat, compare_cols):
        sns.boxplot(data=plot_df, x="day_type", y=col, hue="day_type", palette=palette, legend=False, ax=ax, width=0.55)
        sns.stripplot(
            data=plot_df[plot_df["day_type"] == "Fire Day"],
            x="day_type", y=col, color="black", size=4.5, alpha=0.8, ax=ax,
        )
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")

    n_fire = int(daily["fire_occurred"].sum())
    n_no = int((daily["fire_occurred"] == 0).sum())
    fig.suptitle(f"Weather Conditions: Fire Days (n={n_fire}) vs Non-Fire Days (n={n_no})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "03_weather_distributions_fire_vs_nofire.png", dpi=160)
    plt.close(fig)


def _plot_correlation(daily: pd.DataFrame, figures_dir: Path) -> None:
    corr_cols = [
        "temp_max_c", "rh_min_pct", "vpd_max_kpa", "wind_speed_max_kmh",
        "wind_gust_max_kmh", "precip_sum_mm", "rain_prev_7d_mm",
        "rain_prev_30d_mm", "days_since_rain_1mm", "soil_moisture_mean",
        "fire_danger_proxy_max", "fire_occurred", "fire_count", "total_frp",
    ]
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        daily[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, square=True, ax=ax, annot_kws={"size": 7.5},
    )
    ax.set_title("Daily Weather & Fire-Risk Feature Correlation Matrix", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "04_correlation_heatmap.png", dpi=160)
    plt.close(fig)


def _plot_seasonality(daily: pd.DataFrame, figures_dir: Path) -> pd.DataFrame:
    monthly = daily.groupby("month").agg(
        fire_detections=("fire_count", "sum"),
        fire_days=("fire_occurred", "sum"),
        temp_max_mean=("temp_max_c", "mean"),
        rh_min_mean=("rh_min_pct", "mean"),
        precip_mean=("precip_sum_mm", "mean"),
        soil_mean=("soil_moisture_mean", "mean"),
    ).reset_index()
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    bars = ax1.bar(monthly["month"], monthly["fire_detections"], color="#e34a33", alpha=0.85, label="Fire Detections (2024–2025)")
    for bar, val in zip(bars, monthly["fire_detections"]):
        if val > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.12, str(int(val)), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(range(1, 13))
    ax1.set_xticklabels(month_names)
    ax1.set_ylabel("Total Fire Detections", color="#b30000")
    ax1.set_xlabel("Month")

    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["temp_max_mean"], color="#fd8d3c", marker="o", lw=1.8, label="Avg Daily Max Temp (°C)")
    ax2.plot(monthly["month"], monthly["rh_min_mean"], color="#2b8cbe", marker="s", lw=1.8, label="Avg Daily Min RH (%)")
    ax2.set_ylabel("Temp (°C) / Min RH (%)")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.5)
    ax1.set_title("Monthly Wildfire Seasonality vs Temperature & Humidity (Ooty, 2024–2025)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "05_monthly_seasonality.png", dpi=160)
    plt.close(fig)
    return monthly


def _plot_frp_analysis(ev: pd.DataFrame, figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ev_plot = ev.sort_values("datetime_ist").copy()
    ev_plot["label"] = ev_plot["detection_id"] + " (" + ev_plot["date_ist"].str[5:] + ")"
    colors = [CONF_COLORS.get(c, "#888888") for c in ev_plot["confidence_level"]]

    axes[0].barh(ev_plot["label"], ev_plot["frp"], color=colors, edgecolor="black", linewidth=0.5)
    axes[0].set_xlabel("Fire Radiative Power — FRP (MW)")
    axes[0].set_title("FRP by Detection (colored by Confidence)", fontsize=10.5, fontweight="bold")
    axes[0].legend(
        handles=[Patch(color=v, label=k.title()) for k, v in CONF_COLORS.items()],
        title="Confidence", loc="lower right", fontsize=8,
    )

    for label, grp in ev_plot.groupby("sensor_label"):
        axes[1].scatter(
            grp["brightness_diff_k"], grp["frp"],
            s=80, marker=MARKER_MAP.get(label, "o"),
            label=label, edgecolor="black", linewidth=0.6,
        )
    for _, r in ev_plot.iterrows():
        axes[1].annotate(r["detection_id"], (r["brightness_diff_k"], r["frp"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
    axes[1].set_xlabel("Brightness − T31 (K)")
    axes[1].set_ylabel("FRP (MW)")
    axes[1].set_title("FRP vs Thermal Anomaly by Sensor", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "06_frp_brightness_analysis.png", dpi=160)
    plt.close(fig)


def _write_interactive_map(ev: pd.DataFrame, station_meta: dict, maps_dir: Path) -> None:
    markers = [
        {
            "id": r["detection_id"],
            "ep": int(r["fire_episode_id"]),
            "lat": float(r["latitude"]),
            "lon": float(r["longitude"]),
            "sensor": r["sensor_label"],
            "dt_ist": str(r["datetime_ist"]),
            "dt_utc": str(r["datetime_utc"]),
            "frp": float(r["frp"]),
            "bright": float(r["brightness"]),
            "t31": float(r["bright_t31"]),
            "bdiff": float(r["brightness_diff_k"]),
            "conf": r["confidence_level"],
            "temp": float(r["temp_c"]),
            "rh": float(r["rh_pct"]),
            "wind": float(r["wind_speed_kmh"]),
            "soil": float(r["soil_moisture"]),
            "sat_flag": bool(r["is_saturated"]),
        }
        for _, r in ev.iterrows()
    ]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>AgniShield — Ooty Fire Hotspots Map</title>
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; }}
    #map {{ height: 100vh; width: 100vw; }}
    .legend {{ background: #fff; padding: 10px 14px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.2); font-size: 12px; line-height: 1.6; }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
  </style>
</head>
<body>
  <div id="map"></div>
  <script>
    const station = [{station_meta["latitude"]}, {station_meta["longitude"]}];
    const points = {json.dumps(markers)};
    const map = L.map("map").setView(station, 13);
    L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
      maxZoom: 18, attribution: "&copy; OpenStreetMap contributors"
    }}).addTo(map);
    const confColor = {{ low: "#fecc5c", nominal: "#fd8d3c", high: "#bd0026" }};
    L.circleMarker(station, {{
      radius: 8, color: "#08519c", fillColor: "#3182bd", fillOpacity: 0.9, weight: 2
    }}).addTo(map).bindPopup("<b>Open-Meteo Station</b><br/>Elev: {station_meta['elevation']} m<br/>{station_meta['latitude']}, {station_meta['longitude']}");
    points.forEach(p => {{
      const c = confColor[p.conf] || "#d73027";
      const r = Math.max(6, Math.sqrt(p.frp) * 3.5);
      const satNote = p.sat_flag ? "<br/><b>⚠ VIIRS 367 K Saturation</b>" : "";
      L.circleMarker([p.lat, p.lon], {{
        radius: r, color: "#222", weight: 1, fillColor: c, fillOpacity: 0.85
      }}).addTo(map).bindPopup(
        `<b>${{p.id}} (Episode E${{p.ep}})</b> — ${{p.sensor}}<br/>` +
        `IST: ${{p.dt_ist}}<br/>UTC: ${{p.dt_utc}}<br/>` +
        `FRP: <b>${{p.frp}} MW</b> | ΔT: ${{p.bdiff}} K<br/>` +
        `Brightness: ${{p.bright}} K | T31: ${{p.t31}} K<br/>` +
        `Confidence: ${{p.conf}}${{satNote}}<br/>` +
        `Weather: ${{p.temp}}°C, ${{p.rh}}% RH, ${{p.wind}} km/h wind, soil ${{p.soil}}`
      );
    }});
    const legend = L.control({{ position: "bottomright" }});
    legend.onAdd = () => {{
      const div = L.DomUtil.create("div", "legend");
      div.innerHTML =
        "<b>AgniShield Hotspots</b><br/>" +
        '<span class="dot" style="background:#bd0026"></span>High confidence<br/>' +
        '<span class="dot" style="background:#fd8d3c"></span>Nominal confidence<br/>' +
        '<span class="dot" style="background:#fecc5c"></span>Low confidence<br/>' +
        '<span class="dot" style="background:#3182bd"></span>Weather station<br/>' +
        "<i>Circle size ∝ √FRP</i>";
      return div;
    }};
    legend.addTo(map);
  </script>
</body>
</html>
"""
    (maps_dir / "ooty_fire_map.html").write_text(html, encoding="utf-8")


def generate_eda(
    ev: pd.DataFrame,
    daily: pd.DataFrame,
    station_meta: dict,
    clean_reports: dict,
    figures_dir: Path = FIGURES_DIR,
    maps_dir: Path = MAPS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    """Save 6 PNG charts, interactive HTML map, and JSON statistical summary."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    maps_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    _plot_timeline(daily, figures_dir)
    _plot_spatial_map(ev, station_meta, figures_dir)
    _plot_distributions(daily, figures_dir)
    _plot_correlation(daily, figures_dir)
    monthly = _plot_seasonality(daily, figures_dir)
    _plot_frp_analysis(ev, figures_dir)
    _write_interactive_map(ev, station_meta, maps_dir)

    fire_stats = daily[daily["fire_occurred"] == 1]
    nofire_stats = daily[daily["fire_occurred"] == 0]
    key_weather = [
        "temp_max_c", "rh_min_pct", "vpd_max_kpa", "wind_speed_max_kmh",
        "soil_moisture_mean", "rain_prev_7d_mm", "days_since_rain_1mm",
    ]
    comparison = {
        col: {
            "fire_day_mean": round(float(fire_stats[col].mean()), 3),
            "nofire_day_mean": round(float(nofire_stats[col].mean()), 3),
            "fire_day_median": round(float(fire_stats[col].median()), 3),
            "nofire_day_median": round(float(nofire_stats[col].median()), 3),
            "corr_with_fire_occurred": round(float(daily[col].corr(daily["fire_occurred"])), 3),
        }
        for col in key_weather
    }

    summary = {
        "cleaning": clean_reports,
        "integrated_counts": {
            "fire_detections": int(len(ev)),
            "unique_fire_episodes": int(ev["fire_episode_id"].nunique()),
            "distinct_fire_dates_ist": int(daily["fire_occurred"].sum()),
            "total_days": int(len(daily)),
            "non_fire_days": int((daily["fire_occurred"] == 0).sum()),
            "fire_day_rate_pct": round(100.0 * float(daily["fire_occurred"].mean()), 3),
        },
        "detections_by_sensor": ev["sensor_label"].value_counts().to_dict(),
        "detections_by_confidence": ev["confidence_level"].value_counts().to_dict(),
        "detections_by_daynight": ev["daynight"].value_counts().to_dict(),
        "detections_by_year_ist": ev["datetime_ist"].dt.year.value_counts().sort_index().to_dict(),
        "fire_days_by_year_ist": daily.groupby("year")["fire_occurred"].sum().to_dict(),
        "frp_summary_mw": {
            "min": round(float(ev["frp"].min()), 2),
            "median": round(float(ev["frp"].median()), 2),
            "mean": round(float(ev["frp"].mean()), 2),
            "max": round(float(ev["frp"].max()), 2),
            "total": round(float(ev["frp"].sum()), 2),
        },
        "fire_vs_nofire_weather": comparison,
        "monthly_fire_counts": monthly.set_index("month")["fire_detections"].to_dict(),
    }
    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
