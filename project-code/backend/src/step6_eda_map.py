"""Step 6b: Generate interactive Leaflet hotspot map and eda_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

from .config import MAPS_DIR, REPORTS_DIR


def generate_eda_map_and_summary(
    ev: pd.DataFrame,
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    station_meta: dict,
    clean_reports: dict,
    maps_dir: Path = MAPS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    maps_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    markers = [
        {
            "id": r["detection_id"], "ep": int(r["fire_episode_id"]),
            "lat": float(r["latitude"]), "lon": float(r["longitude"]),
            "sensor": r["sensor_label"], "dt_ist": str(r["datetime_ist"]),
            "frp": float(r["frp"]), "bdiff": float(r["brightness_diff_k"]),
            "conf": r["confidence_level"], "temp": float(r["temp_c"]),
            "rh": float(r["rh_pct"]), "wind": float(r["wind_speed_kmh"]),
            "soil": float(r["soil_moisture"]), "sat_flag": bool(r["is_saturated"]),
        }
        for _, r in ev.iterrows()
    ]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" /><title>AgniShield — Ooty Fire Hotspots Map</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>body {{ margin:0; font-family:system-ui,sans-serif; }} #map {{ height:100vh; width:100vw; }}</style>
</head>
<body>
  <div id="map"></div>
  <script>
    const station = [{station_meta["latitude"]}, {station_meta["longitude"]}];
    const points = {json.dumps(markers)};
    const map = L.map("map").setView(station, 13);
    L.tileLayer("https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{ maxZoom: 18 }}).addTo(map);
    const confColor = {{ low: "#fecc5c", nominal: "#fd8d3c", high: "#bd0026" }};
    L.circleMarker(station, {{ radius: 8, color: "#08519c", fillColor: "#3182bd", fillOpacity: 0.9 }}).addTo(map).bindPopup("Open-Meteo Station");
    points.forEach(p => {{
      L.circleMarker([p.lat, p.lon], {{ radius: Math.max(6, Math.sqrt(p.frp) * 3.5), color: "#222", weight: 1, fillColor: confColor[p.conf] || "#d73027", fillOpacity: 0.85 }})
       .addTo(map)
       .bindPopup(`<b>${{p.id}} (E${{p.ep}})</b> — ${{p.sensor}}<br/>IST: ${{p.dt_ist}}<br/>FRP: ${{p.frp}} MW | ΔT: ${{p.bdiff}} K<br/>Weather: ${{p.temp}}°C, ${{p.rh}}% RH`);
    }});
  </script>
</body>
</html>"""
    (maps_dir / "ooty_fire_map.html").write_text(html, encoding="utf-8")

    fire_s, nofire_s = daily[daily["fire_occurred"] == 1], daily[daily["fire_occurred"] == 0]
    weather_cmp = {
        c: {
            "fire_day_mean": round(float(fire_s[c].mean()), 3),
            "nofire_day_mean": round(float(nofire_s[c].mean()), 3),
            "corr_with_fire_occurred": round(float(daily[c].corr(daily["fire_occurred"])), 3),
        }
        for c in ("temp_max_c", "rh_min_pct", "vpd_max_kpa", "soil_moisture_mean", "rain_prev_7d_mm", "days_since_rain_1mm")
    }

    summary = {
        "cleaning": clean_reports,
        "integrated_counts": {
            "fire_detections": int(len(ev)),
            "unique_fire_episodes": int(ev["fire_episode_id"].nunique()),
            "distinct_fire_dates_ist": int(daily["fire_occurred"].sum()),
            "total_days": int(len(daily)),
        },
        "detections_by_sensor": ev["sensor_label"].value_counts().to_dict(),
        "fire_vs_nofire_weather": weather_cmp,
        "monthly_fire_counts": monthly.set_index("month")["fire_detections"].to_dict(),
    }
    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
