"""Engine 1 (Part A): Build 64x64 spatial grid (100m/cell) & next-24h training samples."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .config import CLEAN_DIR, ENGINE1_SAMPLES_PATH, WILDFIRE_FEATURES_PATH

GRID_SIZE = 64
CELL_SIZE_M = 100.0
CENTER_LAT = 11.4106
CENTER_LON = 76.6930
DEG_PER_100M_LAT = 100.0 / 111320.0
DEG_PER_100M_LON = 100.0 / (111320.0 * np.cos(np.deg2rad(CENTER_LAT)))


def build_static_grid() -> pd.DataFrame:
    """Create 64x64 Ooty cells with coordinates and deterministic terrain/vegetation proxies."""
    rows, cols = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
    lat = CENTER_LAT + (GRID_SIZE / 2.0 - rows) * DEG_PER_100M_LAT
    lon = CENTER_LON + (cols - GRID_SIZE / 2.0) * DEG_PER_100M_LON

    # Deterministic Nilgiris ridge/valley DEM proxy around 2235m (SRTM raster not provided)
    x = (cols - 32) / 16.0
    y = (rows - 32) / 16.0
    elev = 2235.0 + 140.0 * np.sin(0.9 * x) * np.cos(0.8 * y) + 60.0 * np.cos(1.5 * x + y)

    dz_dy, dz_dx = np.gradient(elev, CELL_SIZE_M, CELL_SIZE_M)
    slope_deg = np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy)))
    aspect_deg = (np.rad2deg(np.arctan2(-dz_dx, dz_dy)) + 360.0) % 360.0

    veg_density = np.clip(0.75 - 0.15 * np.tanh((elev - 2260.0) / 100.0) + 0.10 * np.sin(x * 1.7 - y), 0.15, 0.95)
    ndvi_proxy = np.clip(0.25 + 0.55 * veg_density, 0.10, 0.85)
    land_cover = np.where(veg_density > 0.65, 2, np.where(veg_density > 0.40, 1, 0))

    return pd.DataFrame({
        "row": rows.ravel(),
        "col": cols.ravel(),
        "grid_id": [f"G_{r:02d}_{c:02d}" for r, c in zip(rows.ravel(), cols.ravel())],
        "latitude": np.round(lat.ravel(), 5),
        "longitude": np.round(lon.ravel(), 5),
        "elevation_m": np.round(elev.ravel(), 1),
        "slope_deg": np.round(slope_deg.ravel(), 2),
        "aspect_deg": np.round(aspect_deg.ravel(), 1),
        "vegetation_density": np.round(veg_density.ravel(), 3),
        "ndvi_proxy": np.round(ndvi_proxy.ravel(), 3),
        "land_cover_code": land_cover.ravel(),
    })


def latlon_to_cell(lat: float, lon: float) -> tuple[int, int]:
    r = int(np.clip(round(GRID_SIZE / 2.0 - (lat - CENTER_LAT) / DEG_PER_100M_LAT), 0, GRID_SIZE - 1))
    c = int(np.clip(round(GRID_SIZE / 2.0 + (lon - CENTER_LON) / DEG_PER_100M_LON), 0, GRID_SIZE - 1))
    return r, c


def build_grid_training_samples(
    features_path: Path = WILDFIRE_FEATURES_PATH,
    firms_path: Path = CLEAN_DIR / "firms_cleaned.csv",
    out_path: Path = ENGINE1_SAMPLES_PATH,
    neg_cells_per_day: int = 24,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create next-24h cell-level training samples with spatial, rolling, and certainty weights."""
    grid = build_static_grid()
    daily = pd.read_csv(features_path).sort_values("date_ist").reset_index(drop=True)
    firms = pd.read_csv(firms_path)
    firms["row"], firms["col"] = zip(*[latlon_to_cell(la, lo) for la, lo in zip(firms["latitude"], firms["longitude"])])

    fire_by_date: dict[str, set[tuple[int, int]]] = {}
    for _, r in firms.iterrows():
        rr, cc = int(r["row"]), int(r["col"])
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                nr, nc = rr + dr, cc + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    fire_by_date.setdefault(str(r["date_ist"]), set()).add((nr, nc))

    rng = np.random.default_rng(42)
    cell_lookup = grid.set_index(["row", "col"])
    samples = []

    for i in range(len(daily) - 1):
        cur = daily.iloc[i]
        next_date = str(daily.iloc[i + 1]["date_ist"])
        cur_date = str(cur["date_ist"])
        pos_cells = fire_by_date.get(next_date, set())

        past_firms = firms[firms["date_ist"] < cur_date]
        past_30d = past_firms[past_firms["date_ist"] >= (pd.to_datetime(cur_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")]

        neg_indices = rng.choice(len(grid), size=neg_cells_per_day, replace=False)
        chosen_cells = set(pos_cells) | {(int(grid.iloc[idx]["row"]), int(grid.iloc[idx]["col"])) for idx in neg_indices}

        for r, c in chosen_cells:
            cell = cell_lookup.loc[(r, c)]
            if past_firms.empty:
                hist_all, hist_30d, dist_nearest_km = 0, 0, 99.0
            else:
                manhattan = (past_firms["row"] - r).abs() + (past_firms["col"] - c).abs()
                hist_all = int((manhattan <= 5).sum())
                hist_30d = int(((past_30d["row"] - r).abs() + (past_30d["col"] - c).abs() <= 5).sum())
                euclid_cells = np.hypot(past_firms["row"] - r, past_firms["col"] - c)
                dist_nearest_km = round(float(euclid_cells.min() * 0.1), 3)

            is_pos = 1 if (r, c) in pos_cells else 0
            obs_weight = 1.0 if is_pos == 1 else float(cur["observation_certainty"])
            samples.append({
                "date_ist": cur_date,
                "year": int(pd.to_datetime(cur_date).year),
                "grid_id": cell["grid_id"],
                "row": r, "col": c,
                "elevation_m": float(cell["elevation_m"]),
                "slope_deg": float(cell["slope_deg"]),
                "aspect_deg": float(cell["aspect_deg"]),
                "vegetation_density": float(cell["vegetation_density"]),
                "ndvi_proxy": float(cell["ndvi_proxy"]),
                "land_cover_code": int(cell["land_cover_code"]),
                "temp_max_c": float(cur["temp_max_c"]),
                "temp_max_7d_mean": float(cur["temp_max_7d_mean"]),
                "rh_min_pct": float(cur["rh_min_pct"]),
                "rh_min_7d_mean": float(cur["rh_min_7d_mean"]),
                "wind_speed_max_kmh": float(cur["wind_speed_max_kmh"]),
                "precip_sum_mm": float(cur["precip_sum_mm"]),
                "rain_prev_7d_mm": float(cur["rain_prev_7d_mm"]),
                "consecutive_dry_days": float(cur["consecutive_dry_days"]),
                "soil_moisture_mean": float(cur["soil_moisture_mean"]),
                "vpd_max_kpa": float(cur["vpd_max_kpa"]),
                "month": int(cur["month"]),
                "hist_fire_freq_30d": hist_30d,
                "hist_fire_freq_all": hist_all,
                "dist_nearest_hist_fire_km": dist_nearest_km,
                "sample_weight": obs_weight,
                "target_next_24h_fire": is_pos,
            })

    samples_df = pd.DataFrame(samples)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    samples_df.to_csv(out_path, index=False)
    return grid, samples_df
