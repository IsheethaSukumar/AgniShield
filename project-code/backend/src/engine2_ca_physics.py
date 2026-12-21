"""Engine 2 (Part A): 8-neighbor physics & transition feature extraction for CA spread."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine1_grid import CELL_SIZE_M, GRID_SIZE

NEIGHBORS_8 = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
]


def grid_to_layers(grid_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Convert flat 4,096-row grid DataFrame into 64x64 2D numpy arrays."""
    ordered = grid_df.sort_values(["row", "col"])
    return {
        "elevation": ordered["elevation_m"].to_numpy().reshape(GRID_SIZE, GRID_SIZE),
        "veg": ordered["vegetation_density"].to_numpy().reshape(GRID_SIZE, GRID_SIZE),
        "ndvi": ordered["ndvi_proxy"].to_numpy().reshape(GRID_SIZE, GRID_SIZE),
    }


def neighbor_transition_features(
    r: int, c: int, nr: int, nc: int,
    elev: np.ndarray, veg: np.ndarray, ndvi: np.ndarray,
    temp_c: float, rh_pct: float, wind_speed_kmh: float, wind_dir_deg: float, soil_moisture: float,
) -> dict[str, float]:
    """Compute spread features from burning cell (r, c) to neighbor (nr, nc)."""
    dr, dc = nr - r, nc - c
    # Grid row+ is South, col+ is East -> compass bearing of spread vector
    spread_angle = np.arctan2(dc, -dr)
    # Meteorological wind_dir_deg is direction wind comes FROM -> fire blows toward +180 deg
    blow_dir_rad = np.deg2rad((wind_dir_deg + 180.0) % 360.0)
    wind_align = float(np.cos(spread_angle - blow_dir_rad))

    dist_m = CELL_SIZE_M * (1.4142 if (dr != 0 and dc != 0) else 1.0)
    slope_tan = float((elev[nr, nc] - elev[r, c]) / dist_m)

    return {
        "wind_alignment": round(wind_align, 4),
        "wind_speed_kmh": float(wind_speed_kmh),
        "slope_tan": round(slope_tan, 4),
        "vegetation_density": float(veg[nr, nc]),
        "ndvi_proxy": float(ndvi[nr, nc]),
        "temp_c": float(temp_c),
        "rh_pct": float(rh_pct),
        "soil_moisture": float(soil_moisture),
        "is_diagonal": 1.0 if (dr != 0 and dc != 0) else 0.0,
    }


def physics_spread_prob(feat: dict[str, float]) -> float:
    """Rothermel-inspired baseline transition probability (used for bootstrapping & comparison)."""
    base = 0.24
    wind_factor = np.exp(0.045 * feat["wind_speed_kmh"] * feat["wind_alignment"])
    slope_factor = np.exp(1.8 * np.clip(feat["slope_tan"], -0.35, 0.35))
    fuel_factor = 0.55 + 0.85 * feat["vegetation_density"]
    moist_damp = np.exp(-2.2 * feat["soil_moisture"]) * np.clip(1.25 - feat["rh_pct"] / 110.0, 0.25, 1.15)
    temp_boost = 1.0 + 0.025 * (feat["temp_c"] - 18.0)
    diag_scale = 0.78 if feat["is_diagonal"] > 0.5 else 1.0

    prob = base * wind_factor * slope_factor * fuel_factor * moist_damp * temp_boost * diag_scale
    return float(np.clip(prob, 0.01, 0.95))


def generate_transition_dataset(layers: dict[str, np.ndarray], weather_df: pd.DataFrame, n_samples: int = 4000) -> pd.DataFrame:
    """Build neighbor-transition training pairs from real Ooty weather + terrain layers."""
    rng = np.random.default_rng(42)
    elev, veg, ndvi = layers["elevation"], layers["veg"], layers["ndvi"]
    dry_weather = weather_df[(weather_df["rh_pct"] < 65) | (weather_df["temp_c"] > 18)].reset_index(drop=True)
    if dry_weather.empty:
        dry_weather = weather_df

    rows = []
    for _ in range(n_samples):
        r = int(rng.integers(1, GRID_SIZE - 1))
        c = int(rng.integers(1, GRID_SIZE - 1))
        dr, dc = NEIGHBORS_8[int(rng.integers(0, len(NEIGHBORS_8)))]
        w = dry_weather.iloc[int(rng.integers(0, len(dry_weather)))]

        feat = neighbor_transition_features(
            r, c, r + dr, c + dc, elev, veg, ndvi,
            float(w["temp_c"]), float(w["rh_pct"]), float(w["wind_speed_kmh"]),
            float(w["wind_dir_deg"]), float(w["soil_moisture"]),
        )
        p = physics_spread_prob(feat)
        feat["spread_prob"] = round(p, 5)
        feat["caught_fire"] = int(rng.random() < p)
        rows.append(feat)
    return pd.DataFrame(rows)
