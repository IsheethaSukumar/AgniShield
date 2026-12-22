"""Physics-based cellular automata wildfire spread model (offline-ready).

Integrates:
  - Terrain elevation & directional slope (uphill spreads faster)
  - Vegetation / fuel density & burn-duration fuel depletion
  - Soil moisture, relative humidity, and active suppression wetness
  - Wind speed & meteorological wind direction (with mid-sim wind shift)
  - Optional ML risk weights from Engine 1 (`engine1_grid_predictions.csv`)
    with deterministic synthetic fallback when no ML output file is available.

Scientifically honest note:
  Because NASA FIRMS provides point detections rather than burn-perimeter
  progression rasters, this model is a physics-informed scenario simulator
  designed for evaluating multi-agent containment strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from sim_config import (
    CELL_BURNED,
    CELL_BURNING,
    CELL_SUPPRESSED,
    CELL_UNBURNED,
    ML_ENGINE1_RISK_CSV,
    ML_ENGINE2_SPREAD_CSV,
    WEATHER_CLEANED_CSV,
    SimulationConfig,
    SpreadConfig,
    WeatherConfig,
)

# 8-neighbor Moore neighborhood: (dr, dc)
# Row+ is South, Col+ is East
NEIGHBORS_8: Tuple[Tuple[int, int], ...] = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)


@dataclass
class WeatherState:
    """Instantaneous weather snapshot for a simulation step."""

    step: int
    temp_c: float
    rh_pct: float
    wind_speed_kmh: float
    wind_dir_deg: float  # Meteorological FROM direction
    soil_moisture: float
    wind_shifted: bool = False
    event_label: str = ""

    @property
    def blow_to_deg(self) -> float:
        """Compass direction the wind blows TOWARD (fire downwind axis)."""
        return (self.wind_dir_deg + 180.0) % 360.0

    def to_dict(self) -> Dict[str, object]:
        return {
            "step": self.step,
            "temp_c": round(self.temp_c, 2),
            "rh_pct": round(self.rh_pct, 2),
            "wind_speed_kmh": round(self.wind_speed_kmh, 2),
            "wind_dir_from_deg": round(self.wind_dir_deg, 1),
            "wind_blow_to_deg": round(self.blow_to_deg, 1),
            "soil_moisture": round(self.soil_moisture, 4),
            "wind_shifted": self.wind_shifted,
            "event_label": self.event_label,
        }


@dataclass
class LandscapeData:
    """Static 64x64 terrain, fuel, and ML risk arrays."""

    elevation_m: np.ndarray      # (64, 64)
    slope_deg: np.ndarray        # (64, 64)
    fuel_density: np.ndarray     # (64, 64) in [0.15, 0.98]
    ndvi_proxy: np.ndarray       # (64, 64) in [0.10, 0.90]
    ml_risk_prob: np.ndarray     # (64, 64) raw or synthetic probability
    ml_risk_weight: np.ndarray   # (64, 64) normalized spread multiplier centered ~1.0
    ml_risk_source: str          # Provenance description
    ml_target_date: str
    ml_spread_prior: Optional[np.ndarray] = None  # Optional Engine 2 prob_5h layer


def _build_synthetic_landscape(grid_size: int, cell_size_m: float) -> LandscapeData:
    """Deterministic Nilgiris-like ridge/valley terrain and risk fallback."""
    rows, cols = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="ij")
    x = (cols - grid_size / 2.0) / (grid_size / 4.0)
    y = (rows - grid_size / 2.0) / (grid_size / 4.0)

    elev = (
        2235.0
        + 140.0 * np.sin(0.9 * x) * np.cos(0.8 * y)
        + 60.0 * np.cos(1.5 * x + y)
    )
    dz_dy, dz_dx = np.gradient(elev, cell_size_m, cell_size_m)
    slope_deg = np.rad2deg(np.arctan(np.hypot(dz_dx, dz_dy)))

    fuel = np.clip(
        0.74 - 0.16 * np.tanh((elev - 2260.0) / 100.0) + 0.12 * np.sin(1.7 * x - y),
        0.18,
        0.95,
    )
    ndvi = np.clip(0.25 + 0.55 * fuel, 0.15, 0.85)

    # Synthetic deterministic risk score combining slope, fuel, and ridge corridors
    slope_norm = (slope_deg - slope_deg.min()) / max(slope_deg.max() - slope_deg.min(), 1e-6)
    fuel_norm = (fuel - fuel.min()) / max(fuel.max() - fuel.min(), 1e-6)
    hotspot = np.exp(-((x - 0.15) ** 2 + (y + 0.10) ** 2) / 1.4)
    synth_prob = np.clip(0.005 + 0.025 * (0.45 * fuel_norm + 0.30 * slope_norm + 0.25 * hotspot), 0.0, 1.0)
    risk_norm = (synth_prob - synth_prob.min()) / max(synth_prob.max() - synth_prob.min(), 1e-6)
    risk_weight = 0.85 + 0.50 * risk_norm

    return LandscapeData(
        elevation_m=elev.astype(np.float64),
        slope_deg=slope_deg.astype(np.float64),
        fuel_density=fuel.astype(np.float64),
        ndvi_proxy=ndvi.astype(np.float64),
        ml_risk_prob=synth_prob.astype(np.float64),
        ml_risk_weight=risk_weight.astype(np.float64),
        ml_risk_source="synthetic_fallback",
        ml_target_date="synthetic",
        ml_spread_prior=None,
    )


def load_landscape(
    config: SimulationConfig,
    ml_risk_csv: Path = ML_ENGINE1_RISK_CSV,
    ml_spread_csv: Path = ML_ENGINE2_SPREAD_CSV,
) -> LandscapeData:
    """Load 64x64 landscape and optional ML risk weights, falling back deterministically."""
    n = config.grid_size
    if not ml_risk_csv.exists():
        return _build_synthetic_landscape(n, config.cell_size_m)

    try:
        df = pd.read_csv(ml_risk_csv)
        required = {"row", "col", "elevation_m", "slope_deg", "ndvi_proxy", "predicted_probability"}
        if not required.issubset(df.columns) or len(df) != n * n:
            return _build_synthetic_landscape(n, config.cell_size_m)

        ordered = df.sort_values(["row", "col"])
        elev = ordered["elevation_m"].to_numpy(dtype=np.float64).reshape(n, n)
        slope = ordered["slope_deg"].to_numpy(dtype=np.float64).reshape(n, n)
        ndvi = np.clip(ordered["ndvi_proxy"].to_numpy(dtype=np.float64).reshape(n, n), 0.10, 0.95)

        # Invert engine1_grid.py relation: ndvi_proxy = 0.25 + 0.55 * vegetation_density
        fuel = np.clip((ndvi - 0.25) / 0.55, 0.15, 0.98)

        ml_prob = np.clip(
            ordered["predicted_probability"].to_numpy(dtype=np.float64).reshape(n, n),
            0.0,
            1.0,
        )
        # Robust percentile normalization so extreme outliers don't flatten the rest of the grid
        p05, p95 = np.percentile(ml_prob, [5, 95])
        if p95 - p05 > 1e-8:
            prob_norm = np.clip((ml_prob - p05) / (p95 - p05), 0.0, 1.0)
        else:
            prob_norm = np.full((n, n), 0.5, dtype=np.float64)

        # Optional Engine 2 spread prior blend
        spread_prior = None
        source = f"ml_engine1_csv ({ml_risk_csv.name})"
        if ml_spread_csv.exists():
            try:
                e2 = pd.read_csv(ml_spread_csv)
                if {"row", "col", "prob_5h"}.issubset(e2.columns) and len(e2) == n * n:
                    spread_prior = (
                        e2.sort_values(["row", "col"])["prob_5h"]
                        .to_numpy(dtype=np.float64)
                        .reshape(n, n)
                    )
                    source = f"ml_engine1_and_engine2_csv ({ml_risk_csv.name} + {ml_spread_csv.name})"
            except Exception:
                spread_prior = None

        risk_weight = 0.85 + 0.50 * prob_norm
        target_date = (
            str(ordered["target_date_ist"].iloc[0])
            if "target_date_ist" in ordered.columns
            else "unknown"
        )

        return LandscapeData(
            elevation_m=elev,
            slope_deg=slope,
            fuel_density=fuel,
            ndvi_proxy=ndvi,
            ml_risk_prob=ml_prob,
            ml_risk_weight=risk_weight,
            ml_risk_source=source,
            ml_target_date=target_date,
            ml_spread_prior=spread_prior,
        )
    except Exception:
        return _build_synthetic_landscape(n, config.cell_size_m)


def build_weather_schedule(
    config: SimulationConfig,
    weather_csv: Path = WEATHER_CLEANED_CSV,
) -> Tuple[List[WeatherState], str]:
    """Build deterministic step-by-step weather schedule with one mid-sim wind shift."""
    wcfg: WeatherConfig = config.weather
    shift = wcfg.wind_shift
    source = "config_default"

    hourly_rows: Optional[pd.DataFrame] = None
    if wcfg.use_weather_csv and weather_csv.exists():
        try:
            df = pd.read_csv(weather_csv)
            req = {"datetime_ist", "temp_c", "rh_pct", "wind_speed_kmh", "wind_dir_deg", "soil_moisture"}
            if req.issubset(df.columns):
                idx = df.index[df["datetime_ist"] == wcfg.start_datetime_ist].tolist()
                if idx:
                    start_i = idx[0]
                    hourly_rows = df.iloc[start_i : start_i + (config.total_steps // 6) + 3].reset_index(drop=True)
                    source = f"weather_cleaned_csv ({wcfg.start_datetime_ist} IST)"
        except Exception:
            hourly_rows = None

    schedule: List[WeatherState] = []
    for step in range(config.total_steps + 1):
        if hourly_rows is not None and not hourly_rows.empty:
            hr = min(step // 6, len(hourly_rows) - 1)
            row = hourly_rows.iloc[hr]
            temp_c = float(row["temp_c"])
            rh_pct = float(row["rh_pct"])
            # Keep daytime-like dry conditions realistic for active wildfire scenario
            wind_speed = max(float(row["wind_speed_kmh"]), 10.5)
            wind_dir = float(row["wind_dir_deg"])
            soil_m = float(row["soil_moisture"])
        else:
            temp_c = wcfg.temp_c
            rh_pct = wcfg.rh_pct
            wind_speed = wcfg.wind_speed_kmh
            wind_dir = wcfg.wind_dir_deg
            soil_m = wcfg.soil_moisture

        shifted = step >= shift.step
        label = ""
        if shifted:
            wind_dir = shift.new_wind_dir_deg
            wind_speed = shift.new_wind_speed_kmh
            if step == shift.step:
                label = shift.label

        schedule.append(
            WeatherState(
                step=step,
                temp_c=temp_c,
                rh_pct=rh_pct,
                wind_speed_kmh=wind_speed,
                wind_dir_deg=wind_dir,
                soil_moisture=soil_m,
                wind_shifted=shifted,
                event_label=label,
            )
        )
    return schedule, source


def compute_spread_prob_cube(
    landscape: LandscapeData,
    weather: WeatherState,
    config: SimulationConfig,
) -> np.ndarray:
    """Vectorized transition probability cube of shape (64, 64, 8).

    prob_cube[r, c, k] is the probability that a burning cell at (r, c)
    ignites an unburned neighbor at (r + dr, c + dc) in one 10-minute step.
    """
    scfg: SpreadConfig = config.spread
    n = config.grid_size
    elev = landscape.elevation_m
    fuel = landscape.fuel_density
    ml_w = landscape.ml_risk_weight

    # Blend ML risk modifier gently around 1.0 so physics always dominates
    ml_modifier = (1.0 - scfg.ml_weight_strength) + scfg.ml_weight_strength * ml_w

    blow_rad = np.deg2rad(weather.blow_to_deg)
    moist_damp = np.exp(-scfg.moisture_coeff * weather.soil_moisture) * np.clip(
        1.28 - weather.rh_pct / 110.0, 0.25, 1.18
    )
    temp_boost = np.clip(1.0 + 0.025 * (weather.temp_c - 18.0), 0.75, 1.45)

    rr, cc = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    prob_cube = np.zeros((n, n, len(NEIGHBORS_8)), dtype=np.float64)

    for k, (dr, dc) in enumerate(NEIGHBORS_8):
        nr = np.clip(rr + dr, 0, n - 1)
        nc = np.clip(cc + dc, 0, n - 1)

        dist_m = config.cell_size_m * (np.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
        slope_tan = np.clip((elev[nr, nc] - elev) / dist_m, -0.35, 0.35)

        # Row+ is South, Col+ is East -> compass bearing of spread vector
        spread_angle = np.arctan2(dc, -dr)
        wind_align = float(np.cos(spread_angle - blow_rad))
        wind_factor = np.exp(scfg.wind_coeff * weather.wind_speed_kmh * wind_align)

        slope_factor = np.exp(scfg.slope_coeff * slope_tan)
        fuel_factor = scfg.fuel_min_factor + scfg.fuel_scale_factor * fuel[nr, nc]
        diag_scale = scfg.diag_scale if (dr != 0 and dc != 0) else 1.0

        p = (
            scfg.base_spread_prob
            * wind_factor
            * slope_factor
            * fuel_factor
            * moist_damp
            * temp_boost
            * ml_modifier[nr, nc]
            * diag_scale
        )
        prob_cube[:, :, k] = np.clip(p, scfg.min_prob, scfg.max_prob)

    return prob_cube


def create_initial_state(
    config: SimulationConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create identical initial (grid, burn_age, wetness) arrays."""
    n = config.grid_size
    grid = np.full((n, n), CELL_UNBURNED, dtype=np.int32)
    burn_age = np.zeros((n, n), dtype=np.int32)
    wetness = np.zeros((n, n), dtype=np.float64)

    sr, sc = config.initial_spark
    rad = config.initial_spark_radius
    for dr in range(-rad, rad + 1):
        for dc in range(-rad, rad + 1):
            if abs(dr) + abs(dc) <= rad:  # Diamond / cross ignition cluster
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < n and 0 <= nc < n:
                    grid[nr, nc] = CELL_BURNING
                    burn_age[nr, nc] = 1
    return grid, burn_age, wetness


def step_fire_spread(
    grid: np.ndarray,
    burn_age: np.ndarray,
    wetness: np.ndarray,
    landscape: LandscapeData,
    weather: WeatherState,
    config: SimulationConfig,
    step: int,
    prob_cube: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Advance wildfire CA by one 10-minute step using step-seeded common random numbers.

    Using a step-local RNG seeded by `(config.random_seed, step)` ensures
    Scenario A and Scenario B face identical stochastic ignition rolls on every
    untouched cell (variance reduction via Common Random Numbers).
    """
    n = config.grid_size
    scfg = config.spread
    if prob_cube is None:
        prob_cube = compute_spread_prob_cube(landscape, weather, config)

    # Pre-draw deterministic uniform random cube for this step: (64, 64, 8)
    rng = np.random.default_rng(config.random_seed * 100_003 + step * 1_009)
    rand_cube = rng.random((n, n, len(NEIGHBORS_8)))

    nxt_grid = grid.copy()
    nxt_age = burn_age.copy()
    # Gradual evaporation of water/foam wetness on cells over time
    nxt_wetness = np.maximum(0.0, wetness - 0.04)

    new_ignitions = 0
    burned_out = 0

    burning_r, burning_c = np.where(grid == CELL_BURNING)
    for r, c in zip(burning_r, burning_c):
        # Attempt to spread to 8 neighbors
        for k, (dr, dc) in enumerate(NEIGHBORS_8):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < n):
                continue
            target_state = grid[nr, nc]
            if target_state == CELL_BURNING or target_state == CELL_BURNED:
                continue
            if nxt_grid[nr, nc] == CELL_BURNING:
                continue

            base_p = prob_cube[r, c, k]
            # Suppressed / dampened cells strongly resist re-ignition
            if target_state == CELL_SUPPRESSED:
                eff_p = base_p * scfg.wet_barrier_factor * np.exp(-3.0 * wetness[nr, nc])
            else:
                eff_p = base_p * np.exp(-2.8 * wetness[nr, nc])

            if rand_cube[r, c, k] < eff_p:
                nxt_grid[nr, nc] = CELL_BURNING
                nxt_age[nr, nc] = 1
                new_ignitions += 1

        # Fuel depletion: burning cell eventually transitions to BURNED
        # Higher fuel density can sustain slightly longer active burning
        local_duration = scfg.burn_duration_steps + (1 if landscape.fuel_density[r, c] > 0.78 else 0)
        if burn_age[r, c] >= local_duration:
            nxt_grid[r, c] = CELL_BURNED
            nxt_age[r, c] = burn_age[r, c]
            burned_out += 1
        else:
            nxt_age[r, c] = burn_age[r, c] + 1

    # Also treat wet suppressed cells as cool firebreaks that persist
    stats = {
        "new_ignitions": new_ignitions,
        "burned_out": burned_out,
        "burning_cells": int(np.sum(nxt_grid == CELL_BURNING)),
        "burned_cells": int(np.sum(nxt_grid == CELL_BURNED)),
        "suppressed_cells": int(np.sum(nxt_grid == CELL_SUPPRESSED)),
        "unburned_cells": int(np.sum(nxt_grid == CELL_UNBURNED)),
    }
    return nxt_grid, nxt_age, nxt_wetness, stats


def compute_frontier_priority_map(
    grid: np.ndarray,
    landscape: LandscapeData,
    weather: WeatherState,
    config: SimulationConfig,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """Score active perimeter frontier cells for intelligent firefighter targeting.

    Strictly excludes already-burned (CELL_BURNED) and interior burning cells
    that have no unburned neighbors. Prioritizes active burning edge cells that:
      1. Sit downwind relative to the current live wind direction (adapts on wind shift)
      2. Threaten multiple unburned fuel neighbors
      3. Have high ML risk weight, high fuel density, and steep uphill exposure
    """
    n = config.grid_size
    burning_r, burning_c = np.where(grid == CELL_BURNING)
    priority = np.zeros((n, n), dtype=np.float64)
    frontier_cells: List[Tuple[int, int]] = []

    if len(burning_r) == 0:
        return priority, frontier_cells

    center_r = float(np.mean(burning_r))
    center_c = float(np.mean(burning_c))
    blow_rad = np.deg2rad(weather.blow_to_deg)
    wind_strength = 0.5 + weather.wind_speed_kmh / 18.0

    for r, c in zip(burning_r, burning_c):
        unburned_neighbors = 0
        fuel_threat = 0.0
        slope_threat = 0.0
        downwind_neighbor_score = 0.0

        for dr, dc in NEIGHBORS_8:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr, nc] == CELL_UNBURNED:
                unburned_neighbors += 1
                fuel_threat += landscape.fuel_density[nr, nc]
                dist_m = config.cell_size_m * (1.4142 if (dr != 0 and dc != 0) else 1.0)
                uphill = max(0.0, (landscape.elevation_m[nr, nc] - landscape.elevation_m[r, c]) / dist_m)
                slope_threat += uphill
                spread_angle = np.arctan2(dc, -dr)
                align = np.cos(spread_angle - blow_rad)
                downwind_neighbor_score += max(0.0, align)

        # Skip interior burning cells completely surrounded by burned/suppressed cells
        if unburned_neighbors == 0:
            continue

        # Macro downwind heading relative to fire centroid (ensures head-fire gets priority)
        dr_c = r - center_r
        dc_c = c - center_c
        norm_c = np.hypot(dr_c, dc_c)
        if norm_c > 0.25:
            macro_angle = np.arctan2(dc_c, -dr_c)
            macro_downwind = 0.5 * (1.0 + np.cos(macro_angle - blow_rad))
        else:
            macro_downwind = 0.5

        ml_factor = landscape.ml_risk_weight[r, c]
        score = (
            1.40 * (unburned_neighbors / 8.0)
            + 1.65 * wind_strength * macro_downwind
            + 0.70 * (downwind_neighbor_score / max(unburned_neighbors, 1))
            + 0.90 * (fuel_threat / max(unburned_neighbors, 1))
            + 1.10 * (slope_threat / max(unburned_neighbors, 1))
            + 0.85 * ml_factor
        )
        priority[r, c] = float(score)
        frontier_cells.append((int(r), int(c)))

    return priority, frontier_cells
