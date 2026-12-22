"""Clean and harmonize core_reference terrain, weather_packets, and thermal_packets."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .config import DATASET_DIR

GRID_SIZE = 64


def load_clean_terrain(dataset_dir: Path = DATASET_DIR) -> pd.DataFrame:
    """Load core_reference/terrain.csv, convert ft->m, fix -999 sentinels, deduplicate 4096 cells."""
    df = pd.read_csv(dataset_dir / "core_reference" / "terrain.csv")

    # Convert feet to meters
    ft_mask = df["elevation_unit"].astype(str).str.lower() == "ft"
    df.loc[ft_mask, "elevation"] = df.loc[ft_mask, "elevation"] * 0.3048
    df["elevation_m"] = df["elevation"].astype(float)

    # Mark invalid sentinels (-999.0 or outside [0, 1]) as NaN
    df.loc[(df["fuel_density"] < 0) | (df["fuel_density"] > 1), "fuel_density"] = np.nan
    df.loc[(df["fuel_moisture"] < 0) | (df["fuel_moisture"] > 1), "fuel_moisture"] = np.nan

    # Score row completeness to pick best record when deduplicating cell_id
    df["_valid_score"] = df["fuel_density"].notna().astype(int) + df["fuel_moisture"].notna().astype(int)
    df = df.sort_values(["cell_id", "_valid_score"], ascending=[True, False])
    df = df.drop_duplicates(subset=["cell_id"], keep="first").drop(columns=["_valid_score"])

    # Impute remaining missing fuel_density / fuel_moisture by land_cover median
    df["fuel_density"] = df["fuel_density"].fillna(df.groupby("land_cover")["fuel_density"].transform("median"))
    df["fuel_moisture"] = df["fuel_moisture"].fillna(df.groupby("land_cover")["fuel_moisture"].transform("median"))
    df["fuel_density"] = df["fuel_density"].fillna(df["fuel_density"].median()).clip(0.01, 1.0)
    df["fuel_moisture"] = df["fuel_moisture"].fillna(df["fuel_moisture"].median()).clip(0.01, 1.0)

    df["cell_idx"] = df["cell_id"].str.slice(1).astype(int)
    df["row"] = df["cell_idx"] // GRID_SIZE
    df["col"] = df["cell_idx"] % GRID_SIZE
    df = df.sort_values("cell_idx").reset_index(drop=True)
    return df


def clean_weather_packets(
    scenario_id: str,
    cutoff_step: int,
    dataset_dir: Path = DATASET_DIR,
    wp_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return cleaned weather packets strictly available at <= cutoff_step (no future leakage)."""
    if wp_df is None:
        wp_df = pd.read_csv(dataset_dir / "weather_packets.csv")
    sub = wp_df[(wp_df["scenario_id"] == scenario_id) & (wp_df["available_step"] <= cutoff_step)].copy()

    # Convert km/h -> m/s
    kmh_mask = sub["speed_unit"].astype(str).str.lower() == "km/h"
    sub["wind_speed_ms"] = np.where(kmh_mask, sub["wind_speed"] / 3.6, sub["wind_speed"])

    # Filter corrupted sensor spikes (e.g. 95 m/s, 400 deg wind direction, missing values)
    valid = (
        sub["wind_speed_ms"].between(0.0, 35.0)
        & sub["wind_from_deg"].between(0.0, 360.0)
        & sub["temp_c"].between(-10.0, 55.0)
        & sub["humidity_pct"].between(1.0, 100.0)
    )
    return sub[valid].sort_values("event_step").reset_index(drop=True)


def estimate_wind_trajectory(clean_wp: pd.DataFrame, cutoff_step: int) -> dict:
    """Estimate current & shifted wind vector (u, v) at cutoff_step using recent event_step packets."""
    if clean_wp.empty:
        return {"wind_speed_ms": 5.0, "wind_from_deg": 90.0, "wind_shift_detected": False, "shift_deg": 0.0}

    # Decompose meteorological wind_from_deg into (u, v) vector
    rad = np.deg2rad(clean_wp["wind_from_deg"].to_numpy())
    ws = clean_wp["wind_speed_ms"].to_numpy()
    u = ws * np.sin(rad)
    v = ws * np.cos(rad)
    steps = clean_wp["event_step"].to_numpy()

    # Recent window (last 6 steps) vs earlier baseline window
    recent_mask = steps >= max(0, cutoff_step - 6)
    if np.any(recent_mask):
        u_rec, v_rec = float(np.median(u[recent_mask])), float(np.median(v[recent_mask]))
    else:
        # Exponential recency decay if packets are delayed
        w = np.exp(-0.25 * (cutoff_step - steps))
        u_rec = float(np.average(u, weights=w))
        v_rec = float(np.average(v, weights=w))

    cur_speed = float(np.hypot(u_rec, v_rec))
    cur_deg = float((np.rad2deg(np.arctan2(u_rec, v_rec)) + 360.0) % 360.0)

    # Detect wind shift compared to early steps (<= 18)
    early_mask = steps <= min(18, cutoff_step)
    shift_deg = 0.0
    if np.any(early_mask):
        u_early, v_early = float(np.median(u[early_mask])), float(np.median(v[early_mask]))
        early_deg = float((np.rad2deg(np.arctan2(u_early, v_early)) + 360.0) % 360.0)
        diff = (cur_deg - early_deg + 180.0) % 360.0 - 180.0
        shift_deg = round(diff, 1)

    return {
        "wind_speed_ms": round(cur_speed, 3),
        "wind_from_deg": round(cur_deg, 1),
        "wind_shift_detected": abs(shift_deg) >= 25.0,
        "shift_deg": shift_deg,
        "temp_c": round(float(clean_wp.loc[recent_mask, "temp_c"].median() if np.any(recent_mask) else clean_wp["temp_c"].median()), 2),
        "humidity_pct": round(float(clean_wp.loc[recent_mask, "humidity_pct"].median() if np.any(recent_mask) else clean_wp["humidity_pct"].median()), 2),
    }


def reconstruct_thermal_grid(
    scenario_id: str,
    cutoff_step: int,
    ignition_cell: str = "C2015",
    dataset_dir: Path = DATASET_DIR,
    tp_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct (burning_prob, affected_prob) 64x64 grids strictly from available_step <= cutoff_step."""
    if tp_df is None:
        tp_df = pd.read_csv(dataset_dir / "thermal_packets.csv")
    sub = tp_df[(tp_df["scenario_id"] == scenario_id) & (tp_df["available_step"] <= cutoff_step)].copy()

    # Harmonize pct -> fraction and filter invalid values
    pct_mask = sub["thermal_unit"].astype(str).str.lower() == "pct"
    sub["thermal_frac"] = np.where(pct_mask, sub["thermal_value"] / 100.0, sub["thermal_value"])
    sub = sub[sub["thermal_frac"].between(0.0, 1.0) & sub["quality_hint"].between(0.05, 1.0)].copy()

    sub["cell_idx"] = sub["cell_id"].str.slice(1).astype(int)
    # Sensor reliability weights discovered on CAL01: GROUND_A & DRONE_A > SAT_A > DRONE_B
    src_weight = {"GROUND_A": 1.5, "DRONE_A": 1.3, "SAT_A": 0.7, "DRONE_B": 0.5}
    sw = sub["source_id"].map(src_weight).fillna(1.0)
    sub["w"] = sw * sub["quality_hint"] * np.exp(-0.08 * np.maximum(0, cutoff_step - sub["event_step"]))

    # Recent window (last 4 steps) estimates burning_now; all steps up to cutoff estimate affected_now
    burning_grid = np.zeros(GRID_SIZE * GRID_SIZE, dtype=float)
    affected_grid = np.zeros(GRID_SIZE * GRID_SIZE, dtype=float)

    if not sub.empty:
        # Max quality-weighted signal across history for affected_now
        max_sig = sub[sub["thermal_frac"] >= 0.15].groupby("cell_idx")["thermal_frac"].max()
        for idx, val in max_sig.items():
            affected_grid[int(idx)] = float(val)

        recent = sub[sub["event_step"] >= max(0, cutoff_step - 4)]
        if not recent.empty:
            w_sum = (recent["thermal_frac"] * recent["w"]).groupby(recent["cell_idx"]).sum()
            w_tot = recent["w"].groupby(recent["cell_idx"]).sum()
            burn_est = (w_sum / w_tot).clip(0.0, 1.0)
            for idx, val in burn_est.items():
                burning_grid[int(idx)] = float(val)
                affected_grid[int(idx)] = max(affected_grid[int(idx)], float(val))

    ig_idx = int(ignition_cell[1:])
    affected_grid[ig_idx] = max(affected_grid[ig_idx], 1.0)
    return burning_grid.reshape(GRID_SIZE, GRID_SIZE), affected_grid.reshape(GRID_SIZE, GRID_SIZE)


def compute_sensor_coverage_and_reliability(
    scenario_id: str,
    cutoff_step: int,
    dataset_dir: Path = DATASET_DIR,
    tp_df: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 64x64 sensor reliability score and observation coverage count up to cutoff_step."""
    if tp_df is None:
        tp_df = pd.read_csv(dataset_dir / "thermal_packets.csv")
    sub = tp_df[(tp_df["scenario_id"] == scenario_id) & (tp_df["available_step"] <= cutoff_step)].copy()
    sub = sub[sub["quality_hint"].between(0.05, 1.0)].copy()

    rel_grid = np.zeros(GRID_SIZE * GRID_SIZE, dtype=float)
    cov_grid = np.zeros(GRID_SIZE * GRID_SIZE, dtype=int)
    if sub.empty:
        return rel_grid.reshape(GRID_SIZE, GRID_SIZE), cov_grid.reshape(GRID_SIZE, GRID_SIZE)

    sub["cell_idx"] = sub["cell_id"].str.slice(1).astype(int)
    src_weight = {"GROUND_A": 1.0, "DRONE_A": 0.9, "SAT_A": 0.65, "DRONE_B": 0.55}
    sub["eff_rel"] = sub["quality_hint"] * sub["source_id"].map(src_weight).fillna(0.7)

    counts = sub.groupby("cell_idx")["packet_id"].count()
    mean_rel = sub.groupby("cell_idx")["eff_rel"].mean()
    for idx, cnt in counts.items():
        cov_grid[int(idx)] = int(cnt)
    for idx, val in mean_rel.items():
        rel_grid[int(idx)] = float(val)

    return np.round(rel_grid.reshape(GRID_SIZE, GRID_SIZE), 3), cov_grid.reshape(GRID_SIZE, GRID_SIZE)
