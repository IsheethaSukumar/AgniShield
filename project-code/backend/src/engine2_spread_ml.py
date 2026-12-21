"""Engine 2 (Part B): Train XGBoost neighbor spread model & run probabilistic CA simulation."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from .config import (
    CLEAN_DIR,
    ENGINE2_METRICS_PATH,
    ENGINE2_MODEL_PATH,
    ENGINE2_PREDICTIONS_PATH,
    FIGURES_DIR,
    MODELS_DIR,
)
from .engine1_grid import GRID_SIZE, latlon_to_cell
from .engine2_ca_physics import NEIGHBORS_8, generate_transition_dataset, grid_to_layers

SPREAD_FEATURES = [
    "wind_alignment", "wind_speed_kmh", "slope_tan",
    "vegetation_density", "ndvi_proxy", "temp_c", "rh_pct", "soil_moisture", "is_diagonal",
]


def train_spread_model(
    grid_df: pd.DataFrame,
    weather_path: Path = CLEAN_DIR / "weather_cleaned.csv",
    model_path: Path = ENGINE2_MODEL_PATH,
    metrics_path: Path = ENGINE2_METRICS_PATH,
) -> tuple[XGBRegressor, dict]:
    """Train an explainable XGBoost surrogate on Rothermel-inspired neighbor spread probabilities."""
    weather_df = pd.read_csv(weather_path)
    layers = grid_to_layers(grid_df)
    trans_df = generate_transition_dataset(layers, weather_df, n_samples=6000)

    X, y = trans_df[SPREAD_FEATURES], trans_df["spread_prob"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)

    model = XGBRegressor(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
    )
    model.fit(X_tr, y_tr)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(model_path)
    joblib.dump(model, MODELS_DIR / "engine2_spread_xgb_v1.joblib")

    preds = np.clip(model.predict(X_te), 0.01, 0.95)
    metrics = {
        "model": "XGBRegressor_CA_SpreadSurrogate",
        "simulation_type": "physics_informed_scenario_simulation",
        "validation_limitation": (
            "NASA FIRMS provides point detections without burn-perimeter progression rasters. "
            "Engine 2 is a physics-informed scenario simulation calibrated on Ooty weather and terrain, "
            "not an empirically validated real-world fire-perimeter forecast."
        ),
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "test_r2_vs_physics": round(float(r2_score(y_te, preds)), 4),
        "test_rmse": round(float(root_mean_squared_error(y_te, preds)), 4),
        "test_mae": round(float(mean_absolute_error(y_te, preds)), 4),
        "feature_importances": {
            f: round(float(imp), 4)
            for f, imp in sorted(zip(SPREAD_FEATURES, model.feature_importances_), key=lambda x: -x[1])
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


def _precompute_spread_probs(
    model: XGBRegressor,
    layers: dict[str, np.ndarray],
    temp_c: float, rh_pct: float, wind_speed_kmh: float, wind_dir_deg: float, soil_moisture: float,
) -> np.ndarray:
    """Vectorized XGBoost transition probabilities for all (r, c, 8 neighbors) -> shape (64, 64, 8)."""
    elev, veg, ndvi = layers["elevation"], layers["veg"], layers["ndvi"]
    blow_rad = np.deg2rad((wind_dir_deg + 180.0) % 360.0)

    prob_cube = np.zeros((GRID_SIZE, GRID_SIZE, 8), dtype=float)
    rr, cc = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")

    for k, (dr, dc) in enumerate(NEIGHBORS_8):
        nr = np.clip(rr + dr, 0, GRID_SIZE - 1)
        nc = np.clip(cc + dc, 0, GRID_SIZE - 1)
        dist_m = 100.0 * (1.4142 if (dr != 0 and dc != 0) else 1.0)
        wind_align = float(np.cos(np.arctan2(dc, -dr) - blow_rad))

        df_edge = pd.DataFrame({
            "wind_alignment": wind_align,
            "wind_speed_kmh": wind_speed_kmh,
            "slope_tan": ((elev[nr, nc] - elev) / dist_m).ravel(),
            "vegetation_density": veg[nr, nc].ravel(),
            "ndvi_proxy": ndvi[nr, nc].ravel(),
            "temp_c": temp_c,
            "rh_pct": rh_pct,
            "soil_moisture": soil_moisture,
            "is_diagonal": 1.0 if (dr != 0 and dc != 0) else 0.0,
        })
        raw = model.predict(df_edge[SPREAD_FEATURES])
        prob_cube[:, :, k] = np.clip(raw, 0.01, 0.95).reshape(GRID_SIZE, GRID_SIZE)
    return prob_cube


def simulate_spread_mc(
    grid_df: pd.DataFrame,
    model: XGBRegressor,
    weather_path: Path = CLEAN_DIR / "weather_cleaned.csv",
    start_ist: str = "2024-04-23 14:00:00",
    spark_cell: tuple[int, int] | None = None,
    n_runs: int = 25,
    total_ticks: int = 144,  # 144 * 10 min = 24 hours
    wind_shift_deg: float = 0.0,
    wind_shift_tick: int = 36,
    pred_path: Path = ENGINE2_PREDICTIONS_PATH,
    figures_dir: Path = FIGURES_DIR,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """Run N Monte Carlo CA rollouts with hourly Ooty weather and optional wind shift."""
    weather = pd.read_csv(weather_path)
    idx_list = weather.index[weather["datetime_ist"] == start_ist].tolist()
    start_idx = idx_list[0] if idx_list else 0
    if spark_cell is None:
        spark_cell = latlon_to_cell(11.43709, 76.68034)

    layers = grid_to_layers(grid_df)
    checkpoints = {6: "prob_1h", 30: "prob_5h", 144: "prob_24h"}
    burn_hits = {name: np.zeros((GRID_SIZE, GRID_SIZE), dtype=float) for name in checkpoints.values()}

    hourly_cubes_base = {}
    hourly_cubes_shifted = {}
    for hr in range((total_ticks // 6) + 1):
        w = weather.iloc[min(start_idx + hr, len(weather) - 1)]
        w_dir = float(w["wind_dir_deg"])
        hourly_cubes_base[hr] = _precompute_spread_probs(
            model, layers, float(w["temp_c"]), float(w["rh_pct"]),
            float(w["wind_speed_kmh"]), w_dir, float(w["soil_moisture"]),
        )
        if wind_shift_deg != 0.0:
            hourly_cubes_shifted[hr] = _precompute_spread_probs(
                model, layers, float(w["temp_c"]), float(w["rh_pct"]),
                float(w["wind_speed_kmh"]), (w_dir + wind_shift_deg) % 360.0, float(w["soil_moisture"]),
            )

    rng = np.random.default_rng(42)
    for _ in range(n_runs):
        state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)  # 0=Safe, 1=Burning, 2=Burned
        state[spark_cell] = 1
        for tick in range(1, total_ticks + 1):
            use_shifted = wind_shift_deg != 0.0 and tick >= wind_shift_tick
            prob_cube = (hourly_cubes_shifted if use_shifted else hourly_cubes_base)[tick // 6]
            nxt = state.copy()
            br, bc = np.where(state == 1)
            for r, c in zip(br, bc):
                nxt[r, c] = 2
                for k, (dr, dc) in enumerate(NEIGHBORS_8):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and state[nr, nc] == 0:
                        if rng.random() < prob_cube[r, c, k]:
                            nxt[nr, nc] = 1
            state = nxt
            if tick in checkpoints:
                burn_hits[checkpoints[tick]] += (state > 0).astype(float)

    out = grid_df[["grid_id", "row", "col", "latitude", "longitude"]].copy()
    for name, mat in burn_hits.items():
        out[name] = np.round((mat / n_runs).ravel(), 3)

    if save_outputs:
        out.to_csv(pred_path, index=False)
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, (col, title) in zip(axes, [("prob_1h", "+1 Hour (6 ticks)"), ("prob_5h", "+5 Hours (30 ticks)"), ("prob_24h", "+24 Hours (144 ticks)")]):
            im = ax.imshow(out[col].to_numpy().reshape(GRID_SIZE, GRID_SIZE), cmap="inferno", vmin=0.0, vmax=1.0)
            ax.scatter([spark_cell[1]], [spark_cell[0]], c="cyan", s=50, marker="*", label="Spark")
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Col (W→E)"); ax.set_ylabel("Row (N→S)")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, label="Burn Probability")
        fig.suptitle(f"Engine 2 (CA + XGBoost Scenario Simulation): {start_ist} IST (n={n_runs} runs)", fontsize=12, fontweight="bold")
        figures_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(figures_dir / "09_engine2_spread_map.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    return out
