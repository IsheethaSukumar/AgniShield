"""FastAPI backend serving AgniShield risk maps, spread simulation, SHAP, and Adaptive AI status.

Run from backend/:
    uvicorn api:app --reload --port 8000
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from src.adaptive_ai import ADAPTIVE_STATUS_PATH, REGISTRY_PATH, run_adaptive_cycle
from src.config import (
    BACKEND_ROOT,
    CLEAN_DIR,
    ENGINE1_METRICS_PATH,
    ENGINE1_PREDICTIONS_PATH,
    ENGINE2_METRICS_PATH,
    ENGINE2_PREDICTIONS_PATH,
    MODELS_DIR,
    PROJECT_CODE_ROOT,
    WILDFIRE_FEATURES_PATH,
)
from src.engine1_grid import build_static_grid
from src.engine2_spread_ml import simulate_spread_mc
from src.explainability import SHAP_OUTPUT_PATH

FRONTEND_DIR = PROJECT_CODE_ROOT / "frontend"

app = FastAPI(title="AgniShield Wildfire Intelligence API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _read_json(path: Path) -> dict:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Missing artifact: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/")
def serve_dashboard() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found")
    return FileResponse(index_path)


@app.get("/api/overview")
def get_overview() -> dict:
    e1_metrics = _read_json(ENGINE1_METRICS_PATH)
    e2_metrics = _read_json(ENGINE2_METRICS_PATH)
    adaptive = _read_json(ADAPTIVE_STATUS_PATH)
    registry = _read_json(REGISTRY_PATH)

    daily = pd.read_csv(WILDFIRE_FEATURES_PATH)
    target_date = e1_metrics.get("prediction_date_ist", str(daily["date_ist"].iloc[-1]))
    day_rows = daily[daily["date_ist"] == target_date]
    day_env = day_rows.iloc[0].to_dict() if not day_rows.empty else daily.iloc[-1].to_dict()

    risk_counts = e1_metrics.get("risk_category_counts", {})
    extreme_count = int(risk_counts.get("Extreme", 0))
    high_count = int(risk_counts.get("High", 0))
    alert_level = "CRITICAL" if extreme_count > 100 else ("ELEVATED" if high_count > 100 else "NORMAL")

    return {
        "alert_level": alert_level,
        "alert_message": f"{extreme_count} Extreme & {high_count} High-risk 100m grid cells forecast for {target_date} IST.",
        "prediction_date_ist": target_date,
        "environmental_conditions": {
            "temp_max_c": day_env.get("temp_max_c"),
            "rh_min_pct": day_env.get("rh_min_pct"),
            "wind_speed_max_kmh": day_env.get("wind_speed_max_kmh"),
            "vpd_max_kpa": day_env.get("vpd_max_kpa"),
            "soil_moisture_mean": day_env.get("soil_moisture_mean"),
            "consecutive_dry_days": day_env.get("consecutive_dry_days"),
            "fire_danger_label": day_env.get("fire_danger_label"),
        },
        "engine1_metrics": e1_metrics,
        "engine2_metrics": e2_metrics,
        "adaptive_ai": adaptive,
        "model_registry": registry,
    }


@app.get("/api/risk-grid")
def get_risk_grid() -> dict:
    if not ENGINE1_PREDICTIONS_PATH.exists():
        raise HTTPException(status_code=404, detail="Engine 1 predictions not generated yet")
    pred_df = pd.read_csv(ENGINE1_PREDICTIONS_PATH)
    firms_df = pd.read_csv(CLEAN_DIR / "firms_cleaned.csv")
    shap_data = _read_json(SHAP_OUTPUT_PATH)

    return {
        "grid_size": 64,
        "cell_size_m": 100,
        "target_date_ist": str(pred_df["target_date_ist"].iloc[0]),
        "cells": pred_df[["grid_id", "row", "col", "latitude", "longitude", "elevation_m", "slope_deg", "ndvi_proxy", "predicted_probability", "risk_category"]].to_dict(orient="records"),
        "firms_detections": firms_df[["detection_id", "latitude", "longitude", "date_ist", "sensor_label", "frp", "confidence_level"]].to_dict(orient="records"),
        "shap_explanations": shap_data,
    }


@app.get("/api/spread-simulation")
def get_spread_simulation(
    spark_row: int = 2,
    spark_col: int = 17,
    wind_shift_deg: float = 0.0,
) -> dict:
    if wind_shift_deg == 0.0 and spark_row == 2 and spark_col == 17 and ENGINE2_PREDICTIONS_PATH.exists():
        spread_df = pd.read_csv(ENGINE2_PREDICTIONS_PATH)
    else:
        model_path = MODELS_DIR / "engine2_spread_xgb_v1.joblib"
        if not model_path.exists():
            raise HTTPException(status_code=404, detail="Engine 2 model not found")
        model = joblib.load(model_path)
        grid = build_static_grid()
        r = max(0, min(63, spark_row))
        c = max(0, min(63, spark_col))
        spread_df = simulate_spread_mc(
            grid, model, spark_cell=(r, c), n_runs=15, total_ticks=144,
            wind_shift_deg=wind_shift_deg, save_outputs=False,
        )

    return {
        "simulation_type": "physics_informed_scenario_simulation",
        "disclaimer": "Scenario simulation calibrated on Ooty weather and terrain; FIRMS lacks burn-perimeter validation.",
        "spark_cell": [spark_row, spark_col],
        "wind_shift_deg": wind_shift_deg,
        "cells_prob_1h_gt_50pct": int((spread_df["prob_1h"] >= 0.5).sum()),
        "cells_prob_5h_gt_50pct": int((spread_df["prob_5h"] >= 0.5).sum()),
        "cells_prob_24h_gt_50pct": int((spread_df["prob_24h"] >= 0.5).sum()),
        "cells": spread_df[["grid_id", "row", "col", "prob_1h", "prob_5h", "prob_24h"]].to_dict(orient="records"),
    }


@app.post("/api/adaptive/run")
def trigger_adaptive_check(check_live_feeds: bool = False) -> dict:
    return run_adaptive_cycle(check_live_feeds=check_live_feeds)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
