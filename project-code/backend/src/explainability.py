"""Phase 8: Explainable AI (Exact TreeSHAP attributions for Engine 1 XGBoost)."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import ENGINE1_PREDICTIONS_PATH, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, WILDFIRE_FEATURES_PATH
from .engine1_grid import build_static_grid, latlon_to_cell
from .engine1_xgboost import ENGINE1_FEATURES

SHAP_OUTPUT_PATH = REPORTS_DIR / "shap_explanations.json"

FEATURE_GROUPS = {
    "Weather": ["temp_max_c", "temp_max_7d_mean", "rh_min_pct", "rh_min_7d_mean", "wind_speed_max_kmh", "precip_sum_mm", "rain_prev_7d_mm", "consecutive_dry_days", "vpd_max_kpa", "month"],
    "Vegetation & Terrain": ["elevation_m", "slope_deg", "aspect_deg", "vegetation_density", "ndvi_proxy", "land_cover_code"],
    "Historical Fires": ["hist_fire_freq_30d", "hist_fire_freq_all", "dist_nearest_hist_fire_km"],
    "Environmental": ["soil_moisture_mean"],
}


def compute_shap_explanations(
    pred_path: Path = ENGINE1_PREDICTIONS_PATH,
    features_path: Path = WILDFIRE_FEATURES_PATH,
    out_path: Path = SHAP_OUTPUT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict:
    """Compute exact TreeSHAP values using XGBoost's native pred_contribs=True."""
    model = joblib.load(MODELS_DIR / "engine1_xgboost_v1.joblib")
    pred_df = pd.read_csv(pred_path)
    target_date = str(pred_df["target_date_ist"].iloc[0])

    daily = pd.read_csv(features_path)
    day_row = daily[daily["date_ist"] == target_date].iloc[0]
    grid = build_static_grid()

    # Rebuild feature matrix matching pred_df order
    firms = pd.read_csv(pred_path.parent / "cleaned" / "firms_cleaned.csv")
    firms["row"], firms["col"] = zip(*[latlon_to_cell(la, lo) for la, lo in zip(firms["latitude"], firms["longitude"])])
    past_firms = firms[firms["date_ist"] < target_date]
    past_30d = past_firms[past_firms["date_ist"] >= (pd.to_datetime(target_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")]

    X_grid = grid.copy()
    for col in (
        "temp_max_c", "temp_max_7d_mean", "rh_min_pct", "rh_min_7d_mean",
        "wind_speed_max_kmh", "precip_sum_mm", "rain_prev_7d_mm",
        "consecutive_dry_days", "soil_moisture_mean", "vpd_max_kpa", "month",
    ):
        X_grid[col] = float(day_row[col])
    if past_firms.empty:
        X_grid["hist_fire_freq_30d"] = 0
        X_grid["hist_fire_freq_all"] = 0
        X_grid["dist_nearest_hist_fire_km"] = 99.0
    else:
        X_grid["hist_fire_freq_30d"] = [int(((past_30d["row"] - r).abs() + (past_30d["col"] - c).abs() <= 5).sum()) for r, c in zip(X_grid["row"], X_grid["col"])]
        X_grid["hist_fire_freq_all"] = [int(((past_firms["row"] - r).abs() + (past_firms["col"] - c).abs() <= 5).sum()) for r, c in zip(X_grid["row"], X_grid["col"])]
        X_grid["dist_nearest_hist_fire_km"] = [round(float(np.hypot(past_firms["row"] - r, past_firms["col"] - c).min() * 0.1), 3) for r, c in zip(X_grid["row"], X_grid["col"])]

    dmat = xgb.DMatrix(X_grid[ENGINE1_FEATURES])
    # Exact TreeSHAP contributions: last column is bias (base value)
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    global_importance = {
        f: round(float(v), 4)
        for f, v in sorted(zip(ENGINE1_FEATURES, mean_abs_shap), key=lambda x: -x[1])
    }

    # Grouped category contributions (mean |SHAP| share %)
    total_shap = max(float(mean_abs_shap.sum()), 1e-9)
    group_shares = {}
    for gname, cols in FEATURE_GROUPS.items():
        idxs = [ENGINE1_FEATURES.index(c) for c in cols if c in ENGINE1_FEATURES]
        group_shares[gname] = round(100.0 * float(mean_abs_shap[idxs].sum()) / total_shap, 2)

    # Top 5 highest-risk cells local explanations
    top_indices = np.argsort(-pred_df["predicted_probability"].to_numpy())[:5]
    top_cell_explanations = []
    for idx in top_indices:
        row_shap = shap_vals[idx]
        top_drivers = sorted(zip(ENGINE1_FEATURES, row_shap), key=lambda x: -abs(x[1]))[:5]
        prob = float(pred_df.iloc[idx]["predicted_probability"])
        # Confidence is distance from 0.5 uncertainty boundary scaled to 0..1
        confidence = round(float(abs(prob - 0.5) * 2.0), 3)
        top_cell_explanations.append({
            "grid_id": str(pred_df.iloc[idx]["grid_id"]),
            "latitude": float(pred_df.iloc[idx]["latitude"]),
            "longitude": float(pred_df.iloc[idx]["longitude"]),
            "predicted_probability": prob,
            "risk_category": str(pred_df.iloc[idx]["risk_category"]),
            "prediction_confidence": confidence,
            "top_shap_drivers": [
                {"feature": f, "value": round(float(X_grid.iloc[idx][f]), 3), "shap_log_odds": round(float(s), 4)}
                for f, s in top_drivers
            ],
        })

    # Plot top 12 global SHAP drivers
    figures_dir.mkdir(parents=True, exist_ok=True)
    top12 = list(global_importance.items())[:12][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([k for k, _ in top12], [v for _, v in top12], color="#d95f02", edgecolor="black", lw=0.5)
    ax.set_xlabel("Mean |TreeSHAP| (log-odds impact)")
    ax.set_title(f"Engine 1 Explainability: Top Wildfire Risk Drivers ({target_date})", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(figures_dir / "11_shap_summary.png", dpi=150)
    plt.close(fig)

    report = {
        "method": "XGBoost Native Exact TreeSHAP (pred_contribs=True)",
        "scientific_caveat": (
            "TreeSHAP values quantify statistical feature contributions to the model's log-odds "
            "prediction on this dataset. They are model explanations, NOT causal evidence of physical ignition."
        ),
        "target_date_ist": target_date,
        "global_mean_abs_shap": global_importance,
        "category_contribution_pct": group_shares,
        "top_risk_cells_explained": top_cell_explanations,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
