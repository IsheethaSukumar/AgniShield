"""Engine 1 (Part B): Train XGBoost wildfire occurrence model & predict 64x64 grid risk."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from .config import (
    CLEAN_DIR,
    ENGINE1_METRICS_PATH,
    ENGINE1_MODEL_PATH,
    ENGINE1_PREDICTIONS_PATH,
    ENGINE1_SAMPLES_PATH,
    FIGURES_DIR,
    WILDFIRE_FEATURES_PATH,
)
from .engine1_grid import GRID_SIZE, latlon_to_cell

ENGINE1_FEATURES = [
    "elevation_m", "slope_deg", "aspect_deg",
    "vegetation_density", "ndvi_proxy", "land_cover_code",
    "temp_max_c", "rh_min_pct", "wind_speed_max_kmh",
    "precip_sum_mm", "soil_moisture_mean", "vpd_max_kpa", "month",
    "hist_fire_freq_30d", "hist_fire_freq_all",
]


def prob_to_risk_category(prob: float, thresholds: dict[str, float]) -> str:
    if prob >= thresholds["extreme"]:
        return "Extreme"
    if prob >= thresholds["high"]:
        return "High"
    if prob >= thresholds["medium"]:
        return "Medium"
    return "Low"


def train_and_predict_engine1(
    grid: pd.DataFrame,
    samples_path: Path = ENGINE1_SAMPLES_PATH,
    features_path: Path = WILDFIRE_FEATURES_PATH,
    firms_path: Path = CLEAN_DIR / "firms_cleaned.csv",
    model_path: Path = ENGINE1_MODEL_PATH,
    metrics_path: Path = ENGINE1_METRICS_PATH,
    pred_path: Path = ENGINE1_PREDICTIONS_PATH,
    figures_dir: Path = FIGURES_DIR,
    target_date: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    samples = pd.read_csv(samples_path)
    train_df = samples[samples["year"] == 2024].reset_index(drop=True)
    val_df = samples[samples["year"] >= 2025].reset_index(drop=True)

    X_tr, y_tr = train_df[ENGINE1_FEATURES], train_df["target_next_24h_fire"]
    X_val, y_val = val_df[ENGINE1_FEATURES], val_df["target_next_24h_fire"]

    neg_count = int((y_tr == 0).sum())
    pos_count = max(int((y_tr == 1).sum()), 1)
    scale_pos = min(neg_count / pos_count, 20.0)

    base_xgb = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        min_child_weight=5,
        reg_lambda=5.0,
        subsample=0.80,
        colsample_bytree=0.80,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        random_state=42,
    )
    base_xgb.fit(X_tr, y_tr)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    base_xgb.save_model(model_path)

    # Calibrate raw XGBoost probabilities with Platt scaling (sigmoid)
    cal_model = CalibratedClassifierCV(base_xgb, method="sigmoid", cv=3)
    cal_model.fit(X_tr, y_tr)

    val_probs = cal_model.predict_proba(X_val)[:, 1]
    prec_arr, rec_arr, thr_arr = precision_recall_curve(y_val, val_probs)
    f1_arr = (2 * prec_arr[:-1] * rec_arr[:-1]) / np.clip(prec_arr[:-1] + rec_arr[:-1], 1e-9, None)
    best_idx = int(np.argmax(f1_arr)) if len(f1_arr) else 0
    best_thr = float(thr_arr[best_idx]) if len(thr_arr) else 0.05
    q_high = float(np.quantile(val_probs, 0.92))
    q_ext = float(np.quantile(val_probs, 0.98))
    thresholds = {
        "medium": round(best_thr, 4),
        "high": round(max(q_high, best_thr * 1.5), 4),
        "extreme": round(max(q_ext, best_thr * 2.5), 4),
    }

    val_pred_bin = (val_probs >= thresholds["medium"]).astype(int)
    metrics = {
        "model": "XGBoostClassifier (Calibrated)",
        "train_rows": int(len(train_df)),
        "train_positives": int(y_tr.sum()),
        "val_rows": int(len(val_df)),
        "val_positives": int(y_val.sum()),
        "val_roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4) if y_val.nunique() > 1 else None,
        "val_pr_auc": round(float(average_precision_score(y_val, val_probs)), 4) if y_val.nunique() > 1 else None,
        "val_f1": round(float(f1_score(y_val, val_pred_bin, zero_division=0)), 4),
        "val_precision": round(float(precision_score(y_val, val_pred_bin, zero_division=0)), 4),
        "val_recall": round(float(recall_score(y_val, val_pred_bin, zero_division=0)), 4),
        "calibrated_thresholds": thresholds,
        "top_feature_importances": {
            f: round(float(imp), 4)
            for f, imp in sorted(zip(ENGINE1_FEATURES, base_xgb.feature_importances_), key=lambda x: -x[1])[:8]
        },
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Predict next-24h probability for all 4,096 grid cells on target_date (default: peak dry day 2024-04-22)
    daily = pd.read_csv(features_path)
    if target_date is None:
        target_date = "2024-04-22" if "2024-04-22" in daily["date_ist"].values else str(daily.sort_values("composite_fire_risk_score").iloc[-1]["date_ist"])
    day_row = daily[daily["date_ist"] == target_date].iloc[0]

    firms = pd.read_csv(firms_path)
    firms["row"], firms["col"] = zip(*[latlon_to_cell(la, lo) for la, lo in zip(firms["latitude"], firms["longitude"])])
    past_firms = firms[firms["date_ist"] < target_date]
    past_30d = past_firms[past_firms["date_ist"] >= (pd.to_datetime(target_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")]

    pred_grid = grid.copy()
    for col in ("temp_max_c", "rh_min_pct", "wind_speed_max_kmh", "precip_sum_mm", "soil_moisture_mean", "vpd_max_kpa", "month"):
        pred_grid[col] = float(day_row[col])
    pred_grid["hist_fire_freq_30d"] = [int(((past_30d["row"] - r).abs() + (past_30d["col"] - c).abs() <= 5).sum()) for r, c in zip(pred_grid["row"], pred_grid["col"])]
    pred_grid["hist_fire_freq_all"] = [int(((past_firms["row"] - r).abs() + (past_firms["col"] - c).abs() <= 5).sum()) for r, c in zip(pred_grid["row"], pred_grid["col"])]

    probs = cal_model.predict_proba(pred_grid[ENGINE1_FEATURES])[:, 1]
    pred_grid["target_date_ist"] = target_date
    pred_grid["predicted_probability"] = np.round(probs, 4)
    pred_grid["risk_category"] = [prob_to_risk_category(float(p), thresholds) for p in probs]

    out_cols = ["target_date_ist", "grid_id", "row", "col", "latitude", "longitude", "elevation_m", "slope_deg", "ndvi_proxy", "predicted_probability", "risk_category"]
    pred_grid[out_cols].to_csv(pred_path, index=False)

    # Save 64x64 risk heatmap
    prob_mat = pred_grid["predicted_probability"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(prob_mat, cmap="YlOrRd", vmin=0.0, vmax=max(float(probs.max()), 0.05))
    ax.scatter(firms["col"], firms["row"], c="cyan", edgecolors="black", s=45, marker="^", label="Historical FIRMS Hotspots")
    fig.colorbar(im, ax=ax, label="Next-24h Ignition Probability")
    ax.set_title(f"Engine 1 (XGBoost): 64×64 Wildfire Probability Grid ({target_date})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Grid Column (West → East, 100 m/cell)")
    ax.set_ylabel("Grid Row (North → South, 100 m/cell)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "08_engine1_grid_risk_map.png", dpi=150)
    plt.close(fig)

    metrics["prediction_date_ist"] = target_date
    metrics["risk_category_counts"] = pred_grid["risk_category"].value_counts().to_dict()
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return pred_grid, metrics
