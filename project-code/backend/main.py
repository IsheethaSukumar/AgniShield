"""Main runner for the AgniShield end-to-end wildfire pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from src.adaptive_ai import run_adaptive_cycle
from src.blackout_engine import run_blackout_pipeline
from src.config import RAW_DIR, WILDFIRE_FEATURES_PATH, ensure_dirs
from src.engine1_grid import build_grid_training_samples
from src.engine1_xgboost import train_and_predict_engine1
from src.engine2_spread_ml import simulate_spread_mc, train_spread_model
from src.explainability import compute_shap_explanations
from src.step1_clean_firms import clean_firms
from src.step2_clean_weather import clean_weather
from src.step3_integrate import build_integrated_datasets, engineer_hourly_weather
from src.step4_unify import build_unified_dataset
from src.step5_features import build_wildfire_features
from src.step6_eda_map import generate_eda_map_and_summary
from src.step6_eda_plots import generate_eda_plots
from src.step7_split import prepare_model_datasets

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")


def run_pipeline(data_dir: Path = RAW_DIR, skip_eda: bool = False) -> dict:
    ensure_dirs()

    print("[1/11] Cleaning FIRMS fire detections...")
    firms, firms_report = clean_firms(raw_dir=data_dir)

    print("[2/11] Cleaning Open-Meteo weather data...")
    weather, station_meta, weather_report = clean_weather(raw_dir=data_dir)

    print("[3/11] Integrating fire + weather on IST time...")
    weather_hr = engineer_hourly_weather(weather)
    ev_integ, hourly, daily = build_integrated_datasets(firms, weather_hr, station_meta)

    print("[4/11] Building unified_wildfire_dataset.csv...")
    unified = build_unified_dataset(ev_integ, hourly, daily)

    print("[5/11] Engineering leak-free wildfire_features.csv...")
    features_df = build_wildfire_features(unified, ev_integ, station_meta)

    if not skip_eda:
        print("[6/11] Generating EDA charts, map & summary...")
        monthly = generate_eda_plots(ev_integ, daily, station_meta)
        generate_eda_map_and_summary(ev_integ, daily, monthly, station_meta, {"firms": firms_report, "weather": weather_report})
    else:
        print("[6/11] Skipped EDA (--skip-eda).")

    print("[7/11] Creating 80/20 train/test splits...")
    split_meta = prepare_model_datasets(WILDFIRE_FEATURES_PATH)

    print("[8/11] Engine 1: Benchmarking & training XGBoost 64x64 predictor...")
    grid, _samples = build_grid_training_samples()
    _pred_grid, engine1_metrics = train_and_predict_engine1(grid)

    print("[9/11] Engine 2: Training CA+XGBoost spread surrogate & running 24h scenario...")
    spread_model, engine2_metrics = train_spread_model(grid)
    spread_df = simulate_spread_mc(grid, spread_model, n_runs=25, total_ticks=144)

    print("[10/11] Adaptive AI: Running drift detection & versioned model monitoring...")
    adaptive_status = run_adaptive_cycle()

    print("[11/12] Explainable AI: Computing exact TreeSHAP attributions...")
    shap_report = compute_shap_explanations()

    print("[12/12] Blackout Wind-Shift: Running ensemble & CAL01/BLIND01/BLIND02 forecasts...")
    blackout_metrics = run_blackout_pipeline()

    summary = {
        "fire_detections": int(len(ev_integ)),
        "total_days": int(len(daily)),
        "wildfire_features_shape": list(features_df.shape),
        "fire_danger_counts": features_df["fire_danger_label"].value_counts().to_dict(),
        "chronological_80_20": split_meta["chronological_80_20_split"],
        "engine1_comparison": engine1_metrics["model_comparison_holdout_2025"],
        "engine1_grid_risk_counts": engine1_metrics["risk_category_counts"],
        "engine2_spread": {
            "simulation_type": engine2_metrics["simulation_type"],
            "test_r2_vs_physics": engine2_metrics["test_r2_vs_physics"],
            "test_rmse": engine2_metrics["test_rmse"],
            "cells_prob_24h_gt_50pct": int((spread_df["prob_24h"] >= 0.5).sum()),
        },
        "adaptive_ai": {
            "production_version": adaptive_status["production_version"],
            "drift_detected": adaptive_status["feature_drift"]["overall_drift_detected"],
            "retrain_decision": adaptive_status["retrain_decision"],
        },
        "shap_category_pct": shap_report["category_contribution_pct"],
        "blackout_wind_shift": {
            "transition_ensemble_roc_auc": blackout_metrics["transition_ensemble_metrics"]["ensemble_roc_auc"],
            "transition_ensemble_pr_auc": blackout_metrics["transition_ensemble_metrics"]["ensemble_pr_auc"],
            "cal01_mean_roc_auc_6": blackout_metrics["cal01_mean_roc_auc_6"],
            "cal01_mean_pr_auc_6": blackout_metrics["cal01_mean_pr_auc_6"],
        },
    }
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgniShield wildfire prediction & simulation pipeline")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--skip-eda", action="store_true")
    args = parser.parse_args()
    run_pipeline(data_dir=args.data_dir, skip_eda=args.skip_eda)
