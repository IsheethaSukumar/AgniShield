"""Main runner for the AgniShield preprocessing pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import RAW_DIR, WILDFIRE_FEATURES_PATH, ensure_dirs
from src.engine1_grid import build_grid_training_samples
from src.engine1_xgboost import train_and_predict_engine1
from src.engine2_spread_ml import simulate_spread_mc, train_spread_model
from src.step1_clean_firms import clean_firms
from src.step2_clean_weather import clean_weather
from src.step3_integrate import build_integrated_datasets, engineer_hourly_weather
from src.step4_unify import build_unified_dataset
from src.step5_features import build_wildfire_features
from src.step6_eda_map import generate_eda_map_and_summary
from src.step6_eda_plots import generate_eda_plots
from src.step7_split import prepare_model_datasets


def run_pipeline(data_dir: Path = RAW_DIR, skip_eda: bool = False) -> dict:
    ensure_dirs()

    print("[1/7] Cleaning FIRMS fire detections...")
    firms, firms_report = clean_firms(raw_dir=data_dir)

    print("[2/7] Cleaning Open-Meteo weather data...")
    weather, station_meta, weather_report = clean_weather(raw_dir=data_dir)

    print("[3/7] Integrating fire + weather on IST time...")
    weather_hr = engineer_hourly_weather(weather)
    ev_integ, hourly, daily = build_integrated_datasets(firms, weather_hr, station_meta)

    print("[4/7] Building unified_wildfire_dataset.csv...")
    unified = build_unified_dataset(ev_integ, hourly, daily)

    print("[5/7] Engineering wildfire_features.csv & correlations...")
    features_df = build_wildfire_features(unified, ev_integ, station_meta)

    if not skip_eda:
        print("[6/7] Generating EDA charts, map & summary...")
        monthly = generate_eda_plots(ev_integ, daily, station_meta)
        generate_eda_map_and_summary(ev_integ, daily, monthly, station_meta, {"firms": firms_report, "weather": weather_report})
    else:
        print("[6/7] Skipped EDA (--skip-eda).")

    print("[7/8] Creating 80/20 train/test splits...")
    split_meta = prepare_model_datasets(WILDFIRE_FEATURES_PATH)

    print("[8/9] Engine 1: Training XGBoost 64x64 next-24h risk predictor...")
    grid, _samples = build_grid_training_samples()
    _pred_grid, engine1_metrics = train_and_predict_engine1(grid)

    print("[9/9] Engine 2: Training CA+XGBoost spread model & running 24h simulation...")
    spread_model, engine2_metrics = train_spread_model(grid)
    spread_df = simulate_spread_mc(grid, spread_model, n_runs=25, total_ticks=144)

    summary = {
        "fire_detections": int(len(ev_integ)),
        "total_days": int(len(daily)),
        "wildfire_features_shape": list(features_df.shape),
        "risk_label_counts": features_df["wildfire_risk_label"].value_counts().to_dict(),
        "chronological_80_20": split_meta["chronological_80_20_split"],
        "stratified_80_20": split_meta["stratified_80_20_split"],
        "engine1_xgboost": {
            "val_roc_auc": engine1_metrics["val_roc_auc"],
            "val_pr_auc": engine1_metrics["val_pr_auc"],
            "val_f1": engine1_metrics["val_f1"],
            "grid_risk_counts": engine1_metrics["risk_category_counts"],
        },
        "engine2_spread": {
            "test_roc_auc": engine2_metrics["test_roc_auc"],
            "test_f1": engine2_metrics["test_f1"],
            "cells_prob_24h_gt_50pct": int((spread_df["prob_24h"] >= 0.5).sum()),
        },
    }
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AgniShield preprocessing pipeline")
    parser.add_argument("--data-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--skip-eda", action="store_true")
    args = parser.parse_args()
    run_pipeline(data_dir=args.data_dir, skip_eda=args.skip_eda)
