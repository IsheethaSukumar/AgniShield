"""Single entry point for the AgniShield preprocessing pipeline.

Usage:
    python main.py
    python main.py --skip-eda
    python main.py --data-dir "path/to/Dataset"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cleaning import clean_firms, clean_weather
from src.config import DATA_DIR, RAW_DIR, REPORTS_DIR, ensure_dirs
from src.eda import generate_eda
from src.features import build_integrated_datasets, engineer_hourly_weather
from src.model_prep import prepare_model_datasets


def run_pipeline(data_dir: Path = RAW_DIR, skip_eda: bool = False) -> dict:
    """Execute all 6 preprocessing stages end-to-end."""
    ensure_dirs()

    print(f"Raw data source: {data_dir}")
    print("[1-2/6] Inspecting and cleaning datasets...")
    firms, firms_report = clean_firms(raw_dir=data_dir)
    weather, station_meta, weather_report = clean_weather(raw_dir=data_dir)
    clean_reports = {"firms": firms_report, "weather": weather_report}

    print("[3-4/6] Integrating UTC->IST & engineering features...")
    weather_hr = engineer_hourly_weather(weather)
    ev_integ, _hourly, daily = build_integrated_datasets(firms, weather_hr, station_meta)

    eda_summary = None
    if not skip_eda:
        print("[5/6] Generating EDA charts, interactive map, and summary...")
        eda_summary = generate_eda(ev_integ, daily, station_meta, clean_reports)
    else:
        print("[5/6] Skipped EDA (--skip-eda).")

    print("[6/6] Preparing train/test model datasets...")
    model_meta = prepare_model_datasets(daily)

    summary = {
        "fire_detections": int(len(ev_integ)),
        "unique_fire_episodes": int(ev_integ["fire_episode_id"].nunique()),
        "total_days": int(len(daily)),
        "fire_days": int(daily["fire_occurred"].sum()),
        "chronological_split": model_meta["chronological_split"],
        "stratified_split": model_meta["stratified_split"],
        "filename_mismatches": firms_report["filename_mismatches"],
        "saturated_detections": firms_report["saturated_detections"],
        "data_dir": str(DATA_DIR),
        "reports_dir": str(REPORTS_DIR),
    }
    if eda_summary is not None:
        summary["detections_by_sensor"] = eda_summary["detections_by_sensor"]

    print("\n=== PIPELINE COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="AgniShield wildfire preprocessing pipeline.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DIR,
        help="Directory containing NASA FIRMS and Open-Meteo weather CSV files.",
    )
    parser.add_argument(
        "--skip-eda",
        action="store_true",
        help="Skip generating figures, map, and EDA summary JSON.",
    )
    args = parser.parse_args()
    run_pipeline(data_dir=args.data_dir, skip_eda=args.skip_eda)


if __name__ == "__main__":
    main()
