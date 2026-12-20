# AgniShield — Ooty / Nilgiris Wildfire Backend

Data cleaning, UTC→IST integration, feature engineering, EDA, and model-ready dataset preparation combining NASA FIRMS satellite hotspots with hourly Open-Meteo weather data (`11.42°N, 76.68°E`).

## Project Structure

```text
AgniShield/
├── Document/
└── project-code/
    ├── Dataset/
    │   ├── raw/                     # Raw FIRMS & Open-Meteo CSVs
    │   └── processed/
    │       ├── unified_wildfire_dataset.csv   # Single combined AI-ready dataset (732 days)
    │       ├── unified_dataset_schema.json    # Schema, class counts & top correlations
    │       ├── cleaned/                       # firms_cleaned.csv, weather_cleaned.csv
    │       ├── integrated/                    # fire_events_integrated.csv, hourly/daily fire_risk.csv
    │       └── model_ready/                   # X/y train/test splits, scaled, strat, next-day CSV
    ├── backend/
    │   ├── main.py                  # Single entry point for the pipeline
    │   ├── requirements.txt
    │   ├── README.md
    │   ├── src/                     # cleaning, features, eda, model_prep, config, utils
    │   ├── reports/                 # figures/, maps/ooty_fire_map.html, eda_summary.json
    │   ├── models/                  # Saved trained models (next stage)
    │   ├── notebooks/               # Optional notebooks
    │   └── tests/                   # Unit tests
    └── frontend/                    # Frontend application (upcoming)
```

## Setup & Run

```powershell
cd "d:\Ooty Hacks\AgniShield\project-code\backend"
pip install -r requirements.txt
python main.py
```

Optional commands:
```powershell
python main.py --skip-eda                    # skip charts/map for faster runs
python main.py --data-dir "path\to\raw"      # override raw dataset directory
python -m unittest discover -s tests -v      # run unit tests
start "reports\maps\ooty_fire_map.html"      # open interactive map in browser
```
