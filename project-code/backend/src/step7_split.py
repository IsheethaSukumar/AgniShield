"""Step 7: Load wildfire_features.csv and create 80/20 train/test splits."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import (
    MODEL_READY_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SPLIT_RATIO,
    TRAIN_SPLIT_RATIO,
    WILDFIRE_FEATURES_PATH,
    WILDFIRE_MODEL_FEATURES,
)


def prepare_model_datasets(features_path: Path = WILDFIRE_FEATURES_PATH, out_dir: Path = MODEL_READY_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(features_path).sort_values("date_ist").reset_index(drop=True)

    X = df[WILDFIRE_MODEL_FEATURES]
    y = df[TARGET_COLUMN]

    # 1. Time-based 80/20 split (no future leakage)
    split_idx = int(len(df) * TRAIN_SPLIT_RATIO)
    X_train, y_train = X.iloc[:split_idx].reset_index(drop=True), y.iloc[:split_idx].to_frame(TARGET_COLUMN).reset_index(drop=True)
    X_test, y_test = X.iloc[split_idx:].reset_index(drop=True), y.iloc[split_idx:].to_frame(TARGET_COLUMN).reset_index(drop=True)

    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=WILDFIRE_MODEL_FEATURES)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=WILDFIRE_MODEL_FEATURES)

    X_train.to_csv(out_dir / "X_train.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    X_test.to_csv(out_dir / "X_test.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)
    X_train_sc.to_csv(out_dir / "X_train_scaled.csv", index=False)
    X_test_sc.to_csv(out_dir / "X_test_scaled.csv", index=False)

    meta_cols = ["date_ist", "fire_occurred", "fire_count", "total_frp", "wildfire_risk_label"]
    df.iloc[:split_idx][meta_cols].to_csv(out_dir / "train_meta.csv", index=False)
    df.iloc[split_idx:][meta_cols].to_csv(out_dir / "test_meta.csv", index=False)

    # 2. Stratified 80/20 split on risk class
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X, y, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_STATE, stratify=y)
    Xs_tr.to_csv(out_dir / "X_train_strat.csv", index=False)
    ys_tr.to_frame(TARGET_COLUMN).to_csv(out_dir / "y_train_strat.csv", index=False)
    Xs_te.to_csv(out_dir / "X_test_strat.csv", index=False)
    ys_te.to_frame(TARGET_COLUMN).to_csv(out_dir / "y_test_strat.csv", index=False)

    metadata = {
        "source_features_file": str(features_path),
        "target_column": TARGET_COLUMN,
        "target_mapping": {"0": "Low Risk", "1": "Medium Risk", "2": "High Risk"},
        "feature_columns": WILDFIRE_MODEL_FEATURES,
        "n_features": len(WILDFIRE_MODEL_FEATURES),
        "chronological_80_20_split": {
            "train_period": f"{df.iloc[0]['date_ist']} to {df.iloc[split_idx - 1]['date_ist']}",
            "test_period": f"{df.iloc[split_idx]['date_ist']} to {df.iloc[-1]['date_ist']}",
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_class_counts": {str(k): int(v) for k, v in y_train[TARGET_COLUMN].value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test[TARGET_COLUMN].value_counts().sort_index().items()},
        },
        "stratified_80_20_split": {
            "train_rows": int(len(Xs_tr)),
            "test_rows": int(len(Xs_te)),
            "train_class_counts": {str(k): int(v) for k, v in ys_tr.value_counts().sort_index().items()},
            "test_class_counts": {str(k): int(v) for k, v in ys_te.value_counts().sort_index().items()},
        },
    }
    (out_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
