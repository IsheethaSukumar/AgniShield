"""Step 7: Load wildfire_features.csv and create leak-free 80/20 train/test splits."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import (
    DANGER_TARGET_COLUMN,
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

    # Exclude final row where next-24h target is unobserved
    df_valid = df.iloc[:-1].reset_index(drop=True)
    X = df_valid[WILDFIRE_MODEL_FEATURES]
    y_occ = df_valid[TARGET_COLUMN]
    y_danger = df_valid[DANGER_TARGET_COLUMN]

    # 1. Chronological 80/20 split (no future leakage)
    split_idx = int(len(df_valid) * TRAIN_SPLIT_RATIO)
    X_train, y_train = X.iloc[:split_idx].reset_index(drop=True), y_occ.iloc[:split_idx].to_frame(TARGET_COLUMN).reset_index(drop=True)
    X_test, y_test = X.iloc[split_idx:].reset_index(drop=True), y_occ.iloc[split_idx:].to_frame(TARGET_COLUMN).reset_index(drop=True)

    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=WILDFIRE_MODEL_FEATURES)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=WILDFIRE_MODEL_FEATURES)

    X_train.to_csv(out_dir / "X_train.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    X_test.to_csv(out_dir / "X_test.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)
    X_train_sc.to_csv(out_dir / "X_train_scaled.csv", index=False)
    X_test_sc.to_csv(out_dir / "X_test_scaled.csv", index=False)

    meta_cols = ["date_ist", "observation_certainty", "fire_occurred", "fire_count", "total_frp", "fire_danger_label", "target_fire_occurrence_24h"]
    df_valid.iloc[:split_idx][meta_cols].to_csv(out_dir / "train_meta.csv", index=False)
    df_valid.iloc[split_idx:][meta_cols].to_csv(out_dir / "test_meta.csv", index=False)

    # 2. Stratified 80/20 split on observed fire occurrence
    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X, y_occ, test_size=TEST_SPLIT_RATIO, random_state=RANDOM_STATE, stratify=y_occ)
    Xs_tr.to_csv(out_dir / "X_train_strat.csv", index=False)
    ys_tr.to_frame(TARGET_COLUMN).to_csv(out_dir / "y_train_strat.csv", index=False)
    Xs_te.to_csv(out_dir / "X_test_strat.csv", index=False)
    ys_te.to_frame(TARGET_COLUMN).to_csv(out_dir / "y_test_strat.csv", index=False)

    test_pos = int(y_test[TARGET_COLUMN].sum())
    test_high_danger = int((y_danger.iloc[split_idx:] == 2).sum())
    metadata = {
        "source_features_file": str(features_path),
        "occurrence_target": TARGET_COLUMN,
        "danger_target": DANGER_TARGET_COLUMN,
        "feature_columns": WILDFIRE_MODEL_FEATURES,
        "n_features": len(WILDFIRE_MODEL_FEATURES),
        "chronological_80_20_split": {
            "train_period": f"{df_valid.iloc[0]['date_ist']} to {df_valid.iloc[split_idx - 1]['date_ist']}",
            "test_period": f"{df_valid.iloc[split_idx]['date_ist']} to {df_valid.iloc[-1]['date_ist']}",
            "train_rows": int(len(X_train)),
            "train_positives": int(y_train[TARGET_COLUMN].sum()),
            "test_rows": int(len(X_test)),
            "test_positives": test_pos,
            "test_high_danger_days": test_high_danger,
            "note": "Chronological 80/20 test window (Aug-Dec 2025) is outside Ooty's Feb-Apr fire season and has 0 observed fires; dry-season validation is evaluated separately in Engine 1." if test_pos == 0 else "",
        },
        "stratified_80_20_split": {
            "train_rows": int(len(Xs_tr)),
            "train_positives": int(ys_tr.sum()),
            "test_rows": int(len(Xs_te)),
            "test_positives": int(ys_te.sum()),
        },
    }
    (out_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
