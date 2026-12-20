"""Step 6: Feature selection, leak-free scaling, and train/test splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .config import (
    FEATURE_COLUMNS,
    MODEL_READY_DIR,
    RANDOM_STATE,
    STRATIFIED_TEST_SIZE,
    TARGET_COLUMN,
    TEST_START_YEAR,
    TRAIN_YEAR,
)


def prepare_model_datasets(daily: pd.DataFrame, out_dir: Path = MODEL_READY_DIR) -> dict:
    """Create chronological, stratified, and next-day forecast CSV splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_cols = FEATURE_COLUMNS
    target_col = TARGET_COLUMN

    train_mask = daily["year"] == TRAIN_YEAR
    test_mask = daily["year"] >= TEST_START_YEAR

    X_train = daily.loc[train_mask, feature_cols].reset_index(drop=True)
    y_train = daily.loc[train_mask, [target_col]].reset_index(drop=True)
    X_test = daily.loc[test_mask, feature_cols].reset_index(drop=True)
    y_test = daily.loc[test_mask, [target_col]].reset_index(drop=True)

    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train), columns=feature_cols)
    X_test_sc = pd.DataFrame(scaler.transform(X_test), columns=feature_cols)

    X_train.to_csv(out_dir / "X_train.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    X_test.to_csv(out_dir / "X_test.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)
    X_train_sc.to_csv(out_dir / "X_train_scaled.csv", index=False)
    X_test_sc.to_csv(out_dir / "X_test_scaled.csv", index=False)

    daily.loc[train_mask, ["date_ist", "fire_count", "total_frp"]].reset_index(drop=True).to_csv(
        out_dir / "train_meta.csv", index=False
    )
    daily.loc[test_mask, ["date_ist", "fire_count", "total_frp"]].reset_index(drop=True).to_csv(
        out_dir / "test_meta.csv", index=False
    )

    Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
        daily[feature_cols], daily[target_col],
        test_size=STRATIFIED_TEST_SIZE, random_state=RANDOM_STATE, stratify=daily[target_col],
    )
    Xs_tr.to_csv(out_dir / "X_train_strat.csv", index=False)
    ys_tr.to_frame(target_col).to_csv(out_dir / "y_train_strat.csv", index=False)
    Xs_te.to_csv(out_dir / "X_test_strat.csv", index=False)
    ys_te.to_frame(target_col).to_csv(out_dir / "y_test_strat.csv", index=False)

    next_df = daily.copy()
    next_df["target_next_day_fire"] = next_df[target_col].shift(-1)
    next_df = next_df.dropna(subset=["target_next_day_fire"]).copy()
    next_df["target_next_day_fire"] = next_df["target_next_day_fire"].astype(int)
    next_df[["date_ist"] + feature_cols + ["target_next_day_fire"]].to_csv(
        out_dir / "daily_next_day_forecast.csv", index=False
    )

    metadata = {
        "target_column": target_col,
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "chronological_split": {
            "train_period": f"{daily.loc[train_mask, 'date_ist'].min()} to {daily.loc[train_mask, 'date_ist'].max()}",
            "test_period": f"{daily.loc[test_mask, 'date_ist'].min()} to {daily.loc[test_mask, 'date_ist'].max()}",
            "train_rows": int(len(X_train)),
            "train_positives": int(y_train[target_col].sum()),
            "test_rows": int(len(X_test)),
            "test_positives": int(y_test[target_col].sum()),
        },
        "stratified_split": {
            "train_rows": int(len(Xs_tr)),
            "train_positives": int(ys_tr.sum()),
            "test_rows": int(len(Xs_te)),
            "test_positives": int(ys_te.sum()),
        },
        "class_imbalance_ratio_neg_to_pos": round(
            float((daily[target_col] == 0).sum() / max(daily[target_col].sum(), 1)), 2
        ),
        "scaler_mean": {c: round(float(m), 5) for c, m in zip(feature_cols, scaler.mean_)},
        "scaler_std": {c: round(float(s), 5) for c, s in zip(feature_cols, scaler.scale_)},
        "recommended_modeling_notes": [
            "Severe class imbalance (~10 fire days out of 732): use class_weight='balanced' and PR-AUC / F2-score / recall instead of accuracy.",
            "With very few positives, pair the chronological 2024->2025 split with TimeSeriesSplit or Leave-One-Season-Out CV.",
            "Expand FIRMS history (e.g., 2018-2025) and/or widen the Nilgiris bounding box for stronger generalization.",
        ],
    }
    (out_dir / "feature_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
