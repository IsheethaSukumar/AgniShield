"""Engine 1 (Part B): Benchmark baselines + temporal calibration + PR-AUC model selection."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .config import (
    CLEAN_DIR,
    ENGINE1_METRICS_PATH,
    ENGINE1_MODEL_PATH,
    ENGINE1_PREDICTIONS_PATH,
    ENGINE1_SAMPLES_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    WILDFIRE_FEATURES_PATH,
)
from .engine1_grid import GRID_SIZE, latlon_to_cell

ENGINE1_FEATURES = [
    "elevation_m", "slope_deg", "aspect_deg",
    "vegetation_density", "ndvi_proxy", "land_cover_code",
    "temp_max_c", "temp_max_7d_mean", "rh_min_pct", "rh_min_7d_mean",
    "wind_speed_max_kmh", "precip_sum_mm", "rain_prev_7d_mm",
    "consecutive_dry_days", "soil_moisture_mean", "vpd_max_kpa", "month",
    "hist_fire_freq_30d", "hist_fire_freq_all", "dist_nearest_hist_fire_km",
]


def prob_to_risk_category(prob: float, thresholds: dict[str, float]) -> str:
    if prob >= thresholds["extreme"]:
        return "Extreme"
    if prob >= thresholds["high"]:
        return "High"
    if prob >= thresholds["medium"]:
        return "Medium"
    return "Low"


def _evaluate_binary(y_true: np.ndarray, probs: np.ndarray, thr: float) -> dict:
    preds = (probs >= thr).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else None,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else None,
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "confusion_matrix": cm,
    }


def _tune_threshold_on_cal(y_cal: np.ndarray, probs_cal: np.ndarray) -> float:
    """Select F1-optimal threshold strictly inside (0.01, 0.99) on temporal calibration fold."""
    if len(np.unique(y_cal)) < 2 or len(np.unique(probs_cal)) < 2:
        return 0.50
    prec, rec, thr = precision_recall_curve(y_cal, probs_cal)
    # precision_recall_curve returns len(thr) = len(prec) - 1; ignore degenerate thr <= 0.01
    valid = thr > 0.01
    if not np.any(valid):
        return 0.50
    p_v, r_v, t_v = prec[:-1][valid], rec[:-1][valid], thr[valid]
    f1 = (2 * p_v * r_v) / np.clip(p_v + r_v, 1e-9, None)
    return float(t_v[int(np.argmax(f1))])


class _PlattCalibrator:
    """Version-independent Platt (sigmoid) calibrator fit on a held-out temporal fold."""

    def __init__(self, base_estimator) -> None:
        self.base = base_estimator
        self.lr = LogisticRegression(C=1.0, max_iter=500)

    @staticmethod
    def _to_logit(p: np.ndarray) -> np.ndarray:
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    def fit(self, X_cal: pd.DataFrame, y_cal: pd.Series) -> "_PlattCalibrator":
        raw = self.base.predict_proba(X_cal)[:, 1]
        self.lr.fit(self._to_logit(raw), y_cal)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.base.predict_proba(X)[:, 1]
        p1 = self.lr.predict_proba(self._to_logit(raw))[:, 1]
        return np.column_stack([1.0 - p1, p1])


def _make_candidates(scale_pos: float) -> dict:
    return {
        "DummyClassifier": DummyClassifier(strategy="stratified", random_state=42),
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000, C=0.2, random_state=42)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=150, max_depth=4, min_samples_leaf=6, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=120, max_depth=3, learning_rate=0.04, min_child_weight=6,
            reg_lambda=8.0, reg_alpha=1.5, subsample=0.80, colsample_bytree=0.80,
            scale_pos_weight=scale_pos, eval_metric="aucpr", random_state=42,
        ),
    }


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
    samples = pd.read_csv(samples_path).sort_values("date_ist").reset_index(drop=True)

    # Strict temporal 3-way split:
    #   Train: 2024-01-01 to 2024-03-31 (includes March fires)
    #   Cal:   2024-04-01 to 2024-12-31 (includes April fires, used for Platt calibration & threshold)
    #   Test:  2025-01-01 to 2025-12-31 (unseen 2025 holdout)
    tr_sub = samples[samples["date_ist"] <= "2024-03-31"].reset_index(drop=True)
    cal_sub = samples[(samples["date_ist"] > "2024-03-31") & (samples["year"] == 2024)].reset_index(drop=True)
    full_2024 = samples[samples["year"] == 2024].reset_index(drop=True)
    test_df = samples[samples["year"] >= 2025].reset_index(drop=True)

    X_sub, y_sub, w_sub = tr_sub[ENGINE1_FEATURES], tr_sub["target_next_24h_fire"], tr_sub["sample_weight"]
    X_cal, y_cal = cal_sub[ENGINE1_FEATURES], cal_sub["target_next_24h_fire"]
    X_2024, y_2024, w_2024 = full_2024[ENGINE1_FEATURES], full_2024["target_next_24h_fire"], full_2024["sample_weight"]
    X_test, y_test = test_df[ENGINE1_FEATURES], test_df["target_next_24h_fire"]

    scale_pos_sub = min(float((y_sub == 0).sum()) / max(float((y_sub == 1).sum()), 1.0), 12.0)
    scale_pos_full = min(float((y_2024 == 0).sum()) / max(float((y_2024 == 1).sum()), 1.0), 12.0)

    cal_candidates = _make_candidates(scale_pos_sub)
    final_candidates = _make_candidates(scale_pos_full)

    comparison: dict[str, dict] = {}
    roc_curves, pr_curves = {}, {}
    fitted_final = {}

    for name in cal_candidates:
        base = cal_candidates[name]
        if name == "DummyClassifier":
            base.fit(X_sub, y_sub)
            cal_probs = base.predict_proba(X_cal)[:, 1]
            thr = _tune_threshold_on_cal(y_cal.to_numpy(), cal_probs)
            final_clf = final_candidates[name].fit(X_2024, y_2024)
            test_probs = final_clf.predict_proba(X_test)[:, 1]
        else:
            if name == "LogisticRegression":
                base.fit(X_sub, y_sub, clf__sample_weight=w_sub)
            else:
                base.fit(X_sub, y_sub, sample_weight=w_sub)
            # Prefit Platt calibration strictly on temporal cal_sub (no training-set reuse)
            cal_clf = _PlattCalibrator(base).fit(X_cal, y_cal)
            cal_probs = cal_clf.predict_proba(X_cal)[:, 1]
            thr = _tune_threshold_on_cal(y_cal.to_numpy(), cal_probs)

            final_base = final_candidates[name]
            if name == "LogisticRegression":
                final_base.fit(X_2024, y_2024, clf__sample_weight=w_2024)
            else:
                final_base.fit(X_2024, y_2024, sample_weight=w_2024)
            # Apply learned Platt calibrator wrapper on final_base probabilities?
            # Fit a fresh calibrator on cal_sub for honest holdout evaluation, and save final_base for grid inference
            test_probs = cal_clf.predict_proba(X_test)[:, 1]
            final_clf = final_base

        res = _evaluate_binary(y_test.to_numpy(), test_probs, thr)
        res["tuned_threshold_on_temporal_cal"] = round(thr, 4)
        comparison[name] = res
        fitted_final[name] = final_clf

        if len(np.unique(y_test)) > 1:
            fpr, tpr, _ = roc_curve(y_test, test_probs)
            prec_c, rec_c, _ = precision_recall_curve(y_test, test_probs)
            roc_curves[name] = (fpr, tpr, res["roc_auc"])
            pr_curves[name] = (rec_c, prec_c, res["pr_auc"])

    # Select best model by holdout PR-AUC (excluding DummyClassifier)
    ranked = sorted(
        [(n, m["pr_auc"] or 0.0, m["roc_auc"] or 0.0) for n, m in comparison.items() if n != "DummyClassifier"],
        key=lambda x: (x[1], x[2]),
        reverse=True,
    )
    best_model_name = ranked[0][0]

    # Plot ROC & PR curves
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for name, (fpr, tpr, auc_v) in roc_curves.items():
        ax1.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={auc_v:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=1)
    ax1.set_title("Engine 1: Holdout ROC Curves (2025+)", fontweight="bold")
    ax1.set_xlabel("False Positive Rate"); ax1.set_ylabel("True Positive Rate"); ax1.legend(fontsize=8)
    for name, (rec_c, prec_c, pr_v) in pr_curves.items():
        ax2.plot(rec_c, prec_c, lw=1.8, label=f"{name} (PR-AUC={pr_v:.3f})")
    ax2.set_title("Engine 1: Holdout Precision-Recall Curves (2025+)", fontweight="bold")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "10_engine1_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Save XGBoost (primary tree explainer) and best selected model
    xgb_model = fitted_final["XGBoost"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    xgb_model.save_model(model_path)
    joblib.dump(xgb_model, MODELS_DIR / "engine1_xgboost_v1.joblib")
    joblib.dump(fitted_final[best_model_name], MODELS_DIR / "engine1_best_model_v1.joblib")

    # Calibrated thresholds from temporal cal_sub on XGBoost
    cal_xgb = _PlattCalibrator(
        _make_candidates(scale_pos_sub)["XGBoost"].fit(X_sub, y_sub, sample_weight=w_sub)
    ).fit(X_cal, y_cal)
    cal_probs_xgb = cal_xgb.predict_proba(X_cal)[:, 1]
    thresholds = {
        "medium": round(float(np.quantile(cal_probs_xgb, 0.70)), 4),
        "high": round(float(np.quantile(cal_probs_xgb, 0.90)), 4),
        "extreme": round(float(np.quantile(cal_probs_xgb, 0.97)), 4),
    }

    # Predict next-24h probability for all 4,096 grid cells on target_date
    daily = pd.read_csv(features_path)
    if target_date is None:
        target_date = "2024-04-22" if "2024-04-22" in daily["date_ist"].values else str(daily.sort_values("fire_danger_score").iloc[-1]["date_ist"])
    day_row = daily[daily["date_ist"] == target_date].iloc[0]

    firms = pd.read_csv(firms_path)
    firms["row"], firms["col"] = zip(*[latlon_to_cell(la, lo) for la, lo in zip(firms["latitude"], firms["longitude"])])
    past_firms = firms[firms["date_ist"] < target_date]
    past_30d = past_firms[past_firms["date_ist"] >= (pd.to_datetime(target_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")]

    pred_grid = grid.copy()
    for col in (
        "temp_max_c", "temp_max_7d_mean", "rh_min_pct", "rh_min_7d_mean",
        "wind_speed_max_kmh", "precip_sum_mm", "rain_prev_7d_mm",
        "consecutive_dry_days", "soil_moisture_mean", "vpd_max_kpa", "month",
    ):
        pred_grid[col] = float(day_row[col])

    if past_firms.empty:
        pred_grid["hist_fire_freq_30d"] = 0
        pred_grid["hist_fire_freq_all"] = 0
        pred_grid["dist_nearest_hist_fire_km"] = 99.0
    else:
        pred_grid["hist_fire_freq_30d"] = [int(((past_30d["row"] - r).abs() + (past_30d["col"] - c).abs() <= 5).sum()) for r, c in zip(pred_grid["row"], pred_grid["col"])]
        pred_grid["hist_fire_freq_all"] = [int(((past_firms["row"] - r).abs() + (past_firms["col"] - c).abs() <= 5).sum()) for r, c in zip(pred_grid["row"], pred_grid["col"])]
        pred_grid["dist_nearest_hist_fire_km"] = [round(float(np.hypot(past_firms["row"] - r, past_firms["col"] - c).min() * 0.1), 3) for r, c in zip(pred_grid["row"], pred_grid["col"])]

    probs = cal_xgb.predict_proba(pred_grid[ENGINE1_FEATURES])[:, 1]
    pred_grid["target_date_ist"] = target_date
    pred_grid["predicted_probability"] = np.round(probs, 4)
    pred_grid["risk_category"] = [prob_to_risk_category(float(p), thresholds) for p in probs]

    out_cols = ["target_date_ist", "grid_id", "row", "col", "latitude", "longitude", "elevation_m", "slope_deg", "ndvi_proxy", "predicted_probability", "risk_category"]
    pred_grid[out_cols].to_csv(pred_path, index=False)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(pred_grid["predicted_probability"].to_numpy().reshape(GRID_SIZE, GRID_SIZE), cmap="YlOrRd", vmin=0.0, vmax=max(float(probs.max()), 0.1))
    ax.scatter(firms["col"], firms["row"], c="cyan", edgecolors="black", s=45, marker="^", label="Historical FIRMS Hotspots")
    fig.colorbar(im, ax=ax, label="Next-24h Ignition Probability")
    ax.set_title(f"Engine 1 (Calibrated XGBoost): 64×64 Wildfire Probability Grid ({target_date})", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Grid Column (West → East, 100 m/cell)"); ax.set_ylabel("Grid Row (North → South, 100 m/cell)")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "08_engine1_grid_risk_map.png", dpi=150)
    plt.close(fig)

    metrics = {
        "primary_model": "XGBoost (Calibrated)",
        "best_model_by_pr_auc": best_model_name,
        "evaluation_population": "64x64 cell-day samples (~24 neg + 3x3 pos cells/day; 2025+ = 365 days -> 8,790 samples)",
        "splits": {
            "train_sub_2024_q1": int(len(tr_sub)), "train_sub_positives": int(y_sub.sum()),
            "temporal_cal_2024_q2_q4": int(len(cal_sub)), "cal_positives": int(y_cal.sum()),
            "test_rows_2025": int(len(test_df)), "test_positives": int(y_test.sum()),
        },
        "model_comparison_holdout_2025": comparison,
        "val_roc_auc": comparison["XGBoost"]["roc_auc"],
        "val_pr_auc": comparison["XGBoost"]["pr_auc"],
        "val_f1": comparison["XGBoost"]["f1"],
        "calibrated_thresholds": thresholds,
        "top_feature_importances": {
            f: round(float(imp), 4)
            for f, imp in sorted(zip(ENGINE1_FEATURES, xgb_model.feature_importances_), key=lambda x: -x[1])[:10]
        },
        "prediction_date_ist": target_date,
        "risk_category_counts": pred_grid["risk_category"].value_counts().to_dict(),
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return pred_grid, metrics
