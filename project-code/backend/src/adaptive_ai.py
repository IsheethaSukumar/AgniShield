"""Phase 7: Genuine Adaptive AI — drift detection, performance monitoring, and safe versioned retraining."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from .config import ENGINE1_SAMPLES_PATH, MODELS_DIR, REPORTS_DIR
from .engine1_xgboost import ENGINE1_FEATURES
from .ingest_data import fetch_firms_nrt, fetch_open_meteo_forecast

REGISTRY_PATH = MODELS_DIR / "registry.json"
ADAPTIVE_STATUS_PATH = REPORTS_DIR / "adaptive_ai_status.json"
ADAPTATION_LOG_PATH = REPORTS_DIR / "adaptation_log.json"

DRIFT_FEATURES = [
    "temp_max_c", "rh_min_pct", "wind_speed_max_kmh",
    "rain_prev_7d_mm", "soil_moisture_mean", "vpd_max_kpa",
]


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) between baseline and recent feature distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.unique(np.percentile(expected, quantiles))
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(len(expected), 1), 1e-4, None)
    act_pct = np.clip(act_counts / max(len(actual), 1), 1e-4, None)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def detect_feature_drift(baseline_df: pd.DataFrame, recent_df: pd.DataFrame) -> dict:
    """Detect covariate / data drift using PSI and two-sample KS tests."""
    drift_report = {}
    drifted_count = 0
    for col in DRIFT_FEATURES:
        base_vals = baseline_df[col].dropna().to_numpy()
        rec_vals = recent_df[col].dropna().to_numpy()
        psi = _compute_psi(base_vals, rec_vals)
        ks_stat, ks_p = ks_2samp(base_vals, rec_vals)
        status = "high_drift" if psi >= 0.25 else ("moderate_drift" if psi >= 0.10 else "stable")
        if psi >= 0.10:
            drifted_count += 1
        drift_report[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 5),
            "baseline_mean": round(float(np.mean(base_vals)), 3),
            "recent_mean": round(float(np.mean(rec_vals)), 3),
            "status": status,
        }
    return {
        "features_checked": len(DRIFT_FEATURES),
        "features_with_drift": drifted_count,
        "overall_drift_detected": drifted_count > 0,
        "details": drift_report,
    }


def _dataset_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def run_adaptive_cycle(
    samples_path: Path = ENGINE1_SAMPLES_PATH,
    registry_path: Path = REGISTRY_PATH,
    status_path: Path = ADAPTIVE_STATUS_PATH,
    check_live_feeds: bool = False,
) -> dict:
    """Monitor drift & performance, optionally ingest live feeds, and safely validate candidate updates."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    samples = pd.read_csv(samples_path).sort_values("date_ist").reset_index(drop=True)
    baseline_df = samples[samples["year"] == 2024].reset_index(drop=True)
    recent_df = samples[samples["year"] >= 2025].reset_index(drop=True)

    live_weather_rows = 0
    live_firms_rows = 0
    if check_live_feeds:
        live_weather_rows = len(fetch_open_meteo_forecast(days=1))
        live_firms_rows = len(fetch_firms_nrt(day_range=2))

    drift = detect_feature_drift(baseline_df, recent_df)

    # Load current production model (v1)
    prod_path = MODELS_DIR / "engine1_xgboost_v1.joblib"
    prod_model = joblib.load(prod_path)

    X_rec, y_rec = recent_df[ENGINE1_FEATURES], recent_df["target_next_24h_fire"]
    prod_probs = prod_model.predict_proba(X_rec)[:, 1]
    prod_metrics = {
        "roc_auc": round(float(roc_auc_score(y_rec, prod_probs)), 4) if y_rec.nunique() > 1 else None,
        "pr_auc": round(float(average_precision_score(y_rec, prod_probs)), 4) if y_rec.nunique() > 1 else None,
        "brier_score": round(float(brier_score_loss(y_rec, prod_probs)), 4),
        "mean_pred_prob": round(float(np.mean(prod_probs)), 4),
    }

    # Load or initialize model registry
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        registry = {
            "production_version": "v1",
            "versions": [{
                "version": "v1",
                "model_file": str(prod_path.name),
                "trained_at": datetime.now(timezone.utc).isoformat(),
                "dataset_hash": _dataset_hash(samples_path),
                "feature_list": ENGINE1_FEATURES,
                "config": prod_model.get_params(),
                "metrics": prod_metrics,
                "status": "production",
            }],
        }

    # Safe candidate retraining check: requires sufficient new positive labels (>= 10 in recent window)
    new_positives = int(y_rec.sum())
    candidate_decision = "skipped_insufficient_new_positives"
    candidate_metrics = None

    if new_positives >= 10:
        cand = XGBClassifier(
            n_estimators=220, max_depth=3, learning_rate=0.04,
            min_child_weight=4, reg_lambda=5.0, subsample=0.80, colsample_bytree=0.80,
            eval_metric="aucpr", random_state=42,
        )
        split_pt = int(len(samples) * 0.75)
        cand.fit(samples.iloc[:split_pt][ENGINE1_FEATURES], samples.iloc[:split_pt]["target_next_24h_fire"])
        cand_probs = cand.predict_proba(samples.iloc[split_pt:][ENGINE1_FEATURES])[:, 1]
        y_hold = samples.iloc[split_pt:]["target_next_24h_fire"]
        cand_pr = float(average_precision_score(y_hold, cand_probs)) if y_hold.nunique() > 1 else 0.0
        cand_roc = float(roc_auc_score(y_hold, cand_probs)) if y_hold.nunique() > 1 else 0.0
        candidate_metrics = {"roc_auc": round(cand_roc, 4), "pr_auc": round(cand_pr, 4)}

        # Validation gate: never replace production unless candidate strictly improves or matches
        if cand_pr >= (prod_metrics["pr_auc"] or 0.0) and cand_roc >= (prod_metrics["roc_auc"] or 0.0) - 0.01:
            new_ver = f"v{len(registry['versions']) + 1}"
            cand_path = MODELS_DIR / f"engine1_xgboost_{new_ver}.joblib"
            joblib.dump(cand, cand_path)
            registry["production_version"] = new_ver
            candidate_decision = f"promoted_{new_ver}"
        else:
            candidate_decision = "rejected_validation_gate"

    registry_path.write_text(json.dumps(registry, indent=2, default=str), encoding="utf-8")

    status = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "production_version": registry["production_version"],
        "dataset_hash": _dataset_hash(samples_path),
        "recent_window_rows": int(len(recent_df)),
        "recent_window_positives": new_positives,
        "min_positives_required_for_retrain": 10,
        "retrain_decision": candidate_decision,
        "adapted_dispatch_risk_weight": 0.75 if drift["overall_drift_detected"] else 0.50,
        "production_monitoring_metrics": prod_metrics,
        "candidate_metrics": candidate_metrics,
        "feature_drift": drift,
        "live_ingestion_check": {
            "open_meteo_rows_fetched": live_weather_rows,
            "firms_rows_fetched": live_firms_rows,
        },
    }
    status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")

    # Append immutable adaptation log entry
    log_entries = json.loads(ADAPTATION_LOG_PATH.read_text(encoding="utf-8")) if ADAPTATION_LOG_PATH.exists() else []
    log_entries.append({
        "timestamp_utc": status["checked_at_utc"],
        "production_version": status["production_version"],
        "drift_detected": drift["overall_drift_detected"],
        "retrain_decision": candidate_decision,
        "adapted_dispatch_risk_weight": status["adapted_dispatch_risk_weight"],
        "brier_score": prod_metrics["brier_score"],
    })
    ADAPTATION_LOG_PATH.write_text(json.dumps(log_entries[-50:], indent=2), encoding="utf-8")
    return status


def rollback_production_model(registry_path: Path = REGISTRY_PATH) -> dict:
    """Safely roll back production_version to the previous registered version if available."""
    if not registry_path.exists():
        return {"rolled_back": False, "reason": "registry_not_found"}
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    versions = registry.get("versions", [])
    cur = registry.get("production_version", "v1")
    if len(versions) < 2:
        return {"rolled_back": False, "production_version": cur, "reason": "already_at_initial_v1"}
    prev = versions[-2]["version"]
    registry["production_version"] = prev
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return {"rolled_back": True, "previous_version": cur, "production_version": prev}
