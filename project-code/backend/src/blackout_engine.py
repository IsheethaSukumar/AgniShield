"""Blackout Wind-Shift Engine: Particle Filter, Sensor Quarantine, Ensemble Spread & A* Containment."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from .blackout_clean import (
    GRID_SIZE,
    clean_weather_packets,
    compute_sensor_coverage_and_reliability,
    estimate_wind_trajectory,
    load_clean_terrain,
    reconstruct_thermal_grid,
)
from .blackout_pf import compute_ece, particle_filter_reconstruct, score_and_quarantine_sensors
from .config import DATASET_DIR, FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from .containment import _vectorized_ca_step, run_containment_benchmark
from .engine2_ca_physics import NEIGHBORS_8

TRANS_FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]


def train_transition_ensemble(dataset_dir: Path = DATASET_DIR) -> tuple[dict, dict]:
    """Train XGBoost + HistGradientBoosting ensemble on core_reference/historical_transitions.csv."""
    ht = pd.read_csv(dataset_dir / "core_reference" / "historical_transitions.csv")
    ht["moisture"] = ht["moisture"].fillna(ht["moisture"].median())

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, te_idx = next(splitter.split(ht, ht["ignited_next_step"], groups=ht["scenario_id"]))
    X_tr, y_tr = ht.iloc[tr_idx][TRANS_FEATURES], ht.iloc[tr_idx]["ignited_next_step"]
    X_te, y_te = ht.iloc[te_idx][TRANS_FEATURES], ht.iloc[te_idx]["ignited_next_step"]

    xgb_clf = XGBClassifier(
        n_estimators=220, max_depth=4, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.90, reg_lambda=3.0,
        eval_metric="logloss", random_state=42,
    )
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=200, max_depth=5, learning_rate=0.05, l2_regularization=2.0, random_state=42
    )
    xgb_clf.fit(X_tr, y_tr)
    hgb_clf.fit(X_tr, y_tr)

    p_xgb = xgb_clf.predict_proba(X_te)[:, 1]
    p_hgb = hgb_clf.predict_proba(X_te)[:, 1]
    p_ens = 0.5 * p_xgb + 0.5 * p_hgb

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"xgb": xgb_clf, "hgb": hgb_clf, "features": TRANS_FEATURES}
    joblib.dump(bundle, MODELS_DIR / "blackout_transition_ensemble.joblib")

    metrics = {
        "train_rows": int(len(X_tr)),
        "test_rows": int(len(X_te)),
        "positive_rate": round(float(ht["ignited_next_step"].mean()), 4),
        "xgb_roc_auc": round(float(roc_auc_score(y_te, p_xgb)), 4),
        "hgb_roc_auc": round(float(roc_auc_score(y_te, p_hgb)), 4),
        "ensemble_roc_auc": round(float(roc_auc_score(y_te, p_ens)), 4),
        "ensemble_pr_auc": round(float(average_precision_score(y_te, p_ens)), 4),
        "ensemble_f1_at_05": round(float(f1_score(y_te, (p_ens >= 0.5).astype(int))), 4),
        "ensemble_brier": round(float(brier_score_loss(y_te, p_ens)), 4),
        "ensemble_log_loss": round(float(log_loss(y_te, p_ens)), 4),
        "ensemble_ece": compute_ece(y_te.to_numpy(), p_ens),
    }
    return bundle, metrics


def _precompute_edge_probs(
    bundle: dict,
    terrain: pd.DataFrame,
    wind_speed_ms: float,
    wind_from_deg: float,
) -> np.ndarray:
    """Vectorized 8-neighbor ignition probability cube (64, 64, 8) using the trained ensemble."""
    elev = terrain["elevation_m"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    fuel = terrain["fuel_density"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    moist = terrain["fuel_moisture"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    burnable = (terrain["land_cover"].astype(str).str.lower() != "water").to_numpy().reshape(GRID_SIZE, GRID_SIZE)

    blow_rad = np.deg2rad((wind_from_deg + 180.0) % 360.0)
    rr, cc = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
    prob_cube = np.zeros((GRID_SIZE, GRID_SIZE, 8), dtype=float)

    for k, (dr, dc) in enumerate(NEIGHBORS_8):
        nr = np.clip(rr + dr, 0, GRID_SIZE - 1)
        nc = np.clip(cc + dc, 0, GRID_SIZE - 1)
        dist_m = 100.0 * (1.4142 if (dr != 0 and dc != 0) else 1.0)
        slope_deg = np.rad2deg(np.arctan((elev[nr, nc] - elev) / dist_m))
        wind_toward = wind_speed_ms * float(np.cos(np.arctan2(dc, -dr) - blow_rad))

        df_e = pd.DataFrame({
            "fuel_density": fuel[nr, nc].ravel(),
            "moisture": moist[nr, nc].ravel(),
            "slope_deg": slope_deg.ravel(),
            "wind_toward_target_ms": wind_toward,
            "distance_m": dist_m,
        })
        p = 0.5 * bundle["xgb"].predict_proba(df_e)[:, 1] + 0.5 * bundle["hgb"].predict_proba(df_e)[:, 1]
        p_mat = np.clip(p, 0.0, 1.0).reshape(GRID_SIZE, GRID_SIZE)
        p_mat[~burnable[nr, nc]] = 0.0
        prob_cube[:, :, k] = p_mat
    return prob_cube


def _mc_rollout_probs(
    burning_prob: np.ndarray,
    affected_prob: np.ndarray,
    prob_cube: np.ndarray,
    n_runs: int = 30,
    steps: int = 6,
    burn_thr: float = 0.25,
    aff_thr: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized Monte Carlo CA for +3 steps (30m), +6 steps (60m), and spatial uncertainty."""
    rng = np.random.default_rng(42)
    hits_3 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)
    hits_6 = np.zeros((GRID_SIZE, GRID_SIZE), dtype=float)

    init_burning = burning_prob >= burn_thr
    init_affected = (affected_prob >= aff_thr) | init_burning

    for _ in range(n_runs):
        state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)
        state[init_affected] = 2
        state[init_burning] = 1
        for step in range(1, steps + 1):
            state = _vectorized_ca_step(state, prob_cube, rng)
            if step == 3:
                hits_3 += ((state > 0) & (~init_affected)).astype(float)
            elif step == 6:
                hits_6 += ((state > 0) & (~init_affected)).astype(float)

    p3 = hits_3 / n_runs
    p6 = hits_6 / n_runs
    uncertainty = np.sqrt(p6 * (1.0 - p6)) * 2.0
    return p3, p6, uncertainty


def run_blackout_pipeline(dataset_dir: Path = DATASET_DIR) -> dict:
    """Run full Blackout Wind-Shift pipeline across CAL01, BLIND01, and BLIND02."""
    terrain = load_clean_terrain(dataset_dir)
    scenarios = pd.read_csv(dataset_dir / "scenario_catalog.csv")
    checkpoints = pd.read_csv(dataset_dir / "checkpoints.csv")
    wp_all = pd.read_csv(dataset_dir / "weather_packets.csv")
    tp_all = pd.read_csv(dataset_dir / "thermal_packets.csv")
    cal_truth = pd.read_csv(dataset_dir / "calibration_truth.csv")
    resources = pd.read_csv(dataset_dir / "core_reference" / "resources.csv")

    bundle, trans_metrics = train_transition_ensemble(dataset_dir)

    all_preds = []
    cal_eval = []
    scenario_summaries = []
    sensor_trust_snapshots = {}

    for _, sc in scenarios.iterrows():
        sc_id = str(sc["scenario_id"])
        ig_cell = str(sc["initial_ignition_cell"])
        sc_cuts = checkpoints[checkpoints["scenario_id"] == sc_id]["cutoff_step"].tolist()

        for cutoff in sc_cuts:
            clean_wp = clean_weather_packets(sc_id, int(cutoff), dataset_dir, wp_all)
            wind_info = estimate_wind_trajectory(clean_wp, int(cutoff))
            burn_obs, aff_obs = reconstruct_thermal_grid(sc_id, int(cutoff), ig_cell, dataset_dir, tp_all)
            rel_grid, _cov_grid = compute_sensor_coverage_and_reliability(sc_id, int(cutoff), dataset_dir, tp_all)

            tp_filt, sensor_trust = score_and_quarantine_sensors(
                sc_id, int(cutoff), burn_obs, dataset_dir, tp_all
            )
            burn_pf, aff_pf, pf_meta = particle_filter_reconstruct(
                lambda ws, wd: _precompute_edge_probs(bundle, terrain, ws, wd),
                terrain, clean_wp, ig_cell, int(cutoff), tp_filt, sensor_trust, n_particles=28,
            )
            burn_p = np.clip(0.55 * burn_pf + 0.45 * burn_obs, 0.0, 1.0)
            aff_p = np.clip(0.55 * aff_pf + 0.45 * aff_obs, 0.0, 1.0)

            prob_cube = _precompute_edge_probs(bundle, terrain, wind_info["wind_speed_ms"], wind_info["wind_from_deg"])
            p3, p6, unc = _mc_rollout_probs(burn_p, aff_p, prob_cube, n_runs=30, steps=6)

            all_preds.append(pd.DataFrame({
                "scenario_id": sc_id,
                "cutoff_step": int(cutoff),
                "cell_id": terrain["cell_id"],
                "burning_prob": np.round(burn_p.ravel(), 4),
                "affected_prob": np.round(aff_p.ravel(), 4),
                "prob_new_affected_3": np.round(p3.ravel(), 4),
                "prob_new_affected_6": np.round(p6.ravel(), 4),
                "uncertainty": np.round(unc.ravel(), 4),
                "sensor_reliability": rel_grid.ravel(),
            }))

            if sc_id == "CAL01":
                gt = cal_truth[cal_truth["cutoff_step"] == int(cutoff)].sort_values("cell_id")
                y3, y6 = gt["new_affected_3"].to_numpy(), gt["new_affected_6"].to_numpy()
                p6_flat = np.clip(p6.ravel(), 1e-5, 1.0 - 1e-5)
                cal_eval.append({
                    "cutoff_step": int(cutoff),
                    "wind_speed_ms": wind_info["wind_speed_ms"],
                    "wind_from_deg": wind_info["wind_from_deg"],
                    "wind_shift_detected": wind_info["wind_shift_detected"],
                    "roc_auc_3": round(float(roc_auc_score(y3, p3.ravel())), 4),
                    "pr_auc_3": round(float(average_precision_score(y3, p3.ravel())), 4),
                    "roc_auc_6": round(float(roc_auc_score(y6, p6.ravel())), 4),
                    "pr_auc_6": round(float(average_precision_score(y6, p6.ravel())), 4),
                    "brier_6": round(float(brier_score_loss(y6, p6_flat)), 4),
                    "log_loss_6": round(float(log_loss(y6, p6_flat)), 4),
                    "ece_6": compute_ece(y6, p6_flat),
                })

            if int(cutoff) == 42:
                sensor_trust_snapshots[sc_id] = {"sensors": sensor_trust, "particle_filter": pf_meta}
                cont = run_containment_benchmark(terrain, resources, burn_p, aff_p, prob_cube, p6, unc, steps=18, record_frames=False)
                scenario_summaries.append({
                    "scenario_id": sc_id,
                    "cutoff_step": 42,
                    "wind_info": wind_info,
                    "predicted_new_affected_6_gt_30pct": int((p6 >= 0.30).sum()),
                    "containment_comparison": cont,
                })

    preds_df = pd.concat(all_preds, ignore_index=True)
    preds_df.to_csv(PROCESSED_DIR / "blackout_predictions.csv", index=False)

    gt42 = cal_truth[cal_truth["cutoff_step"] == 42].sort_values("cell_id")["new_affected_6"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    p42 = preds_df[(preds_df["scenario_id"] == "CAL01") & (preds_df["cutoff_step"] == 42)]["prob_new_affected_6"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    ax1.imshow(gt42, cmap="Reds", vmin=0, vmax=1); ax1.set_title("CAL01 Ground Truth (+60 min, Cutoff 42)", fontweight="bold")
    im = ax2.imshow(p42, cmap="inferno", vmin=0, vmax=1); ax2.set_title("Particle Filter + Ensemble (+60 min)", fontweight="bold")
    fig.colorbar(im, ax=ax2, label="New Ignition Probability")
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "14_blackout_cal01_validation.png", dpi=150)
    plt.close(fig)

    out_metrics = {
        "transition_ensemble_metrics": trans_metrics,
        "cal01_cutoff_validation": cal_eval,
        "cal01_mean_roc_auc_6": round(float(np.mean([c["roc_auc_6"] for c in cal_eval])), 4),
        "cal01_mean_pr_auc_6": round(float(np.mean([c["pr_auc_6"] for c in cal_eval])), 4),
        "cal01_mean_brier_6": round(float(np.mean([c["brier_6"] for c in cal_eval])), 4),
        "cal01_mean_ece_6": round(float(np.mean([c["ece_6"] for c in cal_eval])), 4),
        "sensor_trust_and_pf_cutoff_42": sensor_trust_snapshots,
        "cutoff_42_wind_shift_and_containment": scenario_summaries,
        "predictions_file": str(PROCESSED_DIR / "blackout_predictions.csv"),
    }
    (REPORTS_DIR / "blackout_metrics.json").write_text(json.dumps(out_metrics, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else float(o)), encoding="utf-8")
    return out_metrics
