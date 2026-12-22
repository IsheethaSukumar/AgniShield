"""Particle-filter hidden fire-state reconstruction & sensor reliability quarantine."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .blackout_clean import GRID_SIZE, estimate_wind_trajectory
from .config import DATASET_DIR
from .engine2_ca_physics import NEIGHBORS_8


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) across probability bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(y_true), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return round(float(ece), 4)


def score_and_quarantine_sensors(
    scenario_id: str,
    cutoff_step: int,
    burn_prior: np.ndarray,
    dataset_dir: Path = DATASET_DIR,
    tp_df: pd.DataFrame | None = None,
    quarantine_threshold: float = 0.45,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Score each sensor (DRONE_A, DRONE_B, SAT_A, GROUND_A) and quarantine unreliable sources."""
    if tp_df is None:
        tp_df = pd.read_csv(dataset_dir / "thermal_packets.csv")

    sub = tp_df[(tp_df["scenario_id"] == scenario_id) & (tp_df["available_step"] <= cutoff_step)].copy()
    pct_mask = sub["thermal_unit"].astype(str).str.lower() == "pct"
    sub["thermal_frac"] = np.where(pct_mask, sub["thermal_value"] / 100.0, sub["thermal_value"])
    sub = sub[sub["thermal_frac"].between(0.0, 1.0) & sub["quality_hint"].between(0.05, 1.0)].copy()

    if sub.empty:
        return sub, {}

    sub["cell_idx"] = sub["cell_id"].str.slice(1).astype(int)
    sub["row"] = sub["cell_idx"] // GRID_SIZE
    sub["col"] = sub["cell_idx"] % GRID_SIZE

    # Base priors from sensor physics + CAL01 reliability
    base_trust = {"GROUND_A": 0.90, "DRONE_A": 0.85, "SAT_A": 0.65, "DRONE_B": 0.50}
    sensor_trust_report: dict[str, dict] = {}
    trust_weights: dict[str, float] = {}

    prior_flat = burn_prior.ravel()
    for src, grp in sub.groupby("source_id"):
        src_str = str(src)
        mean_q = float(grp["quality_hint"].mean())
        # Measure agreement between recent sensor readings and physics-assimilated fire prior
        recent = grp[grp["event_step"] >= max(0, cutoff_step - 6)]
        if not recent.empty:
            obs_vals = recent["thermal_frac"].to_numpy()
            pri_vals = prior_flat[recent["cell_idx"].to_numpy()]
            mae_vs_prior = float(np.mean(np.abs(obs_vals - pri_vals)))
            agreement = float(np.clip(1.0 - mae_vs_prior, 0.1, 1.0))
        else:
            agreement = 0.7

        trust_score = round(0.5 * base_trust.get(src_str, 0.6) + 0.3 * mean_q + 0.2 * agreement, 3)
        quarantined = trust_score < quarantine_threshold
        trust_weights[src_str] = 0.05 if quarantined else trust_score
        sensor_trust_report[src_str] = {
            "source_id": src_str,
            "packet_count": int(len(grp)),
            "mean_quality_hint": round(mean_q, 3),
            "agreement_with_physics": round(agreement, 3),
            "trust_score": trust_score,
            "quarantined": quarantined,
            "status": "QUARANTINED" if quarantined else ("TRUSTED" if trust_score >= 0.70 else "DEGRADED"),
        }

    sub["sensor_trust_weight"] = sub["source_id"].map(trust_weights).fillna(0.5)
    return sub, sensor_trust_report


def particle_filter_reconstruct(
    edge_prob_fn,
    terrain: pd.DataFrame,
    clean_wp: pd.DataFrame,
    ignition_cell: str,
    cutoff_step: int,
    tp_filtered: pd.DataFrame,
    sensor_trust: dict[str, dict],
    n_particles: int = 32,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sequential Monte Carlo Particle Filter for hidden wildfire state reconstruction."""
    cube_cache = {}
    for b in range(0, cutoff_step + 1, 6):
        w_info = estimate_wind_trajectory(clean_wp[clean_wp["event_step"] <= max(b + 5, 6)], min(b + 5, cutoff_step))
        cube_cache[b // 6] = edge_prob_fn(w_info["wind_speed_ms"], w_info["wind_from_deg"])

    ig_idx = int(ignition_cell[1:])
    ig_r, ig_c = ig_idx // GRID_SIZE, ig_idx % GRID_SIZE
    rng = np.random.default_rng(17)

    # Initialize particles
    particles = np.zeros((n_particles, GRID_SIZE, GRID_SIZE), dtype=np.int8)
    particles[:, ig_r, ig_c] = 1
    log_weights = np.zeros(n_particles, dtype=float)

    # Group available observations by event_step for likelihood updates
    obs_by_step = {}
    if not tp_filtered.empty:
        for stp, grp in tp_filtered.groupby("event_step"):
            obs_by_step[int(stp)] = (
                grp["row"].to_numpy(),
                grp["col"].to_numpy(),
                grp["thermal_frac"].to_numpy(),
                (grp["quality_hint"] * grp["sensor_trust_weight"]).to_numpy(),
            )

    resamples = 0
    for step in range(1, cutoff_step + 1):
        prob_cube = cube_cache[(step - 1) // 6]
        for p_idx in range(n_particles):
            state = particles[p_idx]
            burning = state == 1
            if not np.any(burning):
                continue
            p_not = np.ones((GRID_SIZE, GRID_SIZE), dtype=float)
            for k, (dr, dc) in enumerate(NEIGHBORS_8):
                sr0, sr1 = max(0, -dr), min(GRID_SIZE, GRID_SIZE - dr)
                sc0, sc1 = max(0, -dc), min(GRID_SIZE, GRID_SIZE - dc)
                dr0, dr1 = max(0, dr), min(GRID_SIZE, GRID_SIZE + dr)
                dc0, dc1 = max(0, dc), min(GRID_SIZE, GRID_SIZE + dc)
                b_sl = burning[sr0:sr1, sc0:sc1]
                p_sl = prob_cube[sr0:sr1, sc0:sc1, k]
                p_not[dr0:dr1, dc0:dc1] *= np.where(b_sl, 1.0 - p_sl, 1.0)
            new_ign = (state == 0) & (rng.random((GRID_SIZE, GRID_SIZE)) < (1.0 - p_not))
            nxt = state.copy()
            nxt[burning] = 2
            nxt[new_ign] = 1
            particles[p_idx] = nxt

        # Likelihood update from non-quarantined sensor packets at this event_step
        if step in obs_by_step:
            rr, cc, y_obs, w_obs = obs_by_step[step]
            for p_idx in range(n_particles):
                pred_burn = (particles[p_idx, rr, cc] == 1).astype(float)
                err = np.abs(y_obs - pred_burn)
                log_weights[p_idx] -= float(np.sum(w_obs * (err ** 2))) * 0.5

        # Normalize & systematic resample if Effective Sample Size (ESS) < N / 2
        lw = log_weights - np.max(log_weights)
        w = np.exp(lw)
        w /= np.sum(w)
        ess = 1.0 / float(np.sum(w ** 2))
        if ess < n_particles * 0.5:
            positions = (rng.random() + np.arange(n_particles)) / n_particles
            cumsum = np.cumsum(w)
            idx_keep = np.searchsorted(cumsum, positions)
            idx_keep = np.clip(idx_keep, 0, n_particles - 1)
            particles = particles[idx_keep].copy()
            log_weights.fill(0.0)
            resamples += 1

    lw = log_weights - np.max(log_weights)
    weights = np.exp(lw)
    weights /= np.sum(weights)

    burn_prob = np.tensordot(weights, (particles == 1).astype(float), axes=(0, 0))
    aff_prob = np.tensordot(weights, (particles > 0).astype(float), axes=(0, 0))
    pf_meta = {
        "n_particles": n_particles,
        "resample_events": resamples,
        "effective_sample_size": round(1.0 / float(np.sum(weights ** 2)), 2),
        "quarantined_sources": [k for k, v in sensor_trust.items() if v["quarantined"]],
    }
    return np.clip(burn_prob, 0.0, 1.0), np.clip(aff_prob, 0.0, 1.0), pf_meta
