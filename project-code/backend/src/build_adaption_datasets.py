"""Generate verified Stage 1 instruction datasets (Prompt, Context, Completion) for Adaption Labs.

Strictly uses verified AgniShield project data (Ooty wildfire_features.csv,
Engine 1/2/SHAP reports, and CAL01 calibration scenarios only). Never reads
or includes BLIND01/BLIND02 ground-truth labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
DATASET = ROOT / "Dataset"
OUT_DIR = ROOT / "adaption_datasets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_core_dataset() -> pd.DataFrame:
    wf = pd.read_csv(DATASET / "processed" / "wildfire_features.csv")
    e1 = json.loads((BACKEND / "reports" / "engine1_metrics.json").read_text(encoding="utf-8"))
    shap = json.loads((BACKEND / "reports" / "shap_explanations.json").read_text(encoding="utf-8"))

    rows: list[dict[str, str]] = []

    # 1. Sample diverse verified daily Ooty records across Low, Medium, High fire danger
    label_col = "fire_danger_label" if "fire_danger_label" in wf.columns else "fire_danger_class"
    for danger_cls, n_pick in [("High", 12), ("Medium", 10), ("Low", 8)]:
        sub = wf[wf[label_col].astype(str).str.lower().str.contains(danger_cls.lower())]
        if len(sub) == 0:
            continue
        picks = sub.iloc[:: max(1, len(sub) // n_pick)][:n_pick]
        for _, r in picks.iterrows():
            date_ist = str(r["date_ist"])
            temp_max = float(r.get("temp_max_c", 0.0))
            rh_min = float(r.get("rh_min_pct", 0.0))
            wind_max = float(r.get("wind_speed_max_kmh", 0.0))
            precip = float(r.get("precip_sum_mm", 0.0))
            vpd = float(r.get("vpd_max_kpa", 0.0))
            ndvi = float(r.get("ndvi", 0.0))
            soil = float(r.get("soil_moisture_mean", 0.0))
            dry_days = int(r.get("consecutive_dry_days", 0))
            fires_24h = int(r.get("target_fire_occurrence_24h", 0))
            score = float(r.get("fire_danger_score", 0.0))

            prompt = (
                f"Assess the wildfire danger and fire behaviour implications for Ooty (Nilgiris) "
                f"on {date_ist} given the observed weather, vegetation, and soil conditions."
            )
            context = (
                f"Date (IST): {date_ist}; Max Temp: {temp_max:.1f} C; Min RH: {rh_min:.1f}%; "
                f"Max Wind: {wind_max:.1f} km/h; 24h Rainfall: {precip:.1f} mm; Max VPD: {vpd:.2f} kPa; "
                f"NDVI: {ndvi:.3f}; Soil Moisture: {soil:.3f}; Consecutive Dry Days: {dry_days}; "
                f"Computed Fire Danger Score: {score:.2f}; Observed FIRMS Detections Next 24h: {fires_24h}."
            )
            if danger_cls == "High":
                interp = (
                    "Hot, dry atmospheric demand (elevated VPD and low minimum relative humidity) combined with "
                    f"{dry_days} consecutive dry days increases fine-fuel flammability and rapid surface spread potential."
                )
            elif danger_cls == "Medium":
                interp = (
                    "Moderate atmospheric dryness and wind require continued monitoring of dry slopes and "
                    "afternoon wind gusts, though fuel moisture is not at peak extreme."
                )
            else:
                interp = (
                    "Cooler or moister conditions (higher relative humidity, lower VPD, or recent rainfall) "
                    "suppress ignition probability and slow potential surface fire spread."
                )
            completion = (
                f"Observed State: Fire Danger Class is {danger_cls} (score {score:.2f}/100) on {date_ist}, "
                f"with {fires_24h} observed FIRMS fire detection(s) in the following 24 hours. "
                f"Physical Interpretation: {interp} "
                f"Caveat: Fire danger class reflects environmental dryness thresholds, whereas actual ignition "
                f"requires an ignition source and satellite visibility (cloud-free MODIS/VIIRS overpass)."
            )
            rows.append({"Prompt": prompt, "Context": context, "Completion": completion})

    # 2. Engine 1 & TreeSHAP verified model interpretation examples
    cat_pct = shap.get("category_contribution_pct", {})
    rows.append({
        "Prompt": "Explain which environmental feature groups drive Engine 1 wildfire risk predictions and whether SHAP implies causation.",
        "Context": f"Engine 1 TreeSHAP category shares on {shap.get('target_date_ist')}: {json.dumps(cat_pct)}.",
        "Completion": (
            f"Observed Model Attribution: Vegetation & Terrain account for {cat_pct.get('Vegetation & Terrain', 0):.2f}% "
            f"and Weather accounts for {cat_pct.get('Weather', 0):.2f}% of mean |TreeSHAP| log-odds contributions, "
            f"followed by Environmental soil moisture ({cat_pct.get('Environmental', 0):.2f}%) and Historical Fires "
            f"({cat_pct.get('Historical Fires', 0):.2f}%). "
            "Important Distinction: TreeSHAP measures statistical contribution to the XGBoost model output, not physical causality of ignition."
        ),
    })

    mc = e1.get("model_comparison_holdout_2025", {})
    rf = mc.get("RandomForest", {})
    xgb = mc.get("XGBoost", {})
    rows.append({
        "Prompt": "Interpret Engine 1's 2025 holdout evaluation metrics under severe class imbalance.",
        "Context": (
            f"Evaluation population: {e1.get('evaluation_population')}. "
            f"RandomForest ROC-AUC={rf.get('roc_auc')}, PR-AUC={rf.get('pr_auc')}, Brier={rf.get('brier_score')}. "
            f"XGBoost ROC-AUC={xgb.get('roc_auc')}, PR-AUC={xgb.get('pr_auc')}, Recall={xgb.get('recall')}, Brier={xgb.get('brier_score')}."
        ),
        "Completion": (
            "In a severely imbalanced 64x64 cell-day holdout (42 positives out of 8,790 cell-days, 0.48% base rate), "
            "accuracy is misleading and PR-AUC / Brier score are the primary metrics. RandomForest achieves the highest "
            f"PR-AUC ({rf.get('pr_auc')}) and ROC-AUC ({rf.get('roc_auc')}), while calibrated XGBoost achieves PR-AUC "
            f"{xgb.get('pr_auc')} with recall {xgb.get('recall')} and Brier score {xgb.get('brier_score')}. "
            "Low PR-AUC reflects sparse satellite detections in a 6 km x 6 km box rather than a flaw in probability calibration."
        ),
    })

    # 3. Terrain, slope, wind, and CA spread physics examples
    rows.extend([
        {
            "Prompt": "How do terrain slope and wind direction interact in AgniShield's 64x64 (100m, 10-min) fire spread simulation?",
            "Context": "Grid: 64x64 cells at 100 m resolution, 10-minute step. Physics-informed CA uses wind vector alignment and terrain elevation gradient.",
            "Completion": (
                "Fire propagates fastest upslope and downwind because convective heat preheats unburned fuels ahead of the front. "
                "In AgniShield's 8-neighbour cellular automaton, transition probability increases when the neighbour direction aligns with "
                "the wind vector and positive elevation slope, and decreases over water bodies, high soil moisture, or recently suppressed firebreaks."
            ),
        },
        {
            "Prompt": "Why must Engine 2's R^2 = 0.9805 against physics not be reported as empirical wildfire spread accuracy?",
            "Context": "Engine 2 trains an XGBRegressor surrogate on Rothermel-inspired 8-neighbour physics transitions because FIRMS lacks burn-perimeter rasters.",
            "Completion": (
                "R^2 = 0.9805 (RMSE = 0.0101) measures surrogate fidelity—how closely XGBRegressor approximates the physics transition function. "
                "It is a physics-informed scenario simulation, not empirical real-world spread validation, because NASA FIRMS provides point hotspots "
                "rather than continuous 10-minute burn-perimeter progression rasters."
            ),
        },
    ])

    return pd.DataFrame(rows)


def build_blackout_dataset() -> pd.DataFrame:
    bm = json.loads((BACKEND / "reports" / "blackout_metrics.json").read_text(encoding="utf-8"))
    resources = pd.read_csv(DATASET / "core_reference" / "resources.csv")
    sensors = pd.read_csv(DATASET / "sensor_sources.csv")

    rows: list[dict[str, str]] = []

    # 1. CAL01 multi-cutoff checkpoints (strictly calibration scenario, never BLIND01/BLIND02)
    for cp in bm.get("cal01_cutoff_validation", []):
        step = cp["cutoff_step"]
        ws = cp["wind_speed_ms"]
        wd = cp["wind_from_deg"]
        shifted = cp["wind_shift_detected"]
        rows.append({
            "Prompt": f"At BLACKOUT checkpoint step {step} in calibration scenario CAL01, interpret the 30m and 60m spread forecast reliability.",
            "Context": (
                f"Grid: 64x64, 100m, 10-min steps. Only packets with available_step <= {step} used. "
                f"Wind: {ws:.2f} m/s from {wd:.1f} deg; Wind shift detected: {shifted}. "
                f"+30m ROC-AUC={cp['roc_auc_3']}, +60m ROC-AUC={cp['roc_auc_6']}, PR-AUC={cp['pr_auc_6']}, "
                f"Brier={cp['brier_6']}, ECE={cp['ece_6']}."
            ),
            "Completion": (
                f"Observed & Reconstructed State (step {step}): Using strictly causal packets (available_step <= {step}), "
                f"the wind is {ws:.2f} m/s from {wd:.1f} deg ({'post-wind-shift regime' if shifted else 'pre-shift regime'}). "
                f"Forecast Calibration: 60-minute ROC-AUC is {cp['roc_auc_6']:.4f} with Brier score {cp['brier_6']:.4f} and "
                f"Expected Calibration Error (ECE) {cp['ece_6']:.4f}. "
                + (
                    "Uncertainty is elevated after the sudden wind shift, so dispatch must weight spatial uncertainty and outward spread risk rather than over-committing to old downwind cells."
                    if shifted
                    else "Pre-shift atmospheric conditions yield higher discrimination (ROC-AUC 0.78-0.81) and tighter probability calibration."
                )
            ),
        })

    # 2. Sensor trust & quarantine examples from CAL01
    cal_sensors = bm.get("sensor_trust_and_pf_cutoff_42", {}).get("CAL01", {}).get("sensors", {})
    cal_pf = bm.get("sensor_trust_and_pf_cutoff_42", {}).get("CAL01", {}).get("particle_filter", {})
    rows.append({
        "Prompt": "How does AgniShield's BLACKOUT engine handle conflicting or degraded sensor streams without leaking future packets?",
        "Context": (
            f"CAL01 cutoff_step=42 sensor trust scores: {json.dumps(cal_sensors)}. "
            f"Particle Filter: {json.dumps(cal_pf)}. Quarantine threshold: trust_score < 0.45."
        ),
        "Completion": (
            "1. Arrival-Time Gate: Every packet is filtered by available_step <= cutoff_step (never event_step alone), preventing future information leakage. "
            "2. Sensor Trust Scoring: Each source is scored by packet quality hints and agreement with physics-based expectations. In CAL01 at step 42, "
            "GROUND_A (0.866), DRONE_A (0.844), and SAT_A (0.749) are TRUSTED, while DRONE_B (0.638) is flagged DEGRADED (below 0.70, above 0.45 quarantine). "
            f"3. Particle Filter Fusion: A {cal_pf.get('n_particles', 28)}-particle filter maintains Effective Sample Size ({cal_pf.get('effective_sample_size')}) "
            "to output cell-level burning probability, cumulative affected probability, and spatial uncertainty."
        ),
    })

    # 3. Resource & A* containment constraints from resources.csv
    unit_desc = "; ".join(
        f"{r['unit_id']} (start {r['start_cell']}, speed {r['speed_m_per_min']} m/min, cap {r['capacity_cells']} cells, cooldown {r['cooldown_min']} min)"
        for _, r in resources.iterrows()
    )
    rows.append({
        "Prompt": "Explain how firefighting units U1-U6 are dispatched under movement, capacity, cooldown, and terrain constraints.",
        "Context": f"Resources: {unit_desc}. Grid: 64x64, 100m cells, 10-min ticks. Water bodies and active burning cells act as A* obstacles.",
        "Completion": (
            "AgniShield uses A* pathfinding on the 64x64 terrain grid so units route around water bodies, steep hazards, and active fire cores "
            "without violating speed limits (60-100 m/min = 0.6-1.0 km per 10-min step). Each unit respects its remaining firebreak capacity (6-14 cells) "
            "and mandatory cooldown period (25-50 min) after suppression. Dispatch prioritises high-outward-spread frontier cells weighted by "
            "60-minute predicted risk and uncertainty rather than chasing already-burned interior cells."
        ),
    })

    # 4. Sensor metadata & operational blackout reasoning
    for _, s in sensors.iterrows():
        rows.append({
            "Prompt": f"What operational role and failure mode does sensor {s['source_id']} represent in BLACKOUT state reconstruction?",
            "Context": f"Sensor catalog entry: {s.to_dict()}",
            "Completion": (
                f"Sensor {s['source_id']} contributes thermal/observation packets gated by available_step. "
                "When its agreement with neighbouring sensors and physics-informed CA drops, its trust weight decreases smoothly; "
                "if trust falls below 0.45, it is quarantined so corrupted or contradictory packets do not distort the particle filter's burning-probability map."
            ),
        })

    return pd.DataFrame(rows)


def build_windshift_eval_dataset() -> pd.DataFrame:
    """Held-out evaluation-only questions (never used for training)."""
    eval_items = [
        (
            "Wildfire reasoning",
            "Why can a day with high temperature and low humidity still record zero NASA FIRMS fire detections?",
            "Region: Ooty 64x64 grid (100m). Observed FIRMS detections depend on ignition occurrence and cloud-free satellite overpass.",
            "High fire danger (hot, dry, windy weather) measures fuel flammability and spread potential, not guaranteed ignition. Without an ignition source or clear-sky satellite overpass during burning, FIRMS records zero detections.",
        ),
        (
            "Sensor reliability",
            "If DRONE_B reports intense fire in a wet water/forest cell contradicted by GROUND_A and SAT_A, what should BLACKOUT do?",
            "DRONE_B trust_score=0.38 (<0.45 quarantine threshold); GROUND_A=0.87, SAT_A=0.75.",
            "Quarantine DRONE_B because its trust_score (0.38) is below the 0.45 threshold, exclude its corrupted packets from particle-filter updates, and retain GROUND_A and SAT_A with uncertainty noted.",
        ),
        (
            "Missing observations",
            "How should cells with no recent thermal packets up to available_step <= 42 be represented?",
            "Partial observability: 35% of 64x64 cells lack packets in the last 20 minutes.",
            "Treat unobserved cells as uncertain rather than guaranteed fire-free. Use the particle filter prior propagated by wind/terrain physics and report elevated spatial entropy/uncertainty.",
        ),
        (
            "Wind-shift reasoning",
            "Wind shifts abruptly by 125.6 degrees (to 198.6 deg at 9.5 m/s) at step 42. How should containment targets adapt?",
            "64x64 grid, 100m resolution, 10-min step. Active fire front is advancing toward a new unburned flank.",
            "Recompute 30m/60m spread probabilities under the new wind vector, increase the dispatch risk weight for newly downwind unburned cells, and re-route available units via A* to construct firebreaks ahead of the shifted flank.",
        ),
        (
            "Uncertainty estimation",
            "What is the difference between cell burning probability, cumulative affected probability, and spatial uncertainty?",
            "BLACKOUT outputs at cutoff_step=42 across 28 particles.",
            "Burning probability is the fraction of particles currently burning at step t; cumulative affected probability is the fraction burned at any step <= t; spatial uncertainty (variance/entropy across particles) measures disagreement where observations are sparse or conflicting.",
        ),
        (
            "Resource optimisation reasoning",
            "Why does AgniShield avoid overriding unit speed (60-100 m/min), capacity, and cooldown constraints during emergencies?",
            "Units U1-U6 have fixed physical travel speeds, firebreak capacities (6-14 cells), and cooldowns (25-50 min).",
            "Overriding physical constraints produces physically impossible plans that fail in real operations. Instead, AgniShield optimizes target assignment and A* routing strictly within verified unit limits.",
        ),
        (
            "30/60-minute forecast interpretation",
            "How should an operator interpret a +60m new-spread probability of 0.45 with high particle-filter uncertainty?",
            "Grid cell C2418 has p_new_60m=0.45, ESS=26.9, Brier=0.1012.",
            "A 0.45 probability indicates substantial risk of fire arrival within 60 minutes (well above background), while high uncertainty warrants proactive reconnaissance or preventive firebreak staging if units are within A* reach.",
        ),
    ]
    return pd.DataFrame([
        {"Category": cat, "Prompt": p, "Context": c, "Completion": a}
        for cat, p, c, a in eval_items
    ])


def main() -> None:
    core = build_core_dataset()
    blackout = build_blackout_dataset()
    eval_df = build_windshift_eval_dataset()

    core.to_csv(OUT_DIR / "AgniShield_Core.csv", index=False)
    blackout.to_csv(OUT_DIR / "AgniShield_Blackout.csv", index=False)
    eval_df.to_csv(OUT_DIR / "AgniShield_WindShift_Eval.csv", index=False)

    print(
        json.dumps({
            "AgniShield_Core": len(core),
            "AgniShield_Blackout": len(blackout),
            "AgniShield_WindShift_Eval": len(eval_df),
            "output_dir": str(OUT_DIR),
        }, indent=2)
    )


if __name__ == "__main__":
    main()
