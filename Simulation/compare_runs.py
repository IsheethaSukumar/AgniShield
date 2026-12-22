"""Compare Scenario A (Baseline) vs Scenario B (Optimised Multi-Agent Dispatch).

Runs both scenarios from the exact same initial fire, terrain, ML risk weights,
weather schedule (including a mid-simulation wind shift), and random seed.

Saves offline outputs to Simulation/outputs/:
  - metrics.json
  - comparison_table.md
  - comparison.png
  - simulation.gif

Usage (from repository root or Simulation/):
  python Simulation/compare_runs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

# Allow running both as `python Simulation/compare_runs.py` and from inside Simulation/
SIM_DIR = Path(__file__).resolve().parent
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from agents_dispatch import MultiAgentDispatcher
from sim_config import (
    AGENT_COOLDOWN,
    AGENT_IDLE,
    AGENT_MOVING,
    AGENT_SUPPRESSING,
    CELL_BURNED,
    CELL_BURNING,
    CELL_SUPPRESSED,
    CELL_UNBURNED,
    DEFAULT_CONFIG,
    OUTPUT_DIR,
    SimulationConfig,
)
from spread_model import (
    LandscapeData,
    WeatherState,
    build_weather_schedule,
    compute_spread_prob_cube,
    create_initial_state,
    load_landscape,
    step_fire_spread,
)


def _wind_arrow_components(blow_to_deg: float, length: float = 1.0) -> Tuple[float, float]:
    """Convert compass blowing-TO bearing into matplotlib image (dx=col+, dy=row+) vector."""
    rad = np.deg2rad(blow_to_deg)
    dx = np.sin(rad) * length
    dy = -np.cos(rad) * length  # Row+ points South
    return float(dx), float(dy)


def _run_scenario(
    name: str,
    use_agents: bool,
    config: SimulationConfig,
    landscape: LandscapeData,
    weather_schedule: List[WeatherState],
) -> Dict[str, object]:
    """Execute one full simulation scenario and record snapshots and metrics."""
    grid, burn_age, wetness = create_initial_state(config)
    dispatcher = MultiAgentDispatcher(config) if use_agents else None

    # Cache spread probability cubes by (wind_dir, wind_speed, temp, rh, soil_m)
    prob_cache: Dict[Tuple[float, float, float, float, float], np.ndarray] = {}

    def get_cube(w: WeatherState) -> np.ndarray:
        key = (
            round(w.wind_dir_deg, 2),
            round(w.wind_speed_kmh, 2),
            round(w.temp_c, 2),
            round(w.rh_pct, 2),
            round(w.soil_moisture, 4),
        )
        if key not in prob_cache:
            prob_cache[key] = compute_spread_prob_cube(landscape, w, config)
        return prob_cache[key]

    frames: List[np.ndarray] = [grid.copy()]
    agent_frames: List[List[Dict[str, object]]] = [
        [u.snapshot() for u in dispatcher.units] if dispatcher else []
    ]

    init_burning = int(np.sum(grid == CELL_BURNING))
    init_burned = int(np.sum(grid == CELL_BURNED))
    timeseries: List[Dict[str, object]] = [
        {
            "step": 0,
            "time_min": 0,
            "burning": init_burning,
            "burned": init_burned,
            "suppressed": 0,
            "unburned": int(np.sum(grid == CELL_UNBURNED)),
            "total_affected": init_burning + init_burned,
            "total_burned_incl_active": init_burning + init_burned,
            "wind_dir_from_deg": weather_schedule[0].wind_dir_deg,
            "wind_blow_to_deg": weather_schedule[0].blow_to_deg,
            "wind_speed_kmh": weather_schedule[0].wind_speed_kmh,
            "wind_shifted": False,
        }
    ]

    containment_step: int | None = None
    peak_burning = init_burning
    peak_burning_step = 0
    shift_step = config.weather.wind_shift.step

    for step in range(1, config.total_steps + 1):
        weather = weather_schedule[step]
        prob_cube = get_cube(weather)

        grid, burn_age, wetness, fstats = step_fire_spread(
            grid=grid,
            burn_age=burn_age,
            wetness=wetness,
            landscape=landscape,
            weather=weather,
            config=config,
            step=step,
            prob_cube=prob_cube,
        )

        if dispatcher is not None:
            astats = dispatcher.step(grid, burn_age, wetness, landscape, weather, step)
            agent_frames.append(astats["units"])
            # Re-count after agent suppression
            burning = int(np.sum(grid == CELL_BURNING))
            burned = int(np.sum(grid == CELL_BURNED))
            suppressed = int(np.sum(grid == CELL_SUPPRESSED))
            unburned = int(np.sum(grid == CELL_UNBURNED))
        else:
            agent_frames.append([])
            burning = fstats["burning_cells"]
            burned = fstats["burned_cells"]
            suppressed = fstats["suppressed_cells"]
            unburned = fstats["unburned_cells"]

        if burning > peak_burning:
            peak_burning = burning
            peak_burning_step = step

        if containment_step is None and burning == 0:
            containment_step = step

        total_affected = burning + burned + suppressed
        frames.append(grid.copy())
        timeseries.append(
            {
                "step": step,
                "time_min": step * config.step_minutes,
                "burning": burning,
                "burned": burned,
                "suppressed": suppressed,
                "unburned": unburned,
                "total_affected": total_affected,
                "total_burned_incl_active": burning + burned,
                "wind_dir_from_deg": weather.wind_dir_deg,
                "wind_blow_to_deg": weather.blow_to_deg,
                "wind_speed_kmh": weather.wind_speed_kmh,
                "wind_shifted": weather.wind_shifted,
            }
        )

    final_ts = timeseries[-1]
    pre_shift_ts = timeseries[min(shift_step, len(timeseries) - 1)]
    burned_total_cells = final_ts["burned"] + final_ts["burning"]
    affected_total_cells = final_ts["total_affected"]
    pre_shift_burned = pre_shift_ts["burned"] + pre_shift_ts["burning"]
    post_shift_new_burned = burned_total_cells - pre_shift_burned

    total_cells = config.grid_size * config.grid_size
    metrics = {
        "scenario": name,
        "use_agents": use_agents,
        "burned_cells": final_ts["burned"],
        "active_burning_cells_end": final_ts["burning"],
        "suppressed_cells": final_ts["suppressed"],
        "unburned_cells": final_ts["unburned"],
        "total_burned_incl_active_cells": burned_total_cells,
        "total_affected_cells": affected_total_cells,
        "burned_area_ha": round(burned_total_cells * config.cell_area_ha, 2),
        "burned_area_km2": round(burned_total_cells * config.cell_area_km2, 4),
        "affected_area_ha": round(affected_total_cells * config.cell_area_ha, 2),
        "pct_grid_burned": round(100.0 * burned_total_cells / total_cells, 2),
        "peak_burning_cells": peak_burning,
        "peak_burning_time_min": peak_burning_step * config.step_minutes,
        "contained": containment_step is not None,
        "containment_step": containment_step,
        "containment_time_min": (
            containment_step * config.step_minutes if containment_step is not None else None
        ),
        "pre_shift_burned_cells": pre_shift_burned,
        "post_shift_new_burned_cells": post_shift_new_burned,
        "fleet": dispatcher.fleet_summary() if dispatcher is not None else None,
    }

    return {
        "name": name,
        "metrics": metrics,
        "frames": frames,
        "agent_frames": agent_frames,
        "timeseries": timeseries,
        "dispatcher": dispatcher,
    }


def _write_comparison_table(
    output_path: Path,
    payload: Dict[str, object],
) -> None:
    """Write a judge-ready Markdown comparison table and summary."""
    a = payload["scenario_a"]
    b = payload["scenario_b"]
    comp = payload["comparison"]
    prov = payload["provenance"]
    cfg = payload["config"]
    ws = payload["wind_shift_event"]

    contain_a = f"{a['containment_time_min']} min (step {a['containment_step']})" if a["contained"] else "Not Contained"
    contain_b = f"{b['containment_time_min']} min (step {b['containment_step']})" if b["contained"] else "Not Contained"
    fleet = b["fleet"]

    lines = [
        "# AgniShield — Simulation Scenario Comparison (`Mission 01: The Fireline`)",
        "",
        f"**Grid:** `{cfg['grid_size']} × {cfg['grid_size']}` (`{cfg['cell_size_m']} m/cell`, `1.0 ha/cell`) | "
        f"**Step:** `{cfg['step_minutes']} min` | "
        f"**Horizon:** `{cfg['total_steps']} steps ({cfg['total_steps'] * cfg['step_minutes']} min)` | "
        f"**Seed:** `{cfg['random_seed']}`",
        "",
        f"**ML Risk Layer:** `{prov['ml_risk_source']}` (date: `{prov['ml_target_date']}`)  ",
        f"**Weather Schedule:** `{prov['weather_source']}`  ",
        f"**Wind Shift Event:** Step `{ws['step']}` (`{ws['time_min']} min`) → wind **from** `{ws['new_wind_dir_from_deg']}°` "
        f"(blowing **toward** `{ws['new_wind_blow_to_deg']}°`) at `{ws['new_wind_speed_kmh']} km/h`",
        "",
        "## 1. Scenario A vs Scenario B (Identical Initial Fire, Weather & Seed)",
        "",
        "| Metric | Scenario A (Baseline — No Firefighters) | Scenario B (Optimised Multi-Agent Dispatch) | Change / Improvement |",
        "|---|---:|---:|---:|",
        f"| **Total Burned Cells** (`BURNED + BURNING`) | {a['total_burned_incl_active_cells']} | {b['total_burned_incl_active_cells']} | **{comp['burned_cells_saved']} saved ({comp['burned_area_reduction_pct']}% reduction)** |",
        f"| **Burned Area (ha / km²)** | {a['burned_area_ha']} ha ({a['burned_area_km2']} km²) | {b['burned_area_ha']} ha ({b['burned_area_km2']} km²) | **-{comp['area_saved_ha']} ha (-{comp['area_saved_km2']} km²)** |",
        f"| **% of 64×64 Grid Burned** | {a['pct_grid_burned']}% | {b['pct_grid_burned']}% | **{round(b['pct_grid_burned'] - a['pct_grid_burned'], 2)}% pts** |",
        f"| **Suppressed Fireline Cells** | {a['suppressed_cells']} | {b['suppressed_cells']} | +{b['suppressed_cells']} cells |",
        f"| **Peak Active Burning Cells** | {a['peak_burning_cells']} (@ {a['peak_burning_time_min']} min) | {b['peak_burning_cells']} (@ {b['peak_burning_time_min']} min) | **{comp['peak_burning_reduction_pct']}% reduction** |",
        f"| **Active Burning Cells at End** | {a['active_burning_cells_end']} | {b['active_burning_cells_end']} | {b['active_burning_cells_end'] - a['active_burning_cells_end']} |",
        f"| **Containment Time** | {contain_a} | {contain_b} | {'Contained' if b['contained'] else 'Active'} |",
        f"| **Pre-Shift Burned Cells** (`0–{ws['time_min']} min`) | {a['pre_shift_burned_cells']} | {b['pre_shift_burned_cells']} | {b['pre_shift_burned_cells'] - a['pre_shift_burned_cells']} |",
        f"| **Post-Shift New Burned Cells** (`>{ws['time_min']} min`) | {a['post_shift_new_burned_cells']} | {b['post_shift_new_burned_cells']} | **{comp['post_shift_reduction_pct']}% reduction** |",
        f"| **Total Water / Foam Used** | 0 L | {fleet['total_water_used_l']:,.0f} L | {fleet['total_refills']} refills |",
        f"| **Fleet Travel Distance** | 0.00 km | {fleet['total_distance_km']:.2f} km | {fleet['avg_distance_per_unit_km']:.2f} km/unit |",
        f"| **Containment Efficiency** | — | {comp['cells_saved_per_1000l']:.2f} cells / 1,000 L | {comp['cells_saved_per_km']:.2f} cells / km |",
        "",
        "## 2. Multi-Agent Unit Performance Breakdown (Scenario B)",
        "",
        "| Unit | Type | Distance (km) | Water Used (L) | Suppressed | Wet Protected | Refills | Ticks (`IDLE / MOV / SUP / CD`) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]

    for u in fleet["units"]:
        st = u["state_ticks"]
        lines.append(
            f"| `{u['unit_id']}` | {u['unit_type']} | {u['distance_km']:.2f} | "
            f"{u['water_used_l']:,.0f} | {u['cells_suppressed']} | {u['cells_wet_protected']} | "
            f"{u['refill_count']} | `{st['IDLE']} / {st['MOVING']} / {st['SUPPRESSING']} / {st['COOLDOWN']}` |"
        )

    lines.extend([
        "",
        "## 3. Methodology & Validation Caveat",
        "",
        "- **Common Random Numbers:** Both scenarios share identical initial spark, terrain, ML risk weights, weather schedule, wind-shift event, and per-step random ignition draws.",
        "- **Scientific Honesty:** NASA FIRMS detections lack burn-perimeter progression rasters; therefore this engine is a **physics-informed scenario simulation** for evaluating autonomous containment strategies.",
        "- **Offline Execution:** Zero internet calls; uses only `numpy`, `matplotlib`, `pandas` (and `Pillow` bundled with `matplotlib` for GIF rendering).",
        "",
    ])

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _draw_wind_arrow(
    ax: plt.Axes,
    blow_to_deg: float,
    label: str,
    xy: Tuple[float, float] = (8.0, 9.0),
    color: str = "#FFF59D",
    length: float = 6.5,
) -> None:
    dx, dy = _wind_arrow_components(blow_to_deg, length=length)
    ax.annotate(
        "",
        xy=(xy[0] + dx, xy[1] + dy),
        xytext=xy,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.2, mutation_scale=14),
        zorder=8,
    )
    ax.text(
        xy[0],
        xy[1] + 6.5,
        label,
        color=color,
        fontsize=7.5,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="#111827", ec=color, alpha=0.85, lw=0.8),
        zorder=9,
    )


def _save_comparison_png(
    output_path: Path,
    config: SimulationConfig,
    landscape: LandscapeData,
    res_a: Dict[str, object],
    res_b: Dict[str, object],
    weather_schedule: List[WeatherState],
) -> None:
    """Create a 2x3 publication-ready comparison dashboard PNG."""
    cell_cmap = ListedColormap(["#1B5E20", "#FF3D00", "#1C1C1E", "#0288D1"])
    shift = config.weather.wind_shift
    shift_min = shift.step * config.step_minutes

    ts_a = res_a["timeseries"]
    ts_b = res_b["timeseries"]
    times = [t["time_min"] for t in ts_a]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.6), facecolor="#0F172A")
    fig.subplots_adjust(hspace=0.35, wspace=0.26, top=0.835, bottom=0.07, left=0.05, right=0.96)

    def style_ax(ax: plt.Axes, title: str) -> None:
        ax.set_facecolor("#1E293B")
        ax.set_title(title, color="#F8FAFC", fontsize=11, fontweight="bold", pad=8)
        ax.tick_params(colors="#CBD5E1", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#475569")

    # Panel 1: Scenario A Final Map
    ax1 = axes[0, 0]
    style_ax(ax1, f"Scenario A: Baseline (No Firefighters)\nBurned+Active: {res_a['metrics']['total_burned_incl_active_cells']} cells ({res_a['metrics']['burned_area_ha']} ha)")
    ax1.imshow(res_a["frames"][-1], cmap=cell_cmap, vmin=0, vmax=3, origin="upper")
    ax1.contour(landscape.elevation_m, levels=7, colors="#FFFFFF", linewidths=0.45, alpha=0.25)
    ax1.scatter([config.initial_spark[1]], [config.initial_spark[0]], c="#FFD600", s=70, marker="*", zorder=6)
    _draw_wind_arrow(ax1, weather_schedule[0].blow_to_deg, f"Init\n{weather_schedule[0].wind_speed_kmh:.0f} km/h", xy=(10, 9), color="#90CAF9", length=5.5)
    _draw_wind_arrow(ax1, weather_schedule[-1].blow_to_deg, f"Post-Shift\n{weather_schedule[-1].wind_speed_kmh:.0f} km/h", xy=(53, 9), color="#FFAB91", length=5.5)
    ax1.set_xlabel("Col (West → East, 100 m/cell)", color="#CBD5E1", fontsize=8)
    ax1.set_ylabel("Row (North → South)", color="#CBD5E1", fontsize=8)

    # Panel 2: Scenario B Final Map + Unit Trajectories
    ax2 = axes[0, 1]
    style_ax(ax2, f"Scenario B: Optimised Multi-Agent Dispatch\nBurned+Active: {res_b['metrics']['total_burned_incl_active_cells']} cells ({res_b['metrics']['burned_area_ha']} ha)")
    ax2.imshow(res_b["frames"][-1], cmap=cell_cmap, vmin=0, vmax=3, origin="upper")
    ax2.contour(landscape.elevation_m, levels=7, colors="#FFFFFF", linewidths=0.45, alpha=0.25)
    # Depots
    dr = [d[0] for d in config.depots]
    dc = [d[1] for d in config.depots]
    ax2.scatter(dc, dr, c="#00E5FF", s=55, marker="s", edgecolors="#0F172A", linewidths=1.0, zorder=6, label="Refill Depot")
    # Trajectories
    dispatcher = res_b["dispatcher"]
    for u in dispatcher.units:
        tr = np.array(u.trajectory)
        ax2.plot(tr[:, 1], tr[:, 0], color=u.spec.color, lw=1.35, alpha=0.85, zorder=5)
        ax2.scatter([tr[-1, 1]], [tr[-1, 0]], c=u.spec.color, s=48, edgecolors="#0F172A", linewidths=0.8, zorder=7)
    ax2.scatter([config.initial_spark[1]], [config.initial_spark[0]], c="#FFD600", s=70, marker="*", zorder=8)
    _draw_wind_arrow(ax2, weather_schedule[-1].blow_to_deg, f"Post-Shift\n{weather_schedule[-1].wind_speed_kmh:.0f} km/h", xy=(53, 9), color="#FFAB91", length=5.5)
    ax2.set_xlabel("Col (West → East, 100 m/cell)", color="#CBD5E1", fontsize=8)
    ax2.set_ylabel("Row (North → South)", color="#CBD5E1", fontsize=8)

    # Panel 3: ML Risk Layer + Terrain Contours
    ax3 = axes[0, 2]
    src_short = "ML Engine 1 Risk" if "ml_engine1" in landscape.ml_risk_source else "Synthetic Risk"
    style_ax(ax3, f"{src_short} & Terrain ({landscape.ml_target_date})\nElevation Contours + Spark & Depots")
    im = ax3.imshow(landscape.ml_risk_prob, cmap="inferno", origin="upper")
    ax3.contour(landscape.elevation_m, levels=8, colors="#E2E8F0", linewidths=0.55, alpha=0.4)
    ax3.scatter(dc, dr, c="#00E5FF", s=50, marker="s", edgecolors="#0F172A", linewidths=0.9, zorder=6)
    ax3.scatter([config.initial_spark[1]], [config.initial_spark[0]], c="#76FF03", s=85, marker="*", zorder=7)
    cbar = fig.colorbar(im, ax=ax3, shrink=0.84, pad=0.03)
    cbar.ax.tick_params(colors="#CBD5E1", labelsize=7.5)
    cbar.set_label("Ignition Risk Prob.", color="#CBD5E1", fontsize=8)
    ax3.set_xlabel("Col (West → East)", color="#CBD5E1", fontsize=8)
    ax3.set_ylabel("Row (North → South)", color="#CBD5E1", fontsize=8)

    # Panel 4: Cumulative Burned + Active Area Over Time
    ax4 = axes[1, 0]
    style_ax(ax4, "Cumulative Burned Area Over Time")
    a_area = [t["total_burned_incl_active"] * config.cell_area_ha for t in ts_a]
    b_area = [t["total_burned_incl_active"] * config.cell_area_ha for t in ts_b]
    ax4.plot(times, a_area, color="#FF5252", lw=2.4, label="Scenario A: Baseline")
    ax4.plot(times, b_area, color="#00E5FF", lw=2.4, label="Scenario B: Multi-Agent")
    ax4.fill_between(times, b_area, a_area, color="#00E676", alpha=0.14, label="Area Saved")
    ax4.axvline(shift_min, color="#FFD600", ls="--", lw=1.5, label=f"Wind Shift ({shift_min} min)")
    ax4.set_xlabel("Elapsed Time (minutes)", color="#CBD5E1", fontsize=8.5)
    ax4.set_ylabel("Burned + Active Area (ha)", color="#CBD5E1", fontsize=8.5)
    ax4.grid(color="#334155", ls=":", lw=0.7)
    ax4.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC", fontsize=7.5, loc="upper left")

    # Panel 5: Active Burning Perimeter Cells Over Time
    ax5 = axes[1, 1]
    style_ax(ax5, "Active Burning Cells & Containment")
    a_act = [t["burning"] for t in ts_a]
    b_act = [t["burning"] for t in ts_b]
    ax5.plot(times, a_act, color="#FF7043", lw=2.3, label="Scenario A Active")
    ax5.plot(times, b_act, color="#76FF03", lw=2.3, label="Scenario B Active")
    ax5.axvline(shift_min, color="#FFD600", ls="--", lw=1.5, label=f"Wind Shift ({shift_min} min)")
    if res_b["metrics"]["contained"]:
        cmin = res_b["metrics"]["containment_time_min"]
        ax5.axvline(cmin, color="#00E5FF", ls="-.", lw=1.4, label=f"B Contained ({cmin} min)")
    ax5.set_xlabel("Elapsed Time (minutes)", color="#CBD5E1", fontsize=8.5)
    ax5.set_ylabel("Active Burning Cells", color="#CBD5E1", fontsize=8.5)
    ax5.grid(color="#334155", ls=":", lw=0.7)
    ax5.legend(facecolor="#0F172A", edgecolor="#475569", labelcolor="#F8FAFC", fontsize=7.5, loc="upper left")

    # Panel 6: Per-Unit Suppression & Resource Efficiency
    ax6 = axes[1, 2]
    style_ax(ax6, "Unit Performance Breakdown (Scenario B)")
    units_summary = res_b["metrics"]["fleet"]["units"]
    uids = [u["unit_id"] for u in units_summary]
    x = np.arange(len(uids))
    w = 0.36
    sup_vals = [u["cells_suppressed"] for u in units_summary]
    prot_vals = [u["cells_wet_protected"] for u in units_summary]
    water_kl = [u["water_used_l"] / 1000.0 for u in units_summary]

    b1 = ax6.bar(x - w / 2, sup_vals, width=w, color="#00E5FF", label="Extinguished Cells")
    b2 = ax6.bar(x + w / 2, prot_vals, width=w, color="#76FF03", label="Wet-Protected Cells")
    ax6.set_xticks(x)
    ax6.set_xticklabels(uids, color="#F8FAFC", fontsize=8.5)
    ax6.set_ylabel("Cells Treated", color="#CBD5E1", fontsize=8.5)
    ax6.set_ylim(0, max(max(sup_vals), max(prot_vals)) * 1.30)
    ax6.grid(axis="y", color="#334155", ls=":", lw=0.7)

    ax6_r = ax6.twinx()
    ax6_r.plot(x, water_kl, color="#FFD600", marker="o", lw=2.0, label="Water Used (kL)")
    ax6_r.set_ylabel("Water / Foam Used (×1,000 L)", color="#FFD600", fontsize=8.5)
    ax6_r.set_ylim(min(water_kl) * 0.72, max(water_kl) * 1.28)
    ax6_r.tick_params(colors="#FFD600", labelsize=8)
    ax6_r.spines["right"].set_edgecolor("#FFD600")
    ax6_r.spines["top"].set_visible(False)

    h1, l1 = ax6.get_legend_handles_labels()
    h2, l2 = ax6_r.get_legend_handles_labels()
    ax6.legend(
        h1 + h2, l1 + l2, facecolor="#0F172A", edgecolor="#475569",
        labelcolor="#F8FAFC", fontsize=7.2, loc="upper center", ncol=2,
    )

    # Shared Legend Strip
    legend_handles = [
        Patch(facecolor="#1B5E20", edgecolor="#64748B", label="Unburned"),
        Patch(facecolor="#FF3D00", edgecolor="#64748B", label="Burning"),
        Patch(facecolor="#1C1C1E", edgecolor="#64748B", label="Burned"),
        Patch(facecolor="#0288D1", edgecolor="#64748B", label="Suppressed Fireline"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.932),
        ncol=4,
        frameon=True,
        facecolor="#1E293B",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
        fontsize=8.5,
    )
    red = 100.0 * (
        res_a["metrics"]["total_burned_incl_active_cells"]
        - res_b["metrics"]["total_burned_incl_active_cells"]
    ) / max(res_a["metrics"]["total_burned_incl_active_cells"], 1)
    fig.suptitle(
        f"AgniShield — OOTY HACKS 2026 Mission 01: The Fireline  |  "
        f"Burned Area Reduction: {red:.1f}%  |  Seed={config.random_seed}",
        color="#F8FAFC",
        fontsize=14,
        fontweight="bold",
        y=0.975,
    )

    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_simulation_gif(
    output_path: Path,
    config: SimulationConfig,
    landscape: LandscapeData,
    res_a: Dict[str, object],
    res_b: Dict[str, object],
    weather_schedule: List[WeatherState],
) -> None:
    """Create side-by-side animated GIF comparing Baseline vs Multi-Agent Dispatch."""
    cell_cmap = ListedColormap(["#1B5E20", "#FF3D00", "#1C1C1E", "#0288D1"])
    state_markers = {
        AGENT_IDLE: "o",
        AGENT_MOVING: "^",
        AGENT_SUPPRESSING: "*",
        AGENT_COOLDOWN: "s",
    }

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11.2, 5.7), facecolor="#0F172A")
    fig.subplots_adjust(left=0.05, right=0.95, top=0.80, bottom=0.11, wspace=0.14)

    im_a = ax_a.imshow(res_a["frames"][0], cmap=cell_cmap, vmin=0, vmax=3, origin="upper")
    im_b = ax_b.imshow(res_b["frames"][0], cmap=cell_cmap, vmin=0, vmax=3, origin="upper")

    for ax, title in [(ax_a, "Scenario A: Baseline (No Firefighters)"), (ax_b, "Scenario B: Multi-Agent Dispatch")]:
        ax.contour(landscape.elevation_m, levels=6, colors="#FFFFFF", linewidths=0.35, alpha=0.22)
        ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=8)
        ax.tick_params(colors="#CBD5E1", labelsize=7.5)
        ax.set_xlabel("Col (100 m/cell)", color="#CBD5E1", fontsize=8)
        ax.set_ylabel("Row (100 m/cell)", color="#CBD5E1", fontsize=8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#475569")

    # Static depot markers on Scenario B
    dr = [d[0] for d in config.depots]
    dc = [d[1] for d in config.depots]
    ax_b.scatter(dc, dr, c="#00E5FF", s=45, marker="s", edgecolors="#0F172A", linewidths=0.9, zorder=5)

    # Dynamic unit artists on Scenario B
    unit_dots = []
    for spec in config.units:
        (line,) = ax_b.plot([], [], color=spec.color, lw=1.0, alpha=0.55, zorder=4)
        sc = ax_b.scatter([], [], c=spec.color, s=75, edgecolors="#0F172A", linewidths=0.8, zorder=7)
        unit_dots.append((line, sc, spec))

    # Dynamic wind arrows on both panels
    arrow_a = ax_a.annotate(
        "", xy=(10, 10), xytext=(10, 10),
        arrowprops=dict(arrowstyle="-|>", color="#90CAF9", lw=2.3, mutation_scale=14),
        zorder=9,
    )
    arrow_b = ax_b.annotate(
        "", xy=(10, 10), xytext=(10, 10),
        arrowprops=dict(arrowstyle="-|>", color="#90CAF9", lw=2.3, mutation_scale=14),
        zorder=9,
    )

    hud_top = fig.text(0.5, 0.92, "", color="#F8FAFC", fontsize=12, fontweight="bold", ha="center")
    hud_sub = fig.text(0.5, 0.865, "", color="#FFD600", fontsize=9.2, fontweight="bold", ha="center")
    hud_a = ax_a.text(
        0.02, 0.03, "", transform=ax_a.transAxes, color="#F8FAFC", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#0F172A", ec="#475569", alpha=0.85),
    )
    hud_b = ax_b.text(
        0.02, 0.03, "", transform=ax_b.transAxes, color="#F8FAFC", fontsize=8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#0F172A", ec="#475569", alpha=0.85),
    )

    legend_handles = [
        Patch(facecolor="#1B5E20", label="Unburned"),
        Patch(facecolor="#FF3D00", label="Burning"),
        Patch(facecolor="#1C1C1E", label="Burned"),
        Patch(facecolor="#0288D1", label="Suppressed"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=4,
        facecolor="#1E293B",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
        fontsize=8,
    )

    total_frames = len(res_a["frames"])
    # Include all steps and hold final frame briefly
    frame_indices = list(range(total_frames)) + [total_frames - 1] * 4
    trail_r = [[] for _ in config.units]
    trail_c = [[] for _ in config.units]
    # Precompute full trajectories for crisp slice lookup
    dispatcher = res_b["dispatcher"]
    trajs = [np.array(u.trajectory) for u in dispatcher.units]

    def update(frame_pos: int):
        idx = frame_indices[frame_pos]
        im_a.set_data(res_a["frames"][idx])
        im_b.set_data(res_b["frames"][idx])

        ta = res_a["timeseries"][idx]
        tb = res_b["timeseries"][idx]
        w = weather_schedule[idx]

        dx, dy = _wind_arrow_components(w.blow_to_deg, length=7.5)
        acolor = "#FFAB91" if w.wind_shifted else "#90CAF9"
        for arr in (arrow_a, arrow_b):
            arr.set_position((10.0, 10.0))
            arr.xy = (10.0 + dx, 10.0 + dy)
            arr.arrow_patch.set_color(acolor)

        shift_flag = "  [WIND SHIFT ACTIVE]" if w.wind_shifted else ""
        hud_top.set_text(
            f"AgniShield Wildfire Containment  |  Step {idx:02d}/{config.total_steps} ({idx * config.step_minutes:3d} min)"
        )
        hud_sub.set_text(
            f"Wind FROM {w.wind_dir_deg:.0f}° → Blowing TO {w.blow_to_deg:.0f}° @ {w.wind_speed_kmh:.1f} km/h{shift_flag}"
        )
        hud_sub.set_color("#FF8A65" if w.wind_shifted else "#90CAF9")

        hud_a.set_text(f"Burned+Active: {ta['total_burned_incl_active']} ha\nActive: {ta['burning']} cells")
        hud_b.set_text(
            f"Burned+Active: {tb['total_burned_incl_active']} ha\nActive: {tb['burning']} | Suppressed: {tb['suppressed']}"
        )

        # Update unit markers & trails
        usnaps = res_b["agent_frames"][idx]
        for k, (line, sc, spec) in enumerate(unit_dots):
            tr = trajs[k][: idx + 1]
            line.set_data(tr[:, 1], tr[:, 0])
            snap = usnaps[k]
            sc.set_offsets([[snap["col"], snap["row"]]])
            # Size boost when actively suppressing
            sc.set_sizes([125 if snap["state"] == AGENT_SUPPRESSING else 65])
            sc.set_edgecolors(["#FFFFFF" if snap["state"] == AGENT_SUPPRESSING else "#0F172A"])

        return [im_a, im_b, hud_top, hud_sub, hud_a, hud_b]

    anim = FuncAnimation(fig, update, frames=len(frame_indices), interval=160, blit=False)
    anim.save(output_path, writer=PillowWriter(fps=6))
    plt.close(fig)


def run_comparison(config: SimulationConfig = DEFAULT_CONFIG, output_dir: Path = OUTPUT_DIR) -> Dict[str, object]:
    """Run both scenarios, compute comparison metrics, and save all 4 output files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    landscape = load_landscape(config)
    weather_schedule, weather_source = build_weather_schedule(config)

    print("=" * 72)
    print("AgniShield — OOTY HACKS 2026 | Mission 01: The Fireline")
    print("=" * 72)
    print(f"Grid: {config.grid_size}x{config.grid_size} | Cell: {config.cell_size_m:.0f}m | Step: {config.step_minutes} min | Horizon: {config.total_steps} steps")
    print(f"ML Risk Source : {landscape.ml_risk_source} (date={landscape.ml_target_date})")
    print(f"Weather Source : {weather_source}")
    ws = config.weather.wind_shift
    print(f"Wind Shift     : Step {ws.step} ({ws.step * config.step_minutes} min) -> FROM {ws.new_wind_dir_deg:.0f} deg @ {ws.new_wind_speed_kmh:.1f} km/h")
    print("-" * 72)

    res_a = _run_scenario("Baseline (No Firefighters)", False, config, landscape, weather_schedule)
    res_b = _run_scenario("Optimised Multi-Agent Dispatch", True, config, landscape, weather_schedule)

    ma = res_a["metrics"]
    mb = res_b["metrics"]
    burned_saved = ma["total_burned_incl_active_cells"] - mb["total_burned_incl_active_cells"]
    red_pct = 100.0 * burned_saved / max(ma["total_burned_incl_active_cells"], 1)
    peak_red_pct = 100.0 * (ma["peak_burning_cells"] - mb["peak_burning_cells"]) / max(ma["peak_burning_cells"], 1)
    post_shift_red_pct = (
        100.0
        * (ma["post_shift_new_burned_cells"] - mb["post_shift_new_burned_cells"])
        / max(ma["post_shift_new_burned_cells"], 1)
    )
    fleet = mb["fleet"]

    comparison = {
        "burned_cells_saved": burned_saved,
        "area_saved_ha": round(burned_saved * config.cell_area_ha, 2),
        "area_saved_km2": round(burned_saved * config.cell_area_km2, 4),
        "burned_area_reduction_pct": round(red_pct, 2),
        "peak_burning_reduction_pct": round(peak_red_pct, 2),
        "post_shift_reduction_pct": round(post_shift_red_pct, 2),
        "cells_saved_per_1000l": round(
            burned_saved / max(fleet["total_water_used_l"] / 1000.0, 1e-6), 2
        ),
        "cells_saved_per_km": round(
            burned_saved / max(fleet["total_distance_km"], 1e-6), 2
        ),
    }

    payload: Dict[str, object] = {
        "mission": "OOTY HACKS 2026 - Mission 01: The Fireline",
        "simulation_type": "physics_informed_scenario_simulation",
        "validation_caveat": (
            "NASA FIRMS detections lack burn-perimeter progression rasters; "
            "results evaluate containment strategies under a physics-informed CA simulator."
        ),
        "config": {
            "grid_size": config.grid_size,
            "cell_size_m": config.cell_size_m,
            "step_minutes": config.step_minutes,
            "total_steps": config.total_steps,
            "random_seed": config.random_seed,
            "initial_spark": list(config.initial_spark),
            "depots": [list(d) for d in config.depots],
            "num_units": len(config.units),
        },
        "provenance": {
            "ml_risk_source": landscape.ml_risk_source,
            "ml_target_date": landscape.ml_target_date,
            "weather_source": weather_source,
        },
        "wind_shift_event": {
            "step": ws.step,
            "time_min": ws.step * config.step_minutes,
            "initial_wind_dir_from_deg": weather_schedule[0].wind_dir_deg,
            "initial_wind_blow_to_deg": weather_schedule[0].blow_to_deg,
            "initial_wind_speed_kmh": weather_schedule[0].wind_speed_kmh,
            "new_wind_dir_from_deg": ws.new_wind_dir_deg,
            "new_wind_blow_to_deg": (ws.new_wind_dir_deg + 180.0) % 360.0,
            "new_wind_speed_kmh": ws.new_wind_speed_kmh,
            "label": ws.label,
        },
        "scenario_a": ma,
        "scenario_b": mb,
        "comparison": comparison,
        "timeseries_a": res_a["timeseries"],
        "timeseries_b": res_b["timeseries"],
    }

    metrics_path = output_dir / "metrics.json"
    table_path = output_dir / "comparison_table.md"
    png_path = output_dir / "comparison.png"
    gif_path = output_dir / "simulation.gif"

    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _write_comparison_table(table_path, payload)
    _save_comparison_png(png_path, config, landscape, res_a, res_b, weather_schedule)
    _save_simulation_gif(gif_path, config, landscape, res_a, res_b, weather_schedule)

    print(f"Scenario A (Baseline)  : {ma['total_burned_incl_active_cells']} cells ({ma['burned_area_ha']} ha) | Contained: {ma['contained']}")
    print(f"Scenario B (MultiAgent): {mb['total_burned_incl_active_cells']} cells ({mb['burned_area_ha']} ha) | Contained: {mb['contained']} (t={mb['containment_time_min']} min)")
    print(f"Burned Area Reduction  : {comparison['burned_cells_saved']} cells saved ({comparison['burned_area_reduction_pct']:.2f}%)")
    print(f"Post-Shift Reduction   : {comparison['post_shift_reduction_pct']:.2f}%")
    print(f"Fleet Usage            : {fleet['total_water_used_l']:,.0f} L | {fleet['total_distance_km']:.2f} km | {fleet['total_refills']} refills")
    print("-" * 72)
    print(f"Saved: {metrics_path}")
    print(f"Saved: {table_path}")
    print(f"Saved: {png_path}")
    print(f"Saved: {gif_path}")
    print("=" * 72)
    return payload


if __name__ == "__main__":
    run_comparison()
