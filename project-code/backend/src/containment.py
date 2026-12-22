"""Autonomous Multi-Agent Containment: A* Pathfinding, 4-Way Benchmark & Decision Logs."""

from __future__ import annotations

import heapq
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .blackout_clean import GRID_SIZE
from .engine2_ca_physics import NEIGHBORS_8


def astar_next_step(
    start: tuple[int, int],
    goal: tuple[int, int],
    walkable: np.ndarray,
    elev: np.ndarray,
    speed_cells: float,
) -> tuple[tuple[int, int], float]:
    """Find shortest terrain-aware A* path avoiding water/active-fire barriers and advance by speed_cells."""
    if start == goal:
        return start, 0.0

    # Fast fallback if direct line is short and walkable
    sr, sc = start
    gr, gc = goal
    open_heap: list[tuple[float, int, tuple[int, int]]] = [(float(np.hypot(gr - sr, gc - sc)), 0, start)]
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}
    closed: set[tuple[int, int]] = set()
    expansions = 0

    while open_heap and expansions < 1200:
        _, _, cur = heapq.heappop(open_heap)
        if cur == goal:
            break
        if cur in closed:
            continue
        closed.add(cur)
        expansions += 1
        cr, cc = cur

        for dr, dc in NEIGHBORS_8:
            nr, nc = cr + dr, cc + dc
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                continue
            nxt = (nr, nc)
            if nxt != goal and not walkable[nr, nc]:
                continue
            step_cost = 1.4142 if (dr != 0 and dc != 0) else 1.0
            slope_penalty = 0.005 * max(0.0, float(elev[nr, nc] - elev[cr, cc]))
            tentative_g = g_score[cur] + step_cost + slope_penalty
            if tentative_g < g_score.get(nxt, 1e9):
                came_from[nxt] = cur
                g_score[nxt] = tentative_g
                h = float(np.hypot(gr - nr, gc - nc))
                heapq.heappush(open_heap, (tentative_g + h, expansions, nxt))

    # Reconstruct path
    path = [goal]
    cur = goal
    if cur not in came_from:
        # Fallback: direct step toward goal
        dist = float(np.hypot(gr - sr, gc - sc))
        step_d = min(speed_cells, dist)
        nr = int(np.clip(round(sr + step_d * (gr - sr) / max(dist, 1e-6)), 0, GRID_SIZE - 1))
        nc = int(np.clip(round(sc + step_d * (gc - sc) / max(dist, 1e-6)), 0, GRID_SIZE - 1))
        return (nr, nc), round(step_d * 0.1, 3)

    while cur != start:
        cur = came_from[cur]
        path.append(cur)
    path.reverse()

    # Advance along A* path up to speed_cells
    steps_budget = max(1, int(round(speed_cells)))
    pos_idx = min(steps_budget, len(path) - 1)
    traveled_cells = 0.0
    for idx in range(1, pos_idx + 1):
        dr = abs(path[idx][0] - path[idx - 1][0])
        dc = abs(path[idx][1] - path[idx - 1][1])
        traveled_cells += 1.4142 if (dr == 1 and dc == 1) else 1.0
    return (int(path[pos_idx][0]), int(path[pos_idx][1])), round(traveled_cells * 0.1, 3)


def _vectorized_ca_step(state: np.ndarray, prob_cube: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    burning = state == 1
    if not np.any(burning):
        return state.copy()
    p_not = np.ones((GRID_SIZE, GRID_SIZE), dtype=float)
    for k, (dr, dc) in enumerate(NEIGHBORS_8):
        sr0, sr1 = max(0, -dr), min(GRID_SIZE, GRID_SIZE - dr)
        sc0, sc1 = max(0, -dc), min(GRID_SIZE, GRID_SIZE - dc)
        dr0, dr1 = max(0, dr), min(GRID_SIZE, GRID_SIZE + dr)
        dc0, dc1 = max(0, dc), min(GRID_SIZE, GRID_SIZE + dc)
        p_not[dr0:dr1, dc0:dc1] *= np.where(burning[sr0:sr1, sc0:sc1], 1.0 - prob_cube[sr0:sr1, sc0:sc1, k], 1.0)
    new_ign = (state == 0) & (rng.random((GRID_SIZE, GRID_SIZE)) < (1.0 - p_not))
    nxt = state.copy()
    nxt[burning] = 2
    nxt[new_ign] = 1
    return nxt


def run_containment_benchmark(
    terrain: pd.DataFrame,
    resources_df: pd.DataFrame,
    burning_init: np.ndarray,
    affected_init: np.ndarray,
    prob_cube: np.ndarray,
    lookahead_risk: np.ndarray,
    uncertainty_map: np.ndarray,
    steps: int = 18,
    record_frames: bool = False,
    dispatch_risk_weight: float = 0.5,
) -> dict:
    """Compare 4 strategies: No-Intervention, Random Dispatch, Nearest-Fire, and AgniShield Adaptive (A*)."""
    elev = terrain["elevation_m"].to_numpy().reshape(GRID_SIZE, GRID_SIZE)
    water = (terrain["land_cover"].astype(str).str.lower() == "water").to_numpy().reshape(GRID_SIZE, GRID_SIZE)

    def run_policy(mode: str) -> dict:
        rng = np.random.default_rng(101)
        state = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)  # 0=safe, 1=burning, 2=burned, 3=firebreak
        state[affected_init >= 0.30] = 2
        state[burning_init >= 0.25] = 1

        units = []
        for _, u in resources_df.iterrows():
            idx = int(str(u["start_cell"])[1:])
            units.append({
                "unit_id": str(u["unit_id"]),
                "r": idx // GRID_SIZE, "c": idx % GRID_SIZE,
                "speed_cells": float(u["speed_m_per_min"]) * 10.0 / 100.0,
                "cap": int(u["capacity_cells"]), "rem": int(u["capacity_cells"]),
                "cd_ticks": max(1, int(round(float(u["cooldown_min"]) / 10.0))),
                "wait": 0, "dist_km": 0.0, "actions": 0,
            })

        containment_tick = steps
        frames = []
        decision_logs = []
        recommended_firebreaks = []

        for tick in range(1, steps + 1):
            br, bc = np.where(state == 1)
            if len(br) == 0:
                containment_tick = min(containment_tick, tick - 1)
                if record_frames:
                    frames.append({
                        "tick": tick, "burned": int(np.sum((state == 1) | (state == 2))),
                        "burning": 0, "firebreaks": int(np.sum(state == 3)),
                        "grid": state.ravel().tolist(),
                        "units": [{"id": str(u["unit_id"]), "r": int(u["r"]), "c": int(u["c"]), "rem": int(u["rem"]), "wait": int(u["wait"])} for u in units],
                    })
                break

            walkable = (~water) & (state != 1)
            if mode != "no_intervention":
                ready_idx = [i for i, u in enumerate(units) if u["wait"] == 0 and u["rem"] > 0]
                for u in units:
                    if u["wait"] > 0:
                        u["wait"] -= 1
                        if u["wait"] == 0:
                            u["rem"] = u["cap"]

                if ready_idx:
                    if mode == "random":
                        targets = list(zip(br.tolist(), bc.tolist()))
                        for ui in ready_idx:
                            u = units[ui]
                            tr, tc = targets[int(rng.integers(0, len(targets)))]
                            new_pos, d_km = astar_next_step((u["r"], u["c"]), (tr, tc), walkable, elev, u["speed_cells"])
                            u["r"], u["c"] = new_pos
                            u["dist_km"] += d_km
                            if np.hypot(u["r"] - tr, u["c"] - tc) <= 1.5:
                                state[tr, tc] = 3
                                u["rem"] -= 1; u["actions"] += 1
                                if u["rem"] <= 0:
                                    u["wait"] = u["cd_ticks"]
                    elif mode == "baseline":
                        targets = list(zip(br.tolist(), bc.tolist()))
                        for ui in ready_idx:
                            u = units[ui]
                            tr, tc = min(targets, key=lambda rc: abs(rc[0] - u["r"]) + abs(rc[1] - u["c"]))
                            new_pos, d_km = astar_next_step((u["r"], u["c"]), (tr, tc), walkable, elev, u["speed_cells"])
                            u["r"], u["c"] = new_pos
                            u["dist_km"] += d_km
                            if np.hypot(u["r"] - tr, u["c"] - tc) <= 1.5:
                                state[tr, tc] = 3
                                u["rem"] -= 1; u["actions"] += 1
                                if u["rem"] <= 0:
                                    u["wait"] = u["cd_ticks"]
                    else:
                        # AgniShield Adaptive: rank burning fire-head + downwind cells by outward spread & lookahead
                        out_risk = np.sum(prob_cube, axis=2)
                        head_cells = sorted(
                            [
                                (
                                    r, c,
                                    float(out_risk[r, c])
                                    + dispatch_risk_weight * float(lookahead_risk[r, c])
                                    + 0.2 * float(uncertainty_map[r, c]),
                                )
                                for r, c in zip(br, bc)
                            ],
                            key=lambda x: -x[2],
                        )
                        targets = [(r, c) for r, c, _ in head_cells[:max(len(ready_idx) * 3, 18)]]
                        score_map = {(r, c): s for r, c, s in head_cells}

                        if tick == 1:
                            recommended_firebreaks = [
                                {"row": int(r), "col": int(c), "priority_score": float(round(s, 3))}
                                for r, c, s in head_cells[:6]
                            ]

                        cost = np.zeros((len(ready_idx), len(targets)))
                        for i, ui in enumerate(ready_idx):
                            u = units[ui]
                            for j, (tr, tc) in enumerate(targets):
                                travel_ticks = float(np.hypot(tr - u["r"], tc - u["c"])) / max(u["speed_cells"], 0.1)
                                cost[i, j] = (travel_ticks + 0.5) / (0.25 + score_map[(tr, tc)])

                        r_ind, c_ind = linear_sum_assignment(cost)
                        for i, j in zip(r_ind, c_ind):
                            u = units[ready_idx[i]]
                            tr, tc = targets[j]
                            new_pos, d_km = astar_next_step((u["r"], u["c"]), (tr, tc), walkable, elev, u["speed_cells"])
                            u["r"], u["c"] = new_pos
                            u["dist_km"] += d_km
                            acted = False
                            if np.hypot(u["r"] - tr, u["c"] - tc) <= 1.5:
                                state[tr, tc] = 3
                                u["rem"] -= 1; u["actions"] += 1
                                acted = True
                                if u["rem"] <= 0:
                                    u["wait"] = u["cd_ticks"]
                            if tick <= 5 or acted:
                                decision_logs.append({
                                    "tick": int(tick),
                                    "unit_id": str(u["unit_id"]),
                                    "target": [int(tr), int(tc)],
                                    "moved_to": [int(u["r"]), int(u["c"])],
                                    "action": "contained_firebreak" if acted else "astar_en_route",
                                    "reason": f"High outward spread ({round(float(out_risk[tr, tc]), 2)}) & 60m risk ({round(float(lookahead_risk[tr, tc]), 2)})",
                                })

            state = _vectorized_ca_step(state, prob_cube, rng)
            if record_frames:
                frames.append({
                    "tick": tick,
                    "burned": int(np.sum((state == 1) | (state == 2))),
                    "burning": int(np.sum(state == 1)),
                    "firebreaks": int(np.sum(state == 3)),
                    "grid": state.ravel().tolist(),
                    "units": [{"id": str(u["unit_id"]), "r": int(u["r"]), "c": int(u["c"]), "rem": int(u["rem"]), "wait": int(u["wait"])} for u in units],
                })

        burned = int(np.sum((state == 1) | (state == 2)))
        res = {
            "burned_cells": int(burned),
            "burned_ha": int(burned),
            "containment_time_min": int(containment_tick * 10),
            "resource_consumption_cells": int(sum(u["actions"] for u in units)),
            "total_unit_travel_km": round(float(sum(u["dist_km"] for u in units)), 2),
        }
        if mode == "adaptive":
            res["decision_logs"] = decision_logs[:25]
            res["recommended_firebreaks"] = recommended_firebreaks
        if record_frames:
            res["frames"] = frames
        return res

    no_int = run_policy("no_intervention")
    rand_res = run_policy("random")
    base = run_policy("baseline")
    adapt = run_policy("adaptive")
    return {
        "no_intervention": no_int,
        "random_dispatch": rand_res,
        "baseline": base,
        "agnishield_adaptive": adapt,
        "cells_saved_vs_no_intervention": int(no_int["burned_cells"] - adapt["burned_cells"]),
        "cells_saved_vs_random": int(rand_res["burned_cells"] - adapt["burned_cells"]),
        "cells_saved_vs_baseline": int(base["burned_cells"] - adapt["burned_cells"]),
        "pct_reduction_vs_no_intervention": round(100.0 * (no_int["burned_cells"] - adapt["burned_cells"]) / max(no_int["burned_cells"], 1), 2),
        "pct_reduction_vs_baseline": round(100.0 * (base["burned_cells"] - adapt["burned_cells"]) / max(base["burned_cells"], 1), 2),
    }
