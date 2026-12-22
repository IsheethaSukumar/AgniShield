"""Multi-agent firefighting state machine & risk-aware frontier dispatch.

States (strictly enforced):
  - IDLE        : Available and awaiting a frontier target (or no active fire)
  - MOVING      : En route to an assigned frontier cell or refill depot
  - SUPPRESSING : Actively applying water/foam on perimeter frontier cells
  - COOLDOWN    : Post-suppression tactical reset or depot water/foam refill

Key intelligence:
  - Prioritizes high-risk downwind active perimeter frontier cells from
    `compute_frontier_priority_map()` instead of already-burned cells.
  - Dynamically re-evaluates targets each step, adapting instantly when the
    mid-simulation wind shift reverses the head fire direction.
  - Deconflicts targets across all 5 units so agents spread along the fireline
    rather than dogpiling a single cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from sim_config import (
    AGENT_COOLDOWN,
    AGENT_IDLE,
    AGENT_MOVING,
    AGENT_SUPPRESSING,
    ALL_AGENT_STATES,
    CELL_BURNING,
    CELL_SUPPRESSED,
    CELL_UNBURNED,
    SimulationConfig,
    UnitSpec,
)
from spread_model import (
    NEIGHBORS_8,
    LandscapeData,
    WeatherState,
    compute_frontier_priority_map,
)


def _grid_dist(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _move_toward(
    pos: Tuple[int, int],
    target: Tuple[int, int],
    max_steps: int,
) -> Tuple[Tuple[int, int], float]:
    """Move greedily toward `target` up to `max_steps` Chebyshev grid moves."""
    r, c = pos
    tr, tc = target
    moved_euclid = 0.0
    for _ in range(max_steps):
        if (r, c) == (tr, tc):
            break
        dr = int(np.sign(tr - r))
        dc = int(np.sign(tc - c))
        r += dr
        c += dc
        moved_euclid += float(np.hypot(dr, dc))
    return (r, c), moved_euclid


@dataclass
class FirefightingUnit:
    """State and telemetry container for a single autonomous firefighting unit."""

    spec: UnitSpec
    pos: Tuple[int, int]
    state: str = AGENT_IDLE
    water_l: float = 0.0
    cooldown_timer: int = 0
    cooldown_reason: str = ""  # "", "TACTICAL", or "REFILL"
    target: Optional[Tuple[int, int]] = None
    target_mode: str = "NONE"  # "NONE", "FRONTIER", or "DEPOT"

    # Cumulative telemetry
    total_distance_cells: float = 0.0
    total_water_used_l: float = 0.0
    cells_suppressed: int = 0
    cells_wet_protected: int = 0
    refill_count: int = 0
    suppress_actions: int = 0
    state_ticks: Dict[str, int] = field(default_factory=lambda: {s: 0 for s in ALL_AGENT_STATES})
    trajectory: List[Tuple[int, int]] = field(default_factory=list)
    state_history: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.water_l = float(self.spec.tank_capacity_l)
        self.trajectory.append(self.pos)
        self.state_history.append(self.state)

    def record_tick_state(self) -> None:
        self.state_ticks[self.state] += 1
        self.trajectory.append(self.pos)
        self.state_history.append(self.state)

    def snapshot(self) -> Dict[str, object]:
        return {
            "unit_id": self.spec.unit_id,
            "unit_type": self.spec.unit_type,
            "row": self.pos[0],
            "col": self.pos[1],
            "state": self.state,
            "water_l": round(self.water_l, 1),
            "water_pct": round(100.0 * self.water_l / self.spec.tank_capacity_l, 1),
            "target": list(self.target) if self.target is not None else None,
            "target_mode": self.target_mode,
            "cooldown_timer": self.cooldown_timer,
            "cooldown_reason": self.cooldown_reason,
            "color": self.spec.color,
        }

    def summary(self, cell_size_km: float) -> Dict[str, object]:
        return {
            "unit_id": self.spec.unit_id,
            "unit_type": self.spec.unit_type,
            "final_state": self.state,
            "distance_cells": round(self.total_distance_cells, 2),
            "distance_km": round(self.total_distance_cells * cell_size_km, 2),
            "water_used_l": round(self.total_water_used_l, 1),
            "water_remaining_l": round(self.water_l, 1),
            "tank_capacity_l": self.spec.tank_capacity_l,
            "cells_suppressed": self.cells_suppressed,
            "cells_wet_protected": self.cells_wet_protected,
            "suppress_actions": self.suppress_actions,
            "refill_count": self.refill_count,
            "state_ticks": dict(self.state_ticks),
        }


class MultiAgentDispatcher:
    """Coordinates 5 firefighting units via a risk-prioritized frontier dispatch."""

    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.units: List[FirefightingUnit] = [
            FirefightingUnit(spec=spec, pos=spec.start_pos) for spec in config.units
        ]
        self.depots: Tuple[Tuple[int, int], ...] = config.depots

    def _nearest_depot(self, pos: Tuple[int, int]) -> Tuple[int, int]:
        return min(self.depots, key=lambda d: _grid_dist(pos, d))

    def _assign_frontier_targets(
        self,
        available_units: List[FirefightingUnit],
        frontier_cells: List[Tuple[int, int]],
        priority_map: np.ndarray,
    ) -> Dict[str, Tuple[int, int]]:
        """Deconflicted utility-minus-distance assignment across frontier cells."""
        if not available_units or not frontier_cells:
            return {}

        # Sort candidates by descending risk priority
        candidates = sorted(
            frontier_cells,
            key=lambda rc: priority_map[rc[0], rc[1]],
            reverse=True,
        )
        # Keep top candidates for fast, clean spatial dispersion
        top_k = max(len(available_units) * 6, 30)
        candidates = candidates[:top_k]

        assignments: Dict[str, Tuple[int, int]] = {}
        claimed: List[Tuple[int, int]] = []

        # Track targets already claimed by other units so we spread along the fireline
        for u in self.units:
            if u not in available_units and u.target is not None and u.target_mode == "FRONTIER":
                claimed.append(u.target)

        for unit in available_units:
            best_cell: Optional[Tuple[int, int]] = None
            best_score = -1e9
            for rc in candidates:
                dist = _grid_dist(unit.pos, rc)
                travel_steps = dist / max(unit.spec.max_move_cells_per_step, 1)
                risk_val = float(priority_map[rc[0], rc[1]])

                # Penalize clustering near already-assigned unit targets
                crowding_penalty = 0.0
                for other in claimed:
                    d_other = _grid_dist(rc, other)
                    if d_other < 3.5:
                        crowding_penalty += (3.5 - d_other) * 0.65

                score = 2.05 * risk_val - 0.55 * travel_steps - crowding_penalty
                if score > best_score:
                    best_score = score
                    best_cell = rc

            if best_cell is not None:
                assignments[unit.spec.unit_id] = best_cell
                claimed.append(best_cell)

        return assignments

    def _apply_suppression(
        self,
        unit: FirefightingUnit,
        grid: np.ndarray,
        burn_age: np.ndarray,
        wetness: np.ndarray,
        priority_map: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[int, int]:
        """Apply water/foam at unit's position targeting active frontier cells."""
        n = self.config.grid_size
        r, c = unit.pos
        rad = unit.spec.suppress_radius
        dose = min(unit.water_l, unit.spec.water_per_suppress_l)
        if dose <= 0.0:
            return 0, 0

        # Prioritize burning cells inside reach (never waste effort on CELL_BURNED)
        burning_targets: List[Tuple[int, int]] = []
        buffer_targets: List[Tuple[int, int]] = []
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < n and 0 <= nc < n):
                    continue
                if grid[nr, nc] == CELL_BURNING:
                    burning_targets.append((nr, nc))
                elif grid[nr, nc] == CELL_UNBURNED:
                    # Wet nearby unburned fuel cells only if adjacent to active fire
                    if any(
                        0 <= nr + ar < n and 0 <= nc + ac < n and grid[nr + ar, nc + ac] == CELL_BURNING
                        for ar, ac in NEIGHBORS_8
                    ):
                        buffer_targets.append((nr, nc))

        burning_targets.sort(key=lambda rc: priority_map[rc[0], rc[1]], reverse=True)

        suppressed_here = 0
        protected_here = 0

        # Extinguish burning cells up to capacity of this burst (max 3 burning cells per drop)
        for tr, tc in burning_targets[:3]:
            if rng.random() <= unit.spec.suppress_power:
                grid[tr, tc] = CELL_SUPPRESSED
                burn_age[tr, tc] = 0
                wetness[tr, tc] = min(1.0, wetness[tr, tc] + 0.85)
                suppressed_here += 1
            else:
                # Partial knockdown still wets the cell
                wetness[tr, tc] = min(1.0, wetness[tr, tc] + 0.45)

        # Lay preventive wet firebreak foam on adjacent downwind unburned edge (up to 2 cells)
        for tr, tc in buffer_targets[:2]:
            wetness[tr, tc] = min(1.0, wetness[tr, tc] + 0.65)
            protected_here += 1

        if suppressed_here > 0 or protected_here > 0:
            unit.water_l = max(0.0, unit.water_l - dose)
            unit.total_water_used_l += dose
            unit.suppress_actions += 1
            unit.cells_suppressed += suppressed_here
            unit.cells_wet_protected += protected_here

        return suppressed_here, protected_here

    def step(
        self,
        grid: np.ndarray,
        burn_age: np.ndarray,
        wetness: np.ndarray,
        landscape: LandscapeData,
        weather: WeatherState,
        step_idx: int,
    ) -> Dict[str, object]:
        """Advance all 5 firefighting units by one 10-minute step."""
        rng = np.random.default_rng(self.config.random_seed * 9_973 + step_idx * 313)

        priority_map, frontier_cells = compute_frontier_priority_map(
            grid, landscape, weather, self.config
        )
        # If no edge frontier exists but isolated burning cells remain, target them
        if not frontier_cells:
            br, bc = np.where(grid == CELL_BURNING)
            frontier_cells = [(int(r), int(c)) for r, c in zip(br, bc)]
            for r, c in frontier_cells:
                priority_map[r, c] = 1.0

        # 1. Handle units currently in COOLDOWN (either tactical reset or depot refill)
        active_for_dispatch: List[FirefightingUnit] = []
        for unit in self.units:
            if unit.state == AGENT_COOLDOWN:
                unit.cooldown_timer -= 1
                if unit.cooldown_timer <= 0:
                    if unit.cooldown_reason == "REFILL":
                        unit.water_l = float(unit.spec.tank_capacity_l)
                        unit.refill_count += 1
                    unit.cooldown_reason = ""
                    unit.state = AGENT_IDLE
                    unit.target = None
                    unit.target_mode = "NONE"
                else:
                    unit.record_tick_state()
                    continue

            # Check if unit needs refill before taking a new fireline task
            if unit.water_l < unit.spec.water_per_suppress_l:
                depot = self._nearest_depot(unit.pos)
                unit.target = depot
                unit.target_mode = "DEPOT"
                if unit.pos == depot:
                    unit.state = AGENT_COOLDOWN
                    unit.cooldown_reason = "REFILL"
                    unit.cooldown_timer = unit.spec.refill_cooldown_steps
                    unit.record_tick_state()
                else:
                    new_pos, moved = _move_toward(unit.pos, depot, unit.spec.max_move_cells_per_step)
                    unit.pos = new_pos
                    unit.total_distance_cells += moved
                    unit.state = AGENT_MOVING
                    if unit.pos == depot:
                        # Arrived at depot: begin refill cooldown next check or immediately flag
                        unit.cooldown_reason = "REFILL"
                        unit.cooldown_timer = unit.spec.refill_cooldown_steps
                        unit.state = AGENT_COOLDOWN
                    unit.record_tick_state()
                continue

            active_for_dispatch.append(unit)

        # 2. Assign frontier targets dynamically to available units
        assignments = self._assign_frontier_targets(
            active_for_dispatch, frontier_cells, priority_map
        )

        step_suppressed = 0
        step_protected = 0

        for unit in active_for_dispatch:
            target = assignments.get(unit.spec.unit_id)
            if target is None:
                unit.state = AGENT_IDLE
                unit.target = None
                unit.target_mode = "NONE"
                unit.record_tick_state()
                continue

            unit.target = target
            unit.target_mode = "FRONTIER"

            dist = _grid_dist(unit.pos, target)
            if dist > unit.spec.suppress_radius:
                new_pos, moved = _move_toward(unit.pos, target, unit.spec.max_move_cells_per_step)
                unit.pos = new_pos
                unit.total_distance_cells += moved
                unit.state = AGENT_MOVING
                # If the unit reached within suppression range this step, engage immediately!
                if _grid_dist(unit.pos, target) <= unit.spec.suppress_radius:
                    sup, prot = self._apply_suppression(
                        unit, grid, burn_age, wetness, priority_map, rng
                    )
                    if sup > 0 or prot > 0:
                        unit.state = AGENT_SUPPRESSING
                        step_suppressed += sup
                        step_protected += prot
                        # Tactical cooldown applies on next tick if bursts complete or tank empty
                        if unit.water_l < unit.spec.water_per_suppress_l:
                            unit.cooldown_reason = "REFILL"
                            unit.target = self._nearest_depot(unit.pos)
                            unit.target_mode = "DEPOT"
                        elif unit.spec.cooldown_after_suppress > 0:
                            # Schedule brief cooldown when tank crosses half-step rhythm
                            if unit.suppress_actions % 2 == 0:
                                unit.state = AGENT_SUPPRESSING
                                unit.cooldown_timer = unit.spec.cooldown_after_suppress
                                unit.cooldown_reason = "TACTICAL"
            else:
                sup, prot = self._apply_suppression(
                    unit, grid, burn_age, wetness, priority_map, rng
                )
                if sup > 0 or prot > 0:
                    unit.state = AGENT_SUPPRESSING
                    step_suppressed += sup
                    step_protected += prot
                    if unit.water_l < unit.spec.water_per_suppress_l:
                        unit.cooldown_reason = "REFILL"
                        unit.target = self._nearest_depot(unit.pos)
                        unit.target_mode = "DEPOT"
                    elif unit.spec.cooldown_after_suppress > 0 and unit.suppress_actions % 2 == 0:
                        unit.cooldown_timer = unit.spec.cooldown_after_suppress
                        unit.cooldown_reason = "TACTICAL"
                else:
                    unit.state = AGENT_IDLE

            unit.record_tick_state()

        # After logging SUPPRESSING frame, transition units flagged for tactical cooldown
        for unit in self.units:
            if (
                unit.state == AGENT_SUPPRESSING
                and unit.cooldown_reason == "TACTICAL"
                and unit.cooldown_timer > 0
            ):
                unit.state = AGENT_COOLDOWN

        return {
            "step": step_idx,
            "frontier_count": len(frontier_cells),
            "step_suppressed": step_suppressed,
            "step_protected": step_protected,
            "units": [u.snapshot() for u in self.units],
            "state_counts": {
                s: sum(1 for u in self.units if u.state == s) for s in ALL_AGENT_STATES
            },
        }

    def fleet_summary(self) -> Dict[str, object]:
        cell_km = self.config.cell_size_km
        units_out = [u.summary(cell_km) for u in self.units]
        total_dist_km = sum(u.total_distance_cells * cell_km for u in self.units)
        total_water_l = sum(u.total_water_used_l for u in self.units)
        total_suppressed = sum(u.cells_suppressed for u in self.units)
        total_protected = sum(u.cells_wet_protected for u in self.units)
        total_refills = sum(u.refill_count for u in self.units)
        total_state_ticks = {
            s: sum(u.state_ticks[s] for u in self.units) for s in ALL_AGENT_STATES
        }
        return {
            "num_units": len(self.units),
            "total_distance_km": round(total_dist_km, 2),
            "avg_distance_per_unit_km": round(total_dist_km / len(self.units), 2),
            "total_water_used_l": round(total_water_l, 1),
            "total_cells_suppressed": total_suppressed,
            "total_cells_wet_protected": total_protected,
            "total_refills": total_refills,
            "fleet_state_ticks": total_state_ticks,
            "units": units_out,
        }
