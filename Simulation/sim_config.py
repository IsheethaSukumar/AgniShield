"""Configuration for AgniShield Wildfire Simulation & Multi-Agent Containment.

OOTY HACKS 2026 — Mission 01: The Fireline
All parameters align with operational constraints:
  - 64 x 64 spatial grid
  - 100 m per cell (1.0 hectare / 0.01 km^2 per cell)
  - 10 minutes per simulation step
  - 5 firefighting units with movement, capacity, refill, and cooldown limits
  - 100% offline-capable with optional read-only ML output integration
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Paths (relative to repository root; existing ML files are strictly read-only)
# ---------------------------------------------------------------------------
SIM_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = SIM_DIR.parent
OUTPUT_DIR: Path = SIM_DIR / "outputs"

DATASET_PROCESSED_DIR: Path = REPO_ROOT / "project-code" / "Dataset" / "processed"
ML_ENGINE1_RISK_CSV: Path = DATASET_PROCESSED_DIR / "engine1_grid_predictions.csv"
ML_ENGINE2_SPREAD_CSV: Path = DATASET_PROCESSED_DIR / "engine2_spread_predictions.csv"
WEATHER_CLEANED_CSV: Path = DATASET_PROCESSED_DIR / "cleaned" / "weather_cleaned.csv"

# ---------------------------------------------------------------------------
# Cell states
# ---------------------------------------------------------------------------
CELL_UNBURNED: int = 0
CELL_BURNING: int = 1
CELL_BURNED: int = 2
CELL_SUPPRESSED: int = 3  # Extinguished / wetted firebreak barrier

CELL_STATE_NAMES: Dict[int, str] = {
    CELL_UNBURNED: "UNBURNED",
    CELL_BURNING: "BURNING",
    CELL_BURNED: "BURNED",
    CELL_SUPPRESSED: "SUPPRESSED",
}

# ---------------------------------------------------------------------------
# Firefighting unit state machine states
# ---------------------------------------------------------------------------
AGENT_IDLE: str = "IDLE"
AGENT_MOVING: str = "MOVING"
AGENT_SUPPRESSING: str = "SUPPRESSING"
AGENT_COOLDOWN: str = "COOLDOWN"

ALL_AGENT_STATES: Tuple[str, ...] = (
    AGENT_IDLE,
    AGENT_MOVING,
    AGENT_SUPPRESSING,
    AGENT_COOLDOWN,
)


@dataclass(frozen=True)
class WindShiftEvent:
    """Mid-simulation wind shift event to evaluate adaptability."""

    step: int = 7  # 7 * 10 min = 70 min (mid-containment wind shift)
    new_wind_dir_deg: float = 230.0  # Meteorological FROM direction (SW wind -> blows NE)
    new_wind_speed_kmh: float = 21.5
    label: str = "Mid-sim SW wind shift (gust)"


@dataclass(frozen=True)
class WeatherConfig:
    """Initial atmospheric conditions (defaults anchored to Ooty dry season 2024-04-23)."""

    start_datetime_ist: str = "2024-04-23 14:00:00"
    temp_c: float = 24.5
    rh_pct: float = 27.0
    wind_speed_kmh: float = 13.6
    wind_dir_deg: float = 95.0  # Meteorological FROM direction (~East -> blows West)
    soil_moisture: float = 0.168
    use_weather_csv: bool = True
    wind_shift: WindShiftEvent = field(default_factory=WindShiftEvent)


@dataclass(frozen=True)
class UnitSpec:
    """Operational specification for a single firefighting unit."""

    unit_id: str
    unit_type: str
    home_depot: Tuple[int, int]
    start_pos: Tuple[int, int]
    max_move_cells_per_step: int  # Grid cells per 10-min step (Chebyshev/Manhattan limit)
    tank_capacity_l: float        # Water/foam tank capacity in liters
    water_per_suppress_l: float   # Liters consumed per suppression action
    suppress_radius: int          # Neighborhood radius (1 = target + adjacent burning cells)
    suppress_power: float         # Probability / effectiveness of extinguishing active edge
    cooldown_after_suppress: int  # Steps of tactical cooldown after burst
    refill_cooldown_steps: int    # Steps required to refill at depot
    color: str                    # Visualization color


@dataclass(frozen=True)
class SpreadConfig:
    """Physics-based cellular automata wildfire spread parameters."""

    base_spread_prob: float = 0.22
    wind_coeff: float = 0.068
    slope_coeff: float = 1.9
    fuel_min_factor: float = 0.45
    fuel_scale_factor: float = 0.90
    moisture_coeff: float = 2.2
    diag_scale: float = 0.78
    burn_duration_steps: int = 3     # How many 10-min ticks a cell actively burns before exhausting fuel
    ml_weight_strength: float = 0.35 # Blend weight for optional ML risk probabilities [0 = pure physics]
    wet_barrier_factor: float = 0.14 # Residual spread multiplier into suppressed/wetted cells
    min_prob: float = 0.005
    max_prob: float = 0.92


@dataclass(frozen=True)
class SimulationConfig:
    """Master configuration shared identically across Scenario A and Scenario B."""

    grid_size: int = 64
    cell_size_m: float = 100.0
    step_minutes: int = 10
    total_steps: int = 42            # 42 * 10 min = 7.0 hours
    random_seed: int = 42
    initial_spark: Tuple[int, int] = (34, 38)  # Central-East ridge inside Ooty 64x64 box
    initial_spark_radius: int = 2    # Established initial firefront (13-cell diamond)

    # Refill depot locations (row, col) representing Ooty water tanks / staging bases
    depots: Tuple[Tuple[int, int], ...] = (
        (16, 16),  # NW Water Tank
        (16, 48),  # NE Staging Base
        (48, 16),  # SW Reservoir
        (48, 48),  # SE Depot
    )

    weather: WeatherConfig = field(default_factory=WeatherConfig)
    spread: SpreadConfig = field(default_factory=SpreadConfig)

    # 5 Firefighting Units staged realistically at outer bases/depots
    units: Tuple[UnitSpec, ...] = (
        UnitSpec(
            unit_id="FF-1",
            unit_type="Rapid Engine",
            home_depot=(16, 48),
            start_pos=(18, 48),
            max_move_cells_per_step=4,
            tank_capacity_l=2400.0,
            water_per_suppress_l=600.0,
            suppress_radius=1,
            suppress_power=0.86,
            cooldown_after_suppress=1,
            refill_cooldown_steps=2,
            color="#00E5FF",
        ),
        UnitSpec(
            unit_id="FF-2",
            unit_type="Foam Tender",
            home_depot=(48, 48),
            start_pos=(46, 48),
            max_move_cells_per_step=3,
            tank_capacity_l=3200.0,
            water_per_suppress_l=800.0,
            suppress_radius=1,
            suppress_power=0.90,
            cooldown_after_suppress=1,
            refill_cooldown_steps=3,
            color="#FFD600",
        ),
        UnitSpec(
            unit_id="FF-3",
            unit_type="Attack Engine",
            home_depot=(16, 16),
            start_pos=(18, 18),
            max_move_cells_per_step=4,
            tank_capacity_l=2400.0,
            water_per_suppress_l=600.0,
            suppress_radius=1,
            suppress_power=0.85,
            cooldown_after_suppress=1,
            refill_cooldown_steps=2,
            color="#76FF03",
        ),
        UnitSpec(
            unit_id="FF-4",
            unit_type="Hotshot Crew",
            home_depot=(48, 16),
            start_pos=(46, 18),
            max_move_cells_per_step=3,
            tank_capacity_l=1800.0,
            water_per_suppress_l=450.0,
            suppress_radius=1,
            suppress_power=0.82,
            cooldown_after_suppress=1,
            refill_cooldown_steps=2,
            color="#FF4081",
        ),
        UnitSpec(
            unit_id="FF-5",
            unit_type="Heavy Air-Drop",
            home_depot=(16, 48),
            start_pos=(14, 34),
            max_move_cells_per_step=5,
            tank_capacity_l=3000.0,
            water_per_suppress_l=750.0,
            suppress_radius=1,
            suppress_power=0.90,
            cooldown_after_suppress=1,
            refill_cooldown_steps=3,
            color="#FFFFFF",
        ),
    )

    @property
    def cell_area_ha(self) -> float:
        return (self.cell_size_m * self.cell_size_m) / 10_000.0

    @property
    def cell_area_km2(self) -> float:
        return (self.cell_size_m * self.cell_size_m) / 1_000_000.0

    @property
    def cell_size_km(self) -> float:
        return self.cell_size_m / 1000.0


DEFAULT_CONFIG = SimulationConfig()
