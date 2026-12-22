# AgniShield — Simulation Scenario Comparison (`Mission 01: The Fireline`)

**Grid:** `64 × 64` (`100.0 m/cell`, `1.0 ha/cell`) | **Step:** `10 min` | **Horizon:** `42 steps (420 min)` | **Seed:** `42`

**ML Risk Layer:** `ml_engine1_and_engine2_csv (engine1_grid_predictions.csv + engine2_spread_predictions.csv)` (date: `2024-04-22`)  
**Weather Schedule:** `weather_cleaned_csv (2024-04-23 14:00:00 IST)`  
**Wind Shift Event:** Step `7` (`70 min`) → wind **from** `230.0°` (blowing **toward** `50.0°`) at `21.5 km/h`

## 1. Scenario A vs Scenario B (Identical Initial Fire, Weather & Seed)

| Metric | Scenario A (Baseline — No Firefighters) | Scenario B (Optimised Multi-Agent Dispatch) | Change / Improvement |
|---|---:|---:|---:|
| **Total Burned Cells** (`BURNED + BURNING`) | 1779 | 557 | **1222 saved (68.69% reduction)** |
| **Burned Area (ha / km²)** | 1779.0 ha (17.79 km²) | 557.0 ha (5.57 km²) | **-1222.0 ha (-12.22 km²)** |
| **% of 64×64 Grid Burned** | 43.43% | 13.6% | **-29.83% pts** |
| **Suppressed Fireline Cells** | 0 | 160 | +160 cells |
| **Peak Active Burning Cells** | 195 (@ 230 min) | 78 (@ 230 min) | **60.0% reduction** |
| **Active Burning Cells at End** | 95 | 21 | -74 |
| **Containment Time** | Not Contained | Not Contained | Active |
| **Pre-Shift Burned Cells** (`0–70 min`) | 123 | 62 | -61 |
| **Post-Shift New Burned Cells** (`>70 min`) | 1656 | 495 | **70.11% reduction** |
| **Total Water / Foam Used** | 0 L | 46,350 L | 14 refills |
| **Fleet Travel Distance** | 0.00 km | 69.88 km | 13.98 km/unit |
| **Containment Efficiency** | — | 26.36 cells / 1,000 L | 17.49 cells / km |

## 2. Multi-Agent Unit Performance Breakdown (Scenario B)

| Unit | Type | Distance (km) | Water Used (L) | Suppressed | Wet Protected | Refills | Ticks (`IDLE / MOV / SUP / CD`) |
|---|---|---:|---:|---:|---:|---:|---|
| `FF-1` | Rapid Engine | 16.07 | 7,800 | 29 | 25 | 3 | `0 / 23 / 13 / 6` |
| `FF-2` | Foam Tender | 12.16 | 9,600 | 30 | 23 | 2 | `0 / 24 / 12 / 6` |
| `FF-3` | Attack Engine | 13.43 | 12,000 | 43 | 39 | 4 | `0 / 14 / 20 / 8` |
| `FF-4` | Hotshot Crew | 13.81 | 4,950 | 26 | 22 | 2 | `0 / 27 / 11 / 4` |
| `FF-5` | Heavy Air-Drop | 14.42 | 12,000 | 35 | 32 | 3 | `0 / 15 / 16 / 11` |

## 3. Methodology & Validation Caveat

- **Common Random Numbers:** Both scenarios share identical initial spark, terrain, ML risk weights, weather schedule, wind-shift event, and per-step random ignition draws.
- **Scientific Honesty:** NASA FIRMS detections lack burn-perimeter progression rasters; therefore this engine is a **physics-informed scenario simulation** for evaluating autonomous containment strategies.
- **Offline Execution:** Zero internet calls; uses only `numpy`, `matplotlib`, `pandas` (and `Pillow` bundled with `matplotlib` for GIF rendering).
