"""Unit tests for AgniShield core utilities."""

from __future__ import annotations

import unittest

import pandas as pd

from src.engine1_grid import CENTER_LAT, CENTER_LON, latlon_to_cell
from src.engine1_xgboost import prob_to_risk_category
from src.engine2_ca_physics import physics_spread_prob
from src.step4_unify import _compute_days_since_prev_fire
from src.utils import (
    assign_fire_episodes,
    compute_consecutive_dry_hours,
    compute_days_since_rain,
    compute_vpd_kpa,
    harmonize_confidence,
    haversine_km,
)


class TestUtils(unittest.TestCase):
    def test_haversine_zero_and_approx(self) -> None:
        self.assertAlmostEqual(haversine_km(11.42, 76.68, 11.42, 76.68), 0.0, places=6)
        dist = haversine_km(11.40, 76.68, 11.41, 76.68)
        self.assertTrue(1.0 < dist < 1.2)

    def test_vpd_bounds(self) -> None:
        vpd = compute_vpd_kpa(pd.Series([20.0, 25.0]), pd.Series([100.0, 30.0]))
        self.assertAlmostEqual(float(vpd.iloc[0]), 0.0, places=6)
        self.assertGreater(float(vpd.iloc[1]), 2.0)

    def test_harmonize_confidence(self) -> None:
        self.assertEqual(harmonize_confidence("MODIS", 20), ("low", 1))
        self.assertEqual(harmonize_confidence("MODIS", 35), ("nominal", 2))
        self.assertEqual(harmonize_confidence("MODIS", 90), ("high", 3))
        self.assertEqual(harmonize_confidence("VIIRS", "l"), ("low", 1))
        self.assertEqual(harmonize_confidence("VIIRS", "n"), ("nominal", 2))
        self.assertEqual(harmonize_confidence("VIIRS", "h"), ("high", 3))

    def test_assign_fire_episodes_respects_time_and_distance(self) -> None:
        df = pd.DataFrame(
            {
                "latitude": [11.40, 11.401, 11.40, 11.45],
                "longitude": [76.67, 76.671, 76.67, 76.72],
                "datetime_utc": pd.to_datetime(
                    [
                        "2024-03-25 08:08",
                        "2024-03-25 08:40",
                        "2024-04-08 07:42",
                        "2024-03-25 08:15",
                    ]
                ),
            }
        )
        ep = assign_fire_episodes(df, radius_km=1.5, window_hours=6.0)
        self.assertEqual(ep.iloc[0], ep.iloc[1])
        self.assertNotEqual(ep.iloc[0], ep.iloc[2])
        self.assertNotEqual(ep.iloc[0], ep.iloc[3])
        self.assertEqual(ep.nunique(), 3)

    def test_dry_streaks(self) -> None:
        precip_hr = pd.Series([0.0, 0.0, 0.2, 0.0, 0.05, 0.0])
        self.assertEqual(compute_consecutive_dry_hours(precip_hr, 0.1).tolist(), [1, 2, 0, 1, 2, 3])
        precip_day = pd.Series([0.0, 2.0, 0.0, 0.5, 0.0])
        self.assertEqual(compute_days_since_rain(precip_day, 1.0).tolist(), [1, 0, 1, 2, 3])

    def test_days_since_prev_fire_lagged(self) -> None:
        s = pd.Series([0, 1, 0, 0, 1, 0])
        self.assertEqual(_compute_days_since_prev_fire(s).tolist(), [999, 999, 1, 2, 3, 1])

    def test_engine1_grid_and_risk_labels(self) -> None:
        self.assertEqual(latlon_to_cell(CENTER_LAT, CENTER_LON), (32, 32))
        th = {"medium": 0.2, "high": 0.5, "extreme": 0.8}
        self.assertEqual(prob_to_risk_category(0.09, th), "Low")
        self.assertEqual(prob_to_risk_category(0.38, th), "Medium")
        self.assertEqual(prob_to_risk_category(0.71, th), "High")
        self.assertEqual(prob_to_risk_category(0.89, th), "Extreme")

    def test_engine2_wind_and_slope_spread_direction(self) -> None:
        base = {"wind_speed_kmh": 15.0, "vegetation_density": 0.7, "soil_moisture": 0.15, "rh_pct": 30.0, "temp_c": 24.0, "is_diagonal": 0.0}
        downwind_uphill = {**base, "wind_alignment": 1.0, "slope_tan": 0.2}
        upwind_downhill = {**base, "wind_alignment": -1.0, "slope_tan": -0.2}
        self.assertGreater(physics_spread_prob(downwind_uphill), physics_spread_prob(upwind_downhill))


if __name__ == "__main__":
    unittest.main()
