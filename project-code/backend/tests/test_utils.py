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

    def test_psi_drift_zero_on_identical(self) -> None:
        import numpy as np
        from src.adaptive_ai import _compute_psi
        arr = np.linspace(10.0, 30.0, 200)
        self.assertLess(_compute_psi(arr, arr), 1e-4)

    def test_api_endpoints_and_no_leakage(self) -> None:
        from fastapi.testclient import TestClient
        from api import app
        from src.config import MODEL_READY_DIR, WILDFIRE_MODEL_FEATURES

        # Verify no target columns leaked into X_train / X_test
        x_tr = pd.read_csv(MODEL_READY_DIR / "X_train.csv")
        self.assertEqual(list(x_tr.columns), WILDFIRE_MODEL_FEATURES)
        for forbidden in ("fire_occurred", "fire_count", "total_frp", "target_fire_occurrence_24h"):
            self.assertNotIn(forbidden, x_tr.columns)

        client = TestClient(app)
        self.assertEqual(client.get("/").status_code, 200)
        ov = client.get("/api/overview")
        self.assertEqual(ov.status_code, 200)
        self.assertIn("alert_level", ov.json())

        rg = client.get("/api/risk-grid")
        self.assertEqual(rg.status_code, 200)
        self.assertEqual(len(rg.json()["cells"]), 4096)

        sp = client.get("/api/spread-simulation?spark_row=2&spark_col=17&wind_shift_deg=0")
        self.assertEqual(sp.status_code, 200)
        self.assertEqual(len(sp.json()["cells"]), 4096)

    def test_temporal_splits_and_target_separation(self) -> None:
        from src.config import MODEL_READY_DIR, WILDFIRE_FEATURES_PATH
        tr_meta = pd.read_csv(MODEL_READY_DIR / "train_meta.csv")
        te_meta = pd.read_csv(MODEL_READY_DIR / "test_meta.csv")
        self.assertLess(str(tr_meta["date_ist"].max()), str(te_meta["date_ist"].min()))

        wf = pd.read_csv(WILDFIRE_FEATURES_PATH)
        # Fire danger class must exist on days with zero observed fire detections
        no_fire_high_danger = wf[(wf["fire_occurred"] == 0) & (wf["fire_danger_class"] == 2)]
        self.assertGreater(len(no_fire_high_danger), 0)

    def test_threshold_tuning_rejects_zero_dummy_threshold(self) -> None:
        import numpy as np
        from src.engine1_xgboost import _tune_threshold_on_cal
        y = np.array([0, 0, 0, 1, 0, 1])
        dummy_probs = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        thr = _tune_threshold_on_cal(y, dummy_probs)
        self.assertGreater(thr, 0.01)

    def test_causal_lags_no_future_leakage(self) -> None:
        from src.config import WILDFIRE_FEATURES_PATH
        wf = pd.read_csv(WILDFIRE_FEATURES_PATH)
        # Row 0 lag1 must equal row 0 (not row 1 via bfill)
        self.assertEqual(float(wf.iloc[0]["temp_max_lag1"]), float(wf.iloc[0]["temp_max_c"]))
        self.assertEqual(float(wf.iloc[1]["temp_max_lag1"]), float(wf.iloc[0]["temp_max_c"]))

    def test_blackout_no_future_packet_leakage(self) -> None:
        from src.blackout_clean import clean_weather_packets, load_clean_terrain
        terrain = load_clean_terrain()
        self.assertEqual(len(terrain), 4096)
        self.assertTrue((terrain["fuel_density"] >= 0.0).all())
        wp30 = clean_weather_packets("BLIND01", 30)
        self.assertTrue((wp30["available_step"] <= 30).all())
        self.assertTrue((wp30["wind_from_deg"].between(0.0, 360.0)).all())

    def test_blackout_api_and_3way_containment(self) -> None:
        from fastapi.testclient import TestClient
        from api import app
        client = TestClient(app)
        bo = client.get("/api/blackout")
        self.assertEqual(bo.status_code, 200)
        sc = client.get("/api/blackout/scenario?scenario_id=CAL01&cutoff_step=42&include_playback=true")
        self.assertEqual(sc.status_code, 200)
        data = sc.json()
        self.assertEqual(len(data["cells"]), 4096)
        self.assertIn("agnishield_adaptive", data["containment"])
        self.assertIn("no_intervention", data["containment"])
        self.assertIn("random_dispatch", data["containment"])
        self.assertIn("sensor_trust", data)

    def test_astar_avoids_water_and_rollback_safe(self) -> None:
        import numpy as np
        from src.containment import astar_next_step
        from src.adaptive_ai import rollback_production_model
        walkable = np.ones((64, 64), dtype=bool)
        walkable[10, 11] = False  # Water/fire obstacle
        elev = np.full((64, 64), 2000.0)
        nxt, d_km = astar_next_step((10, 10), (10, 13), walkable, elev, speed_cells=2.0)
        self.assertNotEqual(nxt, (10, 11))
        self.assertGreater(d_km, 0.0)
        rb = rollback_production_model()
        self.assertIn("production_version", rb)


if __name__ == "__main__":
    unittest.main()
