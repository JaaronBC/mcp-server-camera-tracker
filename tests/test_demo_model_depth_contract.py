from __future__ import annotations

import unittest

from camera_tracker.dashboard.demo_model_depth_contract import (
    DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
    DEMO_MODEL_DEPTH_UNITS,
    build_demonstration_model_depth_measurement,
    deserialize_demonstration_model_depth_measurement,
)


class TestDemonstrationModelDepthContract(unittest.TestCase):
    def test_build_returns_unavailable_for_missing_measurement(self) -> None:
        measurement = build_demonstration_model_depth_measurement(None)

        self.assertFalse(measurement.available)
        self.assertIsNone(measurement.value)
        self.assertEqual(measurement.source, DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE)
        self.assertEqual(measurement.units, DEMO_MODEL_DEPTH_UNITS)
        self.assertEqual(measurement.reason, "measurement_missing")

    def test_build_rejects_quality_failed_sample(self) -> None:
        measurement = build_demonstration_model_depth_measurement(
            {
                "value": 3.2,
                "quality_flags": ["model_depth_low_finite_ratio"],
                "provenance": "yolo26n-depth",
                "freshness_seconds": 0.1,
            }
        )

        self.assertFalse(measurement.available)
        self.assertIsNone(measurement.value)
        self.assertEqual(measurement.reason, "quality_gate_failed")

    def test_build_and_deserialize_round_trip_valid_sample(self) -> None:
        measurement = build_demonstration_model_depth_measurement(
            {
                "value": 2.75,
                "quality_flags": [],
                "provenance": "yolo26n-depth",
                "freshness_seconds": 0.35,
            }
        )

        payload = measurement.to_dict()
        restored = deserialize_demonstration_model_depth_measurement(payload)

        self.assertTrue(restored.available)
        self.assertAlmostEqual(restored.value or 0.0, 2.75, places=6)
        self.assertEqual(restored.source, DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE)
        self.assertEqual(restored.units, DEMO_MODEL_DEPTH_UNITS)
        self.assertEqual(restored.provenance, "yolo26n-depth")

    def test_build_rejects_stale_measurement_when_freshness_cap_applied(self) -> None:
        measurement = build_demonstration_model_depth_measurement(
            {
                "value": 2.75,
                "quality_flags": [],
                "provenance": "yolo26n-depth",
                "freshness_seconds": 1.5,
            },
            max_freshness_seconds=0.6,
        )

        self.assertFalse(measurement.available)
        self.assertIsNone(measurement.value)
        self.assertEqual(measurement.reason, "model_depth_stale")
        self.assertIn("model_depth_stale", measurement.quality_flags)

    def test_deserialize_rejects_incompatible_units(self) -> None:
        with self.assertRaisesRegex(ValueError, "measurement_units_incompatible"):
            deserialize_demonstration_model_depth_measurement(
                {
                    "available": True,
                    "value": 1.0,
                    "source": DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
                    "units": "meters",
                }
            )

    def test_deserialize_rejects_incompatible_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "measurement_source_incompatible"):
            deserialize_demonstration_model_depth_measurement(
                {
                    "available": True,
                    "value": 1.0,
                    "source": "geometric_estimate",
                    "units": DEMO_MODEL_DEPTH_UNITS,
                }
            )

    def test_deserialize_rejects_available_without_value(self) -> None:
        with self.assertRaisesRegex(ValueError, "measurement_available_without_value"):
            deserialize_demonstration_model_depth_measurement(
                {
                    "available": True,
                    "value": None,
                    "source": DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
                    "units": DEMO_MODEL_DEPTH_UNITS,
                }
            )

    def test_deserialize_rejects_legacy_relative_depth_representation(self) -> None:
        with self.assertRaisesRegex(ValueError, "measurement_units_incompatible"):
            deserialize_demonstration_model_depth_measurement(
                {
                    "available": True,
                    "relative_depth": 0.42,
                    "ground_position": {"x": 1.0, "z": 2.0},
                    "source": DEMO_MODEL_DEPTH_MEASUREMENT_SOURCE,
                    "units": "relative_units",
                }
            )


if __name__ == "__main__":
    unittest.main()
