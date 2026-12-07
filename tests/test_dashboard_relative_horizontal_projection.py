from __future__ import annotations

from collections import deque
from copy import deepcopy
import unittest

from camera_tracker.dashboard import rendering
from camera_tracker.perception.tracking_types import (
    GroundPosition,
    PixelPosition,
    RadarTrackSnapshot,
)


class TestDashboardRelativeHorizontalProjection(unittest.TestCase):
    def _track(self, *, track_id: str, x: float, z: float, ts: float = 1000.0) -> RadarTrackSnapshot:
        return RadarTrackSnapshot(
            track_id=track_id,
            timestamp=ts,
            pixel_position=PixelPosition(x=120.0, y=80.0),
            ground_position=GroundPosition(x=x, z=z),
            ground_coordinate_unit="relative_units",
            position_kind="relative_ground_estimate",
            quality_flags=["position_kind:relative_ground_estimate"],
            confidence=0.9,
            relative_depth=0.2,
        )

    def test_zero_elevation_preserves_horizontal_distance(self) -> None:
        horizontal = rendering.compute_relative_horizontal_distance(
            radial_distance=4.0,
            elevation_degrees=0.0,
        )
        self.assertAlmostEqual(horizontal, 4.0, places=7)

    def test_increasing_elevation_reduces_horizontal_distance(self) -> None:
        at_zero = rendering.compute_relative_horizontal_distance(
            radial_distance=5.0,
            elevation_degrees=0.0,
        )
        at_sixty = rendering.compute_relative_horizontal_distance(
            radial_distance=5.0,
            elevation_degrees=60.0,
        )
        self.assertGreater(at_zero, at_sixty)
        self.assertAlmostEqual(at_sixty, 2.5, places=6)

    def test_invalid_inputs_are_rejected(self) -> None:
        fixtures = [
            {"label": "neg_d", "anchor_x": 0.0, "anchor_z": 1.0, "radial_distance": -1.0, "elevation_degrees": 10.0},
            {"label": "bad_theta", "anchor_x": 0.0, "anchor_z": 1.0, "radial_distance": 2.0, "elevation_degrees": 120.0},
            {"label": "bad_anchor", "anchor_x": "nan", "anchor_z": 1.0, "radial_distance": 2.0, "elevation_degrees": 10.0},
        ]
        accepted, rejected = rendering.build_synthetic_horizontal_projection_entries(
            fixtures=fixtures,
        )
        self.assertEqual(len(accepted), 0)
        self.assertEqual(len(rejected), 3)

    def test_incompatible_coordinate_mode_or_unit_is_rejected(self) -> None:
        fixtures = [
            {
                "label": "bad-unit",
                "anchor_x": 0.0,
                "anchor_z": 0.0,
                "radial_distance": 2.0,
                "elevation_degrees": 10.0,
                "coordinate_unit": "meters",
            }
        ]
        accepted_mode, rejected_mode = rendering.build_synthetic_horizontal_projection_entries(
            fixtures=fixtures,
            mapping_mode="calibrated_ground_plane",
        )
        self.assertEqual(accepted_mode, [])
        self.assertEqual(len(rejected_mode), 1)
        self.assertEqual(rejected_mode[0]["reason"], "incompatible_coordinate_mode")

        accepted_unit, rejected_unit = rendering.build_synthetic_horizontal_projection_entries(
            fixtures=fixtures,
            mapping_mode="relative_image_plane",
        )
        self.assertEqual(accepted_unit, [])
        self.assertEqual(len(rejected_unit), 1)
        self.assertEqual(rejected_unit[0]["reason"], "incompatible_coordinate_unit")

    def test_unit_label_is_relative_uncalibrated(self) -> None:
        accepted, rejected = rendering.build_synthetic_horizontal_projection_entries(
            fixtures=[
                {
                    "label": "ok",
                    "anchor_x": 0.0,
                    "anchor_z": 0.0,
                    "radial_distance": 3.0,
                    "elevation_degrees": 30.0,
                }
            ]
        )
        self.assertEqual(rejected, [])
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0]["unit"], "relative_uncalibrated_units")
        self.assertIn("raw_point", accepted[0])
        self.assertIn("projected_point", accepted[0])
        self.assertLessEqual(
            float(accepted[0]["horizontal_distance"]),
            float(accepted[0]["radial_distance"]),
        )

    def test_draw_radar_panel_with_projection_fixture_does_not_mutate_state_inputs(self) -> None:
        tracks = {
            "1": self._track(track_id="1", x=1.0, z=2.0),
            "2": self._track(track_id="2", x=2.0, z=3.0),
        }
        trails = {
            "1": deque([(0.9, 1.8), (1.0, 2.0)], maxlen=20),
            "2": deque([(1.9, 2.8), (2.0, 3.0)], maxlen=20),
        }
        prediction_map = {
            "app-1": {
                "source_yolo_track_id": "1",
                "estimate_id": "est-1",
                "predicted_for_timestamp": 1000.45,
                "source_estimated_at": 1000.20,
                "expires_at": 1001.0,
                "coordinate_system": "calibrated_ground_plane",
                "coordinate_unit": "meters",
                "estimated_ground_position": {"x": 1.2, "z": 2.2, "unit": "meters"},
                "uncertainty": ["brief_occlusion"],
            }
        }
        advisories = [
            {
                "decision": "matched",
                "source_yolo_track_id": "1",
                "candidate_yolo_track_id": "2",
                "expires_at": 1001.0,
            }
        ]
        synthetic_fixtures = [
            {
                "label": "fixture-a",
                "anchor_x": -1.0,
                "anchor_z": 1.0,
                "radial_distance": 3.0,
                "elevation_degrees": 45.0,
            }
        ]

        tracks_before = {key: value.to_dict() for key, value in tracks.items()}
        trails_before = {key: list(value) for key, value in trails.items()}
        prediction_before = deepcopy(prediction_map)
        advisories_before = deepcopy(advisories)
        fixtures_before = deepcopy(synthetic_fixtures)

        panel = rendering.draw_radar_panel(
            width=640,
            height=360,
            tracks=tracks,
            trails=trails,
            now=1000.4,
            prediction_evidence_by_identity=prediction_map,
            prediction_detection_advisories=advisories,
            synthetic_projection_fixtures=synthetic_fixtures,
            mapping_mode="relative_image_plane",
            calibration_status="loaded",
        )

        self.assertEqual(panel.shape, (360, 640, 3))
        self.assertEqual({key: value.to_dict() for key, value in tracks.items()}, tracks_before)
        self.assertEqual({key: list(value) for key, value in trails.items()}, trails_before)
        self.assertEqual(prediction_map, prediction_before)
        self.assertEqual(advisories, advisories_before)
        self.assertEqual(synthetic_fixtures, fixtures_before)


if __name__ == "__main__":
    unittest.main()
