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


class TestDashboardPredictionVisualization(unittest.TestCase):
    def _track(self, *, track_id: str, x: float, z: float, ts: float = 1000.0) -> RadarTrackSnapshot:
        return RadarTrackSnapshot(
            track_id=track_id,
            timestamp=ts,
            pixel_position=PixelPosition(x=120.0, y=80.0),
            ground_position=GroundPosition(x=x, z=z),
            ground_coordinate_unit="meters",
            position_kind="calibrated_ground_plane",
            quality_flags=["position_kind:calibrated_ground_plane"],
            confidence=0.9,
            relative_depth=0.2,
        )

    def _prediction_record(self, *, source_track_id: str, expires_at: float = 1001.0) -> dict:
        return {
            "source_yolo_track_id": source_track_id,
            "estimate_id": "est-1",
            "predicted_for_timestamp": 1000.45,
            "source_estimated_at": 1000.20,
            "expires_at": expires_at,
            "coordinate_system": "calibrated_ground_plane",
            "coordinate_unit": "meters",
            "estimated_ground_position": {"x": 2.2, "z": 3.2, "unit": "meters"},
            "uncertainty": ["brief_occlusion"],
        }

    def test_collect_prediction_overlays_renders_valid_prediction(self) -> None:
        tracks = {"1": self._track(track_id="1", x=2.0, z=3.0)}
        trails = {"1": deque([(1.9, 2.9), (2.0, 3.0)], maxlen=20)}
        prediction_map = {"app-1": self._prediction_record(source_track_id="1")}

        overlays = rendering._collect_prediction_radar_overlays(
            tracks=tracks,
            trails=trails,
            prediction_evidence_by_identity=prediction_map,
            now=1000.4,
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
        )

        self.assertEqual(len(overlays), 1)
        overlay = overlays[0]
        self.assertEqual(overlay["confirmed_point"], (2.0, 3.0))
        self.assertEqual(overlay["estimated_point"], (2.2, 3.2))
        self.assertIn("EST age=", overlay["label"])
        self.assertIn("brief_occlusion", overlay["label"])

    def test_collect_prediction_overlays_filters_expired_or_invalid(self) -> None:
        tracks = {"1": self._track(track_id="1", x=2.0, z=3.0)}
        trails = {"1": deque([(2.0, 3.0)], maxlen=20)}
        expired = self._prediction_record(source_track_id="1", expires_at=1000.39)
        invalid_unit = self._prediction_record(source_track_id="1")
        invalid_unit["coordinate_unit"] = "relative_units"

        overlays = rendering._collect_prediction_radar_overlays(
            tracks=tracks,
            trails=trails,
            prediction_evidence_by_identity={"a": expired, "b": invalid_unit},
            now=1000.4,
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
        )

        self.assertEqual(overlays, [])

    def test_independent_detection_highlight_only_for_valid_candidates(self) -> None:
        tracks = {
            "source": self._track(track_id="source", x=2.0, z=3.0),
            "candidate": self._track(track_id="candidate", x=2.2, z=3.2),
        }
        advisories = [
            {
                "decision": "matched",
                "source_yolo_track_id": "source",
                "candidate_yolo_track_id": "candidate",
                "expires_at": 1001.0,
            },
            {
                "decision": "matched",
                "source_yolo_track_id": "source",
                "candidate_yolo_track_id": "unknown",
                "expires_at": 1001.0,
            },
            {
                "decision": "matched",
                "source_yolo_track_id": "source",
                "candidate_yolo_track_id": "candidate",
                "expires_at": 999.0,
            },
        ]

        highlighted = rendering._collect_independent_detection_track_ids(
            tracks=tracks,
            advisories=advisories,
            now=1000.4,
        )

        self.assertEqual(highlighted, {"candidate"})

    def test_draw_radar_panel_does_not_mutate_inputs_or_confirm_estimates(self) -> None:
        tracks = {
            "1": self._track(track_id="1", x=2.0, z=3.0),
            "2": self._track(track_id="2", x=2.4, z=3.2),
        }
        trails = {
            "1": deque([(1.8, 2.8), (2.0, 3.0)], maxlen=20),
            "2": deque([(2.3, 3.1), (2.4, 3.2)], maxlen=20),
        }
        prediction_map = {"app-1": self._prediction_record(source_track_id="1")}
        advisories = [
            {
                "decision": "matched",
                "source_yolo_track_id": "1",
                "candidate_yolo_track_id": "2",
                "expires_at": 1001.0,
            }
        ]

        tracks_before = {key: value.to_dict() for key, value in tracks.items()}
        trails_before = {key: list(value) for key, value in trails.items()}
        prediction_before = deepcopy(prediction_map)
        advisories_before = deepcopy(advisories)

        panel = rendering.draw_radar_panel(
            width=640,
            height=360,
            tracks=tracks,
            trails=trails,
            now=1000.4,
            prediction_evidence_by_identity=prediction_map,
            prediction_detection_advisories=advisories,
            mapping_mode="calibrated_ground_plane",
            calibration_status="loaded",
        )

        self.assertEqual(panel.shape[0], 360)
        self.assertEqual(panel.shape[1], 640)
        self.assertEqual({key: value.to_dict() for key, value in tracks.items()}, tracks_before)
        self.assertEqual({key: list(value) for key, value in trails.items()}, trails_before)
        self.assertEqual(prediction_map, prediction_before)
        self.assertEqual(advisories, advisories_before)


if __name__ == "__main__":
    unittest.main()
