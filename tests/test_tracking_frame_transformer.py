from __future__ import annotations

import unittest

import numpy as np

from camera_tracker.perception.calibration import GroundPlaneCalibration
from camera_tracker.perception.frame_transformer import build_tracking_frame_outputs
from camera_tracker.perception.model_depth_runtime import ModelDepthFrameMeasurement


class _FakeTensor:
    def __init__(self, values):
        self._values = values

    def cpu(self):
        return self

    def tolist(self):
        return self._values

    def int(self):
        return self


class _FakeBoxes:
    def __init__(self, xyxy, track_ids, classes, confidences):
        self.xyxy = _FakeTensor(xyxy)
        self.id = _FakeTensor(track_ids)
        self.cls = _FakeTensor(classes)
        self.conf = _FakeTensor(confidences)


class TestTrackingFrameTransformer(unittest.TestCase):
    def test_out_of_bounds_calibration_falls_back_to_relative_estimate(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[100.0, 100.0, 200.0, 300.0]],
            track_ids=[1],
            classes=[0],
            confidences=[0.9],
        )

        calibration = GroundPlaneCalibration(
            matrix=np.array(
                [
                    [1.0, 0.0, 1000.0],
                    [0.0, 1.0, 1000.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            unit="meters",
        )

        tracks, detections_for_file, _candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=calibration,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
        )

        self.assertEqual(len(tracks), 1)
        snapshot = tracks["1"]
        self.assertEqual(snapshot.position_kind, "relative_ground_estimate")
        self.assertEqual(snapshot.ground_coordinate_unit, "relative_units")
        self.assertIn("calibration_projection_out_of_bounds", snapshot.quality_flags)

        self.assertEqual(detections_for_file[0]["position_kind"], "relative_ground_estimate")
        self.assertEqual(detections_for_file[0]["ground_coordinate_unit"], "relative_units")

    def test_model_depth_attached_separately_for_matching_frame(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[100.0, 100.0, 220.0, 340.0]],
            track_ids=[4],
            classes=[0],
            confidences=[0.8],
        )
        measurement = ModelDepthFrameMeasurement(
            frame_reference="frame-123",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=22.0,
            depth_map=np.full((720, 1280), 2.0, dtype=np.float32),
            provenance="yolo26s-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
        )

        tracks, detections_for_file, candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="frame-123",
            model_depth_measurement=measurement,
            model_depth_freshness_seconds=0.02,
        )

        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(candidates), 1)
        self.assertIsNotNone(tracks["4"].relative_depth)
        self.assertIsNotNone(tracks["4"].model_depth)
        assert tracks["4"].model_depth is not None
        self.assertEqual(tracks["4"].model_depth.get("provenance"), "yolo26s-depth")
        self.assertEqual(candidates[0].model_depth, tracks["4"].model_depth)
        self.assertEqual(detections_for_file[0]["model_depth"], tracks["4"].model_depth)

    def test_model_depth_reference_mismatch_does_not_apply(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[80.0, 90.0, 180.0, 260.0]],
            track_ids=[9],
            classes=[0],
            confidences=[0.7],
        )
        measurement = ModelDepthFrameMeasurement(
            frame_reference="other-frame",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=20.0,
            depth_map=np.full((720, 1280), 2.0, dtype=np.float32),
            provenance="yolo26s-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
        )

        tracks, _detections_for_file, candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="frame-expected",
            model_depth_measurement=measurement,
        )

        self.assertIsNone(tracks["9"].model_depth)
        self.assertIsNone(candidates[0].model_depth)
        self.assertIn("model_depth_historical_association_unavailable", tracks["9"].quality_flags)

    def test_model_depth_historical_attachment_with_snapshot_iou(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[82.0, 92.0, 182.0, 262.0]],
            track_ids=[9],
            classes=[0],
            confidences=[0.7],
        )
        measurement = ModelDepthFrameMeasurement(
            frame_reference="previous-frame",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=20.0,
            depth_map=np.full((720, 1280), 2.0, dtype=np.float32),
            provenance="yolo26s-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
            detection_snapshots=[
                {
                    "track_id": "9",
                    "detection_id": "det-old",
                    "pixel_bbox": {"x1": 80.0, "y1": 90.0, "x2": 180.0, "y2": 260.0},
                }
            ],
        )

        tracks, _detections_for_file, candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="current-frame",
            model_depth_measurement=measurement,
            model_depth_freshness_seconds=0.1,
        )

        self.assertIsNotNone(tracks["9"].model_depth)
        self.assertIsNotNone(candidates[0].model_depth)
        assert tracks["9"].model_depth is not None
        self.assertEqual(tracks["9"].model_depth.get("association_mode"), "historical_track_id_iou")
        self.assertIn("model_depth_historical_association", tracks["9"].quality_flags)

    def test_model_depth_historical_cannot_transfer_to_unrelated_track(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[82.0, 92.0, 182.0, 262.0]],
            track_ids=[9],
            classes=[0],
            confidences=[0.7],
        )
        measurement = ModelDepthFrameMeasurement(
            frame_reference="previous-frame",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=20.0,
            depth_map=np.full((720, 1280), 2.0, dtype=np.float32),
            provenance="yolo26s-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
            detection_snapshots=[
                {
                    "track_id": "different-track",
                    "detection_id": "det-old",
                    "pixel_bbox": {"x1": 82.0, "y1": 92.0, "x2": 182.0, "y2": 262.0},
                }
            ],
        )

        tracks, _detections_for_file, candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="current-frame",
            model_depth_measurement=measurement,
            model_depth_freshness_seconds=0.1,
        )

        self.assertIsNone(tracks["9"].model_depth)
        self.assertIsNone(candidates[0].model_depth)
        self.assertIn("model_depth_historical_association_unavailable", tracks["9"].quality_flags)

    def test_relative_depth_estimation_can_be_disabled_for_experimental_mode(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[100.0, 100.0, 220.0, 340.0]],
            track_ids=[4],
            classes=[0],
            confidences=[0.8],
        )

        tracks, _detections_for_file, candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            enable_relative_depth_estimation=False,
        )

        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(candidates), 1)
        self.assertIsNone(tracks["4"].relative_depth)
        self.assertIn("relative_depth_estimation_disabled", tracks["4"].quality_flags)
        self.assertNotIn("estimated_ground_from_relative_depth", tracks["4"].quality_flags)

    def test_model_depth_does_not_substitute_relative_depth_or_ground_position(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[100.0, 100.0, 220.0, 340.0]],
            track_ids=[4],
            classes=[0],
            confidences=[0.8],
        )
        measurement_near = ModelDepthFrameMeasurement(
            frame_reference="frame-123",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=22.0,
            depth_map=np.full((720, 1280), 1.0, dtype=np.float32),
            provenance="yolo26n-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
        )
        measurement_far = ModelDepthFrameMeasurement(
            frame_reference="frame-123",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=22.0,
            depth_map=np.full((720, 1280), 9.0, dtype=np.float32),
            provenance="yolo26n-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
        )

        near_tracks, _near_detections, near_candidates, _near_reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="frame-123",
            model_depth_measurement=measurement_near,
            enable_relative_depth_estimation=False,
        )
        far_tracks, _far_detections, far_candidates, _far_reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="frame-123",
            model_depth_measurement=measurement_far,
            enable_relative_depth_estimation=False,
        )

        near_snapshot = near_tracks["4"]
        far_snapshot = far_tracks["4"]
        self.assertIsNone(near_snapshot.relative_depth)
        self.assertIsNone(far_snapshot.relative_depth)
        self.assertAlmostEqual(near_snapshot.ground_position.x, far_snapshot.ground_position.x, places=6)
        self.assertAlmostEqual(near_snapshot.ground_position.z, far_snapshot.ground_position.z, places=6)
        self.assertNotEqual(
            near_candidates[0].model_depth.get("value") if near_candidates[0].model_depth else None,
            far_candidates[0].model_depth.get("value") if far_candidates[0].model_depth else None,
        )

    def test_prefer_model_depth_for_ground_estimation_scales_from_display_max(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[100.0, 100.0, 220.0, 340.0]],
            track_ids=[4],
            classes=[0],
            confidences=[0.8],
        )
        measurement = ModelDepthFrameMeasurement(
            frame_reference="frame-123",
            frame_timestamp=1000.0,
            produced_at=1000.01,
            inference_latency_ms=22.0,
            depth_map=np.full((720, 1280), 4.0, dtype=np.float32),
            provenance="yolo26n-depth",
            device="cpu",
            finite_ratio=1.0,
            positive_ratio=1.0,
            quality_flags=[],
        )

        tracks, _detections_for_file, candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="frame-123",
            model_depth_measurement=measurement,
            enable_relative_depth_estimation=False,
            prefer_model_depth_for_ground_estimation=True,
            model_depth_display_max=8.0,
        )

        self.assertEqual(len(tracks), 1)
        snapshot = tracks["4"]
        self.assertAlmostEqual(snapshot.ground_position.z, 10.0, places=6)
        self.assertIn("estimated_ground_from_model_depth_display_scaled", snapshot.quality_flags)
        self.assertIsNone(snapshot.relative_depth)
        self.assertIsNotNone(candidates[0].model_depth)
        assert candidates[0].model_depth is not None
        self.assertAlmostEqual(float(candidates[0].model_depth.get("value")), 4.0, places=6)

    def test_prefer_model_depth_marks_unavailable_without_geometric_depth_substitution(self) -> None:
        boxes = _FakeBoxes(
            xyxy=[[100.0, 100.0, 220.0, 340.0]],
            track_ids=[4],
            classes=[0],
            confidences=[0.8],
        )

        tracks, _detections_for_file, _candidates, _reasons = build_tracking_frame_outputs(
            boxes=boxes,
            model_names={0: "person"},
            now=1000.0,
            frame_shape=(720, 1280, 3),
            calibration=None,
            track_trails={},
            max_ground_x=10.0,
            max_ground_z=20.0,
            frame_reference="frame-123",
            model_depth_measurement=None,
            enable_relative_depth_estimation=False,
            prefer_model_depth_for_ground_estimation=True,
            model_depth_display_max=8.0,
        )

        snapshot = tracks["4"]
        self.assertIsNone(snapshot.relative_depth)
        self.assertIn("model_depth_unavailable_for_ground_estimation", snapshot.quality_flags)
        self.assertNotIn("estimated_ground_from_relative_depth", snapshot.quality_flags)


if __name__ == "__main__":
    unittest.main()
