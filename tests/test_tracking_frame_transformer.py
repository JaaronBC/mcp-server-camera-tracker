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


if __name__ == "__main__":
    unittest.main()
