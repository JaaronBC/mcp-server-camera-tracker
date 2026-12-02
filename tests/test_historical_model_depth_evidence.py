from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.orchestration.coordinator import AgentCoordinator
from camera_tracker.dashboard import tracking_loop
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.agents.observation.tools import track_evidence_history as track_evidence_history_tools
from camera_tracker.core.evidence.evidence_packaging import TrackingEvidencePackager
from camera_tracker.core.evidence.evidence_store import TrackingEvidenceStore
from camera_tracker.perception.model_depth_runtime import ModelDepthFrameMeasurement


class TestHistoricalModelDepthEvidence(unittest.TestCase):
    def _candidate(
        self,
        *,
        track_id: str,
        detection_id: str,
        timestamp: float,
        model_depth: dict | None,
    ) -> DetectionCandidate:
        return DetectionCandidate(
            detection_id=detection_id,
            timestamp=timestamp,
            yolo_track_id=track_id,
            label="person",
            detection_confidence=0.9,
            pixel_bbox=BoundingBox(x1=10.0, y1=20.0, x2=60.0, y2=120.0),
            pixel_center_x=35.0,
            pixel_center_y=120.0,
            relative_depth=0.4,
            ground_x=1.0,
            ground_z=2.0,
            ground_coordinate_unit="meters",
            position_kind="calibrated_ground_plane",
            motion_history=[],
            app_identity_id="app-1",
            detection_reference=f"fdet-{int(timestamp * 1_000_000)}-0-{detection_id}-{track_id}",
            model_depth=model_depth,
        )

    def test_historical_evidence_retrievable_after_original_track_disappears(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root = Path(temp_dir) / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)

            candidate = self._candidate(
                track_id="track-old",
                detection_id="det-old",
                timestamp=1000.0,
                model_depth={
                    "value": 2.3,
                    "measurement_scope": "historical_source_observation",
                    "source_track_id": "track-old",
                    "source_detection_reference": "fdet-1000000000-0-det-old-track-old",
                    "source_app_identity_id": "app-legacy",
                    "source_detection_timestamp": 1000.0,
                    "source_frame_reference": "evidence://frame/frame-old",
                    "source_frame_timestamp": 1000.0,
                },
            )

            result = packager.package_detection(
                detection=candidate,
                timestamp=1000.0,
                frame_evidence=None,
                update_payload=None,
                source_frame_reference="evidence://frame/frame-old",
            )
            self.assertTrue(result.validation["valid"])

            with patch.object(track_evidence_history_tools, "EVIDENCE_ROOT_DIR", evidence_root):
                payload = track_evidence_history_tools.get_track_evidence_history("track-old", max_messages=5)

            self.assertTrue(payload["available"])
            self.assertEqual(payload["message_count"], 1)
            model_depth = payload["messages"][0]["model_depth"]
            self.assertIsInstance(model_depth, dict)
            assert isinstance(model_depth, dict)
            self.assertEqual(model_depth.get("measurement_scope"), "historical_source_observation")
            self.assertEqual(model_depth.get("source_track_id"), "track-old")
            self.assertEqual(model_depth.get("source_app_identity_id"), "app-legacy")
            self.assertEqual(payload["messages"][0].get("frame_reference"), "evidence://frame/frame-old")

            store.shutdown()

    def test_delayed_runtime_sample_persists_without_current_visible_track(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root = Path(temp_dir) / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)
            state = SharedDashboardState()
            state.tracking_evidence_store = store
            state.tracking_evidence_packager = packager

            measurement = ModelDepthFrameMeasurement(
                frame_reference="frame-1000",
                frame_timestamp=1000.0,
                produced_at=1000.1,
                inference_latency_ms=25.0,
                depth_map=np.ones((32, 32), dtype=np.float32),
                provenance="yolo26s-depth",
                device="cpu",
                finite_ratio=1.0,
                positive_ratio=1.0,
                quality_flags=[],
                detection_snapshots=[],
                historical_depth_samples=[
                    {
                        "value": 2.4,
                        "measurement_scope": "historical_source_observation",
                        "source_track_id": "track-lost",
                        "source_detection_id": "det-lost",
                        "source_detection_reference": "fdet-1000000000-0-det-lost-track-lost",
                        "source_app_identity_id": "app-lost",
                        "source_detection_timestamp": 1000.0,
                        "source_frame_reference": "evidence://frame/frame-lost",
                        "source_frame_timestamp": 1000.0,
                        "produced_at": 1000.1,
                        "inference_latency_ms": 25.0,
                        "provenance": "yolo26s-depth",
                        "device": "cpu",
                        "finite_ratio": 1.0,
                        "positive_ratio": 1.0,
                        "quality_flags": [],
                        "pixel_bbox": {"x1": 10.0, "y1": 20.0, "x2": 60.0, "y2": 120.0},
                    }
                ],
            )

            tracking_loop._package_historical_model_depth_evidence_if_enabled(
                state=state,
                model_depth_measurement=measurement,
            )

            with patch.object(track_evidence_history_tools, "EVIDENCE_ROOT_DIR", evidence_root):
                payload = track_evidence_history_tools.get_track_evidence_history("track-lost", max_messages=5)

            self.assertTrue(payload["available"])
            self.assertEqual(payload["message_count"], 1)
            model_depth = payload["messages"][0].get("model_depth")
            self.assertIsInstance(model_depth, dict)
            assert isinstance(model_depth, dict)
            self.assertEqual(model_depth.get("measurement_scope"), "historical_source_observation")
            self.assertEqual(model_depth.get("source_track_id"), "track-lost")

            store.shutdown()

    def test_fragmentation_does_not_transfer_historical_evidence_to_new_track(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root = Path(temp_dir) / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)

            historical_candidate = self._candidate(
                track_id="track-old",
                detection_id="det-old",
                timestamp=1000.0,
                model_depth={
                    "value": 2.2,
                    "measurement_scope": "historical_source_observation",
                    "source_track_id": "track-old",
                    "source_detection_reference": "fdet-1000000000-0-det-old-track-old",
                    "source_app_identity_id": "app-legacy",
                    "source_detection_timestamp": 1000.0,
                    "source_frame_reference": "evidence://frame/frame-old",
                    "source_frame_timestamp": 1000.0,
                },
            )
            current_candidate = self._candidate(
                track_id="track-new",
                detection_id="det-new",
                timestamp=1001.0,
                model_depth={
                    "value": 2.1,
                    "measurement_scope": "current_state",
                    "association_mode": "same_frame",
                },
            )

            historical_result = packager.package_detection(
                detection=historical_candidate,
                timestamp=1000.0,
                frame_evidence=None,
                update_payload=None,
                source_frame_reference="evidence://frame/frame-old",
            )
            current_result = packager.package_detection(
                detection=current_candidate,
                timestamp=1001.0,
                frame_evidence=None,
                update_payload=None,
                source_frame_reference="evidence://frame/frame-new",
            )
            self.assertTrue(historical_result.validation["valid"])
            self.assertTrue(current_result.validation["valid"])

            with patch.object(track_evidence_history_tools, "EVIDENCE_ROOT_DIR", evidence_root):
                payload_new = track_evidence_history_tools.get_track_evidence_history("track-new", max_messages=5)
                payload_old = track_evidence_history_tools.get_track_evidence_history("track-old", max_messages=5)

            self.assertEqual(payload_new["message_count"], 1)
            model_depth_new = payload_new["messages"][0].get("model_depth")
            self.assertIsInstance(model_depth_new, dict)
            assert isinstance(model_depth_new, dict)
            self.assertNotEqual(model_depth_new.get("source_track_id"), "track-old")

            self.assertEqual(payload_old["message_count"], 1)
            model_depth_old = payload_old["messages"][0].get("model_depth")
            self.assertIsInstance(model_depth_old, dict)
            assert isinstance(model_depth_old, dict)
            self.assertEqual(model_depth_old.get("source_track_id"), "track-old")

            store.shutdown()

    def test_historical_evidence_does_not_overwrite_newer_current_state_measurement(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            evidence_root = Path(temp_dir) / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)

            historical_candidate = self._candidate(
                track_id="track-1",
                detection_id="det-old",
                timestamp=1000.0,
                model_depth={
                    "value": 2.5,
                    "measurement_scope": "historical_source_observation",
                    "source_track_id": "track-1",
                    "source_detection_timestamp": 1000.0,
                },
            )
            current_candidate = self._candidate(
                track_id="track-1",
                detection_id="det-current",
                timestamp=1005.0,
                model_depth={
                    "value": 2.0,
                    "measurement_scope": "current_state",
                    "association_mode": "same_frame",
                },
            )

            current_result = packager.package_detection(
                detection=current_candidate,
                timestamp=1005.0,
                frame_evidence=None,
                update_payload=None,
                source_frame_reference="evidence://frame/frame-current",
            )
            historical_result = packager.package_detection(
                detection=historical_candidate,
                timestamp=1000.0,
                frame_evidence=None,
                update_payload=None,
                source_frame_reference="evidence://frame/frame-old",
            )
            self.assertTrue(current_result.validation["valid"])
            self.assertTrue(historical_result.validation["valid"])

            with patch.object(track_evidence_history_tools, "EVIDENCE_ROOT_DIR", evidence_root):
                payload = track_evidence_history_tools.get_track_evidence_history("track-1", max_messages=5)

            self.assertEqual(payload["message_count"], 2)
            self.assertEqual(payload["messages"][0].get("timestamp"), 1005.0)
            current_model_depth = payload["messages"][0].get("model_depth")
            historical_model_depth = payload["messages"][1].get("model_depth")
            self.assertIsInstance(current_model_depth, dict)
            self.assertIsInstance(historical_model_depth, dict)
            assert isinstance(current_model_depth, dict)
            assert isinstance(historical_model_depth, dict)
            self.assertEqual(current_model_depth.get("measurement_scope"), "current_state")
            self.assertEqual(historical_model_depth.get("measurement_scope"), "historical_source_observation")

            store.shutdown()


if __name__ == "__main__":
    unittest.main()
