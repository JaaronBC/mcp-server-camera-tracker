from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.orchestration.coordinator import AgentCoordinator
from camera_tracker.agents.observation.evidence_consumption import ObservationEvidenceRequest, consume_tracking_evidence_by_message_id
from camera_tracker.core.evidence.evidence_packaging import TrackingEvidencePackager
from camera_tracker.core.evidence.evidence_protection import EvidenceProtectionLock
from camera_tracker.core.evidence.evidence_store import TrackingEvidenceResolver, TrackingEvidenceStore
from camera_tracker.core.observability.state_publisher import publish_tracking_radar_state
from camera_tracker.perception.tracking_types import GroundPosition, RadarTrackSnapshot


class _InvalidCoordinator:
    def validate_tracking_evidence_envelope(self, envelope, *, supported_schema_versions=None, known_message_ids=None):
        return {
            "valid": False,
            "errors": ["forced_invalid"],
            "warnings": [],
            "message_id": envelope.message_id,
            "track_id": envelope.track_id,
        }


class TestTrackingEvidencePackaging(unittest.TestCase):
    def _detection(self, track_id: str, detection_id: str, timestamp: float) -> DetectionCandidate:
        detection_reference = (
            f"fdet-{int(float(timestamp) * 1_000_000)}-0-{detection_id}-{track_id}"
        )
        return DetectionCandidate(
            detection_id=detection_id,
            timestamp=timestamp,
            yolo_track_id=track_id,
            label="person",
            detection_confidence=0.92,
            pixel_bbox=BoundingBox(x1=100.0, y1=120.0, x2=180.0, y2=260.0),
            pixel_center_x=140.0,
            pixel_center_y=260.0,
            relative_depth=0.4,
            ground_x=1.5,
            ground_z=5.0,
            ground_coordinate_unit="meters",
            position_kind="calibrated_ground_plane",
            motion_history=[],
            detection_reference=detection_reference,
            model_depth={
                "value": 2.25,
                "provenance": "yolo26s-depth",
                "association_mode": "same_frame",
            },
        )

    def _wait_for_frame_available(self, resolver: TrackingEvidenceResolver, frame_reference: str, timeout_seconds: float = 1.0) -> bool:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            result = resolver.resolve_reference(frame_reference)
            if result.get("valid"):
                return True
            time.sleep(0.01)
        return False

    def test_valid_envelope_from_tracking_measurements(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)

            frame = np.zeros((32, 32, 3), dtype=np.uint8)
            frame_evidence = store.register_frame(frame=frame, timestamp=1000.0, width=32, height=32)

            result = packager.package_detection(
                detection=self._detection("track-1", "det-1", 1000.0),
                timestamp=1000.0,
                frame_evidence=frame_evidence,
                update_payload={
                    "detection_id": "det-1",
                    "resolved_track_id": "track-1",
                    "accepted": True,
                    "rejection_reasons": [],
                },
            )

            self.assertTrue(result.validation["valid"])
            self.assertEqual(result.envelope.track_id, "track-1")
            self.assertEqual(result.envelope.timestamp, 1000.0)
            self.assertEqual(result.envelope.pixel_bbox.x1, 100.0)
            self.assertEqual(result.envelope.pixel_center.x, 140.0)
            self.assertEqual(result.envelope.ground_position.unit, "meters")
            self.assertIsNotNone(result.envelope.model_depth)
            assert result.envelope.model_depth is not None
            self.assertEqual(result.envelope.model_depth.get("provenance"), "yolo26s-depth")
            self.assertIsNone(result.envelope.tracking_confidence)
            self.assertEqual(result.envelope.tracking_claims.association_status, "accepted")
            self.assertEqual(result.envelope.tracking_claims.claimed_resolved_track_id, "track-1")
            self.assertEqual(result.envelope.frame_reference, frame_evidence.frame_reference)
            self.assertGreaterEqual(len(result.envelope.source_evidence_refs), 1)

            store.shutdown()

    def test_missing_optional_fields_remain_none(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)

            candidate = self._detection("track-2", "det-2", 1002.0)
            candidate.relative_depth = None
            candidate.ground_x = None
            candidate.ground_z = None
            candidate.ground_coordinate_unit = None
            candidate.position_kind = "relative_ground_estimate"

            result = packager.package_detection(
                detection=candidate,
                timestamp=1002.0,
                frame_evidence=None,
                update_payload=None,
            )

            self.assertTrue(result.validation["valid"])
            self.assertIsNone(result.envelope.relative_depth)
            self.assertIsNone(result.envelope.ground_position)
            self.assertIsNone(result.envelope.frame_reference)
            self.assertIn("relative_depth_unavailable", result.envelope.uncertainty)
            self.assertIn("ground_position_relative_or_estimated", result.envelope.uncertainty)

            store.shutdown()

    def test_message_ids_are_unique_across_packaging_and_restarts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first_store = TrackingEvidenceStore(root / "tracking_evidence")
            first_packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=first_store)

            result_a = first_packager.package_detection(
                detection=self._detection("track-a", "det-a", 1003.0),
                timestamp=1003.0,
                frame_evidence=None,
                update_payload=None,
            )
            result_b = first_packager.package_detection(
                detection=self._detection("track-a", "det-b", 1003.1),
                timestamp=1003.1,
                frame_evidence=None,
                update_payload=None,
            )
            self.assertNotEqual(result_a.envelope.message_id, result_b.envelope.message_id)

            first_store.shutdown()

            second_store = TrackingEvidenceStore(root / "tracking_evidence")
            second_packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=second_store)
            result_c = second_packager.package_detection(
                detection=self._detection("track-a", "det-c", 1003.2),
                timestamp=1003.2,
                frame_evidence=None,
                update_payload=None,
            )
            self.assertNotEqual(result_a.envelope.message_id, result_c.envelope.message_id)
            second_store.shutdown()

    def test_shared_frame_reference_and_cross_process_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)
            resolver = TrackingEvidenceResolver(root / "tracking_evidence")

            frame = np.zeros((24, 24, 3), dtype=np.uint8)
            frame_evidence = store.register_frame(frame=frame, timestamp=1004.0, width=24, height=24)

            result_one = packager.package_detection(
                detection=self._detection("track-1", "det-1", 1004.0),
                timestamp=1004.0,
                frame_evidence=frame_evidence,
                update_payload=None,
            )
            result_two = packager.package_detection(
                detection=self._detection("track-2", "det-2", 1004.0),
                timestamp=1004.0,
                frame_evidence=frame_evidence,
                update_payload=None,
            )

            self.assertEqual(result_one.envelope.frame_reference, result_two.envelope.frame_reference)
            self.assertTrue(self._wait_for_frame_available(resolver, frame_evidence.frame_reference))

            detection_ref = None
            for item in result_one.envelope.source_evidence_refs:
                if item.startswith("evidence://detection/"):
                    detection_ref = item
                    break
            self.assertIsNotNone(detection_ref)
            assert detection_ref is not None

            resolved = resolver.resolve_reference(
                detection_ref,
                expected_track_id="track-1",
                expected_detection_id="det-1",
                expected_frame_reference=frame_evidence.frame_reference,
                expected_tracking_detection_reference="fdet-1004000000-0-det-1-track-1",
            )
            self.assertTrue(resolved["valid"])
            metadata = resolved.get("metadata")
            self.assertIsInstance(metadata, dict)
            assert isinstance(metadata, dict)
            self.assertTrue(
                isinstance(metadata.get("tracking_detection_reference"), str)
                and str(metadata.get("tracking_detection_reference")).startswith("fdet-")
            )

            wrong_linkage = resolver.resolve_reference(
                detection_ref,
                expected_track_id="track-other",
            )
            self.assertFalse(wrong_linkage["valid"])
            self.assertEqual(wrong_linkage["status"], "track_linkage_mismatch")

            mismatched_tracking_reference = resolver.resolve_reference(
                detection_ref,
                expected_tracking_detection_reference="fdet-mismatch",
            )
            self.assertFalse(mismatched_tracking_reference["valid"])
            self.assertEqual(
                mismatched_tracking_reference["status"],
                "tracking_detection_reference_mismatch",
            )

            resolver.shutdown()
            store.shutdown()

    def test_real_visual_evidence_lifecycle_store_to_observation_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)
            resolver = TrackingEvidenceResolver(evidence_root)

            now = time.time()
            frame = np.full((40, 60, 3), 127, dtype=np.uint8)
            frame_evidence = store.register_frame(
                frame=frame,
                timestamp=now,
                width=60,
                height=40,
            )

            packaged = packager.package_detection(
                detection=self._detection("track-1", "det-1", now),
                timestamp=now,
                frame_evidence=frame_evidence,
                update_payload={
                    "detection_id": "det-1",
                    "resolved_track_id": "track-1",
                    "accepted": True,
                    "rejection_reasons": [],
                },
            )

            self.assertTrue(packaged.validation["valid"])
            self.assertEqual(packaged.envelope.track_id, "track-1")
            self.assertEqual(packaged.envelope.frame_reference, frame_evidence.frame_reference)
            self.assertTrue(self._wait_for_frame_available(resolver, frame_evidence.frame_reference, timeout_seconds=1.5))

            frame_resolution = resolver.resolve_reference(
                frame_evidence.frame_reference,
                now_timestamp=now + 0.1,
            )
            self.assertTrue(frame_resolution["valid"])
            self.assertEqual(frame_resolution["status"], "ok")

            detection_reference = next(
                ref for ref in packaged.envelope.source_evidence_refs if ref.startswith("evidence://detection/")
            )
            detection_resolution = resolver.resolve_reference(
                detection_reference,
                expected_track_id="track-1",
                expected_detection_id="det-1",
                expected_frame_reference=frame_evidence.frame_reference,
                expected_tracking_detection_reference=(
                    f"fdet-{int(float(now) * 1_000_000)}-0-det-1-track-1"
                ),
                now_timestamp=now + 0.1,
            )
            self.assertTrue(detection_resolution["valid"])
            self.assertEqual(detection_resolution["status"], "ok")

            package = consume_tracking_evidence_by_message_id(
                ObservationEvidenceRequest(
                    message_id=packaged.envelope.message_id,
                    now_timestamp=now + 0.2,
                    require_visual_evidence=True,
                ),
                evidence_root_dir=evidence_root,
            )

            self.assertTrue(package.preflight["preflight_passed"])
            self.assertTrue(package.preflight["visual_evidence_inspectable"])
            self.assertIsNotNone(package.image_evidence)
            assert package.image_evidence is not None
            self.assertEqual(package.image_evidence.reference, frame_evidence.frame_reference)
            self.assertEqual(package.envelope.track_id, "track-1")
            self.assertEqual(package.envelope.frame_reference, frame_evidence.frame_reference)
            self.assertGreater(len(package.image_evidence.image_bytes), 0)

            resolver.shutdown()
            store.shutdown()

    def test_detection_reference_mapping_missing_fails_explicitly(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")

            reference = store.register_detection_reference(
                track_id="track-1",
                detection_id="det-1",
                timestamp=1234.5,
                frame_reference=None,
                pixel_bbox=None,
                tracking_detection_reference=None,
            )

            resolver = TrackingEvidenceResolver(root / "tracking_evidence")
            resolution = resolver.resolve_reference(
                reference,
                expected_tracking_detection_reference="fdet-required",
            )
            self.assertFalse(resolution["valid"])
            self.assertEqual(resolution["status"], "tracking_detection_reference_missing")

            resolver.shutdown()
            store.shutdown()

    def test_expiration_and_capacity_limits(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(
                root / "tracking_evidence",
                max_age_seconds=0.01,
                max_frame_records=1,
                max_detection_records=1,
                max_envelope_records=1,
            )
            resolver = TrackingEvidenceResolver(root / "tracking_evidence")

            frame_a = store.register_frame(frame=np.zeros((8, 8, 3), dtype=np.uint8), timestamp=1005.0, width=8, height=8)
            frame_b = store.register_frame(frame=np.zeros((8, 8, 3), dtype=np.uint8), timestamp=1005.1, width=8, height=8)

            time.sleep(0.03)
            store.cleanup(now_timestamp=time.time())

            expired = resolver.resolve_reference(frame_a.frame_reference, now_timestamp=time.time())
            self.assertFalse(expired["valid"])
            self.assertIn(expired["status"], {"expired_reference", "missing_reference"})

            recent = resolver.resolve_reference(frame_b.frame_reference, now_timestamp=time.time())
            if not recent["valid"]:
                self.assertIn(recent["status"], {"expired_reference", "pending_reference", "missing_reference", "frame_unavailable"})
            else:
                self.assertEqual(recent["status"], "ok")

            resolver.shutdown()
            store.shutdown()

    def test_invalid_evidence_not_stored_as_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")
            packager = TrackingEvidencePackager(coordinator=_InvalidCoordinator(), evidence_store=store)

            result = packager.package_detection(
                detection=self._detection("track-x", "det-x", 1006.0),
                timestamp=1006.0,
                frame_evidence=None,
                update_payload=None,
            )

            self.assertFalse(result.validation["valid"])
            self.assertIsNone(result.envelope_reference)

            envelope_files = list((root / "tracking_evidence" / "envelopes").glob("*.json"))
            self.assertEqual(envelope_files, [])
            store.shutdown()

    def test_radar_payload_unchanged_no_envelope_or_base64(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            radar_state_path = root / "latest_radar_state.json"
            depth_history_path = root / "radar_depth_coverage_history.jsonl"

            tracks = [
                RadarTrackSnapshot(
                    track_id="1",
                    timestamp=1007.0,
                    pixel_position=None,
                    ground_position=GroundPosition(x=1.0, z=2.0),
                    ground_coordinate_unit="relative_units",
                    position_kind="relative_ground_estimate",
                    quality_flags=["estimated_ground_from_image"],
                    confidence=0.88,
                    relative_depth=0.4,
                )
            ]

            publish_tracking_radar_state(
                radar_state_path=radar_state_path,
                radar_depth_coverage_history_path=depth_history_path,
                now=1007.0,
                coordinate_system="relative_image_plane",
                camera_status="connected",
                detector_status="running",
                calibration_status="missing",
                tracking_agent_status={"model": "qwen"},
                last_observation_timestamp=1007.0,
                tracking_agent_observation={"updates": []},
                tracks=tracks,
            )

            payload = json.loads(radar_state_path.read_text(encoding="utf-8"))
            self.assertNotIn("tracking_evidence", payload)
            self.assertNotIn("tracking_evidence_envelopes", payload)
            serialized = json.dumps(payload)
            self.assertNotIn("data:image/jpeg;base64", serialized)


    def test_frame_capacity_cleanup_invalidates_unexpired_linked_detection_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(
                evidence_root,
                max_age_seconds=120.0,
                max_frame_records=1,
                max_detection_records=100,
                max_envelope_records=100,
            )
            resolver = TrackingEvidenceResolver(evidence_root)
            packager = TrackingEvidencePackager(coordinator=AgentCoordinator(), evidence_store=store)

            now = time.time()
            frame_one = np.full((24, 24, 3), 64, dtype=np.uint8)
            frame_one_record = store.register_frame(
                frame=frame_one,
                timestamp=now,
                width=24,
                height=24,
            )

            self.assertTrue(self._wait_for_frame_available(resolver, frame_one_record.frame_reference, timeout_seconds=1.5))

            packaged = packager.package_detection(
                detection=self._detection("track-cap", "det-cap", now + 0.01),
                timestamp=now + 0.01,
                frame_evidence=frame_one_record,
                update_payload={
                    "detection_id": "det-cap",
                    "resolved_track_id": "track-cap",
                    "accepted": True,
                    "rejection_reasons": [],
                },
            )

            self.assertTrue(packaged.validation["valid"])
            detection_reference = next(
                ref for ref in packaged.envelope.source_evidence_refs if ref.startswith("evidence://detection/")
            )
            envelope_path = evidence_root / "envelopes" / f"{packaged.envelope.message_id}.json"
            self.assertTrue(envelope_path.is_file())

            frame_two = np.full((24, 24, 3), 128, dtype=np.uint8)
            frame_two_record = store.register_frame(
                frame=frame_two,
                timestamp=now + 0.2,
                width=24,
                height=24,
            )
            self.assertTrue(self._wait_for_frame_available(resolver, frame_two_record.frame_reference, timeout_seconds=1.5))

            cleanup_summary = store.cleanup(now_timestamp=now + 1.0)
            self.assertGreaterEqual(cleanup_summary["removed_capacity"], 1)

            repeated_cleanup_summary = store.cleanup(now_timestamp=now + 1.1)
            self.assertEqual(repeated_cleanup_summary["removed_capacity"], 0)

            frame_resolution = resolver.resolve_reference(
                frame_one_record.frame_reference,
                now_timestamp=now + 1.0,
            )
            detection_resolution = resolver.resolve_reference(
                detection_reference,
                expected_track_id="track-cap",
                expected_detection_id="det-cap",
                expected_frame_reference=frame_one_record.frame_reference,
                now_timestamp=now + 1.0,
            )

            self.assertFalse(frame_resolution["valid"])
            self.assertEqual(frame_resolution["status"], "missing_reference")
            self.assertFalse(detection_resolution["valid"])
            self.assertEqual(detection_resolution["status"], "linked_frame_unavailable")
            self.assertEqual(detection_resolution["linked_frame"]["status"], "missing_reference")

            resolver.shutdown()
            store.shutdown()

    def test_shutdown_marks_pending_frames_with_terminal_status(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)

            original_write = store._write_frame_payload

            def _slow_write(payload):
                time.sleep(0.35)
                return original_write(payload)

            with mock.patch.object(store, "_write_frame_payload", side_effect=_slow_write):
                for index in range(8):
                    store.register_frame(
                        frame=np.zeros((12, 12, 3), dtype=np.uint8),
                        timestamp=2000.0 + (index * 0.01),
                        width=12,
                        height=12,
                    )

                store.shutdown()

            frame_refs = list((evidence_root / "refs").glob("frame-*.json"))
            self.assertGreaterEqual(len(frame_refs), 1)

            statuses: list[str] = []
            for ref_path in frame_refs:
                payload = json.loads(ref_path.read_text(encoding="utf-8"))
                status = payload.get("status")
                self.assertIsInstance(status, str)
                assert isinstance(status, str)
                statuses.append(status)

            self.assertNotIn("pending", statuses)
            self.assertTrue(any(status == "shutdown_interrupted" for status in statuses))

    def test_shutdown_is_idempotent_and_rejects_new_frame_registration(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")
            store.shutdown()
            store.shutdown()

            result = store.register_frame(
                frame=np.zeros((8, 8, 3), dtype=np.uint8),
                timestamp=3000.0,
                width=8,
                height=8,
            )
            self.assertEqual(result.status, "dropped_store_shutdown")

    def test_shutdown_is_bounded_when_worker_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)

            release_worker = threading.Event()
            original_write = store._write_frame_payload

            def _blocked_then_write(payload):
                release_worker.wait(timeout=2.0)
                return original_write(payload)

            with mock.patch.object(store, "_write_frame_payload", side_effect=_blocked_then_write):
                store.register_frame(
                    frame=np.zeros((10, 10, 3), dtype=np.uint8),
                    timestamp=4000.0,
                    width=10,
                    height=10,
                )

                start = time.perf_counter()
                store.shutdown()
                elapsed = time.perf_counter() - start

            self.assertLess(elapsed, 1.5)
            release_worker.set()

    def test_queue_saturation_does_not_leave_pending_references(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)

            release_worker = threading.Event()
            original_write = store._write_frame_payload

            def _blocked_then_write(payload):
                release_worker.wait(timeout=2.0)
                return original_write(payload)

            with mock.patch.object(store, "_write_frame_payload", side_effect=_blocked_then_write):
                for index in range(80):
                    store.register_frame(
                        frame=np.zeros((9, 9, 3), dtype=np.uint8),
                        timestamp=4100.0 + (index * 0.001),
                        width=9,
                        height=9,
                    )

                store.shutdown()

            release_worker.set()

            statuses: list[str] = []
            for ref_path in (evidence_root / "refs").glob("frame-*.json"):
                payload = json.loads(ref_path.read_text(encoding="utf-8"))
                status = payload.get("status")
                if isinstance(status, str):
                    statuses.append(status)

            self.assertGreaterEqual(len(statuses), 1)
            self.assertNotIn("pending", statuses)
            self.assertTrue(any(status == "dropped_queue_full" for status in statuses))

    def test_late_worker_completion_cannot_overwrite_shutdown_terminal_status(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)

            release_worker = threading.Event()
            original_write = store._write_frame_payload

            def _blocked_then_write(payload):
                release_worker.wait(timeout=2.0)
                return original_write(payload)

            with mock.patch.object(store, "_write_frame_payload", side_effect=_blocked_then_write):
                frame_record = store.register_frame(
                    frame=np.zeros((11, 11, 3), dtype=np.uint8),
                    timestamp=4200.0,
                    width=11,
                    height=11,
                )

                store.shutdown()
                release_worker.set()
                time.sleep(0.25)

            frame_id = frame_record.frame_id
            metadata_path = evidence_root / "refs" / f"{frame_id}.json"
            self.assertTrue(metadata_path.is_file())
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("status"), "shutdown_interrupted")

    def test_shutdown_does_not_touch_previous_session_pending_references(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            refs_dir = evidence_root / "refs"
            refs_dir.mkdir(parents=True, exist_ok=True)

            legacy_frame_id = "frame-legacy-session"
            legacy_reference = f"evidence://frame/{legacy_frame_id}"
            legacy_metadata_path = refs_dir / f"{legacy_frame_id}.json"
            legacy_payload = {
                "kind": "frame",
                "id": legacy_frame_id,
                "reference": legacy_reference,
                "timestamp": 4300.0,
                "created_at": 4300.0,
                "expires_at": 9999999999.0,
                "status": "pending",
                "frame_path": str(evidence_root / "frames" / f"{legacy_frame_id}.jpg"),
                "width": 8,
                "height": 8,
                "process_nonce": "legacy_nonce",
            }
            legacy_metadata_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

            store = TrackingEvidenceStore(evidence_root)
            store.shutdown()

            reloaded = json.loads(legacy_metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(reloaded.get("status"), "pending")
            self.assertEqual(reloaded.get("process_nonce"), "legacy_nonce")

    def test_missing_frame_payload_is_never_valid_even_if_metadata_claims_available(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            refs_dir = evidence_root / "refs"
            refs_dir.mkdir(parents=True, exist_ok=True)

            frame_id = "frame-missing-file"
            frame_reference = f"evidence://frame/{frame_id}"
            metadata_path = refs_dir / f"{frame_id}.json"
            metadata_path.write_text(
                json.dumps(
                    {
                        "kind": "frame",
                        "id": frame_id,
                        "reference": frame_reference,
                        "timestamp": 4400.0,
                        "created_at": 4400.0,
                        "expires_at": 9999999999.0,
                        "status": "available",
                        "frame_path": str(evidence_root / "frames" / f"{frame_id}.jpg"),
                        "width": 16,
                        "height": 16,
                        "process_nonce": "manual",
                    }
                ),
                encoding="utf-8",
            )

            resolver = TrackingEvidenceResolver(evidence_root)
            resolution = resolver.resolve_reference(frame_reference, now_timestamp=4400.1)
            self.assertFalse(resolution["valid"])
            self.assertEqual(resolution["status"], "missing_frame_payload")
            resolver.shutdown()

    def test_write_path_retries_transient_protection_lock_contention(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")

            frame_record = store.register_frame(
                frame=np.zeros((12, 12, 3), dtype=np.uint8),
                timestamp=4500.0,
                width=12,
                height=12,
            )

            frame_id = frame_record.frame_id
            metadata_path = root / "tracking_evidence" / "refs" / f"{frame_id}.json"
            frame_path = root / "tracking_evidence" / "frames" / f"{frame_id}.jpg"

            deadline = time.time() + 1.0
            while time.time() < deadline and frame_record.status == "pending":
                payload = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
                status = payload.get("status")
                if status in {"available", "write_failed_lock_unavailable", "write_failed"}:
                    break
                time.sleep(0.01)

            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(payload.get("status"), "available")
            self.assertTrue(frame_path.is_file())
            store.shutdown()

    def test_storage_only_workload_does_not_emit_write_failed_lock_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(
                evidence_root,
                max_age_seconds=60.0,
                max_frame_records=5000,
            )
            resolver = TrackingEvidenceResolver(evidence_root)

            failure_statuses: list[str] = []
            for index in range(240):
                record = store.register_frame(
                    frame=np.zeros((64, 64, 3), dtype=np.uint8),
                    timestamp=4600.0 + (index * 0.001),
                    width=64,
                    height=64,
                )
                if record.status != "pending":
                    failure_statuses.append(record.status)
                    continue

                deadline = time.perf_counter() + 0.5
                terminal_status: str | None = None
                while time.perf_counter() < deadline:
                    resolved = resolver.resolve_reference(record.frame_reference)
                    if bool(resolved.get("valid")):
                        terminal_status = "ok"
                        break
                    status = str(resolved.get("status") or "")
                    if status in {
                        "frame_unavailable",
                        "missing_reference",
                        "missing_frame_payload",
                        "invalid_frame_metadata",
                    }:
                        metadata = resolved.get("metadata")
                        if isinstance(metadata, dict):
                            failure_statuses.append(str(metadata.get("status") or status))
                        else:
                            failure_statuses.append(status)
                        terminal_status = status
                        break
                    time.sleep(0.001)

                if terminal_status is None:
                    failure_statuses.append("timeout")

            resolver.shutdown()
            store.shutdown()

            self.assertFalse(any(status == "write_failed_lock_unavailable" for status in failure_statuses))

    def test_persistent_lock_contention_is_bounded_and_terminalized(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            resolver = TrackingEvidenceResolver(evidence_root)

            write_started = threading.Event()
            release_write = threading.Event()

            def _gated_imwrite(path, image):
                write_started.set()
                release_write.wait(timeout=2.0)
                return True

            try:
                with mock.patch("cv2.imwrite", side_effect=_gated_imwrite):
                    frame_record = store.register_frame(
                        frame=np.zeros((32, 32, 3), dtype=np.uint8),
                        timestamp=4700.0,
                        width=32,
                        height=32,
                    )
                    self.assertEqual(frame_record.status, "pending")

                    self.assertTrue(write_started.wait(timeout=1.0))

                    contention_lock = EvidenceProtectionLock(evidence_root)
                    self.assertTrue(contention_lock.acquire(timeout_seconds=0.0))
                    try:
                        release_write.set()

                        terminal_status: str | None = None
                        deadline = time.perf_counter() + 1.5
                        while time.perf_counter() < deadline:
                            resolved = resolver.resolve_reference(frame_record.frame_reference)
                            status = str(resolved.get("status") or "")
                            if status in {"frame_unavailable", "missing_reference", "missing_frame_payload"}:
                                terminal_status = status
                                break
                            time.sleep(0.005)

                        self.assertEqual(terminal_status, "frame_unavailable")
                        metadata = resolver.resolve_reference(frame_record.frame_reference).get("metadata")
                        self.assertIsInstance(metadata, dict)
                        assert isinstance(metadata, dict)
                        self.assertEqual(metadata.get("status"), "write_failed_lock_unavailable")
                    finally:
                        contention_lock.release()

            finally:
                release_write.set()
                resolver.shutdown()
                store.shutdown()

            refs_dir = evidence_root / "refs"
            statuses: list[str] = []
            for path in refs_dir.glob("frame-*.json"):
                payload = json.loads(path.read_text(encoding="utf-8"))
                status = payload.get("status")
                if isinstance(status, str):
                    statuses.append(status)
            self.assertFalse(any(status == "pending" for status in statuses))

    def test_requeue_path_does_not_create_duplicate_frame_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(evidence_root)
            resolver = TrackingEvidenceResolver(evidence_root)

            write_started = threading.Event()
            release_write = threading.Event()

            def _gated_imwrite(path, image):
                write_started.set()
                release_write.wait(timeout=2.0)
                return True

            try:
                with mock.patch("cv2.imwrite", side_effect=_gated_imwrite):
                    frame_record = store.register_frame(
                        frame=np.zeros((24, 24, 3), dtype=np.uint8),
                        timestamp=4800.0,
                        width=24,
                        height=24,
                    )
                    self.assertEqual(frame_record.status, "pending")
                    self.assertTrue(write_started.wait(timeout=1.0))

                    contention_lock = EvidenceProtectionLock(evidence_root)
                    self.assertTrue(contention_lock.acquire(timeout_seconds=0.0))
                    try:
                        release_write.set()
                        deadline = time.perf_counter() + 1.5
                        while time.perf_counter() < deadline:
                            resolved = resolver.resolve_reference(frame_record.frame_reference)
                            status = str(resolved.get("status") or "")
                            if status == "frame_unavailable":
                                break
                            time.sleep(0.005)
                    finally:
                        contention_lock.release()
            finally:
                release_write.set()
                resolver.shutdown()
                store.shutdown()

            frame_refs = list((evidence_root / "refs").glob("frame-*.json"))
            matching_ids = [
                path
                for path in frame_refs
                if json.loads(path.read_text(encoding="utf-8")).get("id") == frame_record.frame_id
            ]
            self.assertEqual(len(matching_ids), 1)

    def test_known_frame_count_consistent_after_admission_eviction_expiration_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(
                evidence_root,
                max_age_seconds=0.05,
                max_frame_records=2,
                max_detection_records=100,
                max_envelope_records=100,
            )
            resolver = TrackingEvidenceResolver(evidence_root)

            frame_a = store.register_frame(
                frame=np.zeros((16, 16, 3), dtype=np.uint8),
                timestamp=5100.0,
                width=16,
                height=16,
            )
            frame_b = store.register_frame(
                frame=np.zeros((16, 16, 3), dtype=np.uint8),
                timestamp=5100.1,
                width=16,
                height=16,
            )
            self.assertTrue(self._wait_for_frame_available(resolver, frame_a.frame_reference, timeout_seconds=1.5))
            self.assertTrue(self._wait_for_frame_available(resolver, frame_b.frame_reference, timeout_seconds=1.5))

            with store._lock:
                self.assertEqual(store._known_frame_count_locked(), 2)

            frame_c = store.register_frame(
                frame=np.zeros((16, 16, 3), dtype=np.uint8),
                timestamp=5100.2,
                width=16,
                height=16,
            )
            self.assertTrue(self._wait_for_frame_available(resolver, frame_c.frame_reference, timeout_seconds=1.5))

            refs_dir = evidence_root / "refs"
            frame_ref_count_after_eviction = len(list(refs_dir.glob("frame-*.json")))
            with store._lock:
                self.assertEqual(store._known_frame_count_locked(), frame_ref_count_after_eviction)
                self.assertLessEqual(store._known_frame_count_locked(), 2)

            time.sleep(0.07)
            store.cleanup(now_timestamp=time.time())
            frame_ref_count_after_cleanup = len(list(refs_dir.glob("frame-*.json")))
            with store._lock:
                self.assertEqual(store._known_frame_count_locked(), frame_ref_count_after_cleanup)

            resolver.shutdown()
            store.shutdown()

            restarted_store = TrackingEvidenceStore(
                evidence_root,
                max_age_seconds=0.05,
                max_frame_records=2,
                max_detection_records=100,
                max_envelope_records=100,
            )
            try:
                expected_count = len(list(refs_dir.glob("frame-*.json")))
                with restarted_store._lock:
                    self.assertEqual(restarted_store._known_frame_count_locked(), expected_count)
            finally:
                restarted_store.shutdown()

    def test_deferred_cleanup_keeps_expired_references_inaccessible_before_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(
                evidence_root,
                max_age_seconds=0.01,
                max_frame_records=8,
            )
            resolver = TrackingEvidenceResolver(evidence_root)

            record = store.register_frame(
                frame=np.zeros((12, 12, 3), dtype=np.uint8),
                timestamp=5200.0,
                width=12,
                height=12,
            )
            self.assertTrue(self._wait_for_frame_available(resolver, record.frame_reference, timeout_seconds=1.5))

            future_now = time.time() + 1.5

            expired_resolution = resolver.resolve_reference(record.frame_reference, now_timestamp=future_now)
            self.assertFalse(expired_resolution["valid"])
            self.assertEqual(expired_resolution["status"], "expired_reference")

            store.cleanup(now_timestamp=future_now)
            removed_resolution = resolver.resolve_reference(record.frame_reference, now_timestamp=future_now)
            self.assertFalse(removed_resolution["valid"])
            self.assertIn(removed_resolution["status"], {"missing_reference", "expired_reference"})

            resolver.shutdown()
            store.shutdown()

    def test_cleanup_tasks_do_not_accumulate_when_cleanup_pending(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")

            cleanup_started = threading.Event()
            release_cleanup = threading.Event()
            cleanup_put_count = 0

            original_cleanup = store.cleanup
            original_put_nowait = store._tasks.put_nowait

            def _blocked_cleanup(*, now_timestamp=None):
                cleanup_started.set()
                release_cleanup.wait(timeout=1.0)
                return original_cleanup(now_timestamp=now_timestamp)

            def _counting_put_nowait(item):
                nonlocal cleanup_put_count
                if isinstance(item, tuple) and len(item) > 0 and item[0] == "cleanup":
                    cleanup_put_count += 1
                return original_put_nowait(item)

            try:
                with mock.patch.object(store, "cleanup", side_effect=_blocked_cleanup):
                    with mock.patch.object(store._tasks, "put_nowait", side_effect=_counting_put_nowait):
                        store._cleanup_tick = 19
                        store._cleanup_maybe(time.time())
                        self.assertTrue(cleanup_started.wait(timeout=1.0))

                        for _ in range(200):
                            store._cleanup_maybe(time.time())

                        self.assertEqual(cleanup_put_count, 1)
            finally:
                release_cleanup.set()
                store.shutdown()

    def test_shutdown_handles_pending_cleanup_task_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            store = TrackingEvidenceStore(root / "tracking_evidence")

            original_cleanup = store.cleanup

            def _slow_cleanup(*, now_timestamp=None):
                time.sleep(0.35)
                return original_cleanup(now_timestamp=now_timestamp)

            with mock.patch.object(store, "cleanup", side_effect=_slow_cleanup):
                store._cleanup_tick = 19
                store._cleanup_maybe(time.time())

                started = time.perf_counter()
                store.shutdown()
                elapsed = time.perf_counter() - started

            self.assertLess(elapsed, 1.5)

    def test_sustained_synthetic_workload_keeps_queue_and_disk_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = root / "tracking_evidence"
            store = TrackingEvidenceStore(
                evidence_root,
                max_age_seconds=120.0,
                max_frame_records=120,
                max_detection_records=1000,
                max_envelope_records=1000,
            )

            max_observed_queue_size = 0
            records = 1200
            for index in range(records):
                store.register_frame(
                    frame=np.zeros((16, 16, 3), dtype=np.uint8),
                    timestamp=5300.0 + (index * 0.001),
                    width=16,
                    height=16,
                )
                queue_size = store._tasks.qsize()
                if queue_size > max_observed_queue_size:
                    max_observed_queue_size = queue_size
                if index % 120 == 0:
                    time.sleep(0.002)

            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                with store._lock:
                    pending_count = len(store._pending_frames)
                if pending_count == 0:
                    break
                time.sleep(0.01)

            store.cleanup(now_timestamp=time.time())

            frame_refs = list((evidence_root / "refs").glob("frame-*.json"))
            frame_payloads = list((evidence_root / "frames").glob("frame-*.jpg"))
            self.assertLessEqual(max_observed_queue_size, 32)
            self.assertLessEqual(len(frame_refs), 120)
            self.assertLessEqual(len(frame_payloads), 120)

            with store._lock:
                self.assertLessEqual(len(store._pending_frames), 120)

            store.shutdown()


if __name__ == "__main__":
    unittest.main()
