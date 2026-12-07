from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from camera_tracker.dashboard import tracking_loop
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate


class _FakeCamera:
    def __init__(self, *, source_timestamps_msec: list[float | None], frame_count: int | None = None) -> None:
        self._source_timestamps_msec = source_timestamps_msec
        self._frame_count = frame_count if frame_count is not None else len(source_timestamps_msec)
        self._read_index = 0
        self.release_called = False

    def read(self):
        if self._read_index < len(self._source_timestamps_msec):
            self._read_index += 1
            return True, np.zeros((12, 12, 3), dtype=np.uint8)
        self._read_index += 1
        return False, None

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            index = max(0, min(self._read_index - 1, len(self._source_timestamps_msec) - 1))
            raw = self._source_timestamps_msec[index] if self._source_timestamps_msec else None
            if raw is None:
                return float("nan")
            return float(raw)
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return float(self._frame_count)
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return float(min(self._read_index, self._frame_count))
        return 0.0

    def release(self) -> None:
        self.release_called = True


class _FakeSocket:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeRuntime:
    def __init__(self) -> None:
        self.shutdown_called = False

    def shutdown(self) -> None:
        self.shutdown_called = True


class _FakeModel:
    names = {0: "person"}


class _FakeResult:
    boxes = object()


class _FakeModelDepthRuntime:
    def __init__(self) -> None:
        self.submitted_frame_timestamps: list[float] = []

    def shutdown(self) -> None:
        return None

    def pop_measurement_for_frame(self, *, frame_reference: str, now: float):
        return None, {"available": False, "reason": "model_depth_unavailable_for_frame"}

    def pop_latest_measurement(self, *, now: float):
        return None, {"available": False, "reason": "model_depth_unavailable_historical"}

    def maybe_submit_frame(self, *, frame_reference: str, frame_timestamp: float, frame, detection_snapshots, now: float):
        self.submitted_frame_timestamps.append(float(frame_timestamp))
        return {"submitted": True, "reason": None}


class TestRecordedVideoPlaybackTimestamps(unittest.TestCase):
    def test_opencv_exposes_source_video_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "timestamp_probe.avi"

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"MJPG"),
                10.0,
                (32, 24),
            )
            if not writer.isOpened():
                writer = cv2.VideoWriter(
                    str(video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    10.0,
                    (32, 24),
                )
            if not writer.isOpened():
                self.skipTest("OpenCV VideoWriter unavailable in this environment")

            frame = np.zeros((24, 32, 3), dtype=np.uint8)
            for _ in range(4):
                writer.write(frame)
            writer.release()

            capture = cv2.VideoCapture(str(video_path))
            self.assertTrue(capture.isOpened())

            observed: list[float] = []
            try:
                while True:
                    ok, _frame = capture.read()
                    if not ok:
                        break
                    ts = tracking_loop._read_video_source_timestamp_seconds(capture)
                    if isinstance(ts, float):
                        observed.append(ts)
            finally:
                capture.release()

            self.assertGreaterEqual(len(observed), 1)
            self.assertTrue(all(ts >= 0.0 for ts in observed))
            self.assertEqual(observed, sorted(observed))

    def test_recorded_timestamp_resolution_uses_monotonic_fallback_when_source_missing(self) -> None:
        first = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=None,
            fallback_elapsed_seconds=0.0,
            previous_timestamp_seconds=None,
        )
        second = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=None,
            fallback_elapsed_seconds=0.25,
            previous_timestamp_seconds=first,
        )

        self.assertGreaterEqual(first, 0.0)
        self.assertGreaterEqual(second, first)

    def test_recorded_timestamp_resolution_clamps_source_regression(self) -> None:
        first = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=1.5,
            fallback_elapsed_seconds=0.0,
            previous_timestamp_seconds=None,
        )
        second = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=1.0,
            fallback_elapsed_seconds=0.1,
            previous_timestamp_seconds=first,
        )

        self.assertEqual(first, 1.5)
        self.assertEqual(second, 1.5)

    def test_recorded_timestamp_resolution_handles_source_to_missing_transition_without_regression(self) -> None:
        source_value = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=2.0,
            fallback_elapsed_seconds=0.0,
            previous_timestamp_seconds=None,
        )
        fallback_value = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=None,
            fallback_elapsed_seconds=0.1,
            previous_timestamp_seconds=source_value,
        )
        self.assertGreaterEqual(fallback_value, source_value)

    def test_recorded_timestamp_resolution_handles_missing_to_source_transition_without_regression(self) -> None:
        fallback_value = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=None,
            fallback_elapsed_seconds=0.3,
            previous_timestamp_seconds=None,
        )
        source_value = tracking_loop._resolve_recorded_frame_timestamp_seconds(
            source_timestamp_seconds=0.4,
            fallback_elapsed_seconds=0.31,
            previous_timestamp_seconds=fallback_value,
        )
        self.assertGreaterEqual(source_value, fallback_value)

    def test_video_playback_uses_wall_clock_for_track_freshness_and_stops_cleanly_at_eof(self) -> None:
        state = SharedDashboardState()
        state.running = True
        state.video_path = "/tmp/offline-source.mp4"

        fake_camera = _FakeCamera(source_timestamps_msec=[100.0, 200.0], frame_count=2)
        fake_socket = _FakeSocket()
        fake_runtime = _FakeRuntime()

        initialized = tracking_loop.TrackingRuntimeResources(
            model=_FakeModel(),
            camera=fake_camera,
            calibration=None,
            udp_socket=fake_socket,
            tracking_runtime=fake_runtime,
            model_depth_runtime=None,
        )

        seen_timestamps: list[float] = []

        def _capture_outputs(**kwargs):
            seen_timestamps.append(float(kwargs["now"]))
            return {
                "1": tracking_loop.RadarTrackSnapshot(
                    track_id="1",
                    timestamp=float(kwargs["now"]),
                    pixel_position=None,
                    ground_position=tracking_loop.GroundPosition(x=0.0, z=0.0),
                    ground_coordinate_unit="relative_units",
                    position_kind="relative_ground_estimate",
                    quality_flags=[],
                    confidence=1.0,
                    relative_depth=0.1,
                )
            }, [], [], []

        with (
            patch("camera_tracker.dashboard.tracking_loop._initialize_tracking_runtime", return_value=initialized),
            patch("camera_tracker.dashboard.tracking_loop._run_detection_or_mark_error", return_value=_FakeResult()),
            patch("camera_tracker.dashboard.tracking_loop.build_tracking_frame_outputs", side_effect=_capture_outputs),
            patch("camera_tracker.dashboard.tracking_loop._build_prediction_detection_advisories"),
            patch("camera_tracker.dashboard.tracking_loop._consume_identity_reassociation_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_identity_registry_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_stable_identity_display_mapping_if_enabled", return_value={}),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_decision_results_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._apply_tracking_agent_runtime_cycle", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop._package_tracking_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._package_historical_model_depth_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_observation_feedback"),
            patch("camera_tracker.dashboard.tracking_loop._generate_tracking_estimate_proposals"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.promote_and_prune_tracking_prediction_evidence"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.publish_tracking_estimate_diagnostics"),
            patch("camera_tracker.dashboard.tracking_loop._publish_tracking_outputs"),
            patch("camera_tracker.dashboard.tracking_loop.write_json_payload"),
        ):
            tracking_loop.run_live_tracking_loop(state)

        self.assertGreaterEqual(len(seen_timestamps), 1)
        self.assertGreater(seen_timestamps[0], 1_000_000_000.0)
        if len(seen_timestamps) > 1:
            self.assertGreaterEqual(seen_timestamps[1], seen_timestamps[0])

    def test_video_playback_submits_source_timeline_to_depth_runtime(self) -> None:
        state = SharedDashboardState()
        state.running = True
        state.video_path = "/tmp/offline-depth-ts.mp4"

        fake_camera = _FakeCamera(source_timestamps_msec=[100.0, 200.0], frame_count=2)
        fake_socket = _FakeSocket()
        fake_runtime = _FakeRuntime()
        fake_depth_runtime = _FakeModelDepthRuntime()

        initialized = tracking_loop.TrackingRuntimeResources(
            model=_FakeModel(),
            camera=fake_camera,
            calibration=None,
            udp_socket=fake_socket,
            tracking_runtime=fake_runtime,
            model_depth_runtime=fake_depth_runtime,
        )

        def _capture_outputs(**kwargs):
            now_value = float(kwargs["now"])
            candidate = DetectionCandidate(
                detection_id="det-1",
                timestamp=now_value,
                yolo_track_id="1",
                label="person",
                detection_confidence=0.99,
                pixel_bbox=BoundingBox(x1=1.0, y1=1.0, x2=5.0, y2=8.0),
                pixel_center_x=3.0,
                pixel_center_y=8.0,
                relative_depth=0.2,
                ground_x=0.0,
                ground_z=0.0,
                ground_coordinate_unit="relative_units",
                position_kind="relative_ground_estimate",
                motion_history=[],
                app_identity_id=None,
                detection_reference="fdet-test",
                model_depth=None,
            )
            return {}, [], [candidate], []

        with (
            patch("camera_tracker.dashboard.tracking_loop._initialize_tracking_runtime", return_value=initialized),
            patch("camera_tracker.dashboard.tracking_loop._run_detection_or_mark_error", return_value=_FakeResult()),
            patch("camera_tracker.dashboard.tracking_loop.build_tracking_frame_outputs", side_effect=_capture_outputs),
            patch("camera_tracker.dashboard.tracking_loop._build_prediction_detection_advisories"),
            patch("camera_tracker.dashboard.tracking_loop._consume_identity_reassociation_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_identity_registry_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_stable_identity_display_mapping_if_enabled", return_value={}),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_decision_results_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._apply_tracking_agent_runtime_cycle", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop._package_tracking_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._package_historical_model_depth_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_observation_feedback"),
            patch("camera_tracker.dashboard.tracking_loop._generate_tracking_estimate_proposals"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.promote_and_prune_tracking_prediction_evidence"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.publish_tracking_estimate_diagnostics"),
            patch("camera_tracker.dashboard.tracking_loop._publish_tracking_outputs"),
            patch("camera_tracker.dashboard.tracking_loop.write_json_payload"),
        ):
            tracking_loop.run_live_tracking_loop(state)

        self.assertGreaterEqual(len(fake_depth_runtime.submitted_frame_timestamps), 1)
        self.assertEqual(fake_depth_runtime.submitted_frame_timestamps[0], 0.1)
        if len(fake_depth_runtime.submitted_frame_timestamps) > 1:
            self.assertGreaterEqual(
                fake_depth_runtime.submitted_frame_timestamps[1],
                fake_depth_runtime.submitted_frame_timestamps[0],
            )

    def test_video_playback_missing_source_timestamps_uses_monotonic_processing_timeline(self) -> None:
        state = SharedDashboardState()
        state.running = True
        state.video_path = "/tmp/offline-missing-ts.mp4"

        fake_camera = _FakeCamera(source_timestamps_msec=[None, None], frame_count=2)
        fake_socket = _FakeSocket()
        fake_runtime = _FakeRuntime()

        initialized = tracking_loop.TrackingRuntimeResources(
            model=_FakeModel(),
            camera=fake_camera,
            calibration=None,
            udp_socket=fake_socket,
            tracking_runtime=fake_runtime,
            model_depth_runtime=None,
        )

        seen_timestamps: list[float] = []

        def _capture_outputs(**kwargs):
            seen_timestamps.append(float(kwargs["now"]))
            return {}, [], [], []

        with (
            patch("camera_tracker.dashboard.tracking_loop._initialize_tracking_runtime", return_value=initialized),
            patch("camera_tracker.dashboard.tracking_loop._run_detection_or_mark_error", return_value=_FakeResult()),
            patch("camera_tracker.dashboard.tracking_loop.build_tracking_frame_outputs", side_effect=_capture_outputs),
            patch("camera_tracker.dashboard.tracking_loop._build_prediction_detection_advisories"),
            patch("camera_tracker.dashboard.tracking_loop._consume_identity_reassociation_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_identity_registry_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_stable_identity_display_mapping_if_enabled", return_value={}),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_decision_results_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._apply_tracking_agent_runtime_cycle", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop._package_tracking_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._package_historical_model_depth_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_observation_feedback"),
            patch("camera_tracker.dashboard.tracking_loop._generate_tracking_estimate_proposals"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.promote_and_prune_tracking_prediction_evidence"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.publish_tracking_estimate_diagnostics"),
            patch("camera_tracker.dashboard.tracking_loop._publish_tracking_outputs"),
            patch("camera_tracker.dashboard.tracking_loop.write_json_payload"),
        ):
            tracking_loop.run_live_tracking_loop(state)

        self.assertEqual(len(seen_timestamps), 2)
        self.assertGreaterEqual(seen_timestamps[0], 0.0)
        self.assertGreaterEqual(seen_timestamps[1], seen_timestamps[0])

    def test_recorded_video_playback_shutdown_is_bounded_offline(self) -> None:
        state = SharedDashboardState()
        state.running = True
        state.video_path = "/tmp/offline-bounded.mp4"

        fake_camera = _FakeCamera(source_timestamps_msec=[0.0], frame_count=1)
        fake_socket = _FakeSocket()
        fake_runtime = _FakeRuntime()

        initialized = tracking_loop.TrackingRuntimeResources(
            model=_FakeModel(),
            camera=fake_camera,
            calibration=None,
            udp_socket=fake_socket,
            tracking_runtime=fake_runtime,
            model_depth_runtime=None,
        )

        def _publish_and_stop(**kwargs):
            with state.lock:
                state.running = False

        with (
            patch("camera_tracker.dashboard.tracking_loop._initialize_tracking_runtime", return_value=initialized),
            patch("camera_tracker.dashboard.tracking_loop._run_detection_or_mark_error", return_value=_FakeResult()),
            patch("camera_tracker.dashboard.tracking_loop.build_tracking_frame_outputs", return_value=({}, [], [], [])),
            patch("camera_tracker.dashboard.tracking_loop._build_prediction_detection_advisories"),
            patch("camera_tracker.dashboard.tracking_loop._consume_identity_reassociation_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_identity_registry_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._update_stable_identity_display_mapping_if_enabled", return_value={}),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_decision_results_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._apply_tracking_agent_runtime_cycle", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop._package_tracking_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._package_historical_model_depth_evidence_if_enabled"),
            patch("camera_tracker.dashboard.tracking_loop._consume_tracking_observation_feedback"),
            patch("camera_tracker.dashboard.tracking_loop._generate_tracking_estimate_proposals"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.promote_and_prune_tracking_prediction_evidence"),
            patch("camera_tracker.dashboard.tracking_loop.tracking_prediction_runtime.publish_tracking_estimate_diagnostics"),
            patch("camera_tracker.dashboard.tracking_loop._publish_tracking_outputs", side_effect=_publish_and_stop),
            patch("camera_tracker.dashboard.tracking_loop.write_json_payload"),
        ):
            start = time.perf_counter()
            tracking_loop.run_live_tracking_loop(state)
            elapsed = time.perf_counter() - start

        self.assertLess(elapsed, 1.5)
        self.assertTrue(fake_camera.release_called)
        self.assertTrue(fake_runtime.shutdown_called)
        self.assertTrue(fake_socket.closed)


if __name__ == "__main__":
    unittest.main()
