from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.dashboard.tracking_loop import (
    _reset_tracking_runtime_state_locked,
    _scheduler_dispatch_locked,
    _scheduler_enqueue_or_coalesce_locked,
    _scheduler_mark_observation_completed_locked,
    run_live_tracking_loop,
)


class FakeCapture:
    def __init__(self, frames: list[np.ndarray], opened: bool = True) -> None:
        self.frames = iter(frames)
        self.opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        frame = next(self.frames, None)
        return (frame is not None, frame)

    def get(self, prop: int) -> float:
        return 1.0

    def release(self) -> None:
        self.released = True


class FakeRuntime:
    def __init__(self, **_kwargs) -> None:
        pass

    def poll_latest_observation(self):
        return None

    def shutdown(self) -> None:
        pass


class TestTrackingLoopVideoInput(unittest.TestCase):
    def test_video_frames_are_shown_and_tracked(self) -> None:
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        annotated_frame = np.full((24, 32, 3), 11, dtype=np.uint8)
        capture = FakeCapture([frame])
        state = SharedDashboardState()
        result = SimpleNamespace(
            boxes=SimpleNamespace(id=None),
            plot=lambda: annotated_frame.copy(),
        )

        with (
            patch("camera_tracker.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture) as video_capture,
            patch("camera_tracker.dashboard.tracking_loop.YOLO") as yolo,
            patch("camera_tracker.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop.socket.socket"),
            patch("camera_tracker.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("camera_tracker.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
            patch("camera_tracker.dashboard.tracking_loop.publish_tracking_frame_message"),
        ):
            model = yolo.return_value
            model.names = {}

            def track_frame(**kwargs):
                self.assertEqual(kwargs["source"].shape, frame.shape)
                self.assertIsNone(state.latest_annotated_frame)
                return [result]

            model.track.side_effect = track_frame
            tracking_agent.return_value.model = "test-agent"

            run_live_tracking_loop(state, "sample.mp4")

        video_capture.assert_called_once_with("sample.mp4")
        yolo.assert_called_once()
        model.track.assert_called_once()
        self.assertTrue(capture.released)
        self.assertTrue(np.array_equal(state.latest_annotated_frame, annotated_frame))
        self.assertIsNone(state.input_error)
        self.assertEqual(state.camera_status, "stopped")
        self.assertIn("rejected", state.tracking_scheduler_accounting)

    def test_raw_frame_does_not_overwrite_existing_annotated_frame_during_inference(self) -> None:
        existing_annotated = np.full((24, 32, 3), 101, dtype=np.uint8)
        raw_frame = np.full((24, 32, 3), 7, dtype=np.uint8)
        next_annotated = np.full((24, 32, 3), 202, dtype=np.uint8)
        capture = FakeCapture([raw_frame])
        state = SharedDashboardState()
        state.latest_annotated_frame = existing_annotated.copy()
        result = SimpleNamespace(
            boxes=SimpleNamespace(id=None),
            plot=lambda: next_annotated.copy(),
        )

        with (
            patch("camera_tracker.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture),
            patch("camera_tracker.dashboard.tracking_loop.YOLO") as yolo,
            patch("camera_tracker.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop.socket.socket"),
            patch("camera_tracker.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("camera_tracker.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
            patch("camera_tracker.dashboard.tracking_loop.publish_tracking_frame_message"),
        ):
            model = yolo.return_value
            model.names = {}

            def track_frame(**kwargs):
                self.assertEqual(kwargs["source"].shape, raw_frame.shape)
                self.assertTrue(np.array_equal(state.latest_annotated_frame, existing_annotated))
                self.assertFalse(np.array_equal(state.latest_annotated_frame, raw_frame))
                return [result]

            model.track.side_effect = track_frame
            tracking_agent.return_value.model = "test-agent"

            run_live_tracking_loop(state, "sample.mp4")

        self.assertTrue(np.array_equal(state.latest_annotated_frame, next_annotated))
        self.assertTrue(capture.released)
        self.assertEqual(state.camera_status, "stopped")

    def test_unavailable_webcam_is_reported_without_initializing_yolo(self) -> None:
        capture = FakeCapture([], opened=False)
        state = SharedDashboardState()

        with (
            patch("camera_tracker.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture) as video_capture,
            patch("camera_tracker.dashboard.tracking_loop.YOLO") as yolo,
        ):
            run_live_tracking_loop(state)

        video_capture.assert_called_once_with(0)
        yolo.assert_not_called()
        self.assertTrue(capture.released)
        self.assertEqual(state.camera_status, "unavailable")
        self.assertIn("webcam", state.input_error or "")

    def test_tracking_exception_is_reported_and_capture_is_released(self) -> None:
        capture = FakeCapture([np.zeros((24, 32, 3), dtype=np.uint8)])
        state = SharedDashboardState()

        with (
            patch("camera_tracker.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture),
            patch("camera_tracker.dashboard.tracking_loop.YOLO") as yolo,
            patch("camera_tracker.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("camera_tracker.dashboard.tracking_loop.socket.socket"),
            patch("camera_tracker.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("camera_tracker.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
        ):
            yolo.return_value.track.side_effect = RuntimeError("inference failed")
            tracking_agent.return_value.model = "test-agent"

            run_live_tracking_loop(state, "sample.mp4")

        self.assertTrue(capture.released)
        self.assertEqual(state.detector_status, "error")
        self.assertIn("inference failed", state.input_error or "")


class _FakeSchedulerRuntime:
    def __init__(self) -> None:
        self.active = 0

    def active_request_count(self) -> int:
        return int(self.active)


class _DummyEvidenceStore:
    def __init__(self) -> None:
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        self.shutdown_calls += 1


class TestTrackingSchedulerHelpers(unittest.TestCase):
    def test_scheduler_enqueue_coalesces_related_tracks(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True

        candidate_t1 = SimpleNamespace(yolo_track_id="t1")
        candidate_t1_t2 = [SimpleNamespace(yolo_track_id="t1"), SimpleNamespace(yolo_track_id="t2")]

        with state.lock:
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=10.0,
                frame=np.zeros((8, 8, 3), dtype=np.uint8),
                tracking_candidates=[candidate_t1],
                event_reasons=["reason_a"],
            )
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=10.1,
                frame=np.zeros((8, 8, 3), dtype=np.uint8),
                tracking_candidates=candidate_t1_t2,
                event_reasons=["reason_b"],
            )

            self.assertEqual(len(state.tracking_scheduler_queue), 1)
            self.assertEqual(state.tracking_scheduler_accounting["coalesced"], 1)
            merged = state.tracking_scheduler_queue[0]
            self.assertEqual(set(merged.get("track_ids", [])), {"t1", "t2"})
            self.assertEqual(set(merged.get("event_reasons", [])), {"reason_a", "reason_b"})

    def test_scheduler_dispatch_respects_active_conflicts(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_max_concurrent_investigations = 2
        state.tracking_scheduler_active = {
            "active1": {
                "runtime_investigation_id": "active1",
                "track_ids": ["t1"],
                "association_candidate_ids": ["t1"],
            }
        }
        state.tracking_scheduler_queue = [
            {
                "runtime_investigation_id": "queued_conflict",
                "created_at": 10.0,
                "frame": np.zeros((8, 8, 3), dtype=np.uint8),
                "detections": [SimpleNamespace(yolo_track_id="t1")],
                "event_reasons": ["reason_conflict"],
                "track_ids": ["t1"],
                "association_candidate_ids": ["t1"],
                "investigation_group_key": "t1",
            },
            {
                "runtime_investigation_id": "queued_ok",
                "created_at": 10.0,
                "frame": np.zeros((8, 8, 3), dtype=np.uint8),
                "detections": [SimpleNamespace(yolo_track_id="t2")],
                "event_reasons": ["reason_ok"],
                "track_ids": ["t2"],
                "association_candidate_ids": ["t2"],
                "investigation_group_key": "t2",
            },
        ]
        runtime = _FakeSchedulerRuntime()

        with patch("camera_tracker.dashboard.tracking_loop.submit_tracking_runtime_candidates", return_value=True):
            with state.lock:
                dispatched = _scheduler_dispatch_locked(
                    state,
                    tracking_runtime=runtime,
                    now=10.2,
                )

        self.assertEqual(dispatched, 1)
        self.assertIn("queued_ok", state.tracking_scheduler_active)
        self.assertEqual(len(state.tracking_scheduler_queue), 1)
        self.assertEqual(state.tracking_scheduler_queue[0].get("runtime_investigation_id"), "queued_conflict")
        self.assertEqual(state.tracking_scheduler_accounting["rejected_conflict"], 1)

    def test_scheduler_completion_uses_runtime_investigation_marker(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_active = {
            "runtime_sched_5": {
                "runtime_investigation_id": "runtime_sched_5",
                "track_ids": ["t7"],
                "association_candidate_ids": ["t7"],
            }
        }
        observation = SimpleNamespace(
            uncertainties=["runtime_investigation_id:runtime_sched_5", "evidence_snapshot_version:12"]
        )

        with state.lock:
            _scheduler_mark_observation_completed_locked(
                state,
                observation=observation,
                now=42.0,
            )

        self.assertNotIn("runtime_sched_5", state.tracking_scheduler_active)
        self.assertEqual(state.tracking_scheduler_accounting["completed"], 1)

    def test_scheduler_completion_rejects_snapshot_mismatch(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_active = {
            "runtime_sched_6": {
                "runtime_investigation_id": "runtime_sched_6",
                "track_ids": ["t8"],
                "association_candidate_ids": ["t8"],
                "evidence_snapshot_version": "12",
                "investigation_group_key": "t8",
            }
        }
        observation = SimpleNamespace(
            uncertainties=[
                "runtime_investigation_id:runtime_sched_6",
                "evidence_snapshot_version:11",
                "investigation_group_key:t8",
            ]
        )

        with state.lock:
            _scheduler_mark_observation_completed_locked(
                state,
                observation=observation,
                now=43.0,
            )

        self.assertNotIn("runtime_sched_6", state.tracking_scheduler_active)
        self.assertEqual(state.tracking_scheduler_accounting["rejected_snapshot_mismatch"], 1)

    def test_scheduler_completion_rejects_missing_snapshot_metadata_when_expected(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_active = {
            "runtime_sched_6b": {
                "runtime_investigation_id": "runtime_sched_6b",
                "track_ids": ["t8"],
                "association_candidate_ids": ["t8"],
                "evidence_snapshot_version": "12",
                "investigation_group_key": "t8",
            }
        }
        observation = SimpleNamespace(
            uncertainties=[
                "runtime_investigation_id:runtime_sched_6b",
                "investigation_group_key:t8",
            ]
        )

        with state.lock:
            _scheduler_mark_observation_completed_locked(
                state,
                observation=observation,
                now=43.5,
            )

        self.assertNotIn("runtime_sched_6b", state.tracking_scheduler_active)
        self.assertEqual(state.tracking_scheduler_accounting["rejected_snapshot_mismatch"], 1)
        self.assertEqual(state.tracking_scheduler_accounting["completed"], 0)

    def test_scheduler_completion_rejects_investigation_group_key_mismatch(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_active = {
            "runtime_sched_6c": {
                "runtime_investigation_id": "runtime_sched_6c",
                "track_ids": ["t8"],
                "association_candidate_ids": ["t8"],
                "evidence_snapshot_version": "12",
                "investigation_group_key": "t8",
            }
        }
        observation = SimpleNamespace(
            uncertainties=[
                "runtime_investigation_id:runtime_sched_6c",
                "evidence_snapshot_version:12",
                "investigation_group_key:t9",
            ]
        )

        with state.lock:
            _scheduler_mark_observation_completed_locked(
                state,
                observation=observation,
                now=43.8,
            )

        self.assertNotIn("runtime_sched_6c", state.tracking_scheduler_active)
        self.assertEqual(state.tracking_scheduler_accounting["rejected_snapshot_mismatch"], 1)
        self.assertEqual(state.tracking_scheduler_accounting["completed"], 0)

    def test_scheduler_dispatch_prioritizes_normal_after_follow_up_streak_limit(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_max_concurrent_investigations = 1
        state.tracking_scheduler_follow_up_max_streak = 1
        state.tracking_scheduler_follow_up_streak = 1
        state.tracking_scheduler_queue = [
            {
                "runtime_investigation_id": "followup_entry",
                "created_at": 10.0,
                "updated_at": 10.0,
                "frame": np.zeros((8, 8, 3), dtype=np.uint8),
                "detections": [SimpleNamespace(yolo_track_id="t1")],
                "event_reasons": ["tracking_decision_follow_up"],
                "track_ids": ["t1"],
                "association_candidate_ids": ["t1"],
                "investigation_group_key": "t1",
                "is_follow_up": True,
            },
            {
                "runtime_investigation_id": "normal_entry",
                "created_at": 10.1,
                "updated_at": 10.1,
                "frame": np.zeros((8, 8, 3), dtype=np.uint8),
                "detections": [SimpleNamespace(yolo_track_id="t2")],
                "event_reasons": ["periodic_visual_continuity_check"],
                "track_ids": ["t2"],
                "association_candidate_ids": ["t2"],
                "investigation_group_key": "t2",
                "is_follow_up": False,
            },
        ]
        runtime = _FakeSchedulerRuntime()

        with patch("camera_tracker.dashboard.tracking_loop.submit_tracking_runtime_candidates", return_value=True):
            with state.lock:
                dispatched = _scheduler_dispatch_locked(
                    state,
                    tracking_runtime=runtime,
                    now=10.2,
                )

        self.assertEqual(dispatched, 1)
        self.assertIn("normal_entry", state.tracking_scheduler_active)
        self.assertEqual(state.tracking_scheduler_follow_up_streak, 0)
        self.assertEqual(len(state.tracking_scheduler_queue), 1)
        self.assertEqual(state.tracking_scheduler_queue[0].get("runtime_investigation_id"), "followup_entry")

    def test_scheduler_follow_up_enqueue_supersedes_same_investigation(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True

        with state.lock:
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=20.0,
                frame=np.zeros((8, 8, 3), dtype=np.uint8),
                tracking_candidates=[SimpleNamespace(yolo_track_id="t3")],
                event_reasons=["tracking_decision_follow_up"],
                evidence_snapshot_version=5,
                follow_up_context={"investigation_id": "inv_1", "request_id": "req_1"},
                prioritize_follow_up=True,
            )
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=20.1,
                frame=np.zeros((8, 8, 3), dtype=np.uint8),
                tracking_candidates=[SimpleNamespace(yolo_track_id="t4")],
                event_reasons=["tracking_decision_follow_up_retry"],
                evidence_snapshot_version=5,
                follow_up_context={"investigation_id": "inv_1", "request_id": "req_1"},
                prioritize_follow_up=True,
            )

        self.assertEqual(len(state.tracking_scheduler_queue), 1)
        self.assertEqual(state.tracking_scheduler_accounting["superseded"], 1)
        queued = state.tracking_scheduler_queue[0]
        self.assertEqual(queued.get("decision_investigation_id"), "inv_1")
        self.assertEqual(set(queued.get("event_reasons", [])), {"tracking_decision_follow_up", "tracking_decision_follow_up_retry"})
        self.assertEqual(set(queued.get("track_ids", [])), {"t4"})


class TestTrackingRuntimeResetSafety(unittest.TestCase):
    def test_reset_runtime_state_is_idempotent_and_returns_evidence_store_once(self) -> None:
        state = SharedDashboardState()
        store = _DummyEvidenceStore()
        state.tracking_evidence_store = store
        state.tracking_scheduler_queue = [{"runtime_investigation_id": "runtime_sched_1", "created_at": 10.0}]
        state.tracking_scheduler_active = {
            "runtime_sched_1": {"runtime_investigation_id": "runtime_sched_1", "created_at": 10.0}
        }
        state.tracking_scheduler_last_seq = 5
        state.tracking_scheduler_follow_up_streak = 2
        state.tracking_scheduler_accounting["queued"] = 1

        with state.lock:
            first = _reset_tracking_runtime_state_locked(state)
            second = _reset_tracking_runtime_state_locked(state)

        self.assertIs(first, store)
        self.assertIsNone(second)
        self.assertEqual(state.tracking_scheduler_queue, [])
        self.assertEqual(state.tracking_scheduler_active, {})
        self.assertEqual(state.tracking_scheduler_last_seq, 0)
        self.assertEqual(state.tracking_scheduler_follow_up_streak, 0)
        self.assertEqual(state.tracking_scheduler_accounting["queued"], 0)

    def test_late_scheduler_result_after_reset_cannot_mutate_state(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_active = {
            "runtime_sched_9": {
                "runtime_investigation_id": "runtime_sched_9",
                "track_ids": ["t9"],
                "association_candidate_ids": ["t9"],
            }
        }

        with state.lock:
            _reset_tracking_runtime_state_locked(state)

        late_observation = SimpleNamespace(
            uncertainties=["runtime_investigation_id:runtime_sched_9", "evidence_snapshot_version:11"],
            decision={"action": "propose_identity_association"},
        )
        with state.lock:
            _scheduler_mark_observation_completed_locked(
                state,
                observation=late_observation,
                now=101.0,
            )

        self.assertEqual(state.tracking_scheduler_active, {})
        self.assertEqual(state.tracking_scheduler_queue, [])
        self.assertEqual(state.tracking_scheduler_accounting["rejected_late"], 1)


if __name__ == "__main__":
    unittest.main()
