from __future__ import annotations

import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from ultralytics.engine.results import Boxes
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import IterableSimpleNamespace, YAML

from agents.dashboard.state import SharedDashboardState
from agents.dashboard.tracking_loop import (
    TRACKER_CONFIG_PATH,
    YOLO_INFERENCE_INTERVAL_SECONDS,
    _resolve_yolo_device,
    resolve_model_path,
    run_live_tracking_loop,
)
from agents.dashboard.timestamped_bytetrack import (
    TimestampedByteTracker,
    use_capture_monotonic_timestamp,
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
        return 30.0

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
    def test_resolve_yolo_device_prefers_cuda_when_available(self) -> None:
        with patch("agents.dashboard.tracking_loop.torch.cuda.is_available", return_value=True):
            self.assertEqual(_resolve_yolo_device(), 0)

    def test_resolve_yolo_device_falls_back_to_cpu_without_cuda(self) -> None:
        with patch("agents.dashboard.tracking_loop.torch.cuda.is_available", return_value=False):
            self.assertEqual(_resolve_yolo_device(), "cpu")

    def test_resolve_model_path_uses_drone_yolo11x_model(self) -> None:
        self.assertEqual(
            resolve_model_path(),
            str(Path(__file__).resolve().parents[1] / "YoloModels" / "drone-yolo11x.pt"),
        )
        self.assertTrue(Path(resolve_model_path()).is_file())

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
            patch("agents.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture) as video_capture,
            patch("agents.dashboard.tracking_loop.YOLO") as yolo,
            patch("agents.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("agents.dashboard.tracking_loop.socket.socket"),
            patch("agents.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("agents.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
            patch("agents.dashboard.tracking_loop.publish_tracking_frame_message"),
        ):
            model = yolo.return_value
            model.names = {}

            def track_frame(**kwargs):
                self.assertEqual(kwargs["source"].shape, frame.shape)
                self.assertEqual(kwargs["tracker"], str(TRACKER_CONFIG_PATH))
                self.assertEqual(kwargs["classes"], [0])
                self.assertEqual(kwargs["conf"], 0.1)
                self.assertEqual(kwargs["imgsz"], 640)
                self.assertFalse(kwargs["augment"])
                self.assertEqual(kwargs["device"], _resolve_yolo_device())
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
        self.assertIs(TRACKER_MAP["timestamped_bytetrack"], TimestampedByteTracker)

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
            patch("agents.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture),
            patch("agents.dashboard.tracking_loop.YOLO") as yolo,
            patch("agents.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("agents.dashboard.tracking_loop.socket.socket"),
            patch("agents.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("agents.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
            patch("agents.dashboard.tracking_loop.publish_tracking_frame_message"),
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

    def test_capture_keeps_latest_frame_while_inference_runs_at_target_cadence(self) -> None:
        frames = [np.full((24, 32, 3), value, dtype=np.uint8) for value in (1, 2, 3)]

        class CoordinatedCapture(FakeCapture):
            def __init__(self) -> None:
                super().__init__(frames)
                self.read_count = 0
                self.inference_started = threading.Event()
                self.additional_frames_captured = threading.Event()

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self.read_count == 1 and not self.inference_started.wait(timeout=2):
                    return False, None
                result = super().read()
                self.read_count += 1
                if self.read_count == 3:
                    self.additional_frames_captured.set()
                return result

        capture = CoordinatedCapture()
        state = SharedDashboardState()
        annotated_frame = np.full((24, 32, 3), 11, dtype=np.uint8)
        result = SimpleNamespace(
            boxes=SimpleNamespace(id=None),
            plot=lambda: annotated_frame.copy(),
        )
        tracked_values: list[int] = []
        inference_times: list[float] = []

        with (
            patch("agents.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture),
            patch("agents.dashboard.tracking_loop.YOLO") as yolo,
            patch("agents.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("agents.dashboard.tracking_loop.socket.socket"),
            patch("agents.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("agents.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
            patch("agents.dashboard.tracking_loop.publish_tracking_frame_message"),
        ):
            model = yolo.return_value
            model.names = {}

            def track_frame(**kwargs):
                tracked_values.append(int(kwargs["source"][0, 0, 0]))
                inference_times.append(time.monotonic())
                if len(tracked_values) == 1:
                    capture.inference_started.set()
                    self.assertTrue(capture.additional_frames_captured.wait(timeout=2))
                return [result]

            model.track.side_effect = track_frame
            tracking_agent.return_value.model = "test-agent"

            run_live_tracking_loop(state, "sample.mp4")

        self.assertEqual(tracked_values, [1, 3])
        self.assertGreaterEqual(
            inference_times[1] - inference_times[0],
            YOLO_INFERENCE_INTERVAL_SECONDS * 0.9,
        )
        self.assertTrue(capture.released)
        self.assertEqual(state.camera_status, "stopped")
        self.assertGreaterEqual(state.last_live_frame_time, state.last_observation_time)
        with state.lock:
            metrics = state.tracking_loop_metrics.snapshot()
        self.assertEqual(metrics["sample_count"], 2)
        self.assertEqual(metrics["skipped_frames_total"], 1)
        self.assertEqual(metrics["skipped_frames_last"], 1)
        for field in (
            "capture_ms",
            "inference_ms",
            "postprocessing_ms",
            "publish_ms",
            "frame_age_ms",
        ):
            self.assertGreaterEqual(metrics["timings"][field]["average_ms"], 0.0)
            self.assertGreaterEqual(metrics["timings"][field]["max_ms"], 0.0)

    def test_unavailable_webcam_is_reported_without_initializing_yolo(self) -> None:
        capture = FakeCapture([], opened=False)
        state = SharedDashboardState()

        with (
            patch("agents.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture) as video_capture,
            patch("agents.dashboard.tracking_loop.YOLO") as yolo,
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
            patch("agents.dashboard.tracking_loop.cv2.VideoCapture", return_value=capture),
            patch("agents.dashboard.tracking_loop.YOLO") as yolo,
            patch("agents.dashboard.tracking_loop.load_ground_plane_calibration", return_value=None),
            patch("agents.dashboard.tracking_loop.socket.socket"),
            patch("agents.dashboard.tracking_loop.LLMVisualTrackingAgent") as tracking_agent,
            patch("agents.dashboard.tracking_loop.AsyncVisualTrackingRuntime", FakeRuntime),
        ):
            yolo.return_value.track.side_effect = RuntimeError("inference failed")
            tracking_agent.return_value.model = "test-agent"

            run_live_tracking_loop(state, "sample.mp4")

        self.assertTrue(capture.released)
        self.assertEqual(state.detector_status, "error")
        self.assertIn("inference failed", state.input_error or "")


class TestTimestampedByteTracker(unittest.TestCase):
    @staticmethod
    def _tracker() -> TimestampedByteTracker:
        args = IterableSimpleNamespace(**YAML.load(str(TRACKER_CONFIG_PATH)))
        return TimestampedByteTracker(args)

    @staticmethod
    def _boxes(center_x: float) -> Boxes:
        return Boxes(
            torch.tensor(
                [[center_x - 10, 40, center_x + 10, 60, 0.9, 0]],
                dtype=torch.float32,
            ),
            orig_shape=(100, 100),
        )

    @staticmethod
    def _empty_boxes() -> Boxes:
        return Boxes(torch.empty((0, 6), dtype=torch.float32), orig_shape=(100, 100))

    @staticmethod
    def _update_at(
        tracker: TimestampedByteTracker,
        timestamp: float,
        boxes: Boxes,
    ) -> np.ndarray:
        with use_capture_monotonic_timestamp(timestamp):
            return tracker.update(boxes)

    def test_motion_prediction_advances_for_elapsed_capture_time(self) -> None:
        predicted_centers = []
        logical_frames = []
        for gap_seconds in (0.1, 0.3):
            tracker = self._tracker()
            self._update_at(tracker, 100.0, self._boxes(40))
            self._update_at(tracker, 100.1, self._boxes(45))
            self._update_at(tracker, 100.1 + gap_seconds, self._empty_boxes())
            predicted_centers.append(float(tracker.lost_stracks[0].mean[0]))
            logical_frames.append(tracker.frame_id)

        self.assertEqual(logical_frames, [3, 5])
        self.assertGreater(predicted_centers[1], predicted_centers[0])

    def test_lost_tracks_expire_by_elapsed_time_not_detector_call_count(self) -> None:
        tracker = self._tracker()
        first_result = self._update_at(tracker, 100.0, self._boxes(40))
        original_track_id = int(first_result[0, 4])
        second_result = self._update_at(tracker, 100.1, self._boxes(45))
        self.assertEqual(int(second_result[0, 4]), original_track_id)
        self._update_at(tracker, 100.3, self._empty_boxes())
        self.assertEqual(len(tracker.lost_stracks), 1)

        self._update_at(tracker, 101.8, self._boxes(45))

        self.assertEqual(len(tracker.lost_stracks), 0)
        self.assertNotEqual(tracker.tracked_stracks[0].track_id, original_track_id)


if __name__ == "__main__":
    unittest.main()
