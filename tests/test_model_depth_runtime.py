from __future__ import annotations

import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

from camera_tracker.perception.model_depth_runtime import (
    ModelDepthFrameMeasurement,
    ModelDepthRuntime,
    extract_depth_map_array,
    resolve_model_depth_device,
)


class _DepthWrapper:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.data = tensor


class TestDepthExtraction(unittest.TestCase):
    def test_extract_depth_map_array_unwraps_depth_wrapper(self) -> None:
        wrapped = _DepthWrapper(torch.ones((1, 4, 5), dtype=torch.float32))
        depth = extract_depth_map_array(wrapped)
        self.assertEqual(depth.shape, (4, 5))
        self.assertTrue(np.all(depth == 1.0))


class TestModelDepthRuntime(unittest.TestCase):
    def test_resolve_model_depth_device_prefers_mps_when_available(self) -> None:
        with patch("camera_tracker.perception.model_depth_runtime._mps_available", return_value=True):
            self.assertEqual(resolve_model_depth_device("auto"), "mps")
            self.assertEqual(resolve_model_depth_device("mps"), "mps")

        with patch("camera_tracker.perception.model_depth_runtime._mps_available", return_value=False):
            self.assertEqual(resolve_model_depth_device("auto"), "cpu")
            self.assertEqual(resolve_model_depth_device("mps"), "cpu")
            self.assertEqual(resolve_model_depth_device("cpu"), "cpu")

    def test_measurement_tracks_actual_torch_device(self) -> None:
        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/yolo26n-depth.pt"),
            target_hz=500.0,
            max_frame_age_seconds=1.0,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=lambda _frame, _device: _DepthWrapper(torch.ones((1, 6, 6), dtype=torch.float32, device="cpu")),
        )
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        submitted = runtime.maybe_submit_frame(
            frame_reference="frame-device",
            frame_timestamp=time.time(),
            frame=frame,
        )
        self.assertTrue(submitted["submitted"])

        for _ in range(50):
            measurement, meta = runtime.pop_measurement_for_frame(frame_reference="frame-device")
            if measurement is not None:
                self.assertTrue(meta["available"])
                self.assertEqual(measurement.device, "cpu")
                self.assertEqual(measurement.requested_device, "cpu")
                self.assertIsNone(measurement.device_fallback_reason)
                break
            time.sleep(0.01)
        else:
            self.fail("Expected depth measurement for actual device verification")
        runtime.shutdown()

    def test_mps_failure_falls_back_to_cpu_explicitly(self) -> None:
        def _infer_with_mps_failure(_frame: np.ndarray, device: str):
            if device == "mps":
                raise RuntimeError("synthetic_mps_failure")
            return np.ones((6, 6), dtype=np.float32)

        with patch("camera_tracker.perception.model_depth_runtime._mps_available", return_value=True):
            runtime = ModelDepthRuntime(
                enabled=True,
                model_path=__import__("pathlib").Path("/tmp/yolo26n-depth.pt"),
                target_hz=500.0,
                max_frame_age_seconds=1.0,
                min_finite_ratio=0.95,
                min_positive_ratio=0.95,
                device_preference="mps",
                infer_fn=_infer_with_mps_failure,
            )

        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        submitted = runtime.maybe_submit_frame(
            frame_reference="frame-fallback",
            frame_timestamp=time.time(),
            frame=frame,
        )
        self.assertTrue(submitted["submitted"])

        for _ in range(50):
            measurement, meta = runtime.pop_measurement_for_frame(frame_reference="frame-fallback")
            if measurement is not None:
                self.assertTrue(meta["available"])
                self.assertEqual(measurement.requested_device, "mps")
                self.assertEqual(measurement.device, "cpu")
                self.assertEqual(measurement.device_fallback_reason, "mps_inference_failed")
                self.assertIn("model_depth_device_fallback_cpu", measurement.quality_flags)
                self.assertIn("model_depth_device_mismatch", measurement.quality_flags)
                break
            time.sleep(0.01)
        else:
            self.fail("Expected depth measurement with explicit CPU fallback")

        runtime.shutdown()

    def test_disabled_feature_returns_disabled_status(self) -> None:
        runtime = ModelDepthRuntime(
            enabled=False,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=5.0,
            max_frame_age_seconds=0.5,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=lambda _frame, _device: np.ones((4, 4), dtype=np.float32),
        )
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        submit = runtime.maybe_submit_frame(
            frame_reference="f-1",
            frame_timestamp=time.time(),
            frame=frame,
        )
        measurement, meta = runtime.pop_measurement_for_frame(frame_reference="f-1")
        self.assertFalse(submit["submitted"])
        self.assertEqual(submit["reason"], "model_depth_disabled")
        self.assertIsNone(measurement)
        self.assertEqual(meta["reason"], "model_depth_disabled")

    def test_submit_busy_and_exact_frame_association(self) -> None:
        def _slow_infer(_frame: np.ndarray, _device: str):
            time.sleep(0.05)
            return np.full((6, 6), 2.0, dtype=np.float32)

        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=500.0,
            max_frame_age_seconds=1.0,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=_slow_infer,
        )
        frame = np.zeros((10, 10, 3), dtype=np.uint8)

        first = runtime.maybe_submit_frame(
            frame_reference="frame-a",
            frame_timestamp=time.time(),
            frame=frame,
        )
        second = runtime.maybe_submit_frame(
            frame_reference="frame-b",
            frame_timestamp=time.time(),
            frame=frame,
        )

        self.assertTrue(first["submitted"])
        self.assertFalse(second["submitted"])
        self.assertEqual(second["reason"], "model_depth_busy")

        for _ in range(50):
            measurement, meta = runtime.pop_measurement_for_frame(frame_reference="frame-a")
            if measurement is not None:
                self.assertTrue(meta["available"])
                self.assertEqual(measurement.frame_reference, "frame-a")
                self.assertEqual(measurement.depth_map.shape, (6, 6))
                break
            time.sleep(0.01)
        else:
            self.fail("Expected depth measurement for matching frame reference")

        wrong_measurement, wrong_meta = runtime.pop_measurement_for_frame(frame_reference="frame-b")
        self.assertIsNone(wrong_measurement)
        self.assertEqual(wrong_meta["reason"], "model_depth_unavailable_for_frame")
        counters = runtime.lifecycle_counters()
        self.assertGreaterEqual(counters.get("submit_accepted", 0), 1)
        self.assertGreaterEqual(counters.get("submit_busy", 0), 1)
        self.assertGreaterEqual(counters.get("pop_exact", 0), 1)
        runtime.shutdown()

    def test_pop_latest_measurement_returns_historical_and_snapshots(self) -> None:
        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=500.0,
            max_frame_age_seconds=1.0,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=lambda _frame, _device: np.full((6, 6), 2.0, dtype=np.float32),
        )

        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        submitted = runtime.maybe_submit_frame(
            frame_reference="frame-a",
            frame_timestamp=time.time(),
            frame=frame,
            detection_snapshots=[
                {
                    "track_id": "4",
                    "detection_id": "det-4",
                    "timestamp": time.time(),
                    "pixel_bbox": {"x1": 1.0, "y1": 2.0, "x2": 7.0, "y2": 8.0},
                    "detection_reference": "fdet-1-0-det-4-4",
                }
            ],
        )
        self.assertTrue(submitted["submitted"])

        for _ in range(50):
            measurement, meta = runtime.pop_latest_measurement()
            if measurement is not None:
                self.assertEqual(meta.get("retrieval_mode"), "historical")
                self.assertEqual(measurement.frame_reference, "frame-a")
                self.assertEqual(len(measurement.detection_snapshots), 1)
                self.assertEqual(measurement.detection_snapshots[0].get("track_id"), "4")
                break
            time.sleep(0.01)
        else:
            self.fail("Expected historical model depth measurement")

        counters = runtime.lifecycle_counters()
        self.assertGreaterEqual(counters.get("pop_historical", 0), 1)
        runtime.shutdown()

    def test_stale_measurement_is_rejected(self) -> None:
        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=100.0,
            max_frame_age_seconds=0.01,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=lambda _frame, _device: np.ones((4, 4), dtype=np.float32),
        )

        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        runtime.maybe_submit_frame(
            frame_reference="stale-frame",
            frame_timestamp=time.time() - 1.0,
            frame=frame,
        )

        for _ in range(50):
            measurement, meta = runtime.pop_measurement_for_frame(frame_reference="stale-frame")
            if meta.get("reason") == "model_depth_stale":
                self.assertIsNone(measurement)
                self.assertFalse(meta["available"])
                break
            time.sleep(0.01)
        else:
            self.fail("Expected stale rejection for delayed frame timestamp")
        runtime.shutdown()

    def test_measurement_cache_is_bounded_and_evicts_oldest(self) -> None:
        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=500.0,
            max_frame_age_seconds=30.0,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=lambda _frame, _device: np.ones((4, 4), dtype=np.float32),
        )
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        for index in range(5):
            submitted = runtime.maybe_submit_frame(
                frame_reference=f"evict-{index}",
                frame_timestamp=time.time() + index,
                frame=frame,
            )
            if not submitted.get("submitted", False):
                time.sleep(0.01)
                submitted = runtime.maybe_submit_frame(
                    frame_reference=f"evict-{index}",
                    frame_timestamp=time.time() + index,
                    frame=frame,
                )
            self.assertTrue(submitted.get("submitted", False))
            time.sleep(0.01)

        runtime.pop_latest_measurement()

        oldest, oldest_meta = runtime.pop_measurement_for_frame(frame_reference="evict-0")
        self.assertIsNone(oldest)
        self.assertEqual(oldest_meta.get("reason"), "model_depth_unavailable_for_frame")

        available_count = 0
        for index in range(1, 5):
            measurement, _meta = runtime.pop_measurement_for_frame(frame_reference=f"evict-{index}")
            if measurement is not None:
                available_count += 1
        self.assertGreaterEqual(available_count, 3)
        runtime.shutdown()

    def test_inference_exception_is_non_fatal_and_recovers(self) -> None:
        call_count = {"count": 0}

        def _flaky_infer(_frame: np.ndarray, _device: str):
            call_count["count"] += 1
            if call_count["count"] == 1:
                raise RuntimeError("synthetic_infer_failure")
            return np.ones((4, 4), dtype=np.float32)

        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=500.0,
            max_frame_age_seconds=30.0,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=_flaky_infer,
        )
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        first = runtime.maybe_submit_frame(
            frame_reference="fail-1",
            frame_timestamp=time.time(),
            frame=frame,
        )
        self.assertTrue(first.get("submitted", False))
        time.sleep(0.02)

        second = runtime.maybe_submit_frame(
            frame_reference="ok-2",
            frame_timestamp=time.time(),
            frame=frame,
        )
        if not second.get("submitted", False):
            time.sleep(0.02)
            second = runtime.maybe_submit_frame(
                frame_reference="ok-2",
                frame_timestamp=time.time(),
                frame=frame,
            )
        self.assertTrue(second.get("submitted", False))

        for _ in range(50):
            measurement, meta = runtime.pop_measurement_for_frame(frame_reference="ok-2")
            if measurement is not None:
                self.assertTrue(meta.get("available", False))
                break
            time.sleep(0.01)
        else:
            self.fail("Expected successful recovery measurement after infer failure")

        counters = runtime.lifecycle_counters()
        self.assertGreaterEqual(counters.get("completion_error", 0), 1)
        self.assertGreaterEqual(counters.get("completion_success", 0), 1)
        runtime.shutdown()

    def test_exact_measurement_does_not_get_overwritten_by_historical(self) -> None:
        runtime = ModelDepthRuntime(
            enabled=True,
            model_path=__import__("pathlib").Path("/tmp/unused.pt"),
            target_hz=500.0,
            max_frame_age_seconds=30.0,
            min_finite_ratio=0.95,
            min_positive_ratio=0.95,
            device_preference="cpu",
            infer_fn=lambda _frame, _device: np.ones((4, 4), dtype=np.float32),
        )
        frame = np.zeros((8, 8, 3), dtype=np.uint8)

        runtime.maybe_submit_frame(frame_reference="older", frame_timestamp=time.time() - 0.1, frame=frame)
        time.sleep(0.02)
        runtime.maybe_submit_frame(frame_reference="current", frame_timestamp=time.time(), frame=frame)
        time.sleep(0.02)

        measurement, meta = runtime.pop_measurement_for_frame(frame_reference="current")
        self.assertIsNotNone(measurement)
        self.assertEqual(meta.get("retrieval_mode"), "exact")

        historical, historical_meta = runtime.pop_latest_measurement()
        self.assertIsNotNone(historical)
        self.assertEqual(historical_meta.get("retrieval_mode"), "historical")
        runtime.shutdown()


if __name__ == "__main__":
    unittest.main()
