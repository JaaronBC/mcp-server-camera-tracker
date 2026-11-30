from __future__ import annotations

import time
from threading import Event
import unittest
from types import SimpleNamespace

import numpy as np

from agents.drone_identification import AsyncDroneIdentificationRuntime


class _FakeIdentifier:
    def __init__(self) -> None:
        self.crops: list[np.ndarray] = []

    def identify(self, image_crop: np.ndarray) -> list[dict[str, object]]:
        self.crops.append(image_crop)
        return [{"drone_label": "DJI Mini 4 Pro", "score": 0.8}]


class _BlockingIdentifier(_FakeIdentifier):
    def __init__(self) -> None:
        super().__init__()
        self.started = Event()
        self.release = Event()

    def identify(self, image_crop: np.ndarray) -> list[dict[str, object]]:
        self.crops.append(image_crop)
        self.started.set()
        self.release.wait(timeout=2.0)
        return [{"drone_label": "DJI Mini 4 Pro", "score": 0.8}]


class TestAsyncDroneIdentificationRuntime(unittest.TestCase):
    def test_identifies_one_bounding_box_crop_per_track(self) -> None:
        identifier = _FakeIdentifier()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=2,
        )
        frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape((10, 12, 3))
        detection = SimpleNamespace(
            yolo_track_id="12",
            pixel_bbox=SimpleNamespace(x1=2.0, y1=3.0, x2=7.0, y2=8.0),
        )

        try:
            runtime.submit_new_tracks(frame, [detection])
            deadline = time.monotonic() + 2.0
            labels: dict[str, str] = {}
            while time.monotonic() < deadline and not labels:
                labels = runtime.labels_snapshot()
                if not labels:
                    time.sleep(0.005)

            runtime.submit_new_tracks(frame, [detection])

            self.assertEqual(labels, {"12": "DJI Mini 4 Pro"})
            self.assertEqual(len(identifier.crops), 1)
            np.testing.assert_array_equal(identifier.crops[0], frame[3:8, 2:7])
        finally:
            runtime.shutdown()

    def test_pending_work_is_bounded_and_retries_unqueued_tracks(self) -> None:
        identifier = _BlockingIdentifier()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=1,
        )
        frame = np.zeros((10, 12, 3), dtype=np.uint8)
        detections = [
            SimpleNamespace(
                yolo_track_id=track_id,
                pixel_bbox=SimpleNamespace(x1=1, y1=1, x2=5, y2=5),
            )
            for track_id in ("12", "13")
        ]

        try:
            runtime.submit_new_tracks(frame, detections)
            self.assertTrue(identifier.started.wait(timeout=1.0))
            self.assertEqual(len(identifier.crops), 1)

            identifier.release.set()
            deadline = time.monotonic() + 2.0
            labels: dict[str, str] = {}
            while time.monotonic() < deadline and "12" not in labels:
                labels = runtime.labels_snapshot()
                if "12" not in labels:
                    time.sleep(0.005)

            runtime.submit_new_tracks(frame, detections)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and "13" not in runtime.labels_snapshot():
                time.sleep(0.005)

            self.assertEqual(runtime.labels_snapshot(), {
                "12": "DJI Mini 4 Pro",
                "13": "DJI Mini 4 Pro",
            })
            self.assertEqual(len(identifier.crops), 2)
        finally:
            identifier.release.set()
            runtime.shutdown()
