from __future__ import annotations

import time
from threading import Event
import unittest
from types import SimpleNamespace

import numpy as np

from agents.drone_identification import (
    AsyncDroneIdentificationRuntime,
    DroneIdentifier,
)


_IDENTIFICATION = {
    "manufacturer": "DJI",
    "model": "DJI Mini 4 Pro",
    "drone_label": "DJI Mini 4 Pro",
    "status": "identified",
    "confidence": 0.8,
    "dimensions_cm": None,
    "dimension_configuration": "",
    "dimension_source_url": None,
}


class _FakeIdentifier:
    def __init__(self) -> None:
        self.crops: list[np.ndarray] = []

    def identify(self, image_crop: np.ndarray) -> dict[str, object]:
        self.crops.append(image_crop)
        return dict(_IDENTIFICATION)


class _BlockingIdentifier(_FakeIdentifier):
    def __init__(self) -> None:
        super().__init__()
        self.started = Event()
        self.release = Event()

    def identify(self, image_crop: np.ndarray) -> dict[str, object]:
        self.crops.append(image_crop)
        self.started.set()
        self.release.wait(timeout=2.0)
        return dict(_IDENTIFICATION)


class TestAsyncDroneIdentificationRuntime(unittest.TestCase):
    def test_identifies_one_bounding_box_crop_per_track(self) -> None:
        identifier = _FakeIdentifier()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=2,
        )
        frame = np.arange(100 * 120 * 3, dtype=np.uint8).reshape((100, 120, 3))
        detection = SimpleNamespace(
            yolo_track_id="12",
            pixel_bbox=SimpleNamespace(x1=2.0, y1=3.0, x2=52.0, y2=53.0),
        )

        try:
            runtime.submit_new_tracks(frame, [detection])
            self.assertEqual(len(identifier.crops), 0)
            runtime.submit_new_tracks(frame, [detection])
            self.assertEqual(len(identifier.crops), 0)
            runtime.submit_new_tracks(frame, [detection])
            deadline = time.monotonic() + 2.0
            labels: dict[str, dict[str, object]] = {}
            while time.monotonic() < deadline and not labels:
                labels = runtime.labels_snapshot()
                if not labels:
                    time.sleep(0.005)

            runtime.submit_new_tracks(frame, [detection])

            self.assertEqual(labels, {"12": _IDENTIFICATION})
            self.assertEqual(len(identifier.crops), 1)
            np.testing.assert_array_equal(identifier.crops[0], frame[3:53, 2:52])
        finally:
            runtime.shutdown()

    def test_pending_work_is_bounded_and_retries_unqueued_tracks(self) -> None:
        identifier = _BlockingIdentifier()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=1,
            minimum_track_observations=1,
        )
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        detections = [
            SimpleNamespace(
                yolo_track_id=track_id,
                pixel_bbox=SimpleNamespace(x1=1, y1=1, x2=55, y2=55),
            )
            for track_id in ("12", "13")
        ]

        try:
            runtime.submit_new_tracks(frame, detections)
            self.assertTrue(identifier.started.wait(timeout=1.0))
            self.assertEqual(len(identifier.crops), 1)

            identifier.release.set()
            deadline = time.monotonic() + 2.0
            labels: dict[str, dict[str, object]] = {}
            while time.monotonic() < deadline and "12" not in labels:
                labels = runtime.labels_snapshot()
                if "12" not in labels:
                    time.sleep(0.005)

            runtime.submit_new_tracks(frame, detections)
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline and "13" not in runtime.labels_snapshot():
                time.sleep(0.005)

            self.assertEqual(runtime.labels_snapshot(), {
                "12": _IDENTIFICATION,
                "13": _IDENTIFICATION,
            })
            self.assertEqual(len(identifier.crops), 2)
        finally:
            identifier.release.set()
            runtime.shutdown()

    def test_reverse_search_and_reasoning_are_composed_and_dimensions_need_evidence(self) -> None:
        product_snippet = "Unfolded dimensions: 29.8 x 37.3 x 10.1 cm"

        class FakeReverseSearch:
            def search(self, image_bytes: bytes) -> dict[str, object]:
                self.image_bytes = image_bytes
                return {"entities": [{"description": "DJI Mini 4 Pro"}], "pages": []}

        class FakeProductSearch:
            def search(self, query: str) -> list[dict[str, str]]:
                self.query = query
                return [{
                    "title": "Manufacturer specifications",
                    "url": "https://example.test/specs",
                    "snippet": product_snippet,
                }]

        class FakeReasoner:
            def identify(
                self,
                _reverse_matches: dict[str, object],
                product_sources: list[dict[str, str]],
            ) -> dict[str, object]:
                self.sources = product_sources
                return {
                    "manufacturer": "DJI",
                    "model": "DJI Mini 4 Pro",
                    "status": "identified",
                    "confidence": 0.91,
                    "dimensions_cm": {"length": 29.8, "width": 37.3, "height": 10.1},
                    "dimension_configuration": "unfolded",
                    "dimension_source_url": "https://example.test/specs",
                    "dimension_evidence": product_snippet,
                }

        reverse_search = FakeReverseSearch()
        product_search = FakeProductSearch()
        reasoner = FakeReasoner()
        identifier = DroneIdentifier(
            reverse_image_search=reverse_search,
            product_search=product_search,
            reasoning_agent=reasoner,
        )

        result = identifier.identify(np.zeros((40, 40, 3), dtype=np.uint8))

        self.assertIn(b"\xff\xd8", reverse_search.image_bytes)
        self.assertIn("DJI Mini 4 Pro", product_search.query)
        self.assertEqual(reasoner.sources[0]["url"], "https://example.test/specs")
        self.assertEqual(result["dimensions_cm"], {
            "length": 29.8,
            "width": 37.3,
            "height": 10.1,
        })

    def test_search_query_uses_best_guess_and_matched_page_for_model_identification(self) -> None:
        class FakeReverseSearch:
            def search(self, image_bytes: bytes) -> dict[str, object]:
                return {
                    "entities": [
                        {"description": "drone", "score": 0.99},
                        {"description": "DJI Mini 4 Pro", "score": 0.7},
                    ],
                    "best_guess_labels": ["DJI Mini 4 Pro product image"],
                    "pages": [{
                        "title": "DJI Mini 4 Pro camera drone",
                        "url": "https://products.example.test/mini-4-pro",
                    }],
                }

        class FakeProductSearch:
            def __init__(self) -> None:
                self.queries: list[str] = []

            def search(self, query: str) -> list[dict[str, str]]:
                self.queries.append(query)
                return []

        class FakeReasoner:
            def identify(
                self,
                _reverse_matches: dict[str, object],
                _product_sources: list[dict[str, str]],
                *,
                resolved_product: dict[str, str] | None = None,
            ) -> dict[str, object]:
                return {
                    "manufacturer": "DJI",
                    "model": "DJI Mini 4 Pro",
                    "product_type": "foldable camera quadcopter",
                    "status": "identified",
                    "confidence": 0.9,
                    "dimensions_cm": None,
                }

        product_search = FakeProductSearch()
        identifier = DroneIdentifier(
            reverse_image_search=FakeReverseSearch(),
            product_search=product_search,
            reasoning_agent=FakeReasoner(),
        )

        result = identifier.identify(np.zeros((40, 40, 3), dtype=np.uint8))

        self.assertIn("DJI Mini 4 Pro", product_search.queries[0])
        self.assertNotIn("drone DJI Mini 4 Pro", product_search.queries[0])
        self.assertEqual(result["model"], "DJI Mini 4 Pro")
        self.assertEqual(result["product_type"], "foldable camera quadcopter")

    def test_generic_drone_label_is_not_accepted_as_a_product_model(self) -> None:
        from agents.drone_identification import _validate_product_result

        result = _validate_product_result(
            {
                "manufacturer": "",
                "model": "drone",
                "product_type": "camera quadcopter",
                "status": "identified",
                "confidence": 0.9,
                "dimensions_cm": None,
            },
            [],
        )

        self.assertEqual(result["model"], "Unidentified drone")
        self.assertEqual(result["product_type"], "camera quadcopter")
        self.assertEqual(result["status"], "candidate")

    def test_unmatched_dimension_quote_is_not_returned(self) -> None:
        from agents.drone_identification import _validate_product_result

        result = _validate_product_result(
            {
                "manufacturer": "DJI",
                "model": "DJI Mini 4 Pro",
                "status": "identified",
                "confidence": 0.9,
                "dimensions_cm": {"length": 29.8, "width": 37.3, "height": 10.1},
                "dimension_source_url": "https://example.test/specs",
                "dimension_evidence": "29.8 x 37.3 x 10.1 cm",
            },
            [{"url": "https://example.test/specs", "snippet": "Official drone product page"}],
        )

        self.assertIsNone(result["dimensions_cm"])
        self.assertIsNone(result["dimension_source_url"])

        low_confidence_estimate = _validate_product_result(
            {
                "manufacturer": "DJI",
                "model": "DJI Mini 4 Pro",
                "status": "identified",
                "confidence": 0.9,
                "dimensions_cm": {"length": 29.8, "width": 37.3, "height": 10.1},
                "dimension_basis": "model_estimate",
                "dimension_confidence": 0.59,
                "dimension_source_url": "https://example.test/specs",
            },
            [{"url": "https://example.test/specs", "snippet": "DJI Mini 4 Pro product page"}],
        )
        self.assertIsNone(low_confidence_estimate["dimensions_cm"])

    def test_followup_search_accepts_nonofficial_estimate_and_caches_size(self) -> None:
        class FakeReverseSearch:
            def search(self, image_bytes: bytes) -> dict[str, object]:
                return {"entities": [{"description": "DJI Mini 4 Pro"}], "pages": []}

        class FakeProductSearch:
            def __init__(self) -> None:
                self.queries: list[str] = []

            def search(self, query: str) -> list[dict[str, str]]:
                self.queries.append(query)
                if query.startswith('"DJI" "DJI Mini 4 Pro"'):
                    return [
                        {
                            "title": "Drone product overview",
                            "url": "https://shop.example.test/mini-4-pro",
                            "snippet": "Product listing for DJI Mini 4 Pro",
                        },
                    ]
                return []

        class FakeReasoner:
            def __init__(self) -> None:
                self.calls = 0
                self.followup_sources: list[dict[str, str]] = []

            def identify(
                self,
                _reverse_matches: dict[str, object],
                product_sources: list[dict[str, str]],
                *,
                resolved_product: dict[str, str] | None = None,
            ) -> dict[str, object]:
                self.calls += 1
                if resolved_product is None:
                    return {
                        "manufacturer": "DJI",
                        "model": "DJI Mini 4 Pro",
                        "status": "identified",
                        "confidence": 0.9,
                        "dimensions_cm": None,
                    }
                self.followup_sources = product_sources
                return {
                    "manufacturer": "DJI",
                    "model": "DJI Mini 4 Pro",
                    "status": "identified",
                    "confidence": 0.9,
                    "dimensions_cm": {"length": 29.8, "width": 37.3, "height": 10.1},
                    "dimension_basis": "model_estimate",
                    "dimension_confidence": 0.78,
                    "dimension_source_url": "https://shop.example.test/mini-4-pro",
                    "dimension_evidence": None,
                }

        product_search = FakeProductSearch()
        reasoner = FakeReasoner()
        identifier = DroneIdentifier(
            reverse_image_search=FakeReverseSearch(),
            product_search=product_search,
            reasoning_agent=reasoner,
        )
        crop = np.zeros((40, 40, 3), dtype=np.uint8)

        first_result = identifier.identify(crop)
        second_result = identifier.identify(crop)

        self.assertEqual(len(product_search.queries), 3)
        self.assertIn("DJI Mini 4 Pro", product_search.queries[1])
        self.assertNotIn("official", product_search.queries[1])
        self.assertEqual(
            reasoner.followup_sources[0]["url"],
            "https://shop.example.test/mini-4-pro",
        )
        self.assertEqual(reasoner.calls, 3)
        self.assertEqual(first_result["dimensions_cm"], second_result["dimensions_cm"])
        self.assertEqual(first_result["dimension_basis"], "model_estimate")
        self.assertEqual(first_result["dimension_confidence"], 0.78)
