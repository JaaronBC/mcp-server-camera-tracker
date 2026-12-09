from __future__ import annotations

import os
import time
from threading import Event
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from agents.drone_identification import (
    BACKBONE_ENV_VAR,
    AggregationConfig,
    AsyncDroneIdentificationRuntime,
    DroneIdentifier,
    _DRONE_CANDIDATES,
    _crop_detection,
    _format_drone_label,
    resolve_backbone,
)
from agents.drone_specifications import (
    DRONE_SPECS,
    SPEC_EXEMPT_MODEL_IDS,
    get_drone_specs,
)

# The runtime skips crops under 64 px by default; these tests use tiny frames.
_SMALL_CROPS = AggregationConfig(min_crop_px=1)


def _with_probability_floor(probability: float) -> float:
    """`probability` after the runtime mixes in `probability_floor` (rounded like the runtime's float math)."""
    floor = _SMALL_CROPS.probability_floor
    return float(np.float64((1 - floor) * probability + floor / len(_DRONE_CANDIDATES)))


class _FakeIdentifier:
    def __init__(self) -> None:
        self.crops: list[np.ndarray] = []

    def identify(self, image_crop: np.ndarray) -> dict[str, object]:
        self.crops.append(image_crop)
        return {
            "manufacturer": "DJI",
            "model_id": "dji_mini_4_pro",
            "identification_level": "exact_model",
            "confidence": 0.8,
        }


class _BlockingIdentifier(_FakeIdentifier):
    def __init__(self) -> None:
        super().__init__()
        self.started = Event()
        self.release = Event()

    def identify(self, image_crop: np.ndarray) -> dict[str, object]:
        self.crops.append(image_crop)
        self.started.set()
        self.release.wait(timeout=2.0)
        return {
            "manufacturer": "DJI",
            "model_id": "dji_mini_4_pro",
            "identification_level": "exact_model",
            "confidence": 0.8,
        }


class _FakeClipModel:
    def __init__(self, feature: int | None) -> None:
        # feature=None produces identical scores for every candidate.
        self.feature = feature
        self.logit_scale = torch.tensor(4.6)

    def encode_image(self, image_tensor: torch.Tensor) -> torch.Tensor:
        features = torch.ones((image_tensor.shape[0], len(_DRONE_CANDIDATES)))
        if self.feature is not None:
            features = torch.zeros_like(features)
            features[0, self.feature] = 10.0
        return features


def _fake_identifier(feature: int | None) -> DroneIdentifier:
    identifier = DroneIdentifier.__new__(DroneIdentifier)
    identifier.config = AggregationConfig()
    identifier.device = "cpu"
    identifier.model = _FakeClipModel(feature)
    identifier.preprocess = lambda image: torch.zeros((3, image.height, image.width))
    identifier.text_features = torch.eye(len(_DRONE_CANDIDATES))
    identifier.drone_candidates = _DRONE_CANDIDATES
    return identifier


class TestDroneIdentifier(unittest.TestCase):
    def test_identification_returns_standard_model_id_fields(self) -> None:
        identifier = _fake_identifier(2)

        result = identifier.identify(np.zeros((8, 8, 3), dtype=np.uint8))

        self.assertEqual(result["manufacturer"], "DJI")
        self.assertEqual(result["model_id"], "dji_mavic_3")
        self.assertEqual(result["identification_level"], "exact_model")
        self.assertGreater(result["confidence"], 0.99)

    def test_class_scores_are_probabilities_in_candidate_order(self) -> None:
        scores = _fake_identifier(2).class_scores(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual(scores.shape, (len(_DRONE_CANDIDATES),))
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=5)
        self.assertEqual(int(scores.argmax()), 2)

    def test_ambiguous_crop_abstains_with_no_model_id(self) -> None:
        result = _fake_identifier(None).identify(np.zeros((8, 8, 3), dtype=np.uint8))

        self.assertIsNone(result["manufacturer"])
        self.assertIsNone(result["model_id"])
        self.assertEqual(result["identification_level"], "unknown")
        self.assertAlmostEqual(result["confidence"], 1 / len(_DRONE_CANDIDATES), places=5)

    def test_candidates_have_no_catch_all_unknown_class(self) -> None:
        self.assertTrue(all(candidate.model_id for candidate in _DRONE_CANDIDATES))
        self.assertTrue(
            all(candidate.identification_level != "unknown" for candidate in _DRONE_CANDIDATES)
        )


class TestBackboneSelection(unittest.TestCase):
    def test_explicit_and_env_choices(self) -> None:
        self.assertEqual(resolve_backbone("fast"), "fast")
        self.assertEqual(resolve_backbone(" Accurate "), "accurate")
        with patch.dict(os.environ, {BACKBONE_ENV_VAR: "balanced"}):
            self.assertEqual(resolve_backbone(), "balanced")
            self.assertEqual(resolve_backbone("fast"), "fast")  # argument wins
        with self.assertRaises(ValueError):
            resolve_backbone("huge")

    def test_auto_uses_accurate_only_on_a_large_gpu(self) -> None:
        big = SimpleNamespace(total_memory=8 * 1024**3)
        small = SimpleNamespace(total_memory=4 * 1024**3)
        with patch.dict(os.environ, {BACKBONE_ENV_VAR: ""}):
            with patch("torch.cuda.is_available", return_value=False):
                self.assertEqual(resolve_backbone(), "balanced")
            with patch("torch.cuda.is_available", return_value=True):
                with patch("torch.cuda.get_device_properties", return_value=big):
                    self.assertEqual(resolve_backbone("auto"), "accurate")
                with patch("torch.cuda.get_device_properties", return_value=small):
                    self.assertEqual(resolve_backbone("auto"), "balanced")

    def test_reference_classifier_is_mixed_with_text_scores(self) -> None:
        identifier = _fake_identifier(None)  # text scores are uniform
        identifier.image_weight = 0.5
        weight = torch.zeros((len(_DRONE_CANDIDATES), len(_DRONE_CANDIDATES)))
        bias = torch.zeros(len(_DRONE_CANDIDATES))
        bias[3] = 50.0  # classifier is certain of class 3
        identifier.probe = (weight, bias)
        scores = identifier.class_scores(np.zeros((8, 8, 3), dtype=np.uint8))
        uniform = 1 / len(_DRONE_CANDIDATES)
        self.assertAlmostEqual(float(scores[3]), 0.5 * uniform + 0.5, places=5)
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=5)


class TestDroneSpecificationLookup(unittest.TestCase):
    def test_specs_are_retrieved_by_model_id(self) -> None:
        self.assertEqual(
            get_drone_specs("dji_mavic_3"),
            {
                "length_mm": 347.5,
                "width_mm": 283,
                "height_mm": 107.7,
                "flying_configuration": True,
                "source": "official_manufacturer_specs",
                "source_url": "https://www.dji.com/support/product/mavic-3",
            },
        )

    def test_unknown_model_id_has_no_specification_record(self) -> None:
        self.assertIsNone(get_drone_specs("unlisted_model"))

    def test_every_identification_candidate_has_dimensions(self) -> None:
        model_ids = {
            candidate.model_id
            for candidate in _DRONE_CANDIDATES
            if candidate.model_id is not None
        }
        self.assertEqual(model_ids - set(SPEC_EXEMPT_MODEL_IDS), set(DRONE_SPECS))
        self.assertTrue(all(specs["length_mm"] > 0 for specs in DRONE_SPECS.values()))

    def test_spec_exemptions_are_real_candidates_without_specs(self) -> None:
        model_ids = {candidate.model_id for candidate in _DRONE_CANDIDATES}
        for model_id in SPEC_EXEMPT_MODEL_IDS:
            self.assertIn(model_id, model_ids)
            self.assertNotIn(model_id, DRONE_SPECS)

    def test_spec_entries_are_internally_consistent(self) -> None:
        for model_id, specs in DRONE_SPECS.items():
            with self.subTest(model_id=model_id):
                self.assertTrue(specs["source_url"].startswith("https://"))
                if "folded_length_mm" in specs:
                    self.assertTrue(specs["flying_configuration"])
                    self.assertGreater(specs["folded_length_mm"], 0)

    def test_drone_label_includes_length_and_marks_folded_dimensions(self) -> None:
        self.assertEqual(
            _format_drone_label("DJI Mini 4 Pro", "dji_mini_4_pro", "exact_model"),
            "DJI Mini 4 Pro (L 298 mm)",
        )
        self.assertEqual(
            _format_drone_label("Parrot Anafi", "parrot_anafi", "model_family"),
            "Parrot Anafi (L 175 mm; base-model dimensions)",
        )
        folded_specs = {**DRONE_SPECS["parrot_anafi"], "flying_configuration": False}
        with patch.dict(DRONE_SPECS, {"parrot_anafi": folded_specs}):
            self.assertEqual(
                _format_drone_label("Parrot Anafi", "parrot_anafi", "exact_model"),
                "Parrot Anafi (L 175 mm folded)",
            )

    def test_exempt_candidate_label_has_no_dimensions(self) -> None:
        self.assertEqual(
            _format_drone_label(
                "DJI Phantom 3 professional", "dji_phantom_3_pro", "model_family"
            ),
            "DJI Phantom 3 professional",
        )


class TestAsyncDroneIdentificationRuntime(unittest.TestCase):
    def test_identifies_one_bounding_box_crop_per_track(self) -> None:
        identifier = _FakeIdentifier()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=2,
            config=_SMALL_CROPS,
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

            self.assertEqual(labels, {"12": "DJI Mini 4 Pro (L 298 mm)"})
            self.assertEqual(
                runtime.results_snapshot(),
                {
                    "12": {
                        "track_id": "12",
                        "manufacturer": "DJI",
                        "model_id": "dji_mini_4_pro",
                        "identification_level": "exact_model",
                        # 0.8 after mixing in the probability floor.
                        "confidence": _with_probability_floor(0.8),
                        # Known model: type from the model, size from its specs (373 mm span).
                        "airframe": "multirotor",
                        "airframe_confidence": _with_probability_floor(0.8),
                        "airframe_source": "model",
                        "size_class": "small",
                        "size_confidence": _with_probability_floor(0.8),
                        "size_source": "specs",
                        "hovering_observed": False,
                    }
                },
            )
            self.assertEqual(len(identifier.crops), 1)
            np.testing.assert_array_equal(identifier.crops[0], frame[2:9, 1:8])
        finally:
            runtime.shutdown()

    def test_detection_crop_adds_context_and_clamps_at_frame_edges(self) -> None:
        frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape((10, 12, 3))

        crop = _crop_detection(
            frame,
            SimpleNamespace(x1=0.0, y1=0.0, x2=5.0, y2=5.0),
        )

        self.assertIsNotNone(crop)
        np.testing.assert_array_equal(crop, frame[0:6, 0:6])

    def test_pending_work_is_bounded_and_retries_unqueued_tracks(self) -> None:
        identifier = _BlockingIdentifier()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=1,
            config=_SMALL_CROPS,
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

            self.assertEqual(
                runtime.labels_snapshot(),
                {
                    "12": "DJI Mini 4 Pro (L 298 mm)",
                    "13": "DJI Mini 4 Pro (L 298 mm)",
                },
            )
            self.assertEqual(len(identifier.crops), 2)
        finally:
            identifier.release.set()
            runtime.shutdown()
