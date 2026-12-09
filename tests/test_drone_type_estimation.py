from __future__ import annotations

import time
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from agents.drone_identification import (
    AIRFRAME_TYPES,
    SIZE_CLASSES,
    _DRONE_CANDIDATES,
    AggregationConfig,
    AsyncDroneIdentificationRuntime,
    DroneIdentifier,
    _format_unknown_drone_label,
    estimate_attributes,
    is_hovering,
    size_class_from_specs,
)

_NUM_CLASSES = len(_DRONE_CANDIDATES)
_FRAME = np.zeros((300, 300, 3), dtype=np.uint8)
_CONFIG = AggregationConfig()
_FIXED_WING = AIRFRAME_TYPES.index("fixed_wing")
_MULTIROTOR = AIRFRAME_TYPES.index("multirotor")


def _peaked(size: int, index: int, top: float) -> np.ndarray:
    scores = np.full(size, (1.0 - top) / (size - 1))
    scores[index] = top
    return scores


def _box(x: float, y: float, size: float = 100.0) -> SimpleNamespace:
    return SimpleNamespace(x1=x, y1=y, x2=x + size, y2=y + size)


class TestSizeFromSpecs(unittest.TestCase):
    def test_known_consumer_models_are_small(self) -> None:
        self.assertEqual(size_class_from_specs("dji_mini_4_pro"), "small")
        self.assertEqual(size_class_from_specs("autel_evo"), "small")

    def test_models_without_specs_have_no_size(self) -> None:
        self.assertIsNone(size_class_from_specs("dji_phantom_3_pro"))
        self.assertIsNone(size_class_from_specs(None))


class TestEstimateAttributes(unittest.TestCase):
    def test_identified_model_fixes_type_and_size(self) -> None:
        # Even if the crops looked fixed-wing, the identified model wins.
        estimate = estimate_attributes(
            0, 0.8, _peaked(4, _FIXED_WING, 0.9), _peaked(3, 2, 0.9), False, _DRONE_CANDIDATES, _CONFIG
        )
        self.assertEqual(
            (estimate["airframe"], estimate["airframe_source"], estimate["size_class"], estimate["size_source"]),
            ("multirotor", "model", "small", "specs"),
        )

    def test_identified_model_without_specs_uses_appearance_for_size(self) -> None:
        phantom_3 = next(i for i, c in enumerate(_DRONE_CANDIDATES) if c.model_id == "dji_phantom_3_pro")
        estimate = estimate_attributes(phantom_3, 0.8, None, _peaked(3, 0, 0.8), False, _DRONE_CANDIDATES, _CONFIG)
        self.assertEqual((estimate["size_class"], estimate["size_source"]), ("small", "appearance"))

    def test_unknown_model_type_comes_from_appearance(self) -> None:
        estimate = estimate_attributes(
            None, 0.3, _peaked(4, _FIXED_WING, 0.8), None, False, _DRONE_CANDIDATES, _CONFIG
        )
        self.assertEqual((estimate["airframe"], estimate["airframe_source"]), ("fixed_wing", "appearance"))
        self.assertAlmostEqual(estimate["airframe_confidence"], 0.8)
        self.assertIsNone(estimate["size_class"])

    def test_hovering_rules_out_fixed_wing(self) -> None:
        scores = np.array([0.35, 0.55, 0.05, 0.05])  # looks fixed-wing, could be multi-rotor
        moving = estimate_attributes(None, 0.3, scores, None, False, _DRONE_CANDIDATES, _CONFIG)
        hovering = estimate_attributes(None, 0.3, scores, None, True, _DRONE_CANDIDATES, _CONFIG)
        self.assertEqual(moving["airframe"], "fixed_wing")
        self.assertEqual(hovering["airframe"], "multirotor")

    def test_ambiguous_type_is_not_reported(self) -> None:
        estimate = estimate_attributes(
            None, 0.3, np.array([0.4, 0.35, 0.15, 0.1]), None, False, _DRONE_CANDIDATES, _CONFIG
        )
        self.assertIsNone(estimate["airframe"])
        self.assertAlmostEqual(estimate["airframe_confidence"], 0.4)

    def test_airframe_prior_shifts_an_unsure_size(self) -> None:
        size_scores = np.array([0.45, 0.2, 0.35])  # small vs large is unclear
        as_multirotor = estimate_attributes(
            None, 0.3, _peaked(4, _MULTIROTOR, 0.97), size_scores, False, _DRONE_CANDIDATES, _CONFIG
        )
        as_helicopter = estimate_attributes(
            None, 0.3, _peaked(4, AIRFRAME_TYPES.index("single_rotor"), 0.97), size_scores, False,
            _DRONE_CANDIDATES, _CONFIG,
        )
        self.assertEqual(as_multirotor["size_class"], "small")
        self.assertEqual(as_helicopter["size_class"], "large")


class TestHoverCheck(unittest.TestCase):
    def _observations(self, step_px: float, seconds: float = 2.5, size_growth: float = 0.0):
        return [
            (t, 100 + step_px * t * 10, 100.0, 50.0 * (1 + size_growth * t))
            for t in np.arange(0.0, seconds, 0.1)
        ]

    def test_jitter_in_place_is_hovering(self) -> None:
        observations = [(t, 100 + (3 if i % 2 else -3), 100.0, 50.0) for i, t in enumerate(np.arange(0, 2.5, 0.1))]
        self.assertTrue(is_hovering(observations, 2.4, _CONFIG))

    def test_crossing_the_frame_is_not_hovering(self) -> None:
        self.assertFalse(is_hovering(self._observations(step_px=5.0), 2.4, _CONFIG))

    def test_approaching_the_camera_is_not_hovering(self) -> None:
        self.assertFalse(is_hovering(self._observations(step_px=0.0, size_growth=0.3), 2.4, _CONFIG))

    def test_too_short_a_window_is_not_hovering(self) -> None:
        self.assertFalse(is_hovering(self._observations(step_px=0.0, seconds=1.0), 0.9, _CONFIG))


class TestUnknownDroneLabel(unittest.TestCase):
    def test_label_includes_whatever_was_decided(self) -> None:
        self.assertEqual(_format_unknown_drone_label("fixed_wing", "large"), "Unknown fixed-wing drone (large, est.)")
        self.assertEqual(_format_unknown_drone_label("hybrid_vtol", None), "Unknown hybrid VTOL drone")
        self.assertEqual(_format_unknown_drone_label(None, "small"), "Unknown drone (small, est.)")
        self.assertEqual(_format_unknown_drone_label(None, None), "Unknown drone")


class _FakeClipModel:
    logit_scale = torch.tensor(4.6)

    def encode_image(self, image_tensor: torch.Tensor) -> torch.Tensor:
        features = torch.zeros((1, 8))
        features[0, 1] = 10.0
        return features


class TestCropScores(unittest.TestCase):
    def test_one_encoding_gives_model_type_and_size_scores(self) -> None:
        identifier = DroneIdentifier.__new__(DroneIdentifier)
        identifier.device = "cpu"
        identifier.model = _FakeClipModel()
        identifier.preprocess = lambda image: torch.zeros((3, image.height, image.width))
        identifier.text_features = torch.eye(_NUM_CLASSES, 8)
        identifier.airframe_text_features = torch.eye(len(AIRFRAME_TYPES), 8)
        identifier.size_text_features = torch.eye(len(SIZE_CLASSES), 8)
        scores = identifier.crop_scores(np.zeros((8, 8, 3), dtype=np.uint8))
        self.assertEqual({key: value.shape for key, value in scores.items()},
                         {"model": (_NUM_CLASSES,), "airframe": (4,), "size": (3,)})
        for value in scores.values():
            self.assertAlmostEqual(float(value.sum()), 1.0, places=5)
            self.assertEqual(int(value.argmax()), 1)


class _TypeIdentifier:
    """No known model matches; the crop looks like the given airframe type."""

    def __init__(
        self, airframe_scores: np.ndarray, size_scores: np.ndarray, model_scores: np.ndarray | None = None
    ) -> None:
        self.airframe_scores = airframe_scores
        self.size_scores = size_scores
        self.model_scores = model_scores if model_scores is not None else np.full(_NUM_CLASSES, 1 / _NUM_CLASSES)

    def crop_scores(self, crop: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "model": self.model_scores,
            "airframe": self.airframe_scores,
            "size": self.size_scores,
        }


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class TestRuntimeTypeEstimation(unittest.TestCase):
    def _run(
        self,
        airframe_scores: np.ndarray,
        positions: list[tuple[float, float]],
        model_scores: np.ndarray | None = None,
    ):
        now = [0.0]
        identifier = _TypeIdentifier(airframe_scores, _peaked(3, 2, 0.8), model_scores)
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            config=AggregationConfig(sample_interval_frames=1),
            clock=lambda: now[0],
        )
        try:
            for x, y in positions:
                runtime.submit_new_tracks(_FRAME, [SimpleNamespace(yolo_track_id="7", pixel_bbox=_box(x, y))])
                # results_snapshot() collects finished work, so call it before checking _pending.
                self.assertTrue(_wait_until(lambda: bool(runtime.results_snapshot()) and not runtime._pending))
                now[0] += 0.1
            return runtime.results_snapshot()["7"], runtime.labels_snapshot()["7"]
        finally:
            runtime.shutdown()

    def test_unknown_fixed_wing_is_described(self) -> None:
        moving = [(10 + 6 * i, 50) for i in range(30)]
        result, label = self._run(_peaked(4, _FIXED_WING, 0.85), moving)
        self.assertIsNone(result["model_id"])
        self.assertFalse(result["hovering_observed"])
        self.assertEqual((result["airframe"], result["size_class"]), ("fixed_wing", "large"))
        self.assertEqual(label, "Unknown fixed-wing drone (large, est.)")

    def test_hovering_track_is_not_called_fixed_wing(self) -> None:
        in_place = [(50 + (2 if i % 2 else 0), 50) for i in range(30)]
        result, label = self._run(np.array([0.35, 0.55, 0.05, 0.05]), in_place)
        self.assertTrue(result["hovering_observed"])
        self.assertEqual(result["airframe"], "multirotor")
        self.assertTrue(label.startswith("Unknown multi-rotor drone"))

    def test_plane_is_not_reported_as_a_known_quadcopter(self) -> None:
        air_3 = _peaked(_NUM_CLASSES, 1, 0.9)  # the model classifier insists on the Air 3
        moving = [(10 + 6 * i, 50) for i in range(30)]
        plane, label = self._run(_peaked(4, _FIXED_WING, 0.9), moving, model_scores=air_3)
        self.assertIsNone(plane["model_id"])
        self.assertEqual(plane["airframe"], "fixed_wing")
        self.assertTrue(label.startswith("Unknown fixed-wing drone"))
        quadcopter, _ = self._run(_peaked(4, _MULTIROTOR, 0.9), moving, model_scores=air_3)
        self.assertEqual(quadcopter["model_id"], "dji_air_3")


if __name__ == "__main__":
    unittest.main()
