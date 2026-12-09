from __future__ import annotations

import time
import unittest
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np

from agents.drone_identification import (
    _DRONE_CANDIDATES,
    AggregationConfig,
    AsyncDroneIdentificationRuntime,
    ScoreAggregator,
    _scores_from_classification,
    crop_sample_weight,
    decide,
)
from scripts.eval_drone_id import (
    UNKNOWN,
    CropOutput,
    EvalTrack,
    TrackResult,
    aggregate_strategy,
    first_crop_strategy,
    majority_vote_strategy,
    sweep_thresholds,
)

_NUM_CLASSES = len(_DRONE_CANDIDATES)
_TRUE_INDEX = 1  # dji_air_3
_FRAME = np.zeros((200, 200, 3), dtype=np.uint8)


def _noisy_scores(rng: np.random.Generator, true_index: int, num_classes: int) -> np.ndarray:
    """Probabilities where the true class is only slightly favoured on each crop."""
    logits = rng.normal(0.0, 1.0, num_classes)
    logits[true_index] += 0.7
    exponentiated = np.exp(2.0 * logits)
    return exponentiated / exponentiated.sum()


def _detection(track_id: str, size: int = 100) -> SimpleNamespace:
    return SimpleNamespace(
        yolo_track_id=track_id,
        pixel_bbox=SimpleNamespace(x1=10, y1=10, x2=10 + size, y2=10 + size),
    )


def _wait_until(predicate, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class _ScoringIdentifier:
    """Fake identifier exposing class_scores with seeded noise."""

    def __init__(self, seed: int = 0, true_index: int = _TRUE_INDEX) -> None:
        self.rng = np.random.default_rng(seed)
        self.true_index = true_index
        self.calls = 0

    def class_scores(self, crop: np.ndarray) -> np.ndarray:
        self.calls += 1
        return _noisy_scores(self.rng, self.true_index, _NUM_CLASSES)

    def identify(self, crop: np.ndarray) -> dict[str, object]:  # pragma: no cover - unused
        raise AssertionError("class_scores should be preferred")


class _FixedIdentifier:
    def __init__(self, scores: np.ndarray) -> None:
        self.scores = scores
        self.calls = 0

    def class_scores(self, crop: np.ndarray) -> np.ndarray:
        self.calls += 1
        return self.scores


class TestScoreAggregator(unittest.TestCase):
    def test_single_sample_returns_its_own_distribution(self) -> None:
        aggregator = ScoreAggregator(3)
        aggregator.add([0.2, 0.5, 0.3], weight=0.4)
        np.testing.assert_allclose(aggregator.distribution(), [0.2, 0.5, 0.3])

    def test_weighted_geometric_mean(self) -> None:
        aggregator = ScoreAggregator(2)
        aggregator.add([0.9, 0.1], weight=1.0)
        aggregator.add([0.1, 0.9], weight=3.0)
        expected = np.array([0.9 ** 0.25 * 0.1 ** 0.75, 0.1 ** 0.25 * 0.9 ** 0.75])
        np.testing.assert_allclose(aggregator.distribution(), expected / expected.sum())
        self.assertEqual(aggregator.top_index, 1)

    def test_consistently_likely_class_beats_occasional_winner(self) -> None:
        aggregator = ScoreAggregator(3)
        # Class 0 wins one crop outright; class 1 is a close second everywhere.
        aggregator.add([0.90, 0.09, 0.01], weight=1.0)
        aggregator.add([0.01, 0.45, 0.54], weight=1.0)
        aggregator.add([0.01, 0.45, 0.54], weight=1.0)
        self.assertEqual(aggregator.top_index, 1)

    def test_stable_count_tracks_consecutive_top_class(self) -> None:
        aggregator = ScoreAggregator(2)
        aggregator.add([0.8, 0.2], 1.0)
        aggregator.add([0.7, 0.3], 1.0)
        self.assertEqual(aggregator.stable_count, 2)
        aggregator.add([0.0, 1.0], 5.0)
        self.assertEqual(aggregator.top_index, 1)
        self.assertEqual(aggregator.stable_count, 1)

    def test_rejects_invalid_samples(self) -> None:
        aggregator = ScoreAggregator(2)
        for scores, weight in (
            ([0.5], 1.0),
            ([np.nan, 0.5], 1.0),
            ([-0.1, 1.1], 1.0),
            ([0.0, 0.0], 1.0),
            ([0.5, 0.5], 0.0),
        ):
            with self.subTest(scores=scores, weight=weight), self.assertRaises(ValueError):
                aggregator.add(scores, weight)
        self.assertEqual(aggregator.samples, 0)
        with self.assertRaises(ValueError):
            aggregator.distribution()


class TestAggregationBeatsSingleFrameDecisions(unittest.TestCase):
    def test_aggregation_beats_first_crop_and_majority_vote_on_noisy_tracks(self) -> None:
        rng = np.random.default_rng(1234)
        labels = [f"class_{index}" for index in range(_NUM_CLASSES)]
        # Abstention off: this compares the aggregation itself.
        config = AggregationConfig(
            min_crop_px=0,
            stable_samples=15,
            max_samples_per_track=15,
            min_confidence=0.0,
            min_margin=0.0,
        )
        correct = {"first": 0, "vote": 0, "aggregate": 0}
        per_crop_correct = 0
        tracks, crops_per_track = 300, 12

        for _ in range(tracks):
            outputs = []
            for _ in range(crops_per_track):
                scores = _noisy_scores(rng, _TRUE_INDEX, _NUM_CLASSES)
                prediction = labels[int(scores.argmax())]
                per_crop_correct += prediction == labels[_TRUE_INDEX]
                outputs.append(CropOutput(prediction, 100, dict(zip(labels, scores))))
            correct["first"] += first_crop_strategy(outputs) == labels[_TRUE_INDEX]
            correct["vote"] += majority_vote_strategy(outputs) == labels[_TRUE_INDEX]
            correct["aggregate"] += aggregate_strategy(outputs, config) == labels[_TRUE_INDEX]

        # Sanity: single crops really are unreliable in this simulation.
        self.assertLess(per_crop_correct / (tracks * crops_per_track), 0.5)
        self.assertGreater(correct["aggregate"], correct["vote"])
        self.assertGreater(correct["vote"], correct["first"])
        self.assertGreater(correct["aggregate"] / tracks, 0.75)


class TestCropSampleWeight(unittest.TestCase):
    def test_small_and_blurry_crops_weigh_less(self) -> None:
        config = AggregationConfig()
        rng = np.random.default_rng(0)
        sharp = rng.integers(0, 255, (160, 160, 3), dtype=np.uint8)
        blurry = cv2.GaussianBlur(sharp, (31, 31), 10)
        small = sharp[:64, :64]

        self.assertEqual(crop_sample_weight(sharp, config), 1.0)
        self.assertLess(crop_sample_weight(small, config), crop_sample_weight(sharp, config))
        self.assertLess(crop_sample_weight(blurry, config), crop_sample_weight(sharp, config))
        flat = np.zeros((160, 160, 3), dtype=np.uint8)
        self.assertEqual(crop_sample_weight(flat, config), config.min_sample_weight)


class TestScoresFromClassification(unittest.TestCase):
    def test_identify_result_becomes_distribution_with_same_top_class(self) -> None:
        scores = _scores_from_classification(
            {
                "manufacturer": "DJI",
                "model_id": "dji_air_3",
                "identification_level": "exact_model",
                "confidence": 0.05,
            },
            _DRONE_CANDIDATES,
        )
        self.assertEqual(int(scores.argmax()), _TRUE_INDEX)

    def test_unknown_model_id_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _scores_from_classification(
                {
                    "manufacturer": "Acme",
                    "model_id": "acme_1",
                    "identification_level": "exact_model",
                    "confidence": 0.5,
                },
                _DRONE_CANDIDATES,
            )


class TestRuntimeAggregation(unittest.TestCase):
    def _run_frames(self, runtime: AsyncDroneIdentificationRuntime, detections, frames: int) -> None:
        for _ in range(frames):
            runtime.submit_new_tracks(_FRAME, detections)
            # Let the single worker finish so every eligible frame can sample.
            self.assertTrue(_wait_until(lambda: runtime.results_snapshot() is not None and not runtime._pending))

    def test_samples_every_interval_and_converges_to_true_class(self) -> None:
        identifier = _ScoringIdentifier(seed=7)
        # Abstention off: each crop here is too noisy for the default thresholds
        # (the aggregate is a mean, so confidence doesn't grow with sample count).
        config = AggregationConfig(
            sample_interval_frames=3,
            max_samples_per_track=20,
            stable_samples=20,
            min_confidence=0.0,
            min_margin=0.0,
        )
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            self._run_frames(runtime, [_detection("5")], 60)
            self.assertEqual(identifier.calls, 20)
            result = runtime.results_snapshot()["5"]
            self.assertEqual(result["model_id"], "dji_air_3")
            self.assertTrue(0.0 < result["confidence"] <= 1.0)
            self.assertTrue(runtime._tracks["5"].finalized)
        finally:
            runtime.shutdown()

    def test_interval_skips_frames_between_samples(self) -> None:
        identifier = _ScoringIdentifier()
        config = AggregationConfig(sample_interval_frames=5)
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            self._run_frames(runtime, [_detection("5")], 11)
            # Frames 1, 6 and 11.
            self.assertEqual(identifier.calls, 3)
        finally:
            runtime.shutdown()

    def test_stable_track_is_finalized_and_no_longer_sampled(self) -> None:
        scores = np.full(_NUM_CLASSES, 0.01)
        scores[_TRUE_INDEX] = 0.9
        identifier = _FixedIdentifier(scores)
        config = AggregationConfig(sample_interval_frames=1, stable_samples=3, max_samples_per_track=15)
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            self._run_frames(runtime, [_detection("5")], 10)
            self.assertEqual(identifier.calls, 3)
            self.assertTrue(runtime._tracks["5"].finalized)
            self.assertEqual(runtime.results_snapshot()["5"]["model_id"], "dji_air_3")
        finally:
            runtime.shutdown()

    def test_estimate_is_available_before_finalization(self) -> None:
        identifier = _ScoringIdentifier()
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier)
        try:
            self._run_frames(runtime, [_detection("5")], 1)
            self.assertIn("5", runtime.labels_snapshot())
            self.assertFalse(runtime._tracks["5"].finalized)
        finally:
            runtime.shutdown()

    def test_small_crops_are_skipped(self) -> None:
        identifier = _ScoringIdentifier()
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier)
        try:
            # A 40 px box pads to 52 px, below the 64 px default.
            self._run_frames(runtime, [_detection("5", size=40)], 6)
            self.assertEqual(identifier.calls, 0)
            self.assertEqual(runtime.results_snapshot(), {})
        finally:
            runtime.shutdown()

    def test_invalid_scores_are_logged_and_ignored(self) -> None:
        identifier = _FixedIdentifier(np.array([0.5, 0.5]))  # wrong length
        config = AggregationConfig(sample_interval_frames=1, max_samples_per_track=2)
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            with self.assertLogs("agents.drone_identification", level="ERROR"):
                self._run_frames(runtime, [_detection("5")], 4)
            self.assertEqual(identifier.calls, 2)
            self.assertEqual(runtime.results_snapshot(), {})
            self.assertTrue(runtime._tracks["5"].finalized)
        finally:
            runtime.shutdown()

    def test_cache_pruning_never_evicts_a_pending_track(self) -> None:
        release = Event()
        started = Event()

        class _Blocking(_ScoringIdentifier):
            def class_scores(self, crop: np.ndarray) -> np.ndarray:
                started.set()
                release.wait(timeout=2.0)
                return super().class_scores(crop)

        identifier = _Blocking()
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier,
            max_pending_tasks=4,
            max_cached_tracks=2,
            config=AggregationConfig(sample_interval_frames=1),
        )
        try:
            runtime.submit_new_tracks(_FRAME, [_detection("a")])
            self.assertTrue(started.wait(timeout=1.0))
            runtime.submit_new_tracks(_FRAME, [_detection("b"), _detection("c"), _detection("d")])
            with runtime._lock:
                # Every track has a pending future, so none could be evicted.
                self.assertEqual(set(runtime._tracks), {"a", "b", "c", "d"})
            release.set()
            # results_snapshot() collects finished futures, so call it before checking _pending.
            self.assertTrue(_wait_until(lambda: len(runtime.results_snapshot()) == 2 and not runtime._pending))
            with runtime._lock:
                self.assertEqual(list(runtime._tracks), ["c", "d"])
        finally:
            release.set()
            runtime.shutdown()


class _SequenceIdentifier:
    """Returns the given score vectors in order, repeating the last one."""

    def __init__(self, sequence: list[np.ndarray]) -> None:
        self.sequence = sequence
        self.calls = 0

    def class_scores(self, crop: np.ndarray) -> np.ndarray:
        scores = self.sequence[min(self.calls, len(self.sequence) - 1)]
        self.calls += 1
        return scores


def _peaked(index: int, top: float) -> np.ndarray:
    scores = np.full(_NUM_CLASSES, (1.0 - top) / (_NUM_CLASSES - 1))
    scores[index] = top
    return scores


class TestFoundModelsArePrioritised(unittest.TestCase):
    def _step(self, runtime: AsyncDroneIdentificationRuntime, detections) -> None:
        runtime.submit_new_tracks(_FRAME, detections)
        self.assertTrue(_wait_until(lambda: runtime.results_snapshot() is not None and not runtime._pending))

    def test_probability_floor_limits_one_bad_crop(self) -> None:
        bad_crop = _peaked(2, 0.999999)
        bad_crop[_TRUE_INDEX] = 1e-9
        bad_crop /= bad_crop.sum()
        without_floor, with_floor = ScoreAggregator(_NUM_CLASSES), ScoreAggregator(_NUM_CLASSES, 0.05)
        for aggregator in (without_floor, with_floor):
            for _ in range(2):
                aggregator.add(_peaked(_TRUE_INDEX, 0.9), 1.0)
            aggregator.add(bad_crop, 1.0)
        self.assertNotEqual(without_floor.top_index, _TRUE_INDEX)
        self.assertEqual(with_floor.top_index, _TRUE_INDEX)

    def test_identified_track_does_not_fall_back_to_unknown(self) -> None:
        identifier = _SequenceIdentifier([_peaked(_TRUE_INDEX, 0.9)] * 2 + [np.full(_NUM_CLASSES, 1 / _NUM_CLASSES)])
        config = AggregationConfig(sample_interval_frames=1, stable_samples=50, max_samples_per_track=8)
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            self._step(runtime, [_detection("5")])
            self.assertEqual(runtime.results_snapshot()["5"]["model_id"], "dji_air_3")
            for _ in range(5):  # uninformative (e.g. blurry) crops
                self._step(runtime, [_detection("5")])
            distribution = runtime._tracks["5"].aggregator.distribution()
            self.assertIsNone(decide(distribution, config))  # would have flipped to unknown before
            self.assertEqual(runtime.results_snapshot()["5"]["model_id"], "dji_air_3")
        finally:
            runtime.shutdown()

    def test_commitment_released_when_another_model_wins(self) -> None:
        identifier = _SequenceIdentifier([_peaked(_TRUE_INDEX, 0.9)] + [_peaked(4, 0.95)])
        config = AggregationConfig(sample_interval_frames=1, stable_samples=50, max_samples_per_track=12)
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            for _ in range(10):
                self._step(runtime, [_detection("5")])
            self.assertEqual(runtime.results_snapshot()["5"]["model_id"], _DRONE_CANDIDATES[4].model_id)
        finally:
            runtime.shutdown()

    def test_recently_found_model_is_recognised_on_a_new_track(self) -> None:
        now = [100.0]
        weak = _peaked(_TRUE_INDEX, 0.42)  # below the 0.5 default, above the 0.35 known-model bar
        identifier = _SequenceIdentifier([_peaked(_TRUE_INDEX, 0.9), weak])
        config = AggregationConfig(sample_interval_frames=1, max_samples_per_track=1, known_model_memory_seconds=60)
        runtime = AsyncDroneIdentificationRuntime(
            identifier_factory=lambda: identifier, config=config, clock=lambda: now[0]
        )
        try:
            self._step(runtime, [_detection("old")])
            self.assertEqual(runtime.results_snapshot()["old"]["model_id"], "dji_air_3")
            self.assertIsNone(decide(weak, config))
            self._step(runtime, [_detection("new")])
            self.assertEqual(runtime.results_snapshot()["new"]["model_id"], "dji_air_3")

            now[0] += 61  # memory expired
            self._step(runtime, [_detection("newer")])
            self.assertIsNone(runtime.results_snapshot()["newer"]["model_id"])
        finally:
            runtime.shutdown()


class _IdentifyOnly:
    def __init__(self, result: dict[str, object]) -> None:
        self.result = result

    def identify(self, crop: np.ndarray) -> dict[str, object]:
        return self.result


class TestAbstention(unittest.TestCase):
    def test_decide_requires_confidence_and_margin(self) -> None:
        config = AggregationConfig(min_confidence=0.5, min_margin=0.2)
        self.assertEqual(decide([0.1, 0.7, 0.2], config), 1)
        self.assertIsNone(decide([0.2, 0.45, 0.35], config))  # below confidence
        self.assertIsNone(decide([0.0, 0.55, 0.45], config))  # below margin
        self.assertEqual(decide([0.45, 0.55], AggregationConfig(min_confidence=0, min_margin=0)), 1)

    def test_thresholds_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            AggregationConfig(min_confidence=1.5)
        with self.assertRaises(ValueError):
            AggregationConfig(min_margin=-0.1)

    def test_ambiguous_track_reports_unknown_and_keeps_sampling(self) -> None:
        scores = np.full(_NUM_CLASSES, 0.02)
        scores[1] = scores[2] = 0.44
        identifier = _FixedIdentifier(scores)
        config = AggregationConfig(sample_interval_frames=1, stable_samples=2, max_samples_per_track=6)
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier, config=config)
        try:
            for _ in range(10):
                runtime.submit_new_tracks(_FRAME, [_detection("5")])
                self.assertTrue(_wait_until(lambda: runtime.results_snapshot() is not None and not runtime._pending))
            # Stable but undecided, so it kept sampling to the limit.
            self.assertEqual(identifier.calls, 6)
            result = runtime.results_snapshot()["5"]
            self.assertEqual(
                {key: result[key] for key in ("manufacturer", "model_id", "identification_level")},
                {"manufacturer": None, "model_id": None, "identification_level": "unknown"},
            )
            # 0.44 after mixing in the probability floor.
            floor = config.probability_floor
            self.assertAlmostEqual(result["confidence"], (1 - floor) * 0.44 + floor / _NUM_CLASSES, places=6)
            self.assertTrue(runtime._is_valid_result(result, "5"))
            # No airframe/size scores from this identifier, so nothing more to say.
            self.assertEqual(runtime.labels_snapshot(), {"5": "Unknown drone"})
        finally:
            runtime.shutdown()

    def test_identify_only_abstentions_add_no_evidence(self) -> None:
        identifier = _IdentifyOnly(
            {"manufacturer": None, "model_id": None, "identification_level": "unknown", "confidence": 0.3}
        )
        runtime = AsyncDroneIdentificationRuntime(identifier_factory=lambda: identifier)
        try:
            runtime.submit_new_tracks(_FRAME, [_detection("5")])
            self.assertTrue(_wait_until(lambda: "5" in runtime.results_snapshot()))
            result = runtime.results_snapshot()["5"]
            self.assertIsNone(result["model_id"])
            self.assertAlmostEqual(result["confidence"], 1 / _NUM_CLASSES)
        finally:
            runtime.shutdown()

    def test_abstention_raises_accuracy_on_committed_tracks(self) -> None:
        rng = np.random.default_rng(99)
        labels = [f"class_{index}" for index in range(_NUM_CLASSES)]
        results = []
        for track_number in range(200):
            # Half the tracks are easy, half are nearly hopeless.
            hard = track_number % 2 == 1
            outputs = []
            for _ in range(10):
                logits = rng.normal(0.0, 1.0, _NUM_CLASSES)
                logits[_TRUE_INDEX] += 0.05 if hard else 1.0
                scores = np.exp(2.0 * logits)
                scores /= scores.sum()
                outputs.append(
                    CropOutput(labels[int(scores.argmax())], 100, dict(zip(labels, scores)))
                )
            track = EvalTrack("test", f"v{track_number}", labels[_TRUE_INDEX], ())
            results.append(TrackResult(track, outputs))

        rows = {
            (row["min_confidence"], row["min_margin"]): row
            for row in sweep_thresholds(results, confidences=(0.0, 0.6), margins=(0.0, 0.3))
        }
        no_abstention = rows[(0.0, 0.0)]
        strict = rows[(0.6, 0.3)]
        self.assertEqual(no_abstention["abstention_rate"], 0.0)
        self.assertGreater(strict["abstention_rate"], 0.1)
        self.assertGreater(strict["committed_accuracy"], no_abstention["committed_accuracy"])
        self.assertNotIn(UNKNOWN, {label for (_, label) in no_abstention["track_confusion"]})


if __name__ == "__main__":
    unittest.main()
