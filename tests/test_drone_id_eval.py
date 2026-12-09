from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from scripts import eval_drone_id
from scripts.eval_drone_id import (
    UNKNOWN,
    CropOutput,
    compute_metrics,
    evaluate,
    first_crop_strategy,
    format_report,
    load_labels,
    load_tracks,
    majority_vote_strategy,
)
from scripts.extract_drone_crops import extract_from_yolo, yolo_boxes_to_pixels

# The fake classifier reads the label from the crop's pixel value.
_VALUE_TO_LABEL = {10: "dji_air_3", 20: "dji_mavic_3", 0: UNKNOWN}


def _fake_classifier(crop: np.ndarray) -> CropOutput:
    return CropOutput(
        prediction=_VALUE_TO_LABEL[int(crop[0, 0, 0])],
        short_side=int(min(crop.shape[:2])),
    )


def _write_image(path: Path, value: int, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((size, size, 3), value, dtype=np.uint8))


def _write_labels(root: Path, rows: list[str]) -> Path:
    labels = root / "labels.csv"
    labels.write_text("video_id,model_id,split\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return labels


class TestDatasetLoading(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.crops = self.root / "crops"
        self.labels = _write_labels(
            self.root,
            ["v1,dji_air_3,test", "v2,dji_mavic_3,test", "v3,dji_air_3,train"],
        )
        _write_image(self.crops / "test/v1/dji_air_3/0001.png", 10, 40)
        _write_image(self.crops / "test/v2/dji_mavic_3/0001.png", 20, 40)
        _write_image(self.crops / "train/v3/dji_air_3/0001.png", 10, 40)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_loads_only_requested_split(self) -> None:
        tracks = load_tracks(self.crops, self.labels, "test")
        self.assertEqual([(t.video_id, t.model_id) for t in tracks], [("v1", "dji_air_3"), ("v2", "dji_mavic_3")])

    def test_video_under_wrong_split_is_rejected(self) -> None:
        _write_image(self.crops / "train/v1/dji_air_3/0002.png", 10, 40)
        with self.assertRaisesRegex(ValueError, "assigns it to 'test'"):
            load_tracks(self.crops, self.labels, "test")

    def test_model_directory_must_match_labels(self) -> None:
        _write_image(self.crops / "test/v1/dji_fpv/0001.png", 10, 40)
        with self.assertRaisesRegex(ValueError, "does not match model_id"):
            load_tracks(self.crops, self.labels, "test")

    def test_duplicate_video_rows_are_rejected(self) -> None:
        labels = _write_labels(self.root, ["v1,dji_air_3,test", "v1,dji_air_3,train"])
        with self.assertRaisesRegex(ValueError, "more than once"):
            load_labels(labels)


class TestStrategiesAndMetrics(unittest.TestCase):
    def test_first_and_vote_strategies(self) -> None:
        outputs = [
            CropOutput("dji_mavic_3", 40),
            CropOutput("dji_air_3", 40),
            CropOutput("dji_air_3", 40),
        ]
        self.assertEqual(first_crop_strategy(outputs), "dji_mavic_3")
        self.assertEqual(majority_vote_strategy(outputs), "dji_air_3")
        self.assertEqual(first_crop_strategy([]), UNKNOWN)
        self.assertEqual(majority_vote_strategy([]), UNKNOWN)

    def test_metrics_cover_accuracy_buckets_and_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = _write_labels(root, ["a,dji_air_3,test", "b,dji_mavic_3,test", "c,dji_air_3,test"])
            crops = root / "crops" / "test"
            # Track a: first crop wrong, then two right -> first wrong, vote right.
            _write_image(crops / "a/dji_air_3/1.png", 20, 20)
            _write_image(crops / "a/dji_air_3/2.png", 10, 50)
            _write_image(crops / "a/dji_air_3/3.png", 10, 200)
            # Track b: right.
            _write_image(crops / "b/dji_mavic_3/1.png", 20, 100)
            # Track c: abstains.
            _write_image(crops / "c/dji_air_3/1.png", 0, 100)

            tracks = load_tracks(root / "crops", labels, "test")
            results = evaluate(
                tracks,
                _fake_classifier,
                {"first": first_crop_strategy, "vote": majority_vote_strategy},
                eval_drone_id._load_bgr_image,
            )

        first = compute_metrics(results, "first")
        vote = compute_metrics(results, "vote")

        self.assertEqual(first["crops"], 5)
        self.assertAlmostEqual(first["crop_accuracy"], 3 / 5)
        self.assertAlmostEqual(first["track_accuracy"], 1 / 3)
        self.assertAlmostEqual(vote["track_accuracy"], 2 / 3)
        self.assertAlmostEqual(vote["abstention_rate"], 1 / 3)
        self.assertAlmostEqual(vote["committed_accuracy"], 1.0)
        self.assertAlmostEqual(first["committed_accuracy"], 1 / 2)
        self.assertEqual(first["crop_accuracy_by_size"]["<32"], (0.0, 1))
        self.assertEqual(first["crop_accuracy_by_size"]["32-64"], (1.0, 1))
        self.assertEqual(first["crop_accuracy_by_size"]["64-128"], (0.5, 2))
        self.assertEqual(first["crop_accuracy_by_size"][">128"], (1.0, 1))
        self.assertEqual(vote["track_confusion"][("dji_air_3", UNKNOWN)], 1)

        report = format_report([first, vote], "Test report")
        self.assertIn("| first | 60.0% | 33.3% |", report)
        self.assertIn("Per-track confusion matrix (vote)", report)


class TestCommandLine(unittest.TestCase):
    def test_main_runs_end_to_end_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = _write_labels(root, ["v1,dji_air_3,test"])
            _write_image(root / "crops/test/v1/dji_air_3/1.png", 10, 64)
            output = root / "report.md"
            with patch.object(eval_drone_id, "build_zero_shot_classifier", return_value=_fake_classifier), patch("builtins.print"):
                code = eval_drone_id.main(
                    [
                        "--crops-root", str(root / "crops"),
                        "--labels", str(labels),
                        "--output", str(output),
                    ]
                )
            self.assertEqual(code, 0)
            self.assertIn("| vote | 100.0% | 100.0% |", output.read_text(encoding="utf-8"))

    def test_main_sweep_adds_threshold_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels = _write_labels(root, ["v1,dji_air_3,test"])
            _write_image(root / "crops/test/v1/dji_air_3/1.png", 10, 64)
            output = root / "report.md"

            def classifier(crop: np.ndarray) -> CropOutput:
                return CropOutput("dji_air_3", 100, {"dji_air_3": 0.9, "dji_mavic_3": 0.1})

            with patch.object(eval_drone_id, "build_zero_shot_classifier", return_value=classifier), patch("builtins.print"):
                code = eval_drone_id.main(
                    ["--crops-root", str(root / "crops"), "--labels", str(labels), "--output", str(output), "--sweep"]
                )
            self.assertEqual(code, 0)
            report = output.read_text(encoding="utf-8")
            self.assertIn("| aggregate | 100.0% | 100.0% |", report)
            self.assertIn("Abstention threshold sweep", report)
            self.assertIn("| 0.80 | 0.30 | 100.0% | 0.0% | 100.0% |", report)


class TestCropExtraction(unittest.TestCase):
    def test_yolo_boxes_convert_to_pixels(self) -> None:
        self.assertEqual(
            yolo_boxes_to_pixels("0 0.5 0.5 0.2 0.4\nbad line\n", 100, 50),
            [(40.0, 15.0, 60.0, 35.0)],
        )

    def test_extract_from_yolo_writes_padded_crops_for_labelled_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            yolo_labels = root / "labels"
            yolo_labels.mkdir()
            _write_image(images / "flight00001.png", 10, 100)
            (yolo_labels / "flight00001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            _write_image(images / "other00001.png", 10, 100)
            (yolo_labels / "other00001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

            written, unlabelled = extract_from_yolo(
                images,
                yolo_labels,
                {"flight": ("dji_air_3", "test")},
                r"^([A-Za-z]+)",
                root / "out",
            )

            self.assertEqual(written, 1)
            self.assertEqual(unlabelled, {"other"})
            crop = cv2.imread(str(root / "out/test/flight/dji_air_3/flight00001_0.jpg"))
            # 20 px box plus 15% padding (3 px) on each side.
            self.assertEqual(crop.shape[:2], (26, 26))


if __name__ == "__main__":
    unittest.main()
