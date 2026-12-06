from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "captures" / "experiments"
DEFAULT_FIXTURE_SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"
DEFAULT_YOLO26S_PATH = PROJECT_ROOT / "models" / "depth" / "yolo26s-depth.pt"
DEFAULT_YOLO26N_PATH = PROJECT_ROOT / "models" / "depth" / "yolo26n-depth.pt"
DEFAULT_COREML_PATH = PROJECT_ROOT / "models" / "depth" / "DepthAnythingV2SmallF16.mlpackage"


@dataclass(frozen=True)
class AnnotationRow:
    fixture_id: str
    stationary_object_id: str
    frame_path: Path
    object_label: str
    measured_distance_m: float
    split: str
    bbox_x1: float | None
    bbox_y1: float | None
    bbox_x2: float | None
    bbox_y2: float | None


@dataclass(frozen=True)
class CalibrationMapping:
    transform: str
    slope: float
    intercept: float


@dataclass(frozen=True)
class PredictionResult:
    raw_value: float | None
    reason: str | None


class Predictor:
    name: str = "predictor"
    native_output_semantics: str = "relative_depth"
    native_output_units: str = "unitless"

    def predict_raw(self, image: np.ndarray, row: AnnotationRow) -> PredictionResult:
        raise NotImplementedError

    def runtime_notes(self) -> dict[str, Any]:
        return {}


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _map_point_between_shapes(
    *,
    x: int,
    y: int,
    src_width: int,
    src_height: int,
    dst_width: int,
    dst_height: int,
) -> tuple[int, int]:
    if src_width <= 0 or src_height <= 0 or dst_width <= 0 or dst_height <= 0:
        raise ValueError("Invalid dimensions for coordinate mapping")
    mapped_x = int(round(((x + 0.5) * dst_width / src_width) - 0.5))
    mapped_y = int(round(((y + 0.5) * dst_height / src_height) - 0.5))
    return _clamp_int(mapped_x, 0, dst_width - 1), _clamp_int(mapped_y, 0, dst_height - 1)


def _extract_depth_map(depth_obj: Any) -> np.ndarray:
    import torch

    if hasattr(depth_obj, "data"):
        depth_obj = getattr(depth_obj, "data")
    if isinstance(depth_obj, torch.Tensor):
        arr = depth_obj.detach().cpu().numpy()
    else:
        arr = np.asarray(depth_obj)
    arr = np.squeeze(arr)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        raise RuntimeError(f"Expected depth map ndim=2, got {arr.ndim}")
    return arr.astype(np.float32)


def _sample_point(image: np.ndarray, row: AnnotationRow) -> tuple[int, int]:
    h, w = image.shape[:2]
    if None not in {row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2}:
        x = int(round((float(row.bbox_x1) + float(row.bbox_x2)) / 2.0))
        y = int(round((float(row.bbox_y1) + float(row.bbox_y2)) / 2.0))
    else:
        x = w // 2
        y = h // 2
    return _clamp_int(x, 0, w - 1), _clamp_int(y, 0, h - 1)


class YoloDepthPredictor(Predictor):
    def __init__(self, *, name: str, model_path: Path, device: str) -> None:
        from ultralytics import YOLO

        self.name = name
        self.native_output_semantics = "relative_depth"
        self.native_output_units = "unitless"
        self._validate_device(device)
        self._device = device
        self._model = YOLO(str(model_path))

    @staticmethod
    def _validate_device(device: str) -> None:
        import torch

        normalized = device.strip().lower()
        if normalized == "cpu":
            return
        if normalized == "mps":
            mps_available = bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()
            if not mps_available:
                raise RuntimeError("Requested --yolo-device mps, but MPS is unavailable")
            return
        if normalized.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA device, but CUDA is unavailable")
            return
        raise ValueError(f"Unsupported yolo device '{device}'. Use cpu, mps, or cuda[:index].")

    def predict_raw(self, image: np.ndarray, row: AnnotationRow) -> PredictionResult:
        result = self._model.predict(source=image, verbose=False, device=self._device)[0]
        depth_obj = getattr(result, "depth", None)
        if depth_obj is None:
            return PredictionResult(raw_value=None, reason="missing_depth_output")
        depth_map = _extract_depth_map(depth_obj)
        sample_x, sample_y = _sample_point(image, row)
        mapped_x, mapped_y = _map_point_between_shapes(
            x=sample_x,
            y=sample_y,
            src_width=image.shape[1],
            src_height=image.shape[0],
            dst_width=depth_map.shape[1],
            dst_height=depth_map.shape[0],
        )
        value = float(depth_map[mapped_y, mapped_x])
        if not math.isfinite(value):
            return PredictionResult(raw_value=None, reason="nonfinite_raw_depth")
        return PredictionResult(raw_value=value, reason=None)


class CoreMLDepthPredictor(Predictor):
    def __init__(self, *, model_path: Path) -> None:
        import coremltools as ct

        self.name = "depth_anything_v2_small_coreml"
        self.native_output_semantics = "relative_depth"
        self.native_output_units = "unitless"

        self._model = ct.models.MLModel(str(model_path), compute_units=ct.ComputeUnit.ALL)
        self._spec = self._model.get_spec()
        self._input = self._spec.description.input[0]
        self._input_name = self._input.name
        self._input_type = self._input.type.WhichOneof("Type")

        self._image_width: int | None = None
        self._image_height: int | None = None
        self._multi_shape: tuple[int, ...] | None = None

        if self._input_type == "imageType":
            image_type = self._input.type.imageType
            if image_type.width > 0 and image_type.height > 0:
                self._image_width = int(image_type.width)
                self._image_height = int(image_type.height)
        elif self._input_type == "multiArrayType":
            shape = tuple(int(item) for item in self._input.type.multiArrayType.shape)
            if len(shape) != 4:
                raise RuntimeError(f"Unsupported Core ML multi-array input shape: {shape}")
            self._multi_shape = shape
        else:
            raise RuntimeError(f"Unsupported Core ML input type: {self._input_type}")

    def runtime_notes(self) -> dict[str, Any]:
        return {
            "input_name": self._input_name,
            "input_type": self._input_type,
            "image_size": {
                "width": self._image_width,
                "height": self._image_height,
            },
            "multi_shape": self._multi_shape,
            "preprocess_alignment_note": (
                "BGR->RGB conversion and deterministic resize are applied to align "
                "with the standalone Core ML probe conditions."
            ),
        }

    def _prepare_input(self, image: np.ndarray) -> tuple[dict[str, Any], tuple[int, int]]:
        if self._input_type == "imageType":
            from PIL import Image

            prepared = image
            if self._image_width and self._image_height:
                prepared = cv2.resize(prepared, (self._image_width, self._image_height), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(prepared, cv2.COLOR_BGR2RGB)
            return {self._input_name: Image.fromarray(rgb)}, (prepared.shape[1], prepared.shape[0])

        assert self._multi_shape is not None
        _, channels, height, width = self._multi_shape
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        chw = np.transpose(rgb, (2, 0, 1))
        if channels == 1:
            chw = np.mean(chw, axis=0, keepdims=True)
        batch = np.expand_dims(chw, axis=0).astype(np.float32)
        return {self._input_name: batch}, (width, height)

    def predict_raw(self, image: np.ndarray, row: AnnotationRow) -> PredictionResult:
        inputs, prepared_size = self._prepare_input(image)
        outputs = self._model.predict(inputs)
        if not outputs:
            return PredictionResult(raw_value=None, reason="missing_depth_output")
        first_value = next(iter(outputs.values()))
        depth_map = _extract_depth_map(first_value)

        sample_x, sample_y = _sample_point(image, row)
        mapped_input_x, mapped_input_y = _map_point_between_shapes(
            x=sample_x,
            y=sample_y,
            src_width=image.shape[1],
            src_height=image.shape[0],
            dst_width=prepared_size[0],
            dst_height=prepared_size[1],
        )
        mapped_x, mapped_y = _map_point_between_shapes(
            x=mapped_input_x,
            y=mapped_input_y,
            src_width=prepared_size[0],
            src_height=prepared_size[1],
            dst_width=depth_map.shape[1],
            dst_height=depth_map.shape[0],
        )
        value = float(depth_map[mapped_y, mapped_x])
        if not math.isfinite(value):
            return PredictionResult(raw_value=None, reason="nonfinite_raw_depth")
        return PredictionResult(raw_value=value, reason=None)


class GeometryPredictor(Predictor):
    def __init__(self) -> None:
        self.name = "geometry_baseline"
        self.native_output_semantics = "relative_depth"
        self.native_output_units = "unitless_relative_geometry"

    def predict_raw(self, image: np.ndarray, row: AnnotationRow) -> PredictionResult:
        if None in {row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2}:
            return PredictionResult(raw_value=None, reason="missing_bbox")
        from camera_tracker.perception.runtime_support import estimate_relative_depth_from_image_geometry

        raw = estimate_relative_depth_from_image_geometry(
            x1=float(row.bbox_x1),
            y1=float(row.bbox_y1),
            x2=float(row.bbox_x2),
            y2=float(row.bbox_y2),
            frame_width=int(image.shape[1]),
            frame_height=int(image.shape[0]),
        )
        if raw is None or not math.isfinite(raw):
            return PredictionResult(raw_value=None, reason="invalid_geometry_depth")
        return PredictionResult(raw_value=float(raw), reason=None)


def _parse_float(value: str | None) -> float | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    return float(text)


def _load_annotations(csv_path: Path) -> list[AnnotationRow]:
    rows: list[AnnotationRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "fixture_id",
            "stationary_object_id",
            "frame_path",
            "object_label",
            "measured_distance_m",
            "split",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")

        for line_index, item in enumerate(reader, start=2):
            split = (item.get("split") or "").strip().lower()
            if split not in {"calibration", "evaluation"}:
                raise ValueError(f"Line {line_index}: invalid split '{split}'.")

            frame_path = Path((item.get("frame_path") or "").strip())
            if not frame_path.is_absolute():
                frame_path = (csv_path.parent / frame_path).resolve()

            rows.append(
                AnnotationRow(
                    fixture_id=(item.get("fixture_id") or "").strip(),
                    stationary_object_id=(item.get("stationary_object_id") or "").strip(),
                    frame_path=frame_path,
                    object_label=(item.get("object_label") or "").strip(),
                    measured_distance_m=float(item.get("measured_distance_m") or "nan"),
                    split=split,
                    bbox_x1=_parse_float(item.get("bbox_x1")),
                    bbox_y1=_parse_float(item.get("bbox_y1")),
                    bbox_x2=_parse_float(item.get("bbox_x2")),
                    bbox_y2=_parse_float(item.get("bbox_y2")),
                )
            )

    if not rows:
        raise ValueError("No annotation rows found")
    return rows


def _validate_annotations(rows: list[AnnotationRow]) -> None:
    invalid_messages: list[str] = []
    for index, row in enumerate(rows, start=1):
        if not row.fixture_id:
            invalid_messages.append(f"row {index}: fixture_id is required")
        if not row.stationary_object_id:
            invalid_messages.append(f"row {index}: stationary_object_id is required")
        if not row.object_label:
            invalid_messages.append(f"row {index}: object_label is required")
        if not row.frame_path.exists():
            invalid_messages.append(f"row {index}: frame_path does not exist -> {row.frame_path}")
        if not math.isfinite(row.measured_distance_m):
            invalid_messages.append(f"row {index}: measured_distance_m must be finite")
        elif row.measured_distance_m <= 0.0:
            invalid_messages.append(f"row {index}: measured_distance_m must be > 0")

    if invalid_messages:
        joined = "\n".join(invalid_messages[:20])
        raise ValueError(f"Annotation validation failed:\n{joined}")


def _validate_split_leakage(calibration: list[AnnotationRow], evaluation: list[AnnotationRow]) -> None:
    calibration_frames = {str(item.frame_path.resolve()) for item in calibration}
    evaluation_frames = {str(item.frame_path.resolve()) for item in evaluation}
    frame_overlap = calibration_frames & evaluation_frames
    if frame_overlap:
        raise ValueError(f"Calibration/evaluation image leakage detected: {sorted(frame_overlap)[:3]}")

    calibration_fixtures = {item.fixture_id for item in calibration}
    evaluation_fixtures = {item.fixture_id for item in evaluation}
    fixture_overlap = calibration_fixtures & evaluation_fixtures
    if fixture_overlap:
        raise ValueError(f"Calibration/evaluation fixture leakage detected: {sorted(fixture_overlap)[:5]}")

    calibration_objects = {item.stationary_object_id for item in calibration}
    evaluation_objects = {item.stationary_object_id for item in evaluation}
    object_overlap = calibration_objects & evaluation_objects
    if object_overlap:
        raise ValueError(
            "Calibration/evaluation stationary-object leakage detected: "
            f"{sorted(object_overlap)[:5]}"
        )


def _transform(values: np.ndarray, name: str) -> np.ndarray:
    if name == "identity":
        return values
    if name == "negate":
        return -values
    if name == "reciprocal":
        return 1.0 / np.clip(values, 1e-6, None)
    if name == "reciprocal_negate":
        return -1.0 / np.clip(values, 1e-6, None)
    raise ValueError(f"Unknown transform: {name}")


def _fit_mapping(raw_values: list[float], measured_values: list[float]) -> CalibrationMapping:
    raw_arr = np.asarray(raw_values, dtype=np.float64)
    measured_arr = np.asarray(measured_values, dtype=np.float64)

    best: tuple[float, CalibrationMapping] | None = None
    for transform in ("identity", "negate", "reciprocal", "reciprocal_negate"):
        transformed = _transform(raw_arr, transform)
        slope, intercept = np.polyfit(transformed, measured_arr, deg=1)
        predicted = slope * transformed + intercept
        mae = float(np.mean(np.abs(predicted - measured_arr)))
        candidate = CalibrationMapping(transform=transform, slope=float(slope), intercept=float(intercept))
        if best is None or mae < best[0]:
            best = (mae, candidate)

    if best is None:
        raise RuntimeError("Unable to fit calibration mapping")
    return best[1]


def _apply_mapping(value: float, mapping: CalibrationMapping) -> float:
    transformed = float(_transform(np.asarray([value], dtype=np.float64), mapping.transform)[0])
    return float(mapping.slope * transformed + mapping.intercept)


def _pairwise_order_accuracy(triples: list[tuple[str, float, float]]) -> float | None:
    by_frame: dict[str, list[tuple[float, float]]] = {}
    for frame_key, measured, predicted in triples:
        by_frame.setdefault(frame_key, []).append((measured, predicted))

    total_pairs = 0
    correct_pairs = 0
    for values in by_frame.values():
        for left in range(len(values)):
            for right in range(left + 1, len(values)):
                m1, p1 = values[left]
                m2, p2 = values[right]
                if abs(m1 - m2) <= 1e-6:
                    continue
                total_pairs += 1
                if (m1 < m2 and p1 < p2) or (m1 > m2 and p1 > p2):
                    correct_pairs += 1

    if total_pairs == 0:
        return None
    return correct_pairs / total_pairs


def _evaluate_predictor(
    *,
    predictor: Predictor,
    calibration: list[AnnotationRow],
    evaluation: list[AnnotationRow],
    get_image: Any,
    min_calibration_points: int,
    min_calibration_objects: int,
) -> dict[str, Any]:
    calibration_raw: list[tuple[AnnotationRow, float]] = []
    coverage_attempted_cal = 0
    missing_by_reason_cal: dict[str, int] = defaultdict(int)

    for row in calibration:
        coverage_attempted_cal += 1
        prediction = predictor.predict_raw(get_image(row.frame_path), row)
        if prediction.raw_value is None:
            missing_by_reason_cal[prediction.reason or "unknown"] += 1
            continue
        calibration_raw.append((row, prediction.raw_value))

    unique_calibration_objects = {row.stationary_object_id for row, _ in calibration_raw}
    unique_calibration_distances = {round(row.measured_distance_m, 6) for row, _ in calibration_raw}

    if len(calibration_raw) < min_calibration_points:
        return {
            "status": "insufficient_calibration_data",
            "reason": f"need >= {min_calibration_points} successful calibration predictions",
            "coverage": {
                "calibration_attempted": coverage_attempted_cal,
                "calibration_success": len(calibration_raw),
                "calibration_missing": coverage_attempted_cal - len(calibration_raw),
                "calibration_missing_by_reason": dict(missing_by_reason_cal),
            },
        }

    if len(unique_calibration_objects) < min_calibration_objects:
        return {
            "status": "insufficient_calibration_diversity",
            "reason": f"need >= {min_calibration_objects} unique calibration stationary_object_id values",
            "coverage": {
                "calibration_attempted": coverage_attempted_cal,
                "calibration_success": len(calibration_raw),
                "calibration_missing": coverage_attempted_cal - len(calibration_raw),
                "calibration_missing_by_reason": dict(missing_by_reason_cal),
            },
        }

    if len(unique_calibration_distances) < 2:
        return {
            "status": "insufficient_calibration_distance_spread",
            "reason": "need >= 2 unique measured calibration distances",
            "coverage": {
                "calibration_attempted": coverage_attempted_cal,
                "calibration_success": len(calibration_raw),
                "calibration_missing": coverage_attempted_cal - len(calibration_raw),
                "calibration_missing_by_reason": dict(missing_by_reason_cal),
            },
        }

    raw_values = [value for _, value in calibration_raw]
    if float(np.std(np.asarray(raw_values, dtype=np.float64))) <= 1e-9:
        return {
            "status": "insufficient_calibration_raw_variance",
            "reason": "raw calibration predictions are nearly constant",
            "coverage": {
                "calibration_attempted": coverage_attempted_cal,
                "calibration_success": len(calibration_raw),
                "calibration_missing": coverage_attempted_cal - len(calibration_raw),
                "calibration_missing_by_reason": dict(missing_by_reason_cal),
            },
        }

    mapping = _fit_mapping(
        raw_values=[value for _, value in calibration_raw],
        measured_values=[row.measured_distance_m for row, _ in calibration_raw],
    )

    attempted_eval = 0
    successful_eval = 0
    missing_by_reason_eval: dict[str, int] = defaultdict(int)

    native_order_pairs: list[tuple[str, float, float]] = []
    calibrated_order_pairs: list[tuple[str, float, float]] = []

    calibrated_records: list[tuple[float, float, float]] = []
    raw_repeatability_by_object: dict[str, list[float]] = defaultdict(list)

    for row in evaluation:
        attempted_eval += 1
        prediction = predictor.predict_raw(get_image(row.frame_path), row)
        if prediction.raw_value is None:
            missing_by_reason_eval[prediction.reason or "unknown"] += 1
            continue

        successful_eval += 1
        raw_value = prediction.raw_value
        calibrated = _apply_mapping(raw_value, mapping)
        error = calibrated - row.measured_distance_m

        native_order_pairs.append((str(row.frame_path), row.measured_distance_m, raw_value))
        calibrated_order_pairs.append((str(row.frame_path), row.measured_distance_m, calibrated))
        calibrated_records.append((row.measured_distance_m, calibrated, error))
        raw_repeatability_by_object[row.stationary_object_id].append(raw_value)

    coverage = {
        "calibration_attempted": coverage_attempted_cal,
        "calibration_success": len(calibration_raw),
        "calibration_missing": coverage_attempted_cal - len(calibration_raw),
        "calibration_missing_by_reason": dict(missing_by_reason_cal),
        "evaluation_attempted": attempted_eval,
        "evaluation_success": successful_eval,
        "evaluation_missing": attempted_eval - successful_eval,
        "evaluation_missing_by_reason": dict(missing_by_reason_eval),
        "evaluation_coverage_ratio": (successful_eval / attempted_eval) if attempted_eval > 0 else 0.0,
    }

    if not calibrated_records:
        return {
            "status": "no_eval_predictions",
            "coverage": coverage,
            "native_output": {
                "semantics": predictor.native_output_semantics,
                "units": predictor.native_output_units,
            },
            "runtime_notes": predictor.runtime_notes(),
        }

    abs_errors = [abs(error) for _, _, error in calibrated_records]
    sq_errors = [error * error for _, _, error in calibrated_records]
    residuals = [error for _, _, error in calibrated_records]

    repeatability_values = [
        float(np.std(values))
        for values in raw_repeatability_by_object.values()
        if len(values) >= 2
    ]

    return {
        "status": "ok",
        "native_output": {
            "semantics": predictor.native_output_semantics,
            "units": predictor.native_output_units,
            "description": "Raw model output before calibration transform/mapping",
        },
        "runtime_notes": predictor.runtime_notes(),
        "coverage": coverage,
        "calibrated_distance_estimate": {
            "mapping": {
                "transform": mapping.transform,
                "slope": mapping.slope,
                "intercept": mapping.intercept,
            },
            "metrics": {
                "count": len(calibrated_records),
                "mae_m": float(np.mean(abs_errors)),
                "rmse_m": float(np.sqrt(np.mean(sq_errors))),
                "median_abs_error_m": float(median(abs_errors)),
                "residual_std_m": float(np.std(residuals)),
            },
        },
        "relative_depth_ordering": {
            "native_raw_pairwise_order_accuracy": _pairwise_order_accuracy(native_order_pairs),
            "calibrated_pairwise_order_accuracy": _pairwise_order_accuracy(calibrated_order_pairs),
        },
        "repeatability": {
            "stationary_object_count": len(raw_repeatability_by_object),
            "stationary_objects_with_repeated_measurements": sum(
                1 for values in raw_repeatability_by_object.values() if len(values) >= 2
            ),
            "raw_std_mean": float(np.mean(repeatability_values)) if repeatability_values else None,
            "raw_std_median": float(np.median(repeatability_values)) if repeatability_values else None,
        },
    }


def _build_prepare(args: argparse.Namespace) -> None:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_root / f"depth_accuracy_fixture_prep_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = output_dir / "frame_manifest.csv"
    template_path = output_dir / "fixture_annotations_template.csv"
    readme_path = output_dir / "README_manual_fixture_instructions.md"

    frames = sorted(
        [
            path
            for path in args.samples_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]
    )

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame_path"])
        for frame in frames:
            writer.writerow([str(frame)])

    with template_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "fixture_id",
                "stationary_object_id",
                "frame_path",
                "object_label",
                "measured_distance_m",
                "split",
                "notes",
                "bbox_x1",
                "bbox_y1",
                "bbox_x2",
                "bbox_y2",
            ]
        )
        if frames:
            writer.writerow(
                [
                    "fixture_cal_001",
                    "obj_cal_chair_01",
                    str(frames[0]),
                    "chair_front_left",
                    "",
                    "calibration",
                    "physical distance in meters from camera optical center to object center",
                    "",
                    "",
                    "",
                    "",
                ]
            )

    readme = """
# Independent Depth Accuracy Fixture Prep

Status: UNVERIFIED until independent physical measurements are provided.

## Required photographs
1. Calibration set: at least 4 photos covering at least 3 distinct stationary classroom objects.
2. Evaluation set: at least 4 photos of different fixtures and stationary objects than calibration.
3. Use a fixed camera mount and record one image per measurement row.

## Required physical measurements
1. Measure distance in meters from camera optical center to each stationary object center.
2. Use tape or laser measurement; record to at least centimeter precision (0.01 m).
3. `measured_distance_m` must be finite and > 0.

## Required annotation fields
- `fixture_id`: fixture grouping identifier.
- `stationary_object_id`: stable object identity across repeated measurements.
- `frame_path`: image path.
- `object_label`: descriptive label.
- `measured_distance_m`: measured physical distance in meters.
- `split`: `calibration` or `evaluation`.
- Optional bbox columns (`bbox_x1`,`bbox_y1`,`bbox_x2`,`bbox_y2`) enable geometry baseline.

## Leakage constraints
- No shared `frame_path` between calibration and evaluation.
- No shared `fixture_id` between calibration and evaluation.
- No shared `stationary_object_id` between calibration and evaluation.

## Evaluation command
python scripts/depth_independent_accuracy_eval.py evaluate --annotations <filled_csv_path> --yolo-device mps
""".strip()
    readme_path.write_text(readme + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "frame_manifest": str(manifest_path),
                "template_csv": str(template_path),
                "instructions": str(readme_path),
                "frames_discovered": len(frames),
            },
            indent=2,
        )
    )


def _build_evaluate(args: argparse.Namespace) -> None:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    annotations = _load_annotations(args.annotations)
    _validate_annotations(annotations)

    calibration = [row for row in annotations if row.split == "calibration"]
    evaluation = [row for row in annotations if row.split == "evaluation"]
    if not calibration or not evaluation:
        raise ValueError("Both calibration and evaluation rows are required.")

    _validate_split_leakage(calibration, evaluation)

    predictors: list[Predictor] = [
        YoloDepthPredictor(name="yolo26s_depth", model_path=args.yolo26s_model, device=args.yolo_device),
        YoloDepthPredictor(name="yolo26n_depth", model_path=args.yolo26n_model, device=args.yolo_device),
        CoreMLDepthPredictor(model_path=args.coreml_model),
    ]
    if any(None not in {row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2} for row in annotations):
        predictors.append(GeometryPredictor())

    image_cache: dict[Path, np.ndarray] = {}

    def get_image(path: Path) -> np.ndarray:
        if path not in image_cache:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Unable to read image: {path}")
            image_cache[path] = image
        return image_cache[path]

    report: dict[str, Any] = {
        "meta": {
            "annotations": str(args.annotations),
            "created_at_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "status": "UNVERIFIED_PHYSICAL_ACCURACY_UNTIL_INDEPENDENT_MEASUREMENTS_AVAILABLE",
            "calibration_count": len(calibration),
            "evaluation_count": len(evaluation),
            "yolo_device": args.yolo_device,
            "methodology_notes": [
                "Raw model outputs are reported as native relative depth outputs.",
                "Calibrated distance estimates are linear mappings fit on calibration split only.",
                "Physical accuracy conclusions require independent measured distances.",
            ],
        },
        "models": {},
    }

    for predictor in predictors:
        report["models"][predictor.name] = _evaluate_predictor(
            predictor=predictor,
            calibration=calibration,
            evaluation=evaluation,
            get_image=get_image,
            min_calibration_points=args.min_calibration_points,
            min_calibration_objects=args.min_calibration_objects,
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_root / f"depth_accuracy_eval_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "independent_depth_accuracy_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary_lines = [
        "# Independent Depth Accuracy Summary",
        "",
        "Status: UNVERIFIED until independent physical measurements are provided.",
        f"Annotations: `{args.annotations}`",
        f"Calibration rows: {len(calibration)}",
        f"Evaluation rows: {len(evaluation)}",
        "",
    ]

    for model_name, model_report in report["models"].items():
        summary_lines.append(f"## {model_name}")
        summary_lines.append(f"- Status: {model_report.get('status')}")

        coverage = model_report.get("coverage")
        if coverage:
            summary_lines.append(
                "- Coverage: "
                f"eval_success={coverage.get('evaluation_success')}/{coverage.get('evaluation_attempted')} "
                f"({coverage.get('evaluation_coverage_ratio', 0.0):.3f})"
            )

        calibrated = model_report.get("calibrated_distance_estimate", {}).get("metrics")
        if calibrated:
            summary_lines.append(f"- MAE (m): {calibrated['mae_m']:.4f}")
            summary_lines.append(f"- RMSE (m): {calibrated['rmse_m']:.4f}")

        ordering = model_report.get("relative_depth_ordering")
        if ordering:
            summary_lines.append(
                "- Pairwise ordering: "
                f"native={ordering.get('native_raw_pairwise_order_accuracy')} "
                f"calibrated={ordering.get('calibrated_pairwise_order_accuracy')}"
            )

        summary_lines.append("")

    summary_path = output_dir / "independent_depth_accuracy_summary.md"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "report": str(report_path),
                "summary": str(summary_path),
            },
            indent=2,
        )
    )


def _run_methodology_selftest() -> None:
    mapped = _map_point_between_shapes(x=3, y=2, src_width=6, src_height=4, dst_width=12, dst_height=8)
    if mapped != (6, 4):
        raise RuntimeError(f"Coordinate mapping self-test failed: expected (6, 4), got {mapped}")

    bad_rows = [
        AnnotationRow(
            fixture_id="fixture_cal_001",
            stationary_object_id="obj_cal_001",
            frame_path=Path("/tmp/does-not-exist.jpg"),
            object_label="chair",
            measured_distance_m=float("nan"),
            split="calibration",
            bbox_x1=None,
            bbox_y1=None,
            bbox_x2=None,
            bbox_y2=None,
        )
    ]
    caught_bad = False
    try:
        _validate_annotations(bad_rows)
    except ValueError:
        caught_bad = True
    if not caught_bad:
        raise RuntimeError("Expected invalid-measurement validation failure")

    cal = [
        AnnotationRow("fixture_cal_1", "obj_cal_1", Path('/tmp/a.jpg'), "chair", 1.0, "calibration", None, None, None, None),
    ]
    evl = [
        AnnotationRow("fixture_cal_1", "obj_eval_1", Path('/tmp/b.jpg'), "desk", 2.0, "evaluation", None, None, None, None),
    ]
    leakage_caught = False
    try:
        _validate_split_leakage(cal, evl)
    except ValueError:
        leakage_caught = True
    if not leakage_caught:
        raise RuntimeError("Expected leakage validation failure")

    print(
        json.dumps(
            {
                "status": "ok",
                "checks": {
                    "coordinate_mapping": "pass",
                    "invalid_measurement_rejection": "pass",
                    "split_leakage_rejection": "pass",
                    "notes": "Synthetic-array methodology checks passed.",
                },
            },
            indent=2,
        )
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Independent depth accuracy prep/evaluation")
    sub = parser.add_subparsers(dest="command", required=True)

    prepare = sub.add_parser("prepare", help="Create fixture annotation templates and instructions")
    prepare.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    prepare.add_argument("--samples-dir", type=Path, default=DEFAULT_FIXTURE_SAMPLES_DIR)

    evaluate = sub.add_parser("evaluate", help="Evaluate calibrated depth accuracy with independent measurements")
    evaluate.add_argument("--annotations", type=Path, required=True)
    evaluate.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    evaluate.add_argument("--yolo26s-model", type=Path, default=DEFAULT_YOLO26S_PATH)
    evaluate.add_argument("--yolo26n-model", type=Path, default=DEFAULT_YOLO26N_PATH)
    evaluate.add_argument("--coreml-model", type=Path, default=DEFAULT_COREML_PATH)
    evaluate.add_argument("--yolo-device", type=str, default="cpu")
    evaluate.add_argument("--min-calibration-points", type=int, default=4)
    evaluate.add_argument("--min-calibration-objects", type=int, default=3)

    sub.add_parser("methodology-selftest", help="Run synthetic offline methodology checks")

    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    if args.command == "prepare":
        _build_prepare(args)
        return
    if args.command == "evaluate":
        _build_evaluate(args)
        return
    if args.command == "methodology-selftest":
        _run_methodology_selftest()
        return

    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
