from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from camera_tracker.core.config import (
    resolve_captures_dir,
    resolve_depth_models_dir,
    resolve_detection_models_dir,
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera_tracker.perception.model_depth_runtime import ModelDepthRuntime

CAPTURES_DIR = resolve_captures_dir(Path(__file__))
DEFAULT_DEPTH_MODEL_PATH = resolve_depth_models_dir(Path(__file__)) / "yolo26n-depth.pt"
DEFAULT_DETECT_MODEL_PATH = resolve_detection_models_dir(Path(__file__)) / "yolo11n.pt"
DEFAULT_FRAMES_DIR = CAPTURES_DIR / "tracking_evidence" / "frames"
DEFAULT_OUTPUT_ROOT = CAPTURES_DIR / "diagnostics"


@dataclass(frozen=True, slots=True)
class DetectionSample:
    index: int
    xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    area: float
    bottom_y: float
    model_depth_value: float | None
    depth_display: str
    depth_unit: str


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated probe for yolo26n-depth checkpoint")
    parser.add_argument("--depth-model", type=Path, default=DEFAULT_DEPTH_MODEL_PATH)
    parser.add_argument("--detect-model", type=Path, default=DEFAULT_DETECT_MODEL_PATH)
    parser.add_argument("--frames-dir", type=Path, default=DEFAULT_FRAMES_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--warmup-runs", type=int, default=5)
    parser.add_argument("--measured-runs", type=int, default=30)
    parser.add_argument("--repeat-runs", type=int, default=10)
    parser.add_argument("--sequence-length", type=int, default=8)
    parser.add_argument("--scan-limit", type=int, default=120)
    parser.add_argument("--det-conf", type=float, default=0.25)
    return parser.parse_args()


def _is_mps_available() -> bool:
    return bool(getattr(torch.backends, "mps", None)) and torch.backends.mps.is_available()


def _resolve_inference_device(device_preference: str) -> tuple[str, str | None]:
    requested = str(device_preference).strip().lower() or "auto"
    if requested == "auto":
        if _is_mps_available():
            return "mps", None
        if torch.cuda.is_available():
            return "cuda", None
        return "cpu", None

    if requested == "mps":
        if _is_mps_available():
            return "mps", None
        return "cpu", "mps_unavailable"

    if requested == "cuda":
        if torch.cuda.is_available():
            return "cuda", None
        return "cpu", "cuda_unavailable"

    return "cpu", None


def _format_model_depth_display(value: float | None) -> str:
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return "depth unavailable"
    return f"{float(value):.5f} (native_unverified_units)"


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    return image


def _extract_frame_index(path: Path) -> int | None:
    stem = path.stem
    parts = stem.split("-")
    if len(parts) < 6:
        return None
    candidate = parts[-3]
    if candidate.isdigit():
        return int(candidate)
    return None


def _list_frame_images(frames_dir: Path) -> list[Path]:
    if not frames_dir.exists():
        raise FileNotFoundError(f"Frames directory does not exist: {frames_dir}")
    candidates = [
        path
        for path in frames_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    return sorted(candidates, key=lambda p: (_extract_frame_index(p) is None, _extract_frame_index(p) or 0, p.name))


def _choose_sample_frame(detector: YOLO, frames: list[Path], det_conf: float, scan_limit: int) -> tuple[Path, list[tuple[float, float, float, float, float, int]]]:
    best: tuple[float, Path, list[tuple[float, float, float, float, float, int]]] | None = None
    for frame_path in frames[: max(1, scan_limit)]:
        result = detector.predict(source=str(frame_path), conf=det_conf, classes=[0], verbose=False, device="cpu")[0]
        boxes = result.boxes
        if boxes is None or boxes.xyxy is None or len(boxes) < 2:
            continue

        coords = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        person_boxes: list[tuple[float, float, float, float, float, int]] = []
        for xyxy, confidence, class_id in zip(coords, confs, classes):
            x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
            area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            if area <= 0.0:
                continue
            person_boxes.append((x1, y1, x2, y2, float(confidence), int(class_id)))
        if len(person_boxes) < 2:
            continue

        areas = [max(1.0, (box[2] - box[0]) * (box[3] - box[1])) for box in person_boxes]
        bottoms = [box[3] for box in person_boxes]
        image = _read_image(frame_path)
        height = float(image.shape[0])
        spread_score = (max(bottoms) - min(bottoms)) / max(1.0, height)
        area_ratio = max(areas) / max(1.0, min(areas))
        score = spread_score + min(5.0, math.log(area_ratio + 1.0))

        if best is None or score > best[0]:
            best = (score, frame_path, person_boxes)

    if best is None:
        fallback = frames[0]
        result = detector.predict(source=str(fallback), conf=det_conf, classes=[0], verbose=False, device="cpu")[0]
        boxes = result.boxes
        person_boxes = []
        if boxes is not None and boxes.xyxy is not None and len(boxes) > 0:
            coords = boxes.xyxy.detach().cpu().numpy()
            confs = boxes.conf.detach().cpu().numpy()
            classes = boxes.cls.detach().cpu().numpy().astype(int)
            for xyxy, confidence, class_id in zip(coords, confs, classes):
                x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
                person_boxes.append((x1, y1, x2, y2, float(confidence), int(class_id)))
        return fallback, person_boxes

    return best[1], best[2]


def _choose_sequence(frames: list[Path], seed: Path, sequence_length: int) -> list[Path]:
    sequence_length = max(2, sequence_length)
    try:
        seed_index = frames.index(seed)
    except ValueError:
        seed_index = 0

    half = sequence_length // 2
    start = max(0, seed_index - half)
    end = min(len(frames), start + sequence_length)
    start = max(0, end - sequence_length)
    selected = frames[start:end]
    if len(selected) >= 2:
        return selected
    return frames[: min(len(frames), sequence_length)]


def _build_model_depth_runtime(*, enabled: bool, model_path: Path, device_preference: str) -> ModelDepthRuntime:
    return ModelDepthRuntime(
        enabled=enabled,
        model_path=model_path,
        target_hz=120.0,
        max_frame_age_seconds=2.0,
        min_finite_ratio=0.95,
        min_positive_ratio=0.95,
        device_preference=device_preference,
    )


def _collect_depth_measurement(
    runtime: ModelDepthRuntime,
    *,
    frame_reference: str,
    frame_timestamp: float,
    frame: np.ndarray,
    timeout_seconds: float = 6.0,
) -> tuple[Any | None, dict[str, Any]]:
    deadline = time.time() + max(0.1, float(timeout_seconds))

    submit_reason: str | None = None
    while time.time() < deadline:
        submit_result = runtime.maybe_submit_frame(
            frame_reference=frame_reference,
            frame_timestamp=frame_timestamp,
            frame=frame,
            detection_snapshots=None,
            now=time.time(),
        )
        if bool(submit_result.get("submitted", False)):
            submit_reason = None
            break
        submit_reason = str(submit_result.get("reason")) if submit_result.get("reason") is not None else None
        if submit_reason not in {"model_depth_busy", "model_depth_throttled"}:
            return None, {
                "available": False,
                "reason": submit_reason or "model_depth_submit_failed",
            }
        time.sleep(0.01)

    if submit_reason is not None and time.time() >= deadline:
        return None, {
            "available": False,
            "reason": "model_depth_submit_timeout",
            "submit_reason": submit_reason,
        }

    while time.time() < deadline:
        measurement, meta = runtime.pop_measurement_for_frame(
            frame_reference=frame_reference,
            now=time.time(),
        )
        reason = meta.get("reason") if isinstance(meta, dict) else None
        if measurement is not None:
            return measurement, meta if isinstance(meta, dict) else {"available": True, "reason": None}
        if reason in {
            "model_depth_unavailable_for_frame",
            "model_depth_unavailable_historical",
            "model_depth_busy",
            None,
        }:
            time.sleep(0.01)
            continue
        return None, meta if isinstance(meta, dict) else {"available": False, "reason": "model_depth_unknown_error"}

    return None, {
        "available": False,
        "reason": "model_depth_collection_timeout",
    }


def _benchmark_latency_with_runtime(
    runtime: ModelDepthRuntime,
    image_path: Path,
    *,
    warmup_runs: int,
    measured_runs: int,
) -> dict[str, Any]:
    frame = _read_image(image_path)
    for warmup_index in range(max(0, warmup_runs)):
        _measurement, _meta = _collect_depth_measurement(
            runtime,
            frame_reference=f"warmup-{warmup_index}-{int(time.time() * 1_000_000)}",
            frame_timestamp=time.time(),
            frame=frame,
        )

    latencies_ms: list[float] = []
    quality_flag_samples: list[list[str]] = []
    for run_index in range(max(1, measured_runs)):
        measurement, meta = _collect_depth_measurement(
            runtime,
            frame_reference=f"benchmark-{run_index}-{int(time.time() * 1_000_000)}",
            frame_timestamp=time.time(),
            frame=frame,
        )
        if measurement is None:
            raise RuntimeError(f"Depth measurement unavailable during benchmark: {meta}")
        latencies_ms.append(float(measurement.inference_latency_ms))
        quality_flag_samples.append(list(measurement.quality_flags))

    lat = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat))
    p50_ms = float(np.percentile(lat, 50))
    p95_ms = float(np.percentile(lat, 95))
    return {
        "device": runtime.device,
        "warmup_runs": int(warmup_runs),
        "measured_runs": int(measured_runs),
        "latency_ms": {
            "mean": round(mean_ms, 3),
            "p50": round(p50_ms, 3),
            "p95": round(p95_ms, 3),
            "min": round(float(np.min(lat)), 3),
            "max": round(float(np.max(lat)), 3),
        },
        "estimated_throughput_fps": {
            "mean_based": round(1000.0 / mean_ms, 3) if mean_ms > 0 else None,
            "p50_based": round(1000.0 / p50_ms, 3) if p50_ms > 0 else None,
            "p95_based": round(1000.0 / p95_ms, 3) if p95_ms > 0 else None,
        },
        "samples_ms": [round(float(item), 3) for item in latencies_ms],
        "quality_flags_samples": quality_flag_samples,
    }


def _depth_stats(depth_map: np.ndarray) -> dict[str, float]:
    finite_mask = np.isfinite(depth_map)
    finite_values = depth_map[finite_mask]
    if finite_values.size == 0:
        return {
            "min": float("nan"),
            "max": float("nan"),
            "mean": float("nan"),
            "median": float("nan"),
            "p05": float("nan"),
            "p95": float("nan"),
            "finite_ratio": 0.0,
            "positive_ratio": 0.0,
        }

    positive_ratio = float(np.mean(finite_values > 0.0))
    return {
        "min": float(np.min(finite_values)),
        "max": float(np.max(finite_values)),
        "mean": float(np.mean(finite_values)),
        "median": float(np.median(finite_values)),
        "p05": float(np.percentile(finite_values, 5)),
        "p95": float(np.percentile(finite_values, 95)),
        "finite_ratio": float(np.mean(finite_mask)),
        "positive_ratio": positive_ratio,
    }


def _save_heatmap(depth_map: np.ndarray, out_path: Path) -> dict[str, float]:
    finite_mask = np.isfinite(depth_map)
    finite_values = depth_map[finite_mask]
    if finite_values.size == 0:
        raise RuntimeError("Cannot render heatmap from depth map with no finite values")

    lo = float(np.percentile(finite_values, 1))
    hi = float(np.percentile(finite_values, 99))
    if hi <= lo:
        hi = lo + 1e-6

    clipped = np.clip(depth_map, lo, hi)
    normalized = ((clipped - lo) / (hi - lo) * 255.0).astype(np.uint8)
    heatmap = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    cv2.imwrite(str(out_path), heatmap)
    return {"percentile_1": lo, "percentile_99": hi}


def _median_depth_interior(depth_map: np.ndarray, bbox: tuple[float, float, float, float], margin_ratio: float = 0.15) -> float | None:
    x1, y1, x2, y2 = bbox
    h, w = depth_map.shape[:2]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    ix1 = int(max(0, min(w - 1, x1 + box_w * margin_ratio)))
    iy1 = int(max(0, min(h - 1, y1 + box_h * margin_ratio)))
    ix2 = int(max(ix1 + 1, min(w, x2 - box_w * margin_ratio)))
    iy2 = int(max(iy1 + 1, min(h, y2 - box_h * margin_ratio)))

    patch = depth_map[iy1:iy2, ix1:ix2]
    finite_patch = patch[np.isfinite(patch)]
    if finite_patch.size == 0:
        return None
    return float(np.median(finite_patch))


def _build_detection_samples(
    detector: YOLO,
    image_path: Path,
    depth_map: np.ndarray,
    det_conf: float,
) -> list[DetectionSample]:
    image = _read_image(image_path)
    frame_h, frame_w = image.shape[:2]
    result = detector.predict(source=str(image_path), conf=det_conf, classes=[0], verbose=False, device="cpu")[0]
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return []

    coords = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    samples: list[DetectionSample] = []
    for idx, (xyxy, conf_value, cls_value) in enumerate(zip(coords, confs, classes)):
        x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area <= 0.0:
            continue
        median_depth = _median_depth_interior(depth_map, (x1, y1, x2, y2))
        samples.append(
            DetectionSample(
                index=idx,
                xyxy=(x1, y1, x2, y2),
                confidence=float(conf_value),
                class_id=int(cls_value),
                area=float(area),
                bottom_y=float(y2),
                model_depth_value=(None if median_depth is None else float(median_depth)),
                depth_display=_format_model_depth_display(median_depth),
                depth_unit="native_unverified_units",
            )
        )
    return samples


def _evaluate_ordering(samples: list[DetectionSample]) -> dict[str, Any]:
    if len(samples) < 2:
        return {"pair_count": 0}

    pair_count = 0
    near_larger_matches = 0
    far_larger_matches = 0
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            a = samples[i]
            b = samples[j]
            if a.model_depth_value is None or b.model_depth_value is None:
                continue
            area_ratio = max(a.area, b.area) / max(1.0, min(a.area, b.area))
            if area_ratio < 1.3:
                continue

            pair_count += 1
            a_is_nearer_by_area = a.area > b.area
            model_a_larger = a.model_depth_value > b.model_depth_value

            if model_a_larger == a_is_nearer_by_area:
                near_larger_matches += 1
            if model_a_larger != a_is_nearer_by_area:
                far_larger_matches += 1

    interpretation = "undetermined"
    if pair_count > 0:
        near_ratio = near_larger_matches / pair_count
        far_ratio = far_larger_matches / pair_count
        if far_ratio > near_ratio:
            interpretation = "larger_depth_values_likely_farther"
        elif near_ratio > far_ratio:
            interpretation = "larger_depth_values_likely_nearer"

    return {
        "pair_count": pair_count,
        "near_larger_matches": near_larger_matches,
        "far_larger_matches": far_larger_matches,
        "near_larger_ratio": (near_larger_matches / pair_count) if pair_count > 0 else None,
        "far_larger_ratio": (far_larger_matches / pair_count) if pair_count > 0 else None,
        "interpretation": interpretation,
    }


def _repeat_consistency(model: YOLO, image_path: Path, device: str, repeat_runs: int) -> dict[str, Any]:
    runtime = _build_model_depth_runtime(
        enabled=True,
        model_path=Path(str(model.ckpt_path)) if hasattr(model, "ckpt_path") else DEFAULT_DEPTH_MODEL_PATH,
        device_preference=device,
    )
    depth_maps: list[np.ndarray] = []
    frame = _read_image(image_path)
    try:
        for index in range(max(2, repeat_runs)):
            measurement, meta = _collect_depth_measurement(
                runtime,
                frame_reference=f"repeat-{index}-{int(time.time() * 1_000_000)}",
                frame_timestamp=time.time(),
                frame=frame,
            )
            if measurement is None:
                raise RuntimeError(f"repeat_consistency_unavailable: {meta}")
            depth_maps.append(measurement.depth_map)
    finally:
        runtime.shutdown()

    stack = np.stack(depth_maps, axis=0)
    ref = stack[0]
    abs_diff = np.abs(stack - ref[None, ...])
    per_run_mae = [float(np.mean(abs_diff[i])) for i in range(stack.shape[0])]
    return {
        "runs": int(stack.shape[0]),
        "mean_abs_diff_vs_first": float(np.mean(per_run_mae)),
        "max_abs_diff_vs_first": float(np.max(abs_diff)),
        "std_over_runs_mean": float(np.mean(np.std(stack, axis=0))),
    }


def _temporal_stability(model: YOLO, sequence: list[Path], device: str) -> dict[str, Any]:
    runtime = _build_model_depth_runtime(
        enabled=True,
        model_path=Path(str(model.ckpt_path)) if hasattr(model, "ckpt_path") else DEFAULT_DEPTH_MODEL_PATH,
        device_preference=device,
    )
    maps: list[np.ndarray] = []
    global_medians: list[float] = []
    global_p95: list[float] = []

    try:
        for index, frame_path in enumerate(sequence):
            frame = _read_image(frame_path)
            measurement, meta = _collect_depth_measurement(
                runtime,
                frame_reference=f"temporal-{index}-{int(time.time() * 1_000_000)}",
                frame_timestamp=time.time(),
                frame=frame,
            )
            if measurement is None:
                raise RuntimeError(f"temporal_measurement_unavailable: {meta}")
            depth_map = measurement.depth_map
            maps.append(depth_map)
            finite = depth_map[np.isfinite(depth_map)]
            global_medians.append(float(np.median(finite)))
            global_p95.append(float(np.percentile(finite, 95)))
    finally:
        runtime.shutdown()

    pairwise_mae: list[float] = []
    for i in range(1, len(maps)):
        pairwise_mae.append(float(np.mean(np.abs(maps[i] - maps[i - 1]))))

    medians_arr = np.array(global_medians, dtype=np.float64)
    median_cv = float(np.std(medians_arr) / np.mean(medians_arr)) if float(np.mean(medians_arr)) > 0 else float("nan")
    return {
        "frame_count": len(sequence),
        "global_medians": global_medians,
        "global_p95": global_p95,
        "median_coefficient_of_variation": median_cv,
        "consecutive_frame_mae": pairwise_mae,
        "consecutive_frame_mae_mean": float(np.mean(pairwise_mae)) if pairwise_mae else None,
    }


def _serialize_detection_samples(samples: list[DetectionSample]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    for item in samples:
        payload.append(
            {
                "index": item.index,
                "bbox_xyxy": [round(v, 3) for v in item.xyxy],
                "confidence": round(item.confidence, 4),
                "class_id": item.class_id,
                "area": round(item.area, 3),
                "bottom_y": round(item.bottom_y, 3),
                "coordinate_frame": "pixel_bbox_xyxy",
                "model_depth_value": item.model_depth_value,
                "depth_display": item.depth_display,
                "depth_unit": item.depth_unit,
            }
        )
    return payload


def main() -> None:
    args = _parse_args()

    depth_model_path = args.depth_model.expanduser().resolve()
    detect_model_path = args.detect_model.expanduser().resolve()
    frames_dir = args.frames_dir.expanduser().resolve()
    if not depth_model_path.exists():
        raise FileNotFoundError(f"Depth model not found: {depth_model_path}")
    if not detect_model_path.exists():
        raise FileNotFoundError(f"Detector model not found: {detect_model_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (DEFAULT_OUTPUT_ROOT / f"depth_probe_{timestamp}").resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_paths = _list_frame_images(frames_dir)
    if not frame_paths:
        raise RuntimeError(f"No frame images found in {frames_dir}")

    detector = YOLO(str(detect_model_path))
    sample_path, _ = _choose_sample_frame(detector, frame_paths, args.det_conf, args.scan_limit)
    sequence_paths = _choose_sequence(frame_paths, sample_path, args.sequence_length)

    depth_model = YOLO(str(depth_model_path))
    requested_device = str(args.device).strip().lower() or "auto"
    resolved_device, resolve_fallback_reason = _resolve_inference_device(requested_device)

    sample_image = _read_image(sample_path)
    original_image_out = output_dir / "sample_original.jpg"
    cv2.imwrite(str(original_image_out), sample_image)

    depth_runtime = _build_model_depth_runtime(
        enabled=True,
        model_path=depth_model_path,
        device_preference=resolved_device,
    )

    sample_depth: np.ndarray
    output_structure: dict[str, Any]
    inference_fallback_reason: str | None = None
    actual_device = "unknown"
    sample_measurement = None
    sample_measurement_meta: dict[str, Any] = {}
    try:
        sample_measurement, sample_measurement_meta = _collect_depth_measurement(
            depth_runtime,
            frame_reference=f"sample-{int(time.time() * 1_000_000)}",
            frame_timestamp=time.time(),
            frame=sample_image,
        )
        if sample_measurement is None:
            raise RuntimeError(f"Model depth unavailable for sample frame: {sample_measurement_meta}")
        sample_depth = sample_measurement.depth_map.astype(np.float32)
        actual_device = str(sample_measurement.device)
        inference_fallback_reason = sample_measurement.device_fallback_reason

        output_structure = {
            "results_depth_python_type": type(sample_depth).__name__,
            "results_depth_torch_dtype": None,
            "results_depth_torch_device": None,
            "results_depth_shape": list(sample_depth.shape),
            "results_depth_ndim": int(sample_depth.ndim),
            "requested_device": requested_device,
            "resolved_device": resolved_device,
            "actual_inference_device": actual_device,
            "resolve_fallback_reason": resolve_fallback_reason,
            "inference_fallback_reason": inference_fallback_reason,
            "model_provenance": sample_measurement.provenance,
            "quality_flags": list(sample_measurement.quality_flags),
            "finite_ratio": float(sample_measurement.finite_ratio),
            "positive_ratio": float(sample_measurement.positive_ratio),
            "inference_latency_ms": float(sample_measurement.inference_latency_ms),
        }

        cpu_runtime = _build_model_depth_runtime(
            enabled=True,
            model_path=depth_model_path,
            device_preference="cpu",
        )
        try:
            cpu_benchmark = _benchmark_latency_with_runtime(
                cpu_runtime,
                sample_path,
                warmup_runs=args.warmup_runs,
                measured_runs=args.measured_runs,
            )
        finally:
            cpu_runtime.shutdown()
        mps_benchmark = None
        if _is_mps_available():
            mps_runtime = _build_model_depth_runtime(
                enabled=True,
                model_path=depth_model_path,
                device_preference="mps",
            )
            try:
                mps_benchmark = _benchmark_latency_with_runtime(
                    mps_runtime,
                    sample_path,
                    warmup_runs=args.warmup_runs,
                    measured_runs=args.measured_runs,
                )
            finally:
                mps_runtime.shutdown()

        repeat_consistency = _repeat_consistency(depth_model, sample_path, actual_device, args.repeat_runs)
        temporal = _temporal_stability(depth_model, sequence_paths, actual_device)
    finally:
        depth_runtime.shutdown()

    depth_raw_npy = output_dir / "sample_depth_raw.npy"
    np.save(depth_raw_npy, sample_depth)
    heatmap_path = output_dir / "sample_depth_heatmap.png"
    heatmap_norm = _save_heatmap(sample_depth, heatmap_path)

    detection_samples = _build_detection_samples(detector, sample_path, sample_depth, args.det_conf)
    ordering_eval = _evaluate_ordering(detection_samples)

    report = {
        "meta": {
            "created_at": time.time(),
            "depth_model_path": str(depth_model_path),
            "detect_model_path": str(detect_model_path),
            "frames_dir": str(frames_dir),
            "output_dir": str(output_dir),
            "physical_accuracy_status": "UNVERIFIED",
        },
        "input_selection": {
            "sample_image": str(sample_path),
            "sequence_images": [str(path) for path in sequence_paths],
        },
        "inference": {
            "status": "success",
            "output_structure": output_structure,
            "sample_depth_stats": _depth_stats(sample_depth),
            "heatmap_normalization": heatmap_norm,
            "model_depth_availability": {
                "available": sample_measurement is not None,
                "reason": sample_measurement_meta.get("reason") if isinstance(sample_measurement_meta, dict) else None,
                "display_if_missing": "depth unavailable",
                "native_unit_representation": "native_unverified_units",
            },
        },
        "latency": {
            "cpu": cpu_benchmark,
            "mps": mps_benchmark,
            "mps_supported": _is_mps_available(),
        },
        "device_verification": {
            "mps_backend_available": _is_mps_available(),
            "requested_device": requested_device,
            "resolved_device": resolved_device,
            "actual_inference_device": actual_device,
            "resolve_fallback_reason": resolve_fallback_reason,
            "inference_fallback_reason": inference_fallback_reason,
            "quality_flags": output_structure.get("quality_flags"),
            "cpu_fallback_applied": bool(
                (isinstance(resolve_fallback_reason, str) and resolve_fallback_reason)
                or (isinstance(inference_fallback_reason, str) and inference_fallback_reason)
            ),
        },
        "consistency": {
            "repeat_identical_frame": repeat_consistency,
            "temporal_sequence": temporal,
        },
        "object_level_depth_sampling": {
            "detections": _serialize_detection_samples(detection_samples),
            "ordering_analysis": ordering_eval,
        },
        "artifacts": {
            "sample_original_image": str(original_image_out),
            "sample_depth_raw_npy": str(depth_raw_npy),
            "sample_depth_heatmap": str(heatmap_path),
        },
    }

    report_path = output_dir / "depth_probe_report.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    summary = {
        "report_path": str(report_path),
        "sample_image": str(sample_path),
        "output_dir": str(output_dir),
        "output_structure": output_structure,
        "device_verification": report["device_verification"],
        "cpu_latency_ms": cpu_benchmark["latency_ms"],
        "mps_latency_ms": None if mps_benchmark is None else mps_benchmark["latency_ms"],
        "ordering_interpretation": report["object_level_depth_sampling"]["ordering_analysis"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()