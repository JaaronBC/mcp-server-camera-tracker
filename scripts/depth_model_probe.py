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

from camera_tracker.perception.runtime_support import estimate_relative_depth_from_image_geometry
from camera_tracker.perception.model_depth_runtime import extract_depth_map_array, infer_depth_output_device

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
    model_depth_median: float
    geometric_depth: float | None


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


def _sync_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    if device == "mps" and _is_mps_available():
        torch.mps.synchronize()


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


def _run_depth_once(model: YOLO, image_path: Path, device: str) -> tuple[Any, np.ndarray, str]:
    result = model.predict(source=str(image_path), verbose=False, device=device)[0]
    depth_obj = getattr(result, "depth", None)
    if depth_obj is None:
        raise RuntimeError("Depth output is missing in results[0].depth")
    depth_map = extract_depth_map_array(depth_obj)
    if depth_map.ndim != 2:
        raise RuntimeError(f"Expected depth map ndim=2, got ndim={depth_map.ndim}")
    actual_device = infer_depth_output_device(depth_obj) or str(device)
    return depth_obj, depth_map.astype(np.float32), actual_device


def _run_depth_with_fallback(model: YOLO, image_path: Path, requested_device: str) -> tuple[Any, np.ndarray, str, str | None]:
    try:
        depth_obj, depth_map, actual_device = _run_depth_once(model, image_path, requested_device)
        fallback_reason = None
        if requested_device != "cpu" and actual_device == "cpu":
            fallback_reason = f"{requested_device}_not_used"
        return depth_obj, depth_map, actual_device, fallback_reason
    except Exception:
        if requested_device == "cpu":
            raise

    depth_obj, depth_map, actual_device = _run_depth_once(model, image_path, "cpu")
    return depth_obj, depth_map, actual_device, f"{requested_device}_inference_failed"


def _benchmark_latency(model: YOLO, image_path: Path, device: str, warmup_runs: int, measured_runs: int) -> dict[str, Any]:
    for _ in range(max(0, warmup_runs)):
        _sync_device(device)
        _run_depth_once(model, image_path, device)
        _sync_device(device)

    latencies_ms: list[float] = []
    for _ in range(max(1, measured_runs)):
        _sync_device(device)
        started = time.perf_counter()
        _run_depth_once(model, image_path, device)
        _sync_device(device)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        latencies_ms.append(float(elapsed_ms))

    lat = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(lat))
    p50_ms = float(np.percentile(lat, 50))
    p95_ms = float(np.percentile(lat, 95))
    return {
        "device": device,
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


def _median_depth_interior(depth_map: np.ndarray, bbox: tuple[float, float, float, float], margin_ratio: float = 0.15) -> float:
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
        return float("nan")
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
        geometric = estimate_relative_depth_from_image_geometry(x1, y1, x2, y2, frame_w, frame_h)
        samples.append(
            DetectionSample(
                index=idx,
                xyxy=(x1, y1, x2, y2),
                confidence=float(conf_value),
                class_id=int(cls_value),
                area=float(area),
                bottom_y=float(y2),
                model_depth_median=float(median_depth),
                geometric_depth=(None if geometric is None else float(geometric)),
            )
        )
    return samples


def _evaluate_ordering(samples: list[DetectionSample]) -> dict[str, Any]:
    if len(samples) < 2:
        return {"pair_count": 0}

    pair_count = 0
    near_larger_matches = 0
    far_larger_matches = 0
    geometric_sign_matches = 0
    geometric_sign_inverse_matches = 0

    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            a = samples[i]
            b = samples[j]
            if not np.isfinite(a.model_depth_median) or not np.isfinite(b.model_depth_median):
                continue
            area_ratio = max(a.area, b.area) / max(1.0, min(a.area, b.area))
            if area_ratio < 1.3:
                continue

            pair_count += 1
            a_is_nearer_by_area = a.area > b.area
            model_a_larger = a.model_depth_median > b.model_depth_median

            if model_a_larger == a_is_nearer_by_area:
                near_larger_matches += 1
            if model_a_larger != a_is_nearer_by_area:
                far_larger_matches += 1

            if a.geometric_depth is not None and b.geometric_depth is not None:
                model_sign = np.sign(a.model_depth_median - b.model_depth_median)
                geometric_sign = np.sign(a.geometric_depth - b.geometric_depth)
                if model_sign == geometric_sign:
                    geometric_sign_matches += 1
                if model_sign == -geometric_sign:
                    geometric_sign_inverse_matches += 1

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
        "geometric_sign_matches": geometric_sign_matches,
        "geometric_sign_inverse_matches": geometric_sign_inverse_matches,
        "interpretation": interpretation,
    }


def _repeat_consistency(model: YOLO, image_path: Path, device: str, repeat_runs: int) -> dict[str, Any]:
    depth_maps: list[np.ndarray] = []
    for _ in range(max(2, repeat_runs)):
        _, depth_map, _ = _run_depth_once(model, image_path, device)
        _sync_device(device)
        depth_maps.append(depth_map)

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
    maps: list[np.ndarray] = []
    global_medians: list[float] = []
    global_p95: list[float] = []

    for frame_path in sequence:
        _, depth_map, _ = _run_depth_once(model, frame_path, device)
        _sync_device(device)
        maps.append(depth_map)
        finite = depth_map[np.isfinite(depth_map)]
        global_medians.append(float(np.median(finite)))
        global_p95.append(float(np.percentile(finite, 95)))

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
                "model_depth_median": item.model_depth_median,
                "geometric_depth": item.geometric_depth,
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

    depth_obj, sample_depth, actual_device, inference_fallback_reason = _run_depth_with_fallback(
        depth_model,
        sample_path,
        resolved_device,
    )
    _sync_device(actual_device)

    depth_raw_npy = output_dir / "sample_depth_raw.npy"
    np.save(depth_raw_npy, sample_depth)
    heatmap_path = output_dir / "sample_depth_heatmap.png"
    heatmap_norm = _save_heatmap(sample_depth, heatmap_path)

    output_structure = {
        "results_depth_python_type": type(depth_obj).__name__,
        "results_depth_torch_dtype": str(depth_obj.dtype) if isinstance(depth_obj, torch.Tensor) else None,
        "results_depth_torch_device": str(depth_obj.device) if isinstance(depth_obj, torch.Tensor) else None,
        "results_depth_shape": list(sample_depth.shape),
        "results_depth_ndim": int(sample_depth.ndim),
        "requested_device": requested_device,
        "resolved_device": resolved_device,
        "actual_inference_device": actual_device,
        "resolve_fallback_reason": resolve_fallback_reason,
        "inference_fallback_reason": inference_fallback_reason,
    }

    cpu_benchmark = _benchmark_latency(depth_model, sample_path, "cpu", args.warmup_runs, args.measured_runs)
    mps_benchmark = None
    if _is_mps_available():
        mps_benchmark = _benchmark_latency(depth_model, sample_path, "mps", args.warmup_runs, args.measured_runs)

    repeat_consistency = _repeat_consistency(depth_model, sample_path, actual_device, args.repeat_runs)
    temporal = _temporal_stability(depth_model, sequence_paths, actual_device)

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