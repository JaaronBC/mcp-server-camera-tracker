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
    label: str
    model_depth_value: float | None
    model_depth_measurement: dict[str, Any]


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
    parser.add_argument("--display-max-depth", type=float, default=8.0)
    parser.add_argument("--max-freshness-seconds", type=float, default=2.0)
    parser.add_argument("--synthetic-fixtures-json", type=str, default=None)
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
        return "ModelDepth(model_native_unvalidated): Unavailable"
    return f"ModelDepth(model_native_unvalidated): {float(value):.5f} native_unverified_units"


def _build_model_depth_measurement_contract(
    *,
    value: float | None,
    provenance: str | None,
    freshness_seconds: float | None,
    quality_flags: list[str] | None,
    max_freshness_seconds: float,
    display_max_depth: float,
    reason: str | None = None,
) -> dict[str, Any]:
    flags = [str(flag) for flag in (quality_flags or []) if isinstance(flag, str) and flag.strip()]
    bounded_max_freshness = max(0.001, float(max_freshness_seconds))
    bounded_display_max = max(0.001, float(display_max_depth))

    stale = (
        isinstance(freshness_seconds, (int, float))
        and math.isfinite(float(freshness_seconds))
        and float(freshness_seconds) > bounded_max_freshness
    )
    finite_value = (
        float(value)
        if isinstance(value, (int, float)) and math.isfinite(float(value))
        else None
    )
    available = finite_value is not None and not stale
    out_of_range = bool(available and finite_value is not None and finite_value > bounded_display_max)

    unavailable_reason = reason
    if not available:
        if stale:
            unavailable_reason = "model_depth_stale"
        elif unavailable_reason is None:
            unavailable_reason = "sample_unavailable"

    return {
        "source": "model_inference_only",
        "units": "model_native_unvalidated_units",
        "available": bool(available),
        "value": (finite_value if available else None),
        "raw_value": finite_value,
        "provenance": (
            str(provenance)
            if isinstance(provenance, str) and provenance.strip()
            else None
        ),
        "freshness_seconds": (
            float(freshness_seconds)
            if isinstance(freshness_seconds, (int, float)) and math.isfinite(float(freshness_seconds))
            else None
        ),
        "quality_flags": flags,
        "reason": unavailable_reason,
        "out_of_range": out_of_range,
    }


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
    for frame_path in frames[: max(1, scan_limit)]:
        result = detector.predict(source=str(frame_path), conf=det_conf, classes=[0], verbose=False, device="cpu")[0]
        boxes = result.boxes
        if boxes is None or boxes.xyxy is None or len(boxes) == 0:
            continue

        coords = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        person_boxes: list[tuple[float, float, float, float, float, int]] = []
        for xyxy, confidence, class_id in zip(coords, confs, classes):
            x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
            person_boxes.append((x1, y1, x2, y2, float(confidence), int(class_id)))
        if person_boxes:
            return frame_path, person_boxes

    if not frames:
        raise RuntimeError("no_frames_available")
    else:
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
    model_measurement: Any,
    det_conf: float,
    *,
    max_freshness_seconds: float,
    display_max_depth: float,
) -> list[DetectionSample]:
    result = detector.predict(source=str(image_path), conf=det_conf, classes=[0], verbose=False, device="cpu")[0]
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return []

    coords = boxes.xyxy.detach().cpu().numpy()
    confs = boxes.conf.detach().cpu().numpy()
    classes = boxes.cls.detach().cpu().numpy().astype(int)
    samples: list[DetectionSample] = []
    freshness_seconds = (
        max(0.0, time.time() - float(model_measurement.produced_at))
        if model_measurement is not None and hasattr(model_measurement, "produced_at")
        else None
    )
    provenance = (
        str(model_measurement.provenance)
        if model_measurement is not None and hasattr(model_measurement, "provenance")
        else None
    )
    quality_flags = (
        list(model_measurement.quality_flags)
        if model_measurement is not None and hasattr(model_measurement, "quality_flags")
        else []
    )

    for idx, (xyxy, conf_value, cls_value) in enumerate(zip(coords, confs, classes)):
        x1, y1, x2, y2 = [float(v) for v in xyxy.tolist()]
        if max(0.0, x2 - x1) * max(0.0, y2 - y1) <= 0.0:
            continue
        median_depth = _median_depth_interior(depth_map, (x1, y1, x2, y2))
        contract = _build_model_depth_measurement_contract(
            value=median_depth,
            provenance=provenance,
            freshness_seconds=freshness_seconds,
            quality_flags=quality_flags,
            max_freshness_seconds=max_freshness_seconds,
            display_max_depth=display_max_depth,
            reason=("sample_unavailable" if median_depth is None else None),
        )
        samples.append(
            DetectionSample(
                index=idx,
                xyxy=(x1, y1, x2, y2),
                confidence=float(conf_value),
                class_id=int(cls_value),
                label=f"ref-{idx}",
                model_depth_value=(None if not contract["available"] else float(contract["value"])),
                model_depth_measurement=contract,
            )
        )
    return samples


def _parse_synthetic_fixtures(raw_json: str | None) -> list[dict[str, Any]]:
    if raw_json is None:
        return []
    value = raw_json.strip()
    if not value:
        return []
    try:
        payload = json.loads(value)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _build_spatial_graph_entries(
    samples: list[DetectionSample],
    *,
    synthetic_fixtures: list[dict[str, Any]] | None,
    display_max_depth: float,
    max_freshness_seconds: float,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    bounded_max = max(0.001, float(display_max_depth))

    for sample in samples:
        contract = dict(sample.model_depth_measurement)
        raw_value = contract.get("raw_value")
        plotted_depth = None
        if isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)):
            plotted_depth = min(float(raw_value), bounded_max)
        entries.append(
            {
                "label": sample.label,
                "kind": "reference",
                "measurement": contract,
                "plotted_depth": plotted_depth,
            }
        )

    if isinstance(synthetic_fixtures, list):
        for index, fixture in enumerate(synthetic_fixtures):
            label = fixture.get("label")
            fixture_label = str(label).strip() if isinstance(label, str) and label.strip() else f"fixture-{index + 1}"
            fixture_value = fixture.get("value")
            fixture_freshness = fixture.get("freshness_seconds")
            fixture_provenance = fixture.get("provenance")
            fixture_quality_flags = fixture.get("quality_flags")
            contract = _build_model_depth_measurement_contract(
                value=(float(fixture_value) if isinstance(fixture_value, (int, float)) and math.isfinite(float(fixture_value)) else None),
                provenance=(str(fixture_provenance) if isinstance(fixture_provenance, str) else "synthetic_fixture"),
                freshness_seconds=(float(fixture_freshness) if isinstance(fixture_freshness, (int, float)) and math.isfinite(float(fixture_freshness)) else None),
                quality_flags=(list(fixture_quality_flags) if isinstance(fixture_quality_flags, list) else []),
                max_freshness_seconds=max_freshness_seconds,
                display_max_depth=display_max_depth,
                reason="synthetic_fixture_unavailable" if fixture_value is None else None,
            )
            raw_value = contract.get("raw_value")
            plotted_depth = None
            if isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)):
                plotted_depth = min(float(raw_value), bounded_max)
            entries.append(
                {
                    "label": fixture_label,
                    "kind": "synthetic",
                    "measurement": contract,
                    "plotted_depth": plotted_depth,
                }
            )

    return entries


def _render_spatial_depth_graph(
    *,
    image_path: Path,
    samples: list[DetectionSample],
    synthetic_fixtures: list[dict[str, Any]],
    display_max_depth: float,
    max_freshness_seconds: float,
    out_path: Path,
) -> None:
    image = _read_image(image_path)
    bounded_max = max(0.001, float(display_max_depth))

    entries = _build_spatial_graph_entries(
        samples,
        synthetic_fixtures=synthetic_fixtures,
        display_max_depth=bounded_max,
        max_freshness_seconds=max_freshness_seconds,
    )

    graph_w = 540
    graph_h = image.shape[0]
    graph = np.zeros((graph_h, graph_w, 3), dtype=np.uint8)
    graph[:] = (18, 20, 26)
    axis_left, axis_right = 60, graph_w - 28
    axis_top, axis_bottom = 60, graph_h - 80
    cv2.rectangle(graph, (8, 8), (graph_w - 8, graph_h - 8), (90, 90, 90), 1)
    cv2.line(graph, (axis_left, axis_top), (axis_left, axis_bottom), (130, 130, 130), 1)
    cv2.line(graph, (axis_left, axis_bottom), (axis_right, axis_bottom), (130, 130, 130), 1)
    cv2.putText(graph, "Model-only Spatial Depth Graph", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(graph, f"depth axis: model_native_unvalidated_units (max={bounded_max:.3f})", (20, graph_h - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(graph, "coordinates are unvalidated demonstration units", (20, graph_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 185, 255), 1, cv2.LINE_AA)

    total = max(1, len(entries))
    avail = 0
    stale = 0
    out_of_range = 0
    for idx, entry in enumerate(entries):
        measurement = entry["measurement"]
        available = bool(measurement.get("available", False))
        reason = measurement.get("reason")
        oob = bool(measurement.get("out_of_range", False))
        if available:
            avail += 1
        if reason == "model_depth_stale":
            stale += 1
        if oob:
            out_of_range += 1

        x = axis_left + int(round((idx + 1) * (axis_right - axis_left) / (total + 1)))
        plotted_depth = entry.get("plotted_depth")
        if isinstance(plotted_depth, (int, float)) and math.isfinite(float(plotted_depth)):
            normalized = max(0.0, min(float(plotted_depth) / bounded_max, 1.0))
            y = axis_bottom - int(round(normalized * (axis_bottom - axis_top)))
            color = (0, 200, 255) if oob else (80, 235, 90)
        else:
            y = axis_bottom
            color = (70, 70, 255)

        if entry["kind"] == "synthetic":
            cv2.rectangle(graph, (x - 5, y - 5), (x + 5, y + 5), color, 1)
        else:
            cv2.circle(graph, (x, y), 5, color, 1)

        if not available:
            cv2.line(graph, (x - 4, y - 4), (x + 4, y + 4), color, 1)
            cv2.line(graph, (x - 4, y + 4), (x + 4, y - 4), color, 1)
        if oob:
            cv2.putText(graph, "^", (x - 3, max(axis_top + 14, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)

        cv2.putText(graph, str(entry["label"]), (x - 24, axis_bottom + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (215, 215, 215), 1, cv2.LINE_AA)
    for sample in samples:
        x1, y1, x2, y2 = sample.xyxy
        top_left = (int(round(x1)), int(round(y1)))
        bottom_right = (int(round(x2)), int(round(y2)))
        cv2.rectangle(image, top_left, bottom_right, (0, 255, 255), 2)

        text_y = max(12, int(round(y1)) - 8)
        cv2.putText(
            image,
            f"track_candidate:{sample.index} conf={sample.confidence:.2f}",
            (top_left[0], text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        measurement = sample.model_depth_measurement
        model_text = (
            _format_model_depth_display(measurement.get("value"))
            if bool(measurement.get("available", False))
            else f"ModelDepth(model_native_unvalidated): Unavailable ({measurement.get('reason')})"
        )
        cv2.putText(image, model_text, (top_left[0], text_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 210, 80), 1, cv2.LINE_AA)

    cv2.putText(
        graph,
        f"available={avail}/{len(entries)} stale={stale} out_of_range={out_of_range}",
        (20, graph_h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )
    combined = cv2.hconcat([image, graph])
    cv2.imwrite(str(out_path), combined)


def _repeat_consistency(model_path: Path, image_path: Path, device: str, repeat_runs: int) -> dict[str, Any]:
    runtime = _build_model_depth_runtime(
        enabled=True,
        model_path=model_path,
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


def _temporal_stability(model_path: Path, sequence: list[Path], device: str) -> dict[str, Any]:
    runtime = _build_model_depth_runtime(
        enabled=True,
        model_path=model_path,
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
                "label": item.label,
                "coordinate_frame": "pixel_bbox_xyxy",
                "model_measurement_source": "model_inference_only",
                "model_depth_value": item.model_depth_value,
                "model_depth_measurement": dict(item.model_depth_measurement),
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

    requested_device = str(args.device).strip().lower() or "auto"
    resolved_device, resolve_fallback_reason = _resolve_inference_device(requested_device)
    synthetic_fixtures = _parse_synthetic_fixtures(args.synthetic_fixtures_json)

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

        repeat_consistency = _repeat_consistency(depth_model_path, sample_path, actual_device, args.repeat_runs)
        temporal = _temporal_stability(depth_model_path, sequence_paths, actual_device)
    finally:
        depth_runtime.shutdown()

    depth_raw_npy = output_dir / "sample_depth_raw.npy"
    np.save(depth_raw_npy, sample_depth)

    detection_samples = _build_detection_samples(
        detector,
        sample_path,
        sample_depth,
        sample_measurement,
        args.det_conf,
        max_freshness_seconds=args.max_freshness_seconds,
        display_max_depth=args.display_max_depth,
    )
    spatial_graph_path = output_dir / "sample_spatial_depth_graph.jpg"
    _render_spatial_depth_graph(
        image_path=sample_path,
        samples=detection_samples,
        synthetic_fixtures=synthetic_fixtures,
        display_max_depth=args.display_max_depth,
        max_freshness_seconds=args.max_freshness_seconds,
        out_path=spatial_graph_path,
    )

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
            "model_depth_availability": {
                "available": sample_measurement is not None,
                "reason": sample_measurement_meta.get("reason") if isinstance(sample_measurement_meta, dict) else None,
                "display_if_missing": "ModelDepth(model_native_unvalidated): Unavailable",
                "native_unit_representation": "native_unverified_units",
                "measurement_source": "model_inference_only",
            },
            "display_max_depth": float(max(0.001, args.display_max_depth)),
            "max_freshness_seconds": float(max(0.001, args.max_freshness_seconds)),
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
            "fallback_report": (
                "cpu_fallback_applied"
                if bool(
                    (isinstance(resolve_fallback_reason, str) and resolve_fallback_reason)
                    or (isinstance(inference_fallback_reason, str) and inference_fallback_reason)
                )
                else "no_fallback"
            ),
        },
        "consistency": {
            "repeat_identical_frame": repeat_consistency,
            "temporal_sequence": temporal,
        },
        "object_level_depth_sampling": {
            "detections": _serialize_detection_samples(detection_samples),
            "synthetic_fixtures": synthetic_fixtures,
        },
        "artifacts": {
            "sample_original_image": str(original_image_out),
            "sample_depth_raw_npy": str(depth_raw_npy),
            "sample_spatial_depth_graph": str(spatial_graph_path),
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
        "spatial_graph_artifact": report["artifacts"].get("sample_spatial_depth_graph"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()