from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import threading
import time
from typing import Any, Callable

import numpy as np
import torch
from ultralytics import YOLO


@dataclass(slots=True)
class ModelDepthFrameMeasurement:
    frame_reference: str
    frame_timestamp: float
    produced_at: float
    inference_latency_ms: float
    depth_map: np.ndarray
    provenance: str
    device: str
    finite_ratio: float
    positive_ratio: float
    quality_flags: list[str]
    requested_device: str | None = None
    device_fallback_reason: str | None = None
    detection_snapshots: list[dict[str, Any]] = field(default_factory=list)
    historical_depth_samples: list[dict[str, Any]] = field(default_factory=list)


def _mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    if backend is None:
        return False
    return bool(backend.is_built() and backend.is_available())


def _synchronize_device(device: str) -> None:
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and _mps_available():
        torch.mps.synchronize()


def resolve_model_depth_device(device_preference: str) -> str:
    normalized = str(device_preference).strip().lower()
    if normalized in {"mps", "cpu"}:
        if normalized == "mps" and _mps_available():
            return "mps"
        if normalized == "cpu":
            return "cpu"
    return "mps" if _mps_available() else "cpu"


def infer_depth_output_device(depth_output: Any) -> str | None:
    candidate = depth_output
    if not isinstance(candidate, torch.Tensor) and hasattr(candidate, "data"):
        candidate = getattr(candidate, "data")
    if isinstance(candidate, torch.Tensor):
        return str(candidate.device.type).lower()
    return None


def extract_depth_map_array(depth_output: Any) -> np.ndarray:
    candidate = depth_output
    if not isinstance(candidate, (np.ndarray, torch.Tensor)) and hasattr(candidate, "data"):
        candidate = getattr(candidate, "data")

    if isinstance(candidate, torch.Tensor):
        array = candidate.detach().cpu().numpy()
    elif isinstance(candidate, np.ndarray):
        array = candidate
    else:
        raise TypeError(f"Unsupported model depth output type: {type(depth_output).__name__}")

    if array.ndim == 3 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Expected depth map with ndim=2, got ndim={array.ndim}")
    return array.astype(np.float32, copy=False)


def sample_model_depth_median_from_bbox(
    depth_map: np.ndarray,
    *,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    margin_ratio: float,
) -> float | None:
    if depth_map.ndim != 2:
        return None

    map_h, map_w = depth_map.shape
    box_w = max(1.0, float(x2) - float(x1))
    box_h = max(1.0, float(y2) - float(y1))

    margin_x = box_w * max(0.0, min(margin_ratio, 0.45))
    margin_y = box_h * max(0.0, min(margin_ratio, 0.45))

    ix1 = int(max(0, min(map_w - 1, x1 + margin_x)))
    iy1 = int(max(0, min(map_h - 1, y1 + margin_y)))
    ix2 = int(max(ix1 + 1, min(map_w, x2 - margin_x)))
    iy2 = int(max(iy1 + 1, min(map_h, y2 - margin_y)))

    patch = depth_map[iy1:iy2, ix1:ix2]
    if patch.size == 0:
        return None
    finite_patch = patch[np.isfinite(patch)]
    if finite_patch.size == 0:
        return None

    return float(np.median(finite_patch))


class ModelDepthRuntime:
    def __init__(
        self,
        *,
        enabled: bool,
        model_path: Path,
        target_hz: float,
        max_frame_age_seconds: float,
        min_finite_ratio: float,
        min_positive_ratio: float,
        device_preference: str,
        infer_fn: Callable[[np.ndarray, str], Any] | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.model_path = model_path
        self.target_hz = max(0.1, float(target_hz))
        self.interval_seconds = 1.0 / self.target_hz
        self.max_frame_age_seconds = max(0.01, float(max_frame_age_seconds))
        self.min_finite_ratio = max(0.0, min(1.0, float(min_finite_ratio)))
        self.min_positive_ratio = max(0.0, min(1.0, float(min_positive_ratio)))
        self.requested_device = resolve_model_depth_device(device_preference)
        self.device = self.requested_device
        self._provenance = self.model_path.stem or "model-depth"

        self._lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None
        self._pending_future: Future | None = None
        self._pending_frame_reference: str | None = None
        self._pending_frame_timestamp: float | None = None
        self._pending_detection_snapshots: list[dict[str, Any]] = []
        self._last_submission_time: float = 0.0
        self._latest_measurements: dict[str, ModelDepthFrameMeasurement] = {}
        self._counters: dict[str, int] = {
            "submit_attempted": 0,
            "submit_accepted": 0,
            "submit_busy": 0,
            "submit_throttled": 0,
            "completion_success": 0,
            "completion_error": 0,
            "pop_exact": 0,
            "pop_historical": 0,
            "pop_unavailable": 0,
            "pop_stale": 0,
            "pop_invalid_finite": 0,
            "pop_invalid_positive": 0,
        }

        self._infer_fn = infer_fn
        self._model: YOLO | None = None

        if not self.enabled:
            return

        if self._infer_fn is None:
            if not self.model_path.exists():
                self.enabled = False
                return
            self._model = YOLO(str(self.model_path))
            self._infer_fn = self._run_model_inference

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-depth")

    def _run_model_inference(self, frame: np.ndarray, device: str) -> Any:
        assert self._model is not None
        result = self._model.predict(source=frame, device=device, verbose=False)[0]
        return getattr(result, "depth", None)

    def _collect_completed(self) -> None:
        if not self.enabled:
            return

        pending = self._pending_future
        if pending is None or not pending.done():
            return

        frame_reference = self._pending_frame_reference
        frame_timestamp = self._pending_frame_timestamp
        detection_snapshots = list(self._pending_detection_snapshots)
        self._pending_future = None
        self._pending_frame_reference = None
        self._pending_frame_timestamp = None
        self._pending_detection_snapshots = []

        if frame_reference is None or frame_timestamp is None:
            return

        produced_at = time.time()
        try:
            payload = pending.result()
            depth_map = extract_depth_map_array(payload["depth_output"])
            latency_ms = float(payload["latency_ms"])
            requested_device = str(payload.get("requested_device") or self.requested_device)
            inference_device = str(payload.get("actual_device") or requested_device)
            fallback_reason = payload.get("fallback_reason")

            finite_ratio = float(np.mean(np.isfinite(depth_map)))
            positive_ratio = float(np.mean(depth_map > 0.0))

            quality_flags: list[str] = []
            if finite_ratio < self.min_finite_ratio:
                quality_flags.append("model_depth_low_finite_ratio")
            if positive_ratio < self.min_positive_ratio:
                quality_flags.append("model_depth_low_positive_ratio")
            if isinstance(fallback_reason, str) and fallback_reason:
                quality_flags.append("model_depth_device_fallback_cpu")
            if requested_device != inference_device:
                quality_flags.append("model_depth_device_mismatch")

            measurement = ModelDepthFrameMeasurement(
                frame_reference=frame_reference,
                frame_timestamp=float(frame_timestamp),
                produced_at=produced_at,
                inference_latency_ms=latency_ms,
                depth_map=depth_map,
                provenance=self._provenance,
                device=inference_device,
                finite_ratio=finite_ratio,
                positive_ratio=positive_ratio,
                quality_flags=quality_flags,
                requested_device=requested_device,
                device_fallback_reason=(str(fallback_reason) if isinstance(fallback_reason, str) and fallback_reason else None),
                detection_snapshots=detection_snapshots,
                historical_depth_samples=self._extract_historical_depth_samples(
                    depth_map=depth_map,
                    detection_snapshots=detection_snapshots,
                    source_frame_reference=frame_reference,
                    source_frame_timestamp=float(frame_timestamp),
                    produced_at=produced_at,
                    inference_latency_ms=latency_ms,
                    provenance=self._provenance,
                    inference_device=inference_device,
                ),
            )
            self._latest_measurements[frame_reference] = measurement
            self._counters["completion_success"] += 1
            if len(self._latest_measurements) > 4:
                oldest_key = sorted(
                    self._latest_measurements.items(),
                    key=lambda item: item[1].frame_timestamp,
                )[0][0]
                self._latest_measurements.pop(oldest_key, None)
        except Exception:
            self._counters["completion_error"] += 1
            return

    def _normalize_detection_snapshots(self, detection_snapshots: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        if not isinstance(detection_snapshots, list):
            return []

        normalized: list[dict[str, Any]] = []
        for item in detection_snapshots[:64]:
            if not isinstance(item, dict):
                continue
            track_id = item.get("track_id")
            detection_id = item.get("detection_id")
            if not isinstance(track_id, str) or not track_id.strip():
                continue
            if not isinstance(detection_id, str) or not detection_id.strip():
                continue
            bbox = item.get("pixel_bbox")
            normalized_bbox: dict[str, float] | None = None
            if isinstance(bbox, dict):
                x1 = bbox.get("x1")
                y1 = bbox.get("y1")
                x2 = bbox.get("x2")
                y2 = bbox.get("y2")
                if all(isinstance(value, (int, float)) for value in (x1, y1, x2, y2)):
                    normalized_bbox = {
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                    }

            snapshot: dict[str, Any] = {
                "track_id": str(track_id),
                "detection_id": str(detection_id),
                "pixel_bbox": normalized_bbox,
            }
            if isinstance(item.get("timestamp"), (int, float)):
                snapshot["timestamp"] = float(item["timestamp"])
            if isinstance(item.get("detection_reference"), str) and item.get("detection_reference", "").strip():
                snapshot["detection_reference"] = str(item["detection_reference"])
            if isinstance(item.get("app_identity_id"), str) and item.get("app_identity_id", "").strip():
                snapshot["app_identity_id"] = str(item["app_identity_id"])
            normalized.append(snapshot)

        return normalized

    def _extract_historical_depth_samples(
        self,
        *,
        depth_map: np.ndarray,
        detection_snapshots: list[dict[str, Any]],
        source_frame_reference: str,
        source_frame_timestamp: float,
        produced_at: float,
        inference_latency_ms: float,
        provenance: str,
        inference_device: str,
    ) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        for snapshot in detection_snapshots:
            if not isinstance(snapshot, dict):
                continue

            source_track_id = snapshot.get("track_id")
            source_detection_id = snapshot.get("detection_id")
            bbox = snapshot.get("pixel_bbox")

            if not isinstance(source_track_id, str) or not source_track_id.strip():
                continue
            if not isinstance(source_detection_id, str) or not source_detection_id.strip():
                continue
            if not isinstance(bbox, dict):
                continue
            if not all(isinstance(bbox.get(coord), (int, float)) for coord in ("x1", "y1", "x2", "y2")):
                continue

            sampled_value = sample_model_depth_median_from_bbox(
                depth_map,
                x1=float(bbox["x1"]),
                y1=float(bbox["y1"]),
                x2=float(bbox["x2"]),
                y2=float(bbox["y2"]),
                margin_ratio=0.15,
            )
            if sampled_value is None:
                continue

            record: dict[str, Any] = {
                "value": float(sampled_value),
                "measurement_scope": "historical_source_observation",
                "source_track_id": str(source_track_id),
                "source_detection_id": str(source_detection_id),
                "source_frame_reference": source_frame_reference,
                "source_frame_timestamp": float(source_frame_timestamp),
                "produced_at": float(produced_at),
                "inference_latency_ms": float(inference_latency_ms),
                "provenance": provenance,
                "device": inference_device,
                "finite_ratio": float(np.mean(np.isfinite(depth_map))),
                "positive_ratio": float(np.mean(depth_map > 0.0)),
                "quality_flags": [],
                "pixel_bbox": {
                    "x1": float(bbox["x1"]),
                    "y1": float(bbox["y1"]),
                    "x2": float(bbox["x2"]),
                    "y2": float(bbox["y2"]),
                },
            }

            source_detection_reference = snapshot.get("detection_reference")
            if isinstance(source_detection_reference, str) and source_detection_reference.strip():
                record["source_detection_reference"] = str(source_detection_reference)

            source_app_identity_id = snapshot.get("app_identity_id")
            if isinstance(source_app_identity_id, str) and source_app_identity_id.strip():
                record["source_app_identity_id"] = str(source_app_identity_id)

            source_detection_timestamp = snapshot.get("timestamp")
            if isinstance(source_detection_timestamp, (int, float)):
                record["source_detection_timestamp"] = float(source_detection_timestamp)

            samples.append(record)

        return samples

    def _validate_measurement(
        self,
        *,
        measurement: ModelDepthFrameMeasurement,
        now: float,
    ) -> tuple[bool, dict[str, Any]]:
        freshness_seconds = now - measurement.frame_timestamp
        if freshness_seconds > self.max_frame_age_seconds:
            self._counters["pop_stale"] += 1
            return False, {
                "available": False,
                "reason": "model_depth_stale",
                "freshness_seconds": freshness_seconds,
                "measurement_frame_reference": measurement.frame_reference,
            }

        if measurement.finite_ratio < self.min_finite_ratio:
            self._counters["pop_invalid_finite"] += 1
            return False, {
                "available": False,
                "reason": "model_depth_invalid_finite_ratio",
                "finite_ratio": measurement.finite_ratio,
                "measurement_frame_reference": measurement.frame_reference,
            }

        if measurement.positive_ratio < self.min_positive_ratio:
            self._counters["pop_invalid_positive"] += 1
            return False, {
                "available": False,
                "reason": "model_depth_invalid_positive_ratio",
                "positive_ratio": measurement.positive_ratio,
                "measurement_frame_reference": measurement.frame_reference,
            }

        return True, {
            "available": True,
            "reason": None,
            "freshness_seconds": freshness_seconds,
            "measurement_frame_reference": measurement.frame_reference,
        }

    def maybe_submit_frame(
        self,
        *,
        frame_reference: str,
        frame_timestamp: float,
        frame: np.ndarray,
        detection_snapshots: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"submitted": False, "reason": "model_depth_disabled"}

        assert self._executor is not None
        assert self._infer_fn is not None

        current_time = time.time() if now is None else float(now)
        with self._lock:
            self._counters["submit_attempted"] += 1
            self._collect_completed()

            if self._pending_future is not None and not self._pending_future.done():
                self._counters["submit_busy"] += 1
                return {"submitted": False, "reason": "model_depth_busy"}

            if (current_time - self._last_submission_time) < self.interval_seconds:
                self._counters["submit_throttled"] += 1
                return {"submitted": False, "reason": "model_depth_throttled"}

            frame_copy = frame.copy()
            requested_device = self.requested_device

            def _job() -> dict[str, Any]:
                started = time.perf_counter()
                fallback_reason: str | None = None
                active_device = requested_device

                try:
                    _synchronize_device(requested_device)
                    depth_output = self._infer_fn(frame_copy, requested_device)
                except Exception:
                    if requested_device == "cpu":
                        raise
                    fallback_reason = f"{requested_device}_inference_failed"
                    active_device = "cpu"
                    _synchronize_device(active_device)
                    depth_output = self._infer_fn(frame_copy, active_device)

                _synchronize_device(active_device)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                actual_device = infer_depth_output_device(depth_output) or active_device
                if requested_device != "cpu" and actual_device == "cpu" and fallback_reason is None:
                    fallback_reason = f"{requested_device}_not_used"
                return {
                    "depth_output": depth_output,
                    "latency_ms": elapsed_ms,
                    "requested_device": requested_device,
                    "actual_device": actual_device,
                    "fallback_reason": fallback_reason,
                }

            self._pending_future = self._executor.submit(_job)
            self._pending_frame_reference = frame_reference
            self._pending_frame_timestamp = float(frame_timestamp)
            self._pending_detection_snapshots = self._normalize_detection_snapshots(detection_snapshots)
            self._last_submission_time = current_time
            self._counters["submit_accepted"] += 1

        return {"submitted": True, "reason": None}

    def pop_measurement_for_frame(
        self,
        *,
        frame_reference: str,
        now: float | None = None,
    ) -> tuple[ModelDepthFrameMeasurement | None, dict[str, Any]]:
        if not self.enabled:
            return None, {"available": False, "reason": "model_depth_disabled"}

        current_time = time.time() if now is None else float(now)
        with self._lock:
            self._collect_completed()
            measurement = self._latest_measurements.pop(frame_reference, None)

        if measurement is None:
            self._counters["pop_unavailable"] += 1
            return None, {"available": False, "reason": "model_depth_unavailable_for_frame"}

        valid, meta = self._validate_measurement(measurement=measurement, now=current_time)
        if not valid:
            return None, meta

        self._counters["pop_exact"] += 1
        return measurement, {**meta, "retrieval_mode": "exact"}

    def pop_latest_measurement(
        self,
        *,
        now: float | None = None,
    ) -> tuple[ModelDepthFrameMeasurement | None, dict[str, Any]]:
        if not self.enabled:
            return None, {"available": False, "reason": "model_depth_disabled"}

        current_time = time.time() if now is None else float(now)
        with self._lock:
            self._collect_completed()
            if not self._latest_measurements:
                self._counters["pop_unavailable"] += 1
                return None, {"available": False, "reason": "model_depth_unavailable_historical"}

            selected_key, measurement = max(
                self._latest_measurements.items(),
                key=lambda item: item[1].frame_timestamp,
            )
            self._latest_measurements.pop(selected_key, None)

        valid, meta = self._validate_measurement(measurement=measurement, now=current_time)
        if not valid:
            return None, meta

        self._counters["pop_historical"] += 1
        return measurement, {**meta, "retrieval_mode": "historical"}

    def lifecycle_counters(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counters)

    def shutdown(self) -> None:
        with self._lock:
            pending = self._pending_future
            self._pending_future = None
            self._pending_frame_reference = None
            self._pending_frame_timestamp = None
            self._pending_detection_snapshots = []
            self._latest_measurements = {}

        if pending is not None and not pending.done():
            pending.cancel()

        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
