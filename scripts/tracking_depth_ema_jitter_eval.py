from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.dashboard import tracking_loop
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.perception.tracking_types import GroundPosition, RadarTrackSnapshot


@dataclass(frozen=True)
class _SeriesRun:
    ground_z: list[float]
    mean_compute_cost_ms: float
    update_rate_hz: float


def _build_depth_measurement(*, value: float, timestamp: float) -> dict:
    return {
        "value": float(value),
        "provenance": "yolo26n-depth",
        "frame_reference": f"frame-{int(timestamp * 1_000_000)}",
        "frame_timestamp": float(timestamp),
        "produced_at": float(timestamp) + 0.01,
        "freshness_seconds": 0.05,
        "device": "mps",
        "requested_device": "mps",
        "device_fallback_reason": None,
        "inference_latency_ms": 40.0,
        "finite_ratio": 1.0,
        "positive_ratio": 1.0,
        "quality_flags": [],
    }


def _build_snapshot(*, track_id: str, model_depth: dict) -> RadarTrackSnapshot:
    return RadarTrackSnapshot(
        track_id=track_id,
        timestamp=0.0,
        pixel_position=None,
        ground_position=GroundPosition(x=1.0, z=2.0),
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        quality_flags=[],
        confidence=0.9,
        relative_depth=None,
        model_depth=model_depth,
    )


def _build_candidate(*, track_id: str, model_depth: dict) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id=f"det-{track_id}",
        timestamp=0.0,
        yolo_track_id=track_id,
        label="person",
        detection_confidence=0.9,
        pixel_bbox=BoundingBox(x1=10.0, y1=20.0, x2=50.0, y2=80.0),
        pixel_center_x=30.0,
        pixel_center_y=80.0,
        relative_depth=None,
        ground_x=1.0,
        ground_z=2.0,
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        motion_history=[],
        model_depth=model_depth,
    )


def _build_detection(*, track_id: str, model_depth: dict) -> dict:
    return {
        "id": int(track_id),
        "label": "person",
        "confidence": 0.9,
        "x": 100.0,
        "y": 200.0,
        "relative_depth": None,
        "model_depth": model_depth,
        "position_kind": "relative_ground_estimate",
        "ground_coordinate_unit": "relative_units",
        "position_frame": "relative_ground_estimate",
    }


def _run_series(*, values: list[float], target_hz: float) -> _SeriesRun:
    state = SharedDashboardState()
    dt = 1.0 / target_hz
    ground_z_values: list[float] = []
    per_frame_cost_ms: list[float] = []
    fresh_count = 0

    for index, value in enumerate(values):
        timestamp = 1000.0 + index * dt
        model_depth = _build_depth_measurement(value=float(value), timestamp=timestamp)
        tracks = {"1": _build_snapshot(track_id="1", model_depth=model_depth)}
        candidates = [_build_candidate(track_id="1", model_depth=model_depth)]
        detections = [_build_detection(track_id="1", model_depth=model_depth)]

        start = time.perf_counter()
        tracking_loop._apply_per_track_model_depth_sample_and_hold(
            state=state,
            tracks=tracks,
            tracking_candidates=candidates,
            detections_for_file=detections,
            frame_timestamp=timestamp,
            max_ground_z=10.0,
            model_depth_display_max=8.0,
        )
        per_frame_cost_ms.append((time.perf_counter() - start) * 1000.0)

        track_output = tracks["1"]
        ground_z_values.append(float(track_output.ground_position.z))
        if track_output.model_depth.get("tracking_depth_state") == "fresh":
            fresh_count += 1

    elapsed_seconds = max(1e-6, dt * max(0, len(values) - 1))
    return _SeriesRun(
        ground_z=ground_z_values,
        mean_compute_cost_ms=(sum(per_frame_cost_ms) / max(1, len(per_frame_cost_ms))),
        update_rate_hz=(fresh_count / elapsed_seconds),
    )


def _variance_and_rms(values: list[float]) -> tuple[float, float]:
    mean_value = statistics.fmean(values)
    variance = statistics.fmean((value - mean_value) ** 2 for value in values)
    return variance, math.sqrt(variance)


def _max_frame_displacement(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return max(abs(values[index] - values[index - 1]) for index in range(1, len(values)))


def _response_delay_seconds(*, values: list[float], target_hz: float, low_value: float, high_value: float) -> float | None:
    if not values:
        return None
    step_index = len(values) // 2
    threshold = low_value + 0.9 * (high_value - low_value)
    for index in range(step_index, len(values)):
        if values[index] >= threshold:
            return (index - step_index) / target_hz
    return None


def run_benchmark(*, seed: int, samples: int, target_hz: float, noise_sigma: float, ema_alpha: float) -> dict:
    random.seed(seed)

    stationary_values = [4.0 + random.gauss(0.0, noise_sigma) for _ in range(samples)]
    step_values = [3.0] * (samples // 2) + [6.0] * (samples - (samples // 2))

    with (
        patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_ENABLED", True),
        patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_TARGET_HZ", float(target_hz)),
    ):
        with patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_EMA_ALPHA", 1.0):
            raw_stationary = _run_series(values=stationary_values, target_hz=target_hz)
            raw_step = _run_series(values=step_values, target_hz=target_hz)

        with patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_EMA_ALPHA", float(ema_alpha)):
            ema_stationary = _run_series(values=stationary_values, target_hz=target_hz)
            ema_step = _run_series(values=step_values, target_hz=target_hz)

    raw_variance, raw_rms = _variance_and_rms(raw_stationary.ground_z)
    ema_variance, ema_rms = _variance_and_rms(ema_stationary.ground_z)

    raw_delay = _response_delay_seconds(
        values=raw_step.ground_z,
        target_hz=target_hz,
        low_value=3.0,
        high_value=6.0,
    )
    ema_delay = _response_delay_seconds(
        values=ema_step.ground_z,
        target_hz=target_hz,
        low_value=3.0,
        high_value=6.0,
    )

    return {
        "schema_version": "1.0",
        "settings": {
            "seed": int(seed),
            "samples": int(samples),
            "target_hz": float(target_hz),
            "noise_sigma": float(noise_sigma),
            "ema_alpha": float(ema_alpha),
        },
        "stationary_noise_metrics": {
            "variance_before": float(raw_variance),
            "variance_after": float(ema_variance),
            "variance_reduction_pct": float((1.0 - (ema_variance / raw_variance)) * 100.0) if raw_variance > 0 else None,
            "rms_jitter_before": float(raw_rms),
            "rms_jitter_after": float(ema_rms),
            "rms_jitter_reduction_pct": float((1.0 - (ema_rms / raw_rms)) * 100.0) if raw_rms > 0 else None,
            "max_frame_displacement_before": float(_max_frame_displacement(raw_stationary.ground_z)),
            "max_frame_displacement_after": float(_max_frame_displacement(ema_stationary.ground_z)),
        },
        "response_metrics": {
            "step_response_delay_before_s": raw_delay,
            "step_response_delay_after_s": ema_delay,
            "step_response_delay_delta_s": (None if raw_delay is None or ema_delay is None else float(ema_delay - raw_delay)),
        },
        "runtime_metrics": {
            "mean_compute_cost_before_ms": float(raw_stationary.mean_compute_cost_ms),
            "mean_compute_cost_after_ms": float(ema_stationary.mean_compute_cost_ms),
            "mean_compute_cost_delta_ms": float(ema_stationary.mean_compute_cost_ms - raw_stationary.mean_compute_cost_ms),
            "update_rate_before_hz": float(raw_stationary.update_rate_hz),
            "update_rate_after_hz": float(ema_stationary.update_rate_hz),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate tracking depth EMA jitter stabilization metrics.")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--target-hz", type=float, default=5.0)
    parser.add_argument("--noise-sigma", type=float, default=0.3)
    parser.add_argument("--ema-alpha", type=float, default=0.2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    payload = run_benchmark(
        seed=int(args.seed),
        samples=max(8, int(args.samples)),
        target_hz=max(0.1, float(args.target_hz)),
        noise_sigma=max(0.0, float(args.noise_sigma)),
        ema_alpha=max(0.001, min(1.0, float(args.ema_alpha))),
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
