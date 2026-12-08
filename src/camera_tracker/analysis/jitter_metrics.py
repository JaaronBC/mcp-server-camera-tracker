from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Iterable, Sequence
from typing import Any


def _safe_float(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def split_contiguous_intervals(
    rows: Sequence[dict[str, Any]],
    *,
    time_getter: Callable[[dict[str, Any]], float | None],
    state_getter: Callable[[dict[str, Any]], str],
    continuity_break: Callable[[dict[str, Any], dict[str, Any]], bool],
    min_length: int = 2,
) -> list[list[dict[str, Any]]]:
    if not rows:
        return []
    intervals: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = [rows[0]]

    for row in rows[1:]:
        previous = current[-1]
        previous_time = time_getter(previous)
        current_time = time_getter(row)
        previous_state = state_getter(previous)
        current_state = state_getter(row)
        should_break = (
            previous_time is None
            or current_time is None
            or current_time <= previous_time
            or previous_state != current_state
            or continuity_break(previous, row)
        )
        if should_break:
            if len(current) >= min_length:
                intervals.append(current)
            current = [row]
            continue
        current.append(row)

    if len(current) >= min_length:
        intervals.append(current)
    return intervals


def interval_residual_metrics(values: Iterable[float]) -> dict[str, float | int | None]:
    sequence = [float(value) for value in values if math.isfinite(float(value))]
    if not sequence:
        return {
            "count": 0,
            "mean": None,
            "within_variance": None,
            "within_rms": None,
            "max_consecutive_displacement": None,
            "peak_to_peak": None,
        }

    if len(sequence) == 1:
        return {
            "count": 1,
            "mean": sequence[0],
            "within_variance": 0.0,
            "within_rms": 0.0,
            "max_consecutive_displacement": 0.0,
            "peak_to_peak": 0.0,
        }

    mean_value = statistics.fmean(sequence)
    residuals = [value - mean_value for value in sequence]
    variance = statistics.fmean(residual * residual for residual in residuals)
    max_consecutive = max(abs(sequence[index] - sequence[index - 1]) for index in range(1, len(sequence)))
    return {
        "count": len(sequence),
        "mean": float(mean_value),
        "within_variance": float(variance),
        "within_rms": float(math.sqrt(variance)),
        "max_consecutive_displacement": float(max_consecutive),
        "peak_to_peak": float(max(sequence) - min(sequence)),
    }


def aggregate_within_interval_metrics(
    interval_values: Sequence[Sequence[float]],
) -> dict[str, Any]:
    per_interval: list[dict[str, float | int | None]] = []
    total_samples = 0
    weighted_squared_residual_sum = 0.0
    weighted_max_displacement_sum = 0.0
    weighted_peak_to_peak_sum = 0.0
    max_consecutive_overall: float | None = None
    peak_to_peak_overall: float | None = None

    for values in interval_values:
        metrics = interval_residual_metrics(values)
        count = int(metrics["count"] or 0)
        if count <= 0:
            continue
        per_interval.append(metrics)
        total_samples += count

        variance = metrics["within_variance"]
        if isinstance(variance, (int, float)):
            weighted_squared_residual_sum += float(variance) * count

        max_displacement = metrics["max_consecutive_displacement"]
        if isinstance(max_displacement, (int, float)):
            weighted_max_displacement_sum += float(max_displacement) * count
            max_consecutive_overall = (
                float(max_displacement)
                if max_consecutive_overall is None
                else max(max_consecutive_overall, float(max_displacement))
            )

        peak_to_peak = metrics["peak_to_peak"]
        if isinstance(peak_to_peak, (int, float)):
            weighted_peak_to_peak_sum += float(peak_to_peak) * count
            peak_to_peak_overall = (
                float(peak_to_peak)
                if peak_to_peak_overall is None
                else max(peak_to_peak_overall, float(peak_to_peak))
            )

    if total_samples <= 0:
        aggregate = {
            "samples": 0,
            "intervals": 0,
            "within_variance_weighted": None,
            "within_rms_weighted": None,
            "max_consecutive_displacement_weighted": None,
            "max_consecutive_displacement_overall": None,
            "peak_to_peak_weighted": None,
            "peak_to_peak_overall": None,
        }
    else:
        weighted_variance = weighted_squared_residual_sum / total_samples
        aggregate = {
            "samples": total_samples,
            "intervals": len(per_interval),
            "within_variance_weighted": float(weighted_variance),
            "within_rms_weighted": float(math.sqrt(max(0.0, weighted_variance))),
            "max_consecutive_displacement_weighted": float(weighted_max_displacement_sum / total_samples),
            "max_consecutive_displacement_overall": max_consecutive_overall,
            "peak_to_peak_weighted": float(weighted_peak_to_peak_sum / total_samples),
            "peak_to_peak_overall": peak_to_peak_overall,
        }

    return {
        "aggregate": aggregate,
        "per_interval": per_interval,
    }
