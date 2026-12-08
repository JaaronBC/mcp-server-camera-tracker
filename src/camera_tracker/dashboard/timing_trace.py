from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import CAPTURES_DIR


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None:
        return max(minimum, int(default))
    try:
        value = int(float(raw))
    except ValueError:
        value = int(default)
    return max(minimum, value)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    ratio = max(0.0, min(1.0, percentile / 100.0))
    index = int(round((len(sorted_values) - 1) * ratio))
    return sorted_values[index]


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "median": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return {
        "count": len(values),
        "median": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "p99": _percentile(values, 99.0),
        "max": max(values),
    }


def _stall_summary(values: list[float]) -> dict[str, float | int | None]:
    over_100 = [value for value in values if value > 100.0]
    over_200 = [value for value in values if value > 200.0]
    return {
        "over_100ms_count": len(over_100),
        "over_200ms_count": len(over_200),
        "over_100ms_max": max(over_100) if over_100 else None,
        "over_200ms_max": max(over_200) if over_200 else None,
    }


def _sustained_or_intermittent(values: list[float]) -> str:
    if not values:
        return "unknown"
    over_100 = sum(1 for value in values if value > 100.0)
    ratio = over_100 / max(1, len(values))
    if over_100 == 0:
        return "none"
    if ratio >= 0.20:
        return "sustained"
    return "intermittent"


@dataclass(slots=True)
class _TraceState:
    max_samples: int
    session_started_monotonic: float
    session_started_wall: float
    frame_production_intervals_ms: list[float]
    gui_refresh_intervals_ms: list[float]
    unique_frame_presentation_intervals_ms: list[float]
    aggregate_frame_processing_ms: list[float]
    frame_read_ms: list[float]
    frame_detection_ms: list[float]
    frame_publish_ms: list[float]
    frame_publish_io_ms: list[float]
    gui_render_ms: list[float]
    gui_wait_ms: list[float]
    gui_state_lock_wait_ms: list[float]
    dashboard_event_load_ms: list[float]
    frame_produced_count: int
    gui_refresh_count: int
    unique_frame_presented_count: int
    event_load_count: int
    previous_frame_produced_monotonic: float | None
    previous_gui_refresh_monotonic: float | None
    previous_unique_frame_key: float | None
    previous_unique_frame_presented_monotonic: float | None


class _TimingTrace:
    def __init__(self) -> None:
        self._enabled = _env_flag("TRACKING_MINIMAL_TIMING_TRACE_ENABLED", default=False)
        self._max_samples = _env_int("TRACKING_MINIMAL_TIMING_TRACE_MAX_SAMPLES", 240, minimum=16)
        configured_output = os.getenv("TRACKING_MINIMAL_TIMING_TRACE_OUTPUT", "").strip()
        self._configured_output = Path(configured_output).expanduser().resolve() if configured_output else None
        self._lock = threading.Lock()
        self._state: _TraceState | None = None
        self._finalized = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def _ensure_state(self) -> _TraceState | None:
        if not self._enabled:
            return None
        if self._state is None:
            self._state = _TraceState(
                max_samples=self._max_samples,
                session_started_monotonic=time.perf_counter(),
                session_started_wall=time.time(),
                frame_production_intervals_ms=[],
                gui_refresh_intervals_ms=[],
                unique_frame_presentation_intervals_ms=[],
                aggregate_frame_processing_ms=[],
                frame_read_ms=[],
                frame_detection_ms=[],
                frame_publish_ms=[],
                frame_publish_io_ms=[],
                gui_render_ms=[],
                gui_wait_ms=[],
                gui_state_lock_wait_ms=[],
                dashboard_event_load_ms=[],
                frame_produced_count=0,
                gui_refresh_count=0,
                unique_frame_presented_count=0,
                event_load_count=0,
                previous_frame_produced_monotonic=None,
                previous_gui_refresh_monotonic=None,
                previous_unique_frame_key=None,
                previous_unique_frame_presented_monotonic=None,
            )
        return self._state

    def _append_bounded(self, values: list[float], value: float, limit: int) -> None:
        if len(values) < limit:
            values.append(value)
            return
        if values:
            values.pop(0)
        values.append(value)

    def record_frame_produced(
        self,
        *,
        produced_monotonic: float,
        aggregate_processing_ms: float,
        frame_read_ms: float,
        frame_detection_ms: float,
        frame_publish_ms: float,
        frame_publish_io_ms: float,
    ) -> None:
        if not self._enabled:
            return
        with self._lock:
            state = self._ensure_state()
            if state is None:
                return
            if isinstance(state.previous_frame_produced_monotonic, float):
                self._append_bounded(
                    state.frame_production_intervals_ms,
                    max(0.0, (produced_monotonic - state.previous_frame_produced_monotonic) * 1000.0),
                    state.max_samples,
                )
            state.previous_frame_produced_monotonic = produced_monotonic
            state.frame_produced_count += 1
            self._append_bounded(state.aggregate_frame_processing_ms, max(0.0, aggregate_processing_ms), state.max_samples)
            self._append_bounded(state.frame_read_ms, max(0.0, frame_read_ms), state.max_samples)
            self._append_bounded(state.frame_detection_ms, max(0.0, frame_detection_ms), state.max_samples)
            self._append_bounded(state.frame_publish_ms, max(0.0, frame_publish_ms), state.max_samples)
            self._append_bounded(state.frame_publish_io_ms, max(0.0, frame_publish_io_ms), state.max_samples)

    def record_dashboard_event_load_ms(self, load_ms: float) -> None:
        if not self._enabled:
            return
        with self._lock:
            state = self._ensure_state()
            if state is None:
                return
            self._append_bounded(state.dashboard_event_load_ms, max(0.0, load_ms), state.max_samples)
            state.event_load_count += 1

    def record_gui_state_lock_wait_ms(self, wait_ms: float) -> None:
        if not self._enabled:
            return
        with self._lock:
            state = self._ensure_state()
            if state is None:
                return
            self._append_bounded(state.gui_state_lock_wait_ms, max(0.0, wait_ms), state.max_samples)

    def record_gui_refresh(
        self,
        *,
        refresh_monotonic: float,
        gui_render_ms: float,
        gui_wait_ms: float,
        gui_state_lock_wait_ms: float,
        unique_frame_key: float | None,
    ) -> None:
        if not self._enabled:
            return
        with self._lock:
            state = self._ensure_state()
            if state is None:
                return
            if isinstance(state.previous_gui_refresh_monotonic, float):
                self._append_bounded(
                    state.gui_refresh_intervals_ms,
                    max(0.0, (refresh_monotonic - state.previous_gui_refresh_monotonic) * 1000.0),
                    state.max_samples,
                )
            state.previous_gui_refresh_monotonic = refresh_monotonic
            state.gui_refresh_count += 1

            self._append_bounded(state.gui_render_ms, max(0.0, gui_render_ms), state.max_samples)
            self._append_bounded(state.gui_wait_ms, max(0.0, gui_wait_ms), state.max_samples)
            self._append_bounded(state.gui_state_lock_wait_ms, max(0.0, gui_state_lock_wait_ms), state.max_samples)

            if isinstance(unique_frame_key, (int, float)):
                resolved_unique_key = float(unique_frame_key)
                if state.previous_unique_frame_key is None:
                    state.previous_unique_frame_key = resolved_unique_key
                    state.previous_unique_frame_presented_monotonic = refresh_monotonic
                    state.unique_frame_presented_count += 1
                elif resolved_unique_key != state.previous_unique_frame_key:
                    if isinstance(state.previous_unique_frame_presented_monotonic, float):
                        self._append_bounded(
                            state.unique_frame_presentation_intervals_ms,
                            max(0.0, (refresh_monotonic - state.previous_unique_frame_presented_monotonic) * 1000.0),
                            state.max_samples,
                        )
                    state.previous_unique_frame_key = resolved_unique_key
                    state.previous_unique_frame_presented_monotonic = refresh_monotonic
                    state.unique_frame_presented_count += 1

    def should_request_stop(self) -> bool:
        if not self._enabled:
            return False
        with self._lock:
            state = self._ensure_state()
            if state is None:
                return False
            return state.frame_produced_count >= state.max_samples

    def finalize(self, *, context: dict[str, Any] | None = None) -> Path | None:
        if not self._enabled:
            return None
        with self._lock:
            if self._finalized:
                return self._configured_output
            state = self._ensure_state()
            if state is None:
                return None

            ended_monotonic = time.perf_counter()
            ended_wall = time.time()
            artifact = {
                "schema_version": "1.0",
                "session": {
                    "started_wall": state.session_started_wall,
                    "ended_wall": ended_wall,
                    "duration_seconds": max(0.0, ended_monotonic - state.session_started_monotonic),
                },
                "sampling": {
                    "max_samples": state.max_samples,
                    "frame_produced_count": state.frame_produced_count,
                    "gui_refresh_count": state.gui_refresh_count,
                    "unique_frame_presented_count": state.unique_frame_presented_count,
                    "event_load_count": state.event_load_count,
                },
                "cadence_ms": {
                    "frame_production_interval": _summary(state.frame_production_intervals_ms),
                    "gui_refresh_interval": _summary(state.gui_refresh_intervals_ms),
                    "unique_frame_presentation_interval": _summary(state.unique_frame_presentation_intervals_ms),
                },
                "stalls": {
                    "frame_production_interval": _stall_summary(state.frame_production_intervals_ms),
                    "gui_refresh_interval": _stall_summary(state.gui_refresh_intervals_ms),
                    "unique_frame_presentation_interval": _stall_summary(state.unique_frame_presentation_intervals_ms),
                },
                "classification": {
                    "frame_production": _sustained_or_intermittent(state.frame_production_intervals_ms),
                    "gui_refresh": _sustained_or_intermittent(state.gui_refresh_intervals_ms),
                    "unique_frame_presentation": _sustained_or_intermittent(state.unique_frame_presentation_intervals_ms),
                },
                "durations_ms": {
                    "aggregate_frame_processing": _summary(state.aggregate_frame_processing_ms),
                    "frame_read": _summary(state.frame_read_ms),
                    "frame_detection": _summary(state.frame_detection_ms),
                    "frame_publish_total": _summary(state.frame_publish_ms),
                    "frame_publish_io": _summary(state.frame_publish_io_ms),
                    "gui_render": _summary(state.gui_render_ms),
                    "gui_wait": _summary(state.gui_wait_ms),
                    "gui_state_lock_wait": _summary(state.gui_state_lock_wait_ms),
                    "dashboard_event_load": _summary(state.dashboard_event_load_ms),
                },
                "context": context or {},
            }

            if self._configured_output is not None:
                output_path = self._configured_output
            else:
                output_path = CAPTURES_DIR / "diagnostics" / f"fps_minimal_timing_trace_{time.strftime('%Y%m%d_%H%M%S')}.json"
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")

            self._configured_output = output_path
            self._finalized = True
            return output_path


timing_trace = _TimingTrace()
