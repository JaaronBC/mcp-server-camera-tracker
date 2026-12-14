from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2

from camera_tracker.perception.geometry import ground_to_radar_screen
from camera_tracker.perception.tracking_types import RadarTrackSnapshot
from camera_tracker.perception.runtime_support import build_relative_depth_coverage_text, compute_relative_depth_coverage
from camera_tracker.core.observability.state_publisher import resolve_coordinate_system
from .demo_model_depth_contract import (
    DEMO_MODEL_DEPTH_UNITS,
    build_demonstration_model_depth_measurement,
)

from .config import (
    CAPTURES_DIR,
    MAX_GROUND_X,
    MAX_GROUND_Z,
    RADAR_LOST_SECONDS,
    RADAR_STALE_SECONDS,
    RADAR_TRAIL_LENGTH,
    RENDER_HZ,
    TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS,
    TRACKING_MODEL_DEPTH_ENABLED,
    TRACKING_MODEL_DEPTH_DISPLAY_MAX,
    TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
    WINDOW_NAME,
)
from .state import SharedDashboardState
from .timing_trace import timing_trace
from .tracking_prediction_runtime import build_tracking_estimate_diagnostic_payload

AGENT_EVENTS_PATH = CAPTURES_DIR / "agent_events.jsonl"
AGENT_EVENT_FRESHNESS_SECONDS = 30.0
AGENT_EVENTS_TAIL_MAX_BYTES = 1_048_576


def _build_experimental_model_depth_coverage_text(
    tracks: dict[str, RadarTrackSnapshot],
) -> str:
    total_tracks = len(tracks)
    available = 0
    for snapshot in tracks.values():
        measurement = build_demonstration_model_depth_measurement(
            snapshot.model_depth if isinstance(snapshot.model_depth, dict) else None,
            max_freshness_seconds=TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
        )
        if measurement.available:
            available += 1

    coverage_ratio = (available / total_tracks) if total_tracks > 0 else 0.0
    coverage_percent = round(coverage_ratio * 100.0, 1)
    return f"model_depth coverage: {available}/{total_tracks} ({coverage_percent}%)"


def _format_ground_detail_line(selected: RadarTrackSnapshot) -> str:
    unit = (
        selected.ground_coordinate_unit
        if isinstance(selected.ground_coordinate_unit, str) and selected.ground_coordinate_unit.strip()
        else "unknown_units"
    )
    return f"ground [{unit}]: ({selected.ground_position.x:.2f}, {selected.ground_position.z:.2f})"


def _resolve_model_depth_presentation_availability(
    snapshot: RadarTrackSnapshot,
) -> tuple[bool, str | None]:
    if not TRACKING_MODEL_DEPTH_ENABLED:
        return True, None

    model_depth = snapshot.model_depth if isinstance(snapshot.model_depth, dict) else None
    depth_state = (
        str(model_depth.get("tracking_depth_state")).strip()
        if isinstance(model_depth, dict) and isinstance(model_depth.get("tracking_depth_state"), str)
        else None
    )
    raw_value = model_depth.get("value") if isinstance(model_depth, dict) else None
    if depth_state in {"fresh", "held"} and isinstance(raw_value, (int, float)) and math.isfinite(float(raw_value)):
        return True, None

    measurement = build_demonstration_model_depth_measurement(
        model_depth,
        max_freshness_seconds=TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
    )
    if measurement.available and measurement.value is not None:
        return True, None

    reason = measurement.reason if isinstance(measurement.reason, str) and measurement.reason.strip() else "sample_unavailable"
    return False, reason


def _resolve_radar_marker_point(
    *,
    snapshot: RadarTrackSnapshot,
    depth_available: bool,
    width: int,
    height: int,
    margin: int,
) -> tuple[int, int]:
    z_value = float(snapshot.ground_position.z) if depth_available else 0.0
    return ground_to_radar_screen(
        float(snapshot.ground_position.x),
        z_value,
        width,
        height,
        MAX_GROUND_X,
        MAX_GROUND_Z,
        margin,
    )


def _build_radar_panel_title(
    *,
    mapping_mode: str,
    tracks: dict[str, RadarTrackSnapshot],
) -> str:
    if mapping_mode == "simulation_fallback":
        return "Ground-Plane Radar (simulation_fallback, unit=relative_units)"

    if mapping_mode == "calibrated_ground_plane":
        units = {
            snapshot.ground_coordinate_unit.strip()
            for snapshot in tracks.values()
            if isinstance(snapshot.ground_coordinate_unit, str)
            and snapshot.ground_coordinate_unit.strip()
            and snapshot.position_kind == "calibrated_ground_plane"
            and snapshot.ground_coordinate_unit != "relative_units"
        }
        if len(units) == 1:
            unit_text = next(iter(units))
        elif len(units) > 1:
            unit_text = "mixed_units"
        else:
            unit_text = "unknown_units"
        return f"Ground-Plane Radar (calibrated_ground_plane, unit={unit_text})"

    return "Ground-Plane Radar (relative_image_plane, unit=relative_units)"


def _load_latest_agent_event(
    last_mtime: float,
    last_event_snapshot: dict | None,
    events_path: Path = AGENT_EVENTS_PATH,
) -> tuple[float, dict | None]:
    load_start = time.perf_counter()
    if not events_path.is_file():
        timing_trace.record_dashboard_event_load_ms((time.perf_counter() - load_start) * 1000.0)
        return 0.0, None

    try:
        current_mtime = events_path.stat().st_mtime
    except OSError:
        timing_trace.record_dashboard_event_load_ms((time.perf_counter() - load_start) * 1000.0)
        return 0.0, None

    if current_mtime == last_mtime:
        timing_trace.record_dashboard_event_load_ms((time.perf_counter() - load_start) * 1000.0)
        return last_mtime, last_event_snapshot

    try:
        file_size = events_path.stat().st_size
    except OSError:
        timing_trace.record_dashboard_event_load_ms((time.perf_counter() - load_start) * 1000.0)
        return last_mtime, last_event_snapshot

    try:
        with events_path.open("rb") as handle:
            if file_size > AGENT_EVENTS_TAIL_MAX_BYTES:
                handle.seek(max(0, file_size - AGENT_EVENTS_TAIL_MAX_BYTES))
                _ = handle.readline()
            raw = handle.read()
        lines = raw.decode("utf-8", errors="replace").splitlines()
    except OSError:
        return last_mtime, last_event_snapshot

    latest_payload: dict | None = None
    latest_by_track: dict[str, dict] = {}

    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue

        if latest_payload is None:
            latest_payload = payload

        track_id = payload.get("track_id")
        if isinstance(track_id, str) and track_id and track_id not in latest_by_track:
            latest_by_track[track_id] = payload

    if latest_payload is None:
        timing_trace.record_dashboard_event_load_ms((time.perf_counter() - load_start) * 1000.0)
        return current_mtime, None

    timing_trace.record_dashboard_event_load_ms((time.perf_counter() - load_start) * 1000.0)

    return current_mtime, {
        "latest": latest_payload,
        "latest_by_track": latest_by_track,
    }


def _select_assessment_event(
    event_snapshot: dict | None,
    selected_track_id: str | None,
) -> dict | None:
    if not isinstance(event_snapshot, dict):
        return None

    latest_by_track = event_snapshot.get("latest_by_track")
    if (
        isinstance(latest_by_track, dict)
        and isinstance(selected_track_id, str)
        and selected_track_id
    ):
        selected_event = latest_by_track.get(selected_track_id)
        if isinstance(selected_event, dict):
            return selected_event

    latest_event = event_snapshot.get("latest")
    if isinstance(latest_event, dict):
        return latest_event
    return None


def _format_assessment_summary(
    now: float,
    latest_event: dict | None,
) -> tuple[str, str, tuple[int, int, int]]:
    if not isinstance(latest_event, dict):
        return (
            "assessment: unavailable",
            "limits: event_log=missing_or_empty",
            (170, 170, 170),
        )

    event_timestamp = latest_event.get("timestamp")
    age_seconds: float | None = None
    if isinstance(event_timestamp, (int, float)):
        age_seconds = max(0.0, now - float(event_timestamp))
    is_fresh = isinstance(age_seconds, float) and age_seconds <= AGENT_EVENT_FRESHNESS_SECONDS

    event_status = latest_event.get("status")
    if isinstance(event_status, str) and event_status.strip():
        status_text = event_status.strip()
    else:
        status_text = "unknown"

    assessment_label = latest_event.get("assessment_label")
    label_text = assessment_label if isinstance(assessment_label, str) and assessment_label.strip() else "n/a"

    handoff_quality = latest_event.get("handoff_quality")
    handoff_text = handoff_quality if isinstance(handoff_quality, str) and handoff_quality.strip() else "n/a"

    obs_error_code = latest_event.get("observation_agent_error_code")
    rea_error_code = latest_event.get("reasoning_agent_error_code")
    cycle_error_code = latest_event.get("cycle_error_code")

    obs_text = obs_error_code if isinstance(obs_error_code, str) and obs_error_code.strip() else "none"
    rea_text = rea_error_code if isinstance(rea_error_code, str) and rea_error_code.strip() else "none"
    cycle_text = cycle_error_code if isinstance(cycle_error_code, str) and cycle_error_code.strip() else "none"

    freshness_text = "fresh" if is_fresh else "stale"
    age_text = f"{age_seconds:.1f}s" if isinstance(age_seconds, float) else "n/a"

    summary_line = (
        f"assessment: status={status_text} | label={label_text} | handoff={handoff_text} | {freshness_text} ({age_text})"
    )
    limits_line = f"limits: obs_err={obs_text} | rea_err={rea_text} | cycle_err={cycle_text}"

    if not is_fresh:
        color = (0, 180, 255)
    elif status_text == "error" or cycle_text != "none":
        color = (0, 0, 255)
    else:
        color = (180, 220, 180)

    return summary_line, limits_line, color


def draw_placeholder_webcam_panel(
    width: int,
    height: int,
    message: str,
    source_label: str = "Webcam",
):
    panel = cv2.UMat(height, width, cv2.CV_8UC3).get()
    panel[:] = (22, 22, 22)
    cv2.putText(
        panel,
        f"{source_label} feed unavailable",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 170, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        message,
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return panel


def draw_radar_panel(
    width: int,
    height: int,
    tracks: dict[str, RadarTrackSnapshot],
    trails: dict[str, deque[tuple[float, float]]],
    now: float,
    display_identity_by_track: dict[str, dict] | None = None,
    partner_labels_by_track: dict[str, str] | None = None,
    prediction_evidence_by_identity: dict[str, dict] | None = None,
    prediction_detection_advisories: list[dict] | None = None,
    synthetic_projection_fixtures: list[dict] | None = None,
    mapping_mode: str = "relative_image_plane",
    calibration_status: str = "unknown",
    prediction_status_line: str | None = None,
    prediction_status_color: tuple[int, int, int] = (180, 180, 180),
):
    panel = cv2.UMat(height, width, cv2.CV_8UC3).get()
    panel[:] = (15, 18, 22)

    margin = 40
    center_x = margin + (width - 2 * margin) // 2
    camera_y = height - margin

    cv2.line(panel, (center_x, margin), (center_x, camera_y), (70, 70, 70), 1)
    cv2.line(panel, (margin, camera_y), (width - margin, camera_y), (70, 70, 70), 1)
    cv2.putText(panel, "X", (width - margin + 8, camera_y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(panel, "Z", (center_x + 8, margin + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    cv2.putText(panel, "Camera", (center_x - 25, camera_y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    independent_track_ids = _collect_independent_detection_track_ids(
        tracks=tracks,
        advisories=prediction_detection_advisories,
        now=now,
    )

    unavailable_depth_track_ids: list[str] = []

    for track_id, snapshot in tracks.items():
        depth_available, depth_reason = _resolve_model_depth_presentation_availability(snapshot)
        trail = trails.get(track_id)
        if depth_available and isinstance(trail, deque) and len(trail) >= 2:
            points = [
                ground_to_radar_screen(
                    x,
                    z,
                    width,
                    height,
                    MAX_GROUND_X,
                    MAX_GROUND_Z,
                    margin,
                )
                for (x, z) in trail
            ]

            for i in range(1, len(points)):
                cv2.line(panel, points[i - 1], points[i], (80, 130, 240), 1)

        marker_point = _resolve_radar_marker_point(
            snapshot=snapshot,
            depth_available=depth_available,
            width=width,
            height=height,
            margin=margin,
        )
        age_seconds = now - snapshot.timestamp
        if not depth_available:
            marker_color = (160, 160, 160)
            status_label = "depth_unavailable"
            unavailable_depth_track_ids.append(track_id)
        elif age_seconds > RADAR_LOST_SECONDS:
            marker_color = (0, 0, 255)
            status_label = "lost"
        elif age_seconds > RADAR_STALE_SECONDS:
            marker_color = (0, 180, 255)
            status_label = "stale"
        else:
            marker_color = (70, 230, 70)
            status_label = "fresh"

        cv2.circle(panel, marker_point, 6, marker_color, -1)
        display_track_label = _resolve_track_display_label(
            track_id,
            display_identity_by_track,
            partner_labels_by_track,
        )
        if not depth_available and isinstance(depth_reason, str) and depth_reason.strip():
            status_label = f"{status_label}({depth_reason})"
        cv2.putText(
            panel,
            f"{display_track_label} {status_label}",
            (marker_point[0] + 8, marker_point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        if track_id in independent_track_ids:
            cv2.circle(panel, marker_point, 10, (255, 0, 255), 1)
            cv2.putText(
                panel,
                "IND",
                (marker_point[0] + 8, marker_point[1] + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (255, 180, 255),
                1,
                cv2.LINE_AA,
            )

    if unavailable_depth_track_ids:
        listed = sorted(set(unavailable_depth_track_ids))
        preview = ", ".join(listed[:4])
        extra_count = max(0, len(listed) - 4)
        suffix = f" +{extra_count} more" if extra_count > 0 else ""
        cv2.putText(
            panel,
            f"model_depth unavailable: {preview}{suffix}",
            (14, height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

    overlays = _collect_prediction_radar_overlays(
        tracks=tracks,
        trails=trails,
        prediction_evidence_by_identity=prediction_evidence_by_identity,
        now=now,
        mapping_mode=mapping_mode,
        calibration_status=calibration_status,
    )
    for overlay in overlays:
        confirmed_point = overlay.get("confirmed_point")
        estimated_point = overlay.get("estimated_point")
        if not isinstance(confirmed_point, tuple) or not isinstance(estimated_point, tuple):
            continue

        confirmed_xy = ground_to_radar_screen(
            float(confirmed_point[0]),
            float(confirmed_point[1]),
            width,
            height,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            margin,
        )
        estimated_xy = ground_to_radar_screen(
            float(estimated_point[0]),
            float(estimated_point[1]),
            width,
            height,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            margin,
        )

        _draw_dashed_line(
            panel,
            confirmed_xy,
            estimated_xy,
            color=(0, 255, 255),
            thickness=1,
            dash_length=6,
            gap_length=4,
        )
        cv2.circle(panel, confirmed_xy, 5, (255, 255, 0), 1)
        _draw_estimated_diamond(panel, estimated_xy, color=(0, 255, 255), size=6)

        label = overlay.get("label")
        if isinstance(label, str) and label:
            cv2.putText(
                panel,
                label,
                (estimated_xy[0] + 8, estimated_xy[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.37,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

    _draw_prediction_legend(
        panel,
        prediction_status_line=prediction_status_line,
        prediction_status_color=prediction_status_color,
    )

    synthetic_entries, _ = build_synthetic_horizontal_projection_entries(
        fixtures=synthetic_projection_fixtures,
        mapping_mode=mapping_mode,
    )
    if synthetic_entries:
        _draw_synthetic_horizontal_projection_overlays(
            panel,
            synthetic_entries,
            width=width,
            height=height,
            margin=margin,
        )
        _draw_synthetic_projection_legend(panel)

    return panel


def _draw_dashed_line(
    image,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 6,
    gap_length: int = 4,
) -> None:
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return

    dash = max(1, int(dash_length))
    gap = max(1, int(gap_length))
    ux = dx / length
    uy = dy / length

    cursor = 0.0
    while cursor < length:
        segment_start = cursor
        segment_end = min(length, cursor + dash)
        sx = int(round(x1 + ux * segment_start))
        sy = int(round(y1 + uy * segment_start))
        ex = int(round(x1 + ux * segment_end))
        ey = int(round(y1 + uy * segment_end))
        cv2.line(image, (sx, sy), (ex, ey), color, thickness)
        cursor += dash + gap


def _draw_estimated_diamond(
    image,
    center: tuple[int, int],
    *,
    color: tuple[int, int, int],
    size: int = 6,
) -> None:
    cx, cy = center
    radius = max(3, int(size))
    points = [
        (cx, cy - radius),
        (cx + radius, cy),
        (cx, cy + radius),
        (cx - radius, cy),
    ]
    cv2.line(image, points[0], points[1], color, 1)
    cv2.line(image, points[1], points[2], color, 1)
    cv2.line(image, points[2], points[3], color, 1)
    cv2.line(image, points[3], points[0], color, 1)


def _draw_prediction_legend(
    panel,
    *,
    prediction_status_line: str | None = None,
    prediction_status_color: tuple[int, int, int] = (180, 180, 180),
) -> None:
    x0, y0 = 14, 42
    legend_w, legend_h = 430, 108
    cv2.rectangle(panel, (x0, y0), (x0 + legend_w, y0 + legend_h), (38, 42, 52), -1)
    cv2.rectangle(panel, (x0, y0), (x0 + legend_w, y0 + legend_h), (90, 90, 90), 1)

    cv2.putText(panel, "Legend", (x0 + 8, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (240, 240, 240), 1, cv2.LINE_AA)

    y = y0 + 32
    cv2.circle(panel, (x0 + 16, y), 4, (70, 230, 70), -1)
    cv2.putText(panel, "Confirmed observation", (x0 + 28, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (225, 225, 225), 1, cv2.LINE_AA)

    y += 20
    cv2.circle(panel, (x0 + 16, y), 4, (255, 255, 0), 1)
    _draw_estimated_diamond(panel, (x0 + 36, y), color=(0, 255, 255), size=5)
    cv2.putText(panel, "Estimated prediction", (x0 + 48, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (225, 225, 225), 1, cv2.LINE_AA)

    y += 20
    cv2.circle(panel, (x0 + 16, y), 4, (70, 230, 70), -1)
    cv2.circle(panel, (x0 + 16, y), 8, (255, 0, 255), 1)
    cv2.putText(panel, "Independent detection", (x0 + 28, y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (225, 225, 225), 1, cv2.LINE_AA)

    if isinstance(prediction_status_line, str) and prediction_status_line.strip():
        cv2.putText(
            panel,
            prediction_status_line.strip()[:58],
            (x0 + 8, y0 + legend_h - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            prediction_status_color,
            1,
            cv2.LINE_AA,
        )


def _resolve_prediction_overlay_status(
    *,
    running: bool,
    camera_status: str,
    detector_status: str,
    mapping_mode: str,
    calibration_status: str,
    estimate_diagnostics: dict[str, Any] | None,
    prediction_evidence_by_identity: dict[str, dict] | None,
) -> tuple[str, tuple[int, int, int]]:
    if not running or camera_status == "stopped" or detector_status == "stopped":
        return "prediction unavailable: runtime stopped", (170, 170, 170)

    supported_mapping_modes = {
        "calibrated_ground_plane",
        "relative_image_plane",
        "simulation_fallback",
    }
    if mapping_mode not in supported_mapping_modes:
        return "prediction unavailable: unsupported coordinate mode", (0, 180, 255)
    if mapping_mode == "calibrated_ground_plane" and calibration_status != "loaded":
        return "prediction unavailable: calibration unavailable", (0, 180, 255)

    diagnostics = estimate_diagnostics if isinstance(estimate_diagnostics, dict) else {}
    current_valid_count = int(diagnostics.get("current_valid_count", 0) or 0)
    expired_count = int(diagnostics.get("expired_count", 0) or 0)
    rejected_or_invalid_count = int(diagnostics.get("rejected_or_invalid_count", 0) or 0)
    rejected_reason_counts = diagnostics.get("rejected_reason_counts")
    rejected_reason_counts = rejected_reason_counts if isinstance(rejected_reason_counts, dict) else {}

    if current_valid_count <= 0:
        if rejected_or_invalid_count > 0:
            return "prediction unavailable: estimate rejected", (0, 140, 255)
        if expired_count > 0:
            return "prediction unavailable: estimate expired", (0, 180, 255)
        if int(rejected_reason_counts.get("estimation_not_warranted", 0) or 0) > 0:
            return "prediction idle: no occlusion trigger", (170, 170, 170)
        if int(rejected_reason_counts.get("insufficient_or_invalid_history_or_horizon", 0) or 0) > 0:
            return "prediction idle: awaiting occlusion evidence", (170, 170, 170)
        return "prediction idle: awaiting occlusion evidence", (170, 170, 170)

    promoted_count = len(prediction_evidence_by_identity) if isinstance(prediction_evidence_by_identity, dict) else 0
    display_candidate_count = max(promoted_count, current_valid_count)
    return f"prediction available: {display_candidate_count} overlay candidate(s)", (180, 220, 180)


def _draw_synthetic_projection_legend(panel) -> None:
    x0, y0 = 14, 136
    legend_w, legend_h = 375, 66
    cv2.rectangle(panel, (x0, y0), (x0 + legend_w, y0 + legend_h), (34, 36, 44), -1)
    cv2.rectangle(panel, (x0, y0), (x0 + legend_w, y0 + legend_h), (90, 90, 90), 1)
    cv2.putText(
        panel,
        "Synthetic Horizontal Projection (relative_uncalibrated_units)",
        (x0 + 8, y0 + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    y = y0 + 36
    cv2.rectangle(panel, (x0 + 13, y - 3), (x0 + 19, y + 3), (255, 210, 0), 1)
    cv2.putText(
        panel,
        "Displayed marker: projected horizontal G",
        (x0 + 28, y + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )


def compute_relative_horizontal_distance(
    *,
    radial_distance: float,
    elevation_degrees: float,
) -> float:
    if not isinstance(radial_distance, (int, float)) or not math.isfinite(float(radial_distance)):
        raise ValueError("radial_distance_invalid")
    if float(radial_distance) < 0.0:
        raise ValueError("radial_distance_negative")
    if not isinstance(elevation_degrees, (int, float)) or not math.isfinite(float(elevation_degrees)):
        raise ValueError("elevation_degrees_invalid")

    theta = float(elevation_degrees)
    if theta < -90.0 or theta > 90.0:
        raise ValueError("elevation_degrees_out_of_range")

    radians = math.radians(theta)
    projected = float(radial_distance) * math.cos(radians)
    return max(0.0, projected)


def build_synthetic_horizontal_projection_entries(
    *,
    fixtures: list[dict] | None,
    mapping_mode: str = "relative_image_plane",
) -> tuple[list[dict], list[dict]]:
    normalized_mode = mapping_mode.strip() if isinstance(mapping_mode, str) else ""
    if normalized_mode not in {"relative_image_plane", "simulation_fallback"}:
        return [], [{"reason": "incompatible_coordinate_mode", "mapping_mode": normalized_mode or None}]

    if not isinstance(fixtures, list):
        return [], []

    accepted: list[dict] = []
    rejected: list[dict] = []
    for fixture in fixtures:
        if not isinstance(fixture, dict):
            rejected.append({"reason": "fixture_invalid"})
            continue

        anchor_x = fixture.get("anchor_x")
        anchor_z = fixture.get("anchor_z")
        radial_distance = fixture.get("radial_distance")
        elevation_degrees = fixture.get("elevation_degrees")
        label = fixture.get("label")
        coordinate_unit = fixture.get("coordinate_unit", "relative_uncalibrated_units")

        if (
            not isinstance(anchor_x, (int, float))
            or not math.isfinite(float(anchor_x))
            or not isinstance(anchor_z, (int, float))
            or not math.isfinite(float(anchor_z))
        ):
            rejected.append({"reason": "anchor_invalid", "fixture": fixture})
            continue

        if not isinstance(coordinate_unit, str) or coordinate_unit.strip() != "relative_uncalibrated_units":
            rejected.append({"reason": "incompatible_coordinate_unit", "fixture": fixture})
            continue

        try:
            horizontal_distance = compute_relative_horizontal_distance(
                radial_distance=float(radial_distance),
                elevation_degrees=float(elevation_degrees),
            )
        except Exception as error:
            rejected.append({
                "reason": str(error),
                "fixture": fixture,
            })
            continue

        raw_point = (float(anchor_x), float(anchor_z) + float(radial_distance))
        projected_point = (float(anchor_x), float(anchor_z) + float(horizontal_distance))
        fixture_label = label.strip() if isinstance(label, str) and label.strip() else "synthetic_projection"
        accepted.append(
            {
                "label": fixture_label,
                "anchor": (float(anchor_x), float(anchor_z)),
                "raw_point": raw_point,
                "projected_point": projected_point,
                "radial_distance": float(radial_distance),
                "horizontal_distance": float(horizontal_distance),
                "elevation_degrees": float(elevation_degrees),
                "unit": "relative_uncalibrated_units",
            }
        )

    return accepted, rejected


def _draw_synthetic_horizontal_projection_overlays(
    panel,
    entries: list[dict],
    *,
    width: int,
    height: int,
    margin: int,
) -> None:
    for item in entries:
        if not isinstance(item, dict):
            continue
        raw_point = item.get("raw_point")
        projected_point = item.get("projected_point")
        label = item.get("label")
        radial_distance = item.get("radial_distance")
        horizontal_distance = item.get("horizontal_distance")
        elevation_degrees = item.get("elevation_degrees")
        unit = item.get("unit")

        if (
            not isinstance(raw_point, tuple)
            or len(raw_point) != 2
            or not isinstance(projected_point, tuple)
            or len(projected_point) != 2
        ):
            continue

        raw_xy = ground_to_radar_screen(
            float(raw_point[0]),
            float(raw_point[1]),
            width,
            height,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            margin,
        )
        projected_xy = ground_to_radar_screen(
            float(projected_point[0]),
            float(projected_point[1]),
            width,
            height,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            margin,
        )

        cv2.rectangle(
            panel,
            (projected_xy[0] - 4, projected_xy[1] - 4),
            (projected_xy[0] + 4, projected_xy[1] + 4),
            (255, 210, 0),
            1,
        )

        cv2.line(panel, raw_xy, projected_xy, (120, 120, 120), 1)

        if isinstance(label, str) and label:
            if all(
                isinstance(value, (int, float))
                for value in (radial_distance, horizontal_distance, elevation_degrees)
            ):
                label_text = (
                    f"{label}: G={float(horizontal_distance):.2f} primary, "
                    f"raw D={float(radial_distance):.2f}, "
                    f"theta={float(elevation_degrees):.1f}deg ({unit})"
                )
            else:
                label_text = f"{label} ({unit})"
            cv2.putText(
                panel,
                label_text,
                (projected_xy[0] + 8, projected_xy[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )


def _collect_prediction_radar_overlays(
    *,
    tracks: dict[str, RadarTrackSnapshot],
    trails: dict[str, deque[tuple[float, float]]],
    prediction_evidence_by_identity: dict[str, dict] | None,
    now: float,
    mapping_mode: str,
    calibration_status: str,
) -> list[dict]:
    supported_mapping_modes = {
        "calibrated_ground_plane",
        "relative_image_plane",
        "simulation_fallback",
    }
    if mapping_mode not in supported_mapping_modes:
        return []
    if mapping_mode == "calibrated_ground_plane" and calibration_status != "loaded":
        return []
    if not isinstance(prediction_evidence_by_identity, dict):
        return []

    overlays: list[dict] = []
    horizon_limit = max(0.1, float(TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS))

    for _identity_id, record in prediction_evidence_by_identity.items():
        if not isinstance(record, dict):
            continue

        expires_at = record.get("expires_at")
        predicted_for = record.get("predicted_for_timestamp")
        estimated_at = record.get("source_estimated_at")
        source_track_id = record.get("source_yolo_track_id")
        coordinate_system = record.get("coordinate_system")
        estimated_ground_position = record.get("estimated_ground_position")
        coordinate_unit = record.get("coordinate_unit")

        if (
            not isinstance(expires_at, (int, float))
            or float(expires_at) <= float(now)
            or not isinstance(predicted_for, (int, float))
            or not isinstance(estimated_at, (int, float))
            or float(predicted_for) < float(estimated_at)
            or abs(float(now) - float(predicted_for)) > horizon_limit
            or not isinstance(source_track_id, str)
            or not source_track_id.strip()
        ):
            continue

        has_estimated_ground = (
            isinstance(estimated_ground_position, dict)
            and isinstance(estimated_ground_position.get("x"), (int, float))
            and isinstance(estimated_ground_position.get("z"), (int, float))
        )
        has_coordinate_unit = isinstance(coordinate_unit, str) and bool(coordinate_unit.strip())

        if mapping_mode == "calibrated_ground_plane":
            if (
                coordinate_system != "calibrated_ground_plane"
                or not has_coordinate_unit
                or coordinate_unit == "relative_units"
                or not has_estimated_ground
            ):
                continue
        else:
            if coordinate_system not in {"relative_image_plane", "simulation_fallback"}:
                continue

        if has_estimated_ground:
            estimated_point = (
                float(estimated_ground_position.get("x")),
                float(estimated_ground_position.get("z")),
            )
        elif mapping_mode in {"relative_image_plane", "simulation_fallback"}:
            estimated_point = None
        else:
            continue

        if estimated_point is None and mapping_mode in {"relative_image_plane", "simulation_fallback"}:
            trail_for_estimation = trails.get(source_track_id)
            if isinstance(trail_for_estimation, deque) and len(trail_for_estimation) >= 2:
                previous_point = trail_for_estimation[-2]
                latest_point = trail_for_estimation[-1]
                if (
                    isinstance(previous_point, tuple)
                    and len(previous_point) == 2
                    and isinstance(previous_point[0], (int, float))
                    and isinstance(previous_point[1], (int, float))
                    and isinstance(latest_point, tuple)
                    and len(latest_point) == 2
                    and isinstance(latest_point[0], (int, float))
                    and isinstance(latest_point[1], (int, float))
                ):
                    dx = float(latest_point[0]) - float(previous_point[0])
                    dz = float(latest_point[1]) - float(previous_point[1])
                    estimated_point = (float(latest_point[0]) + dx, float(latest_point[1]) + dz)

        confirmed_point: tuple[float, float] | None = None
        source_track = tracks.get(source_track_id)
        if isinstance(source_track, RadarTrackSnapshot):
            confirmed_point = (
                float(source_track.ground_position.x),
                float(source_track.ground_position.z),
            )
        elif source_track_id in trails:
            trail = trails[source_track_id]
            if isinstance(trail, deque) and len(trail) > 0:
                last = trail[-1]
                if (
                    isinstance(last, tuple)
                    and len(last) == 2
                    and isinstance(last[0], (int, float))
                    and isinstance(last[1], (int, float))
                ):
                    confirmed_point = (float(last[0]), float(last[1]))

        if estimated_point is None and isinstance(confirmed_point, tuple):
            estimated_point = confirmed_point
        if confirmed_point is None and isinstance(estimated_point, tuple):
            confirmed_point = estimated_point
        if confirmed_point is None or not isinstance(estimated_point, tuple):
            continue

        uncertainty = record.get("uncertainty")
        uncertainty_items = [
            str(item).strip()
            for item in (uncertainty if isinstance(uncertainty, list) else [])
            if isinstance(item, str) and item.strip()
        ]
        uncertainty_text = uncertainty_items[0] if uncertainty_items else "none"
        age_seconds = max(0.0, float(now) - float(estimated_at))
        label = f"EST age={age_seconds:.2f}s u={uncertainty_text}"

        overlays.append(
            {
                "source_track_id": source_track_id,
                "confirmed_point": confirmed_point,
                "estimated_point": estimated_point,
                "label": label,
            }
        )

    return overlays


def _collect_independent_detection_track_ids(
    *,
    tracks: dict[str, RadarTrackSnapshot],
    advisories: list[dict] | None,
    now: float,
) -> set[str]:
    if not isinstance(advisories, list):
        return set()

    highlighted: set[str] = set()
    for advisory in advisories:
        if not isinstance(advisory, dict):
            continue
        expires_at = advisory.get("expires_at")
        if isinstance(expires_at, (int, float)) and float(expires_at) <= float(now):
            continue
        decision = advisory.get("decision")
        if decision not in {"matched", "ambiguous"}:
            continue
        source_track_id = advisory.get("source_yolo_track_id")
        candidate_track_id = advisory.get("candidate_yolo_track_id")
        if (
            not isinstance(candidate_track_id, str)
            or not candidate_track_id.strip()
            or candidate_track_id == source_track_id
            or candidate_track_id not in tracks
        ):
            continue
        highlighted.add(candidate_track_id)
    return highlighted


def _read_dashboard_state_snapshot(state: SharedDashboardState) -> dict:
    lock_wait_start = time.perf_counter()
    with state.lock:
        lock_wait_ms = (time.perf_counter() - lock_wait_start) * 1000.0
        timing_trace.record_gui_state_lock_wait_ms(lock_wait_ms)
        calibration_status = state.calibration_status
        tracks = dict(state.active_tracks)
        mapping_mode = resolve_coordinate_system(
            mapping_mode=state.mapping_mode,
            calibration_status=calibration_status,
            tracks=list(tracks.values()),
        )
        return {
            "running": state.running,
            "camera_status": state.camera_status,
            "detector_status": state.detector_status,
            "video_path": state.video_path,
            "input_error": state.input_error,
            "calibration_status": calibration_status,
            "mapping_mode": mapping_mode,
            "latest_frame": state.latest_annotated_frame,
            "tracks": tracks,
            "trails": {
                key: deque(value, maxlen=RADAR_TRAIL_LENGTH)
                for key, value in state.track_trails.items()
            },
            "last_obs_time": state.last_observation_time,
            "selected_track_id": state.selected_track_id,
            "tracking_stable_identity_visualization_enabled": (
                state.tracking_stable_identity_visualization_enabled
            ),
            "display_identity_by_track": dict(state.latest_tracking_display_identity_by_track),
            "partner_identification_enabled": bool(state.tracking_partner_identification_enabled),
            "partner_labels_by_track": dict(state.latest_tracking_partner_identification_by_track),
            "partner_identification_summary": (
                dict(state.latest_tracking_partner_identification_summary)
                if isinstance(state.latest_tracking_partner_identification_summary, dict)
                else None
            ),
            "prediction_evidence_by_identity": dict(
                state.latest_tracking_prediction_evidence_by_identity
            ),
            "prediction_detection_advisories": list(
                state.latest_tracking_prediction_detection_advisories
            ),
            "estimate_proposal_summary": (
                dict(state.latest_tracking_estimate_proposals)
                if isinstance(state.latest_tracking_estimate_proposals, dict)
                else None
            ),
        }


def _resolve_track_display_label(
    track_id: str,
    display_identity_by_track: dict[str, dict] | None,
    partner_labels_by_track: dict[str, str] | None = None,
) -> str:
    resolved_track_id = track_id.strip() if isinstance(track_id, str) else str(track_id)
    if not isinstance(display_identity_by_track, dict):
        display_label = None
    else:
        metadata = display_identity_by_track.get(track_id)
        display_label = metadata.get("display_label") if isinstance(metadata, dict) else None

    if isinstance(display_label, str) and display_label.strip():
        return display_label.strip()

    if isinstance(partner_labels_by_track, dict):
        partner_label = partner_labels_by_track.get(track_id)
        if isinstance(partner_label, str) and partner_label.strip():
            return f"{resolved_track_id} ({partner_label.strip()})"

    return f"{resolved_track_id} (unknown model)"


def _resolve_assessment_display(
    now: float,
    selected_track_id: str | None,
    latest_event_mtime: float,
    latest_agent_event_snapshot: dict | None,
) -> tuple[float, dict | None, str, str, tuple[int, int, int]]:
    next_event_mtime, next_event_snapshot = _load_latest_agent_event(
        latest_event_mtime,
        latest_agent_event_snapshot,
    )
    latest_agent_event = _select_assessment_event(
        next_event_snapshot,
        selected_track_id,
    )
    assessment_summary_line, assessment_limits_line, assessment_color = _format_assessment_summary(
        now,
        latest_agent_event,
    )
    return (
        next_event_mtime,
        next_event_snapshot,
        assessment_summary_line,
        assessment_limits_line,
        assessment_color,
    )


def _build_webcam_panel(
    panel_width: int,
    panel_height: int,
    latest_frame,
    camera_status: str,
    source_label: str,
    input_error: str | None,
):
    if latest_frame is None:
        return draw_placeholder_webcam_panel(
            panel_width,
            panel_height,
            input_error or f"camera_status={camera_status}",
            source_label=source_label,
        )

    webcam_panel = cv2.resize(latest_frame, (panel_width, panel_height))
    cv2.putText(
        webcam_panel,
        f"Live {source_label} (YOLO + ByteTrack)",
        (18, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    if input_error:
        cv2.putText(
            webcam_panel,
            input_error[:100],
            (18, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )
    return webcam_panel


def _build_header_panel(
    dashboard_width: int,
    header_height: int,
    now: float,
    camera_status: str,
    detector_status: str,
    mapping_mode: str,
    calibration_status: str,
    tracks: dict[str, RadarTrackSnapshot],
    last_obs_time: float,
    assessment_summary_line: str,
    assessment_limits_line: str,
    assessment_color: tuple[int, int, int],
):
    header = cv2.UMat(header_height, dashboard_width, cv2.CV_8UC3).get()
    header[:] = (28, 30, 38)
    cv2.putText(
        header,
        "Counter-UAS Visual Radar Dashboard Demo",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )

    active_track_count = len(tracks)
    if TRACKING_MODEL_DEPTH_ENABLED:
        depth_coverage_text = _build_experimental_model_depth_coverage_text(tracks)
    else:
        relative_depth_coverage = compute_relative_depth_coverage(list(tracks.values()))
        depth_coverage_text = build_relative_depth_coverage_text(relative_depth_coverage)
    last_obs_ago = "n/a" if last_obs_time == 0 else f"{now - last_obs_time:.2f}s ago"
    status_text = (
        f"camera={camera_status} | detector={detector_status} | "
        f"tracks={active_track_count} | last_obs={last_obs_ago} | "
        f"mode={mapping_mode} | calibration={calibration_status}"
    )
    cv2.putText(
        header,
        status_text,
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        header,
        depth_coverage_text,
        (980, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (170, 220, 255),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        header,
        assessment_summary_line,
        (20, 94),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        assessment_color,
        1,
        cv2.LINE_AA,
    )

    cv2.putText(
        header,
        assessment_limits_line,
        (20, 116),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (190, 190, 190),
        1,
        cv2.LINE_AA,
    )

    return header


def _ensure_selected_track_id(
    state: SharedDashboardState,
    tracks: dict[str, RadarTrackSnapshot],
    selected_track_id: str | None,
) -> str | None:
    if not tracks:
        return selected_track_id

    sorted_ids = sorted(tracks.keys())
    if selected_track_id not in tracks:
        selected_track_id = sorted_ids[0]
    with state.lock:
        state.selected_track_id = selected_track_id
    return selected_track_id


def _build_experimental_depth_display_lines(selected: RadarTrackSnapshot) -> list[str]:
    model_depth = selected.model_depth if isinstance(selected.model_depth, dict) else None
    measurement = build_demonstration_model_depth_measurement(
        model_depth,
        max_freshness_seconds=TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
    )

    model_display = (
        "model_depth(unvalidated): Unavailable"
        if not measurement.available or measurement.value is None
        else f"model_depth(unvalidated): {float(measurement.value):.5f} native_unverified_units"
    )

    provenance = (
        str(model_depth.get("provenance"))
        if isinstance(model_depth, dict) and isinstance(model_depth.get("provenance"), str) and model_depth.get("provenance", "").strip()
        else "unavailable"
    )

    selected_device = (
        str(model_depth.get("device"))
        if isinstance(model_depth, dict) and isinstance(model_depth.get("device"), str) and model_depth.get("device", "").strip()
        else "unavailable"
    )
    requested_device = (
        str(model_depth.get("requested_device"))
        if isinstance(model_depth, dict) and isinstance(model_depth.get("requested_device"), str) and model_depth.get("requested_device", "").strip()
        else "unavailable"
    )

    fallback_reason = (
        str(model_depth.get("device_fallback_reason"))
        if isinstance(model_depth, dict)
        and isinstance(model_depth.get("device_fallback_reason"), str)
        and model_depth.get("device_fallback_reason", "").strip()
        else None
    )
    quality_flags = model_depth.get("quality_flags") if isinstance(model_depth, dict) else None
    fallback_flagged = isinstance(quality_flags, list) and "model_depth_device_fallback_cpu" in quality_flags
    fallback_text = fallback_reason if isinstance(fallback_reason, str) else ("cpu_fallback_applied" if fallback_flagged else "none")
    display_max = max(0.001, float(TRACKING_MODEL_DEPTH_DISPLAY_MAX))
    tracking_depth_state = (
        str(model_depth.get("tracking_depth_state")).strip()
        if isinstance(model_depth, dict) and isinstance(model_depth.get("tracking_depth_state"), str)
        else "unknown"
    )
    out_of_range = bool(measurement.available and measurement.value is not None and float(measurement.value) > display_max)
    display_value = (
        min(float(measurement.value), display_max)
        if measurement.available and measurement.value is not None
        else None
    )

    return [
        model_display,
        (
            "measurement: source="
            f"{measurement.source} units={DEMO_MODEL_DEPTH_UNITS}"
        ),
        (
            "model_depth_display_range: "
            f"max={display_max:.3f} display_value="
            f"{display_value:.5f}"
            if isinstance(display_value, float)
            else f"model_depth_display_range: max={display_max:.3f} display_value=unavailable"
        ),
        (
            (
                f"model_depth_status: unavailable state={tracking_depth_state} reason={measurement.reason}"
                if tracking_depth_state in {"fresh", "held", "never_acquired"}
                else f"model_depth_status: unavailable reason={measurement.reason}"
            )
            if not measurement.available and tracking_depth_state != "held"
            else (
                (
                    f"model_depth_status: available state={tracking_depth_state} out_of_range(raw>{display_max:.3f})"
                    if tracking_depth_state in {"fresh", "held", "never_acquired"}
                    else f"model_depth_status: available out_of_range(raw>{display_max:.3f})"
                )
                if out_of_range
                else (
                    f"model_depth_status: available state={tracking_depth_state} in_range"
                    if tracking_depth_state in {"fresh", "held", "never_acquired"}
                    else "model_depth_status: available in_range"
                )
            )
        ),
        f"model_provenance(unvalidated): {provenance}",
        (
            "model_freshness_seconds: "
            f"{measurement.freshness_seconds:.3f}"
            if isinstance(measurement.freshness_seconds, (int, float))
            else "model_freshness_seconds: unavailable"
        ),
        f"model_device: selected={selected_device} requested={requested_device} fallback={fallback_text}",
    ]


def _render_selected_track_details(
    radar_panel,
    panel_height: int,
    selected: RadarTrackSnapshot,
    display_identity_by_track: dict[str, dict] | None,
) -> None:
    selected_display_label = _resolve_track_display_label(
        selected.track_id,
        display_identity_by_track,
    )
    detail_lines = [
        f"Selected: {selected_display_label}",
        f"ByteTrack: {selected.track_id}",
        f"timestamp: {selected.timestamp:.3f}",
        (
            "pixel: n/a"
            if selected.pixel_position is None
            else f"pixel: ({selected.pixel_position.x:.1f}, {selected.pixel_position.y:.1f})"
        ),
        _format_ground_detail_line(selected),
        f"position_kind: {selected.position_kind}",
        f"quality_flags: {', '.join(selected.quality_flags) if selected.quality_flags else 'none'}",
    ]
    if TRACKING_MODEL_DEPTH_ENABLED:
        detail_lines[5:5] = _build_experimental_depth_display_lines(selected)
    else:
        detail_lines.insert(
            5,
            (
                "relative_depth: n/a"
                if selected.relative_depth is None
                else f"relative_depth: {selected.relative_depth:.3f}"
            ),
        )
    y_cursor = 20
    for line in detail_lines:
        cv2.putText(
            radar_panel,
            line,
            (18, panel_height - 130 + y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        y_cursor += 18


def _handle_dashboard_keypress(
    state: SharedDashboardState,
    key: int,
    tracks: dict[str, RadarTrackSnapshot],
) -> bool:
    if key == ord("q"):
        with state.lock:
            state.running = False
        return False

    if key in {ord("n"), ord("p")} and tracks:
        sorted_ids = sorted(tracks.keys())
        current_id = state.selected_track_id if state.selected_track_id in sorted_ids else sorted_ids[0]
        current_index = sorted_ids.index(current_id)
        if key == ord("n"):
            next_id = sorted_ids[(current_index + 1) % len(sorted_ids)]
        else:
            next_id = sorted_ids[(current_index - 1) % len(sorted_ids)]
        with state.lock:
            state.selected_track_id = next_id

    return True


def _resolve_dashboard_wait_key_delay_ms(
    *,
    video_path: str | None,
    current_frame_key: float | None,
    previously_presented_frame_key: float | None,
) -> int:
    default_delay_ms = max(1, int(1000 / RENDER_HZ))
    if video_path is None:
        return default_delay_ms

    if not isinstance(current_frame_key, (int, float)):
        return default_delay_ms

    resolved_current_key = float(current_frame_key)
    if resolved_current_key <= 0.0:
        return default_delay_ms

    if previously_presented_frame_key is None:
        return 1
    if resolved_current_key != float(previously_presented_frame_key):
        return 1
    return default_delay_ms


def render_dashboard(state: SharedDashboardState) -> None:
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    latest_event_mtime = 0.0
    latest_agent_event_snapshot: dict | None = None
    previously_presented_frame_key: float | None = None

    while True:
        loop_start = time.perf_counter()
        snapshot = _read_dashboard_state_snapshot(state)
        if not snapshot["running"]:
            break

        camera_status = snapshot["camera_status"]
        detector_status = snapshot["detector_status"]
        video_path = snapshot["video_path"]
        input_error = snapshot["input_error"]
        calibration_status = snapshot["calibration_status"]
        mapping_mode = snapshot["mapping_mode"]
        latest_frame = snapshot["latest_frame"]
        tracks = snapshot["tracks"]
        trails = snapshot["trails"]
        last_obs_time = snapshot["last_obs_time"]
        selected_track_id = snapshot["selected_track_id"]
        stable_identity_visualization_enabled = snapshot[
            "tracking_stable_identity_visualization_enabled"
        ]
        display_identity_by_track = snapshot["display_identity_by_track"]
        partner_labels_by_track = snapshot["partner_labels_by_track"]
        prediction_evidence_by_identity = snapshot["prediction_evidence_by_identity"]
        prediction_detection_advisories = snapshot["prediction_detection_advisories"]
        estimate_proposal_summary = snapshot["estimate_proposal_summary"]

        now = time.time()
        estimate_diagnostics = build_tracking_estimate_diagnostic_payload(
            proposal_summary=estimate_proposal_summary,
            now=now,
        )
        prediction_status_line, prediction_status_color = _resolve_prediction_overlay_status(
            running=snapshot["running"],
            camera_status=camera_status,
            detector_status=detector_status,
            mapping_mode=mapping_mode,
            calibration_status=calibration_status,
            estimate_diagnostics=estimate_diagnostics,
            prediction_evidence_by_identity=prediction_evidence_by_identity,
        )
        (
            latest_event_mtime,
            latest_agent_event_snapshot,
            assessment_summary_line,
            assessment_limits_line,
            assessment_color,
        ) = _resolve_assessment_display(
            now,
            selected_track_id,
            latest_event_mtime,
            latest_agent_event_snapshot,
        )

        dashboard_width = 1380
        dashboard_height = 760
        header_height = 132
        panel_height = dashboard_height - header_height
        panel_width = dashboard_width // 2
        source_label = "Video" if video_path is not None else "Webcam"

        webcam_panel = _build_webcam_panel(
            panel_width,
            panel_height,
            latest_frame,
            camera_status,
            source_label,
            input_error,
        )

        radar_panel = draw_radar_panel(
            panel_width,
            panel_height,
            tracks,
            trails,
            now,
            display_identity_by_track=(
                display_identity_by_track
                if stable_identity_visualization_enabled
                else None
            ),
            partner_labels_by_track=(
                partner_labels_by_track
                if snapshot["partner_identification_enabled"]
                else None
            ),
            prediction_evidence_by_identity=prediction_evidence_by_identity,
            prediction_detection_advisories=prediction_detection_advisories,
            mapping_mode=mapping_mode,
            calibration_status=calibration_status,
            prediction_status_line=prediction_status_line,
            prediction_status_color=prediction_status_color,
        )
        cv2.putText(
            radar_panel,
            _build_radar_panel_title(mapping_mode=mapping_mode, tracks=tracks),
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        header = _build_header_panel(
            dashboard_width,
            header_height,
            now,
            camera_status,
            detector_status,
            mapping_mode,
            calibration_status,
            tracks,
            last_obs_time,
            assessment_summary_line,
            assessment_limits_line,
            assessment_color,
        )

        if tracks:
            selected_track_id = _ensure_selected_track_id(
                state,
                tracks,
                selected_track_id,
            )
            if selected_track_id is None:
                selected_track_id = sorted(tracks.keys())[0]

            selected = tracks[selected_track_id]
            _render_selected_track_details(
                radar_panel,
                panel_height,
                selected,
                (
                    display_identity_by_track
                    if stable_identity_visualization_enabled
                    else None
                ),
            )

        body = cv2.hconcat([webcam_panel, radar_panel])
        dashboard = cv2.vconcat([header, body])
        cv2.imshow(WINDOW_NAME, dashboard)

        render_done = time.perf_counter()

        current_frame_key = (
            float(last_obs_time)
            if isinstance(last_obs_time, (int, float)) and float(last_obs_time) > 0.0
            else None
        )
        wait_delay_ms = _resolve_dashboard_wait_key_delay_ms(
            video_path=video_path,
            current_frame_key=current_frame_key,
            previously_presented_frame_key=previously_presented_frame_key,
        )

        wait_start = time.perf_counter()
        key = cv2.waitKey(wait_delay_ms) & 0xFF
        wait_done = time.perf_counter()
        timing_trace.record_gui_refresh(
            refresh_monotonic=wait_done,
            gui_render_ms=max(0.0, (render_done - loop_start) * 1000.0),
            gui_wait_ms=max(0.0, (wait_done - wait_start) * 1000.0),
            gui_state_lock_wait_ms=0.0,
            unique_frame_key=current_frame_key,
        )
        if isinstance(current_frame_key, (int, float)):
            previously_presented_frame_key = float(current_frame_key)
        if not _handle_dashboard_keypress(state, key, tracks):
            break

    cv2.destroyAllWindows()
