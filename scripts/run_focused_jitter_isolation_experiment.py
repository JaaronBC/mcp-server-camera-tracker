from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

from camera_tracker.analysis.jitter_metrics import aggregate_within_interval_metrics, split_contiguous_intervals
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.dashboard import tracking_loop
from camera_tracker.dashboard.config import MAX_GROUND_X, MAX_GROUND_Z
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.perception.geometry import ground_to_radar_screen, image_to_relative_ground
from camera_tracker.perception.tracking_types import GroundPosition, PixelPosition, RadarTrackSnapshot


@dataclass(frozen=True)
class FrameInput:
    index: int
    detection_frame_timestamp: float
    wall_clock_timestamp: float
    pixel_x: float
    pixel_y: float
    image_ground_x: float
    image_ground_z: float
    true_depth: float
    raw_depth: float | None


def _build_depth_metadata(*, raw_depth: float, timestamp: float) -> dict[str, Any]:
    return {
        "value": float(raw_depth),
        "provenance": "focused_jitter_isolation",
        "frame_reference": f"frame-{int(timestamp * 1_000_000)}",
        "frame_timestamp": float(timestamp),
        "produced_at": float(timestamp) + 0.001,
        "freshness_seconds": 0.0,
        "device": "offline",
        "requested_device": "offline",
        "device_fallback_reason": None,
        "inference_latency_ms": 0.5,
        "finite_ratio": 1.0,
        "positive_ratio": 1.0,
        "quality_flags": [],
        "association_mode": "same_frame",
        "association_iou": 1.0,
        "target_frame_reference": f"frame-{int(timestamp * 1_000_000)}",
    }


def _build_snapshot(frame: FrameInput, model_depth: dict[str, Any] | None) -> RadarTrackSnapshot:
    return RadarTrackSnapshot(
        track_id="1",
        timestamp=float(frame.detection_frame_timestamp),
        pixel_position=PixelPosition(x=float(frame.pixel_x), y=float(frame.pixel_y)),
        ground_position=GroundPosition(x=float(frame.image_ground_x), z=float(frame.image_ground_z)),
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        quality_flags=["offline_focused_jitter_isolation"],
        confidence=1.0,
        relative_depth=None,
        model_depth=model_depth,
    )


def _build_candidate(frame: FrameInput, model_depth: dict[str, Any] | None) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id="det-1",
        timestamp=float(frame.detection_frame_timestamp),
        yolo_track_id="1",
        label="person",
        detection_confidence=1.0,
        pixel_bbox=BoundingBox(
            x1=float(frame.pixel_x - 20.0),
            y1=float(frame.pixel_y - 60.0),
            x2=float(frame.pixel_x + 20.0),
            y2=float(frame.pixel_y),
        ),
        pixel_center_x=float(frame.pixel_x),
        pixel_center_y=float(frame.pixel_y),
        relative_depth=None,
        ground_x=float(frame.image_ground_x),
        ground_z=float(frame.image_ground_z),
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        motion_history=[],
        model_depth=model_depth,
    )


def _build_detection(frame: FrameInput, model_depth: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "id": 1,
        "label": "person",
        "confidence": 1.0,
        "x": float(frame.pixel_x),
        "y": float(frame.pixel_y),
        "relative_depth": None,
        "model_depth": model_depth,
        "position_kind": "relative_ground_estimate",
        "ground_coordinate_unit": "relative_units",
        "position_frame": "relative_ground_estimate",
    }


def _depth_to_ground_z(raw_depth: float, display_max: float) -> float:
    ratio = max(0.0, min(float(raw_depth) / max(0.001, float(display_max)), 1.0))
    return ratio * float(MAX_GROUND_Z)


def _compute_interval_metrics(rows: list[dict[str, Any]], fps: float) -> dict[str, Any]:
    rows_sorted = sorted(
        rows,
        key=lambda row: (
            row.get("track_id", ""),
            float(row.get("detection_frame_timestamp", 0.0)),
            float(row.get("wall_clock_timestamp", 0.0)),
        ),
    )

    per_track: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows_sorted:
        grouped.setdefault(str(row.get("track_id", "unknown")), []).append(row)

    interval_x_values: list[list[float]] = []
    interval_z_values: list[list[float]] = []
    interval_radar_x_values: list[list[float]] = []
    interval_radar_y_values: list[list[float]] = []

    max_gap = 1.5 / max(1.0, float(fps))

    for track_id, track_rows in grouped.items():
        intervals = split_contiguous_intervals(
            track_rows,
            time_getter=lambda row: float(row.get("detection_frame_timestamp")) if isinstance(row.get("detection_frame_timestamp"), (int, float)) else None,
            state_getter=lambda row: str(row.get("depth_measurement_state") or "unknown"),
            continuity_break=lambda prev, curr: (
                not isinstance(prev.get("detection_frame_timestamp"), (int, float))
                or not isinstance(curr.get("detection_frame_timestamp"), (int, float))
                or (float(curr["detection_frame_timestamp"]) - float(prev["detection_frame_timestamp"])) > max_gap
            ),
            min_length=2,
        )

        interval_reports: list[dict[str, Any]] = []
        for interval in intervals:
            x_values = [float(row["ground_x"]) for row in interval if isinstance(row.get("ground_x"), (int, float))]
            z_values = [float(row["ground_z"]) for row in interval if isinstance(row.get("ground_z"), (int, float))]
            radar_x_values = [float(row["radar_x"]) for row in interval if isinstance(row.get("radar_x"), (int, float))]
            radar_y_values = [float(row["radar_y"]) for row in interval if isinstance(row.get("radar_y"), (int, float))]
            if len(x_values) >= 2:
                interval_x_values.append(x_values)
            if len(z_values) >= 2:
                interval_z_values.append(z_values)
            if len(radar_x_values) >= 2:
                interval_radar_x_values.append(radar_x_values)
            if len(radar_y_values) >= 2:
                interval_radar_y_values.append(radar_y_values)

            interval_reports.append(
                {
                    "state": str(interval[0].get("depth_measurement_state") or "unknown"),
                    "start_detection_frame_timestamp": interval[0].get("detection_frame_timestamp"),
                    "end_detection_frame_timestamp": interval[-1].get("detection_frame_timestamp"),
                    "samples": len(interval),
                    "x_metrics": aggregate_within_interval_metrics([x_values])["aggregate"] if len(x_values) >= 2 else None,
                    "z_metrics": aggregate_within_interval_metrics([z_values])["aggregate"] if len(z_values) >= 2 else None,
                    "radar_x_metrics": aggregate_within_interval_metrics([radar_x_values])["aggregate"] if len(radar_x_values) >= 2 else None,
                    "radar_y_metrics": aggregate_within_interval_metrics([radar_y_values])["aggregate"] if len(radar_y_values) >= 2 else None,
                }
            )

        per_track[track_id] = {
            "intervals": interval_reports,
            "interval_count": len(interval_reports),
        }

    x_agg = aggregate_within_interval_metrics(interval_x_values)
    z_agg = aggregate_within_interval_metrics(interval_z_values)
    radar_x_agg = aggregate_within_interval_metrics(interval_radar_x_values)
    radar_y_agg = aggregate_within_interval_metrics(interval_radar_y_values)

    return {
        "per_track": per_track,
        "aggregate": {
            "ground_x": x_agg,
            "ground_z": z_agg,
            "radar_x": radar_x_agg,
            "radar_y": radar_y_agg,
        },
    }


def _scenario_a(rows_in: list[FrameInput]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frame in rows_in:
        radar_x, radar_y = ground_to_radar_screen(
            frame.image_ground_x,
            frame.image_ground_z,
            800,
            600,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            25,
        )
        rows.append(
            {
                "scenario": "A_pixel_projection_only",
                "track_id": "1",
                "frame_index": frame.index,
                "depth_measurement_state": "never_acquired",
                "detection_frame_timestamp": frame.detection_frame_timestamp,
                "depth_measurement_timestamp": None,
                "radar_state_timestamp": frame.detection_frame_timestamp,
                "render_timestamp": frame.detection_frame_timestamp,
                "wall_clock_timestamp": frame.wall_clock_timestamp,
                "pixel_x": frame.pixel_x,
                "pixel_y": frame.pixel_y,
                "raw_depth": frame.raw_depth,
                "effective_depth": None,
                "ground_x": frame.image_ground_x,
                "ground_z": frame.image_ground_z,
                "radar_x": radar_x,
                "radar_y": radar_y,
            }
        )
    return rows


def _scenario_b(rows_in: list[FrameInput], display_max: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for frame in rows_in:
        if isinstance(frame.raw_depth, float):
            ground_z = _depth_to_ground_z(frame.raw_depth, display_max)
            state = "fresh"
            effective_depth = frame.raw_depth
            depth_ts = frame.detection_frame_timestamp
        else:
            ground_z = frame.image_ground_z
            state = "never_acquired"
            effective_depth = None
            depth_ts = None

        radar_x, radar_y = ground_to_radar_screen(
            frame.image_ground_x,
            ground_z,
            800,
            600,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            25,
        )
        rows.append(
            {
                "scenario": "B_pixel_plus_raw_depth",
                "track_id": "1",
                "frame_index": frame.index,
                "depth_measurement_state": state,
                "detection_frame_timestamp": frame.detection_frame_timestamp,
                "depth_measurement_timestamp": depth_ts,
                "radar_state_timestamp": frame.detection_frame_timestamp,
                "render_timestamp": frame.detection_frame_timestamp,
                "wall_clock_timestamp": frame.wall_clock_timestamp,
                "pixel_x": frame.pixel_x,
                "pixel_y": frame.pixel_y,
                "raw_depth": frame.raw_depth,
                "effective_depth": effective_depth,
                "ground_x": frame.image_ground_x,
                "ground_z": ground_z,
                "radar_x": radar_x,
                "radar_y": radar_y,
            }
        )
    return rows


def _scenario_c(rows_in: list[FrameInput], display_max: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    held_depth: float | None = None
    for frame in rows_in:
        if isinstance(frame.raw_depth, float):
            held_depth = frame.raw_depth
            state = "fresh"
            depth_ts = frame.detection_frame_timestamp
        elif isinstance(held_depth, float):
            state = "held"
            depth_ts = None
        else:
            state = "never_acquired"
            depth_ts = None

        if isinstance(held_depth, float):
            ground_z = _depth_to_ground_z(held_depth, display_max)
        else:
            ground_z = frame.image_ground_z

        radar_x, radar_y = ground_to_radar_screen(
            frame.image_ground_x,
            ground_z,
            800,
            600,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            25,
        )
        rows.append(
            {
                "scenario": "C_raw_depth_with_hold",
                "track_id": "1",
                "frame_index": frame.index,
                "depth_measurement_state": state,
                "detection_frame_timestamp": frame.detection_frame_timestamp,
                "depth_measurement_timestamp": depth_ts,
                "radar_state_timestamp": frame.detection_frame_timestamp,
                "render_timestamp": frame.detection_frame_timestamp,
                "wall_clock_timestamp": frame.wall_clock_timestamp,
                "pixel_x": frame.pixel_x,
                "pixel_y": frame.pixel_y,
                "raw_depth": frame.raw_depth,
                "effective_depth": held_depth,
                "ground_x": frame.image_ground_x,
                "ground_z": ground_z,
                "radar_x": radar_x,
                "radar_y": radar_y,
            }
        )
    return rows


def _scenario_d(rows_in: list[FrameInput], display_max: float, ema_alpha: float) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    smoothed_depth: float | None = None
    for frame in rows_in:
        if isinstance(frame.raw_depth, float):
            smoothed_depth = frame.raw_depth if smoothed_depth is None else smoothed_depth + ema_alpha * (frame.raw_depth - smoothed_depth)
            state = "fresh"
            depth_ts = frame.detection_frame_timestamp
        else:
            state = "never_acquired"
            depth_ts = None

        if isinstance(smoothed_depth, float) and state == "fresh":
            ground_z = _depth_to_ground_z(smoothed_depth, display_max)
            effective_depth = smoothed_depth
        else:
            ground_z = frame.image_ground_z
            effective_depth = None

        radar_x, radar_y = ground_to_radar_screen(
            frame.image_ground_x,
            ground_z,
            800,
            600,
            MAX_GROUND_X,
            MAX_GROUND_Z,
            25,
        )
        rows.append(
            {
                "scenario": "D_raw_depth_with_ema_no_hold",
                "track_id": "1",
                "frame_index": frame.index,
                "depth_measurement_state": state,
                "detection_frame_timestamp": frame.detection_frame_timestamp,
                "depth_measurement_timestamp": depth_ts,
                "radar_state_timestamp": frame.detection_frame_timestamp,
                "render_timestamp": frame.detection_frame_timestamp,
                "wall_clock_timestamp": frame.wall_clock_timestamp,
                "pixel_x": frame.pixel_x,
                "pixel_y": frame.pixel_y,
                "raw_depth": frame.raw_depth,
                "effective_depth": effective_depth,
                "ground_x": frame.image_ground_x,
                "ground_z": ground_z,
                "radar_x": radar_x,
                "radar_y": radar_y,
            }
        )
    return rows


def _scenario_e_or_f(rows_in: list[FrameInput], *, ema_alpha: float, target_hz: float, display_max: float, scenario_name: str) -> list[dict[str, Any]]:
    state = SharedDashboardState()
    rows: list[dict[str, Any]] = []

    with (
        patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_ENABLED", True),
        patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_EMA_ALPHA", float(ema_alpha)),
        patch.object(tracking_loop, "TRACKING_MODEL_DEPTH_TARGET_HZ", float(target_hz)),
    ):
        for frame in rows_in:
            model_depth = _build_depth_metadata(raw_depth=frame.raw_depth, timestamp=frame.detection_frame_timestamp) if isinstance(frame.raw_depth, float) else {}
            snapshot = _build_snapshot(frame, model_depth if model_depth else None)
            candidate = _build_candidate(frame, model_depth if model_depth else None)
            detection = _build_detection(frame, model_depth if model_depth else None)

            tracks = {"1": snapshot}
            candidates = [candidate]
            detections = [detection]

            tracking_loop._apply_per_track_model_depth_sample_and_hold(
                state=state,
                tracks=tracks,
                tracking_candidates=candidates,
                detections_for_file=detections,
                frame_timestamp=float(frame.detection_frame_timestamp),
                max_ground_z=float(MAX_GROUND_Z),
                model_depth_display_max=float(display_max),
            )

            final_snapshot = tracks["1"]
            diagnostics = detections[0].get("depth_diagnostics") if isinstance(detections[0].get("depth_diagnostics"), dict) else {}

            radar_x, radar_y = ground_to_radar_screen(
                float(final_snapshot.ground_position.x),
                float(final_snapshot.ground_position.z),
                800,
                600,
                MAX_GROUND_X,
                MAX_GROUND_Z,
                25,
            )

            rows.append(
                {
                    "scenario": scenario_name,
                    "track_id": "1",
                    "frame_index": frame.index,
                    "depth_measurement_state": detections[0].get("model_depth_state") or final_snapshot.model_depth.get("tracking_depth_state") or "unknown",
                    "detection_frame_timestamp": diagnostics.get("detection_frame_timestamp", frame.detection_frame_timestamp),
                    "depth_measurement_timestamp": diagnostics.get("depth_measurement_timestamp"),
                    "radar_state_timestamp": diagnostics.get("radar_state_timestamp", frame.detection_frame_timestamp),
                    "render_timestamp": diagnostics.get("render_timestamp", frame.detection_frame_timestamp),
                    "wall_clock_timestamp": diagnostics.get("wall_clock_timestamp", frame.wall_clock_timestamp),
                    "pixel_x": frame.pixel_x,
                    "pixel_y": frame.pixel_y,
                    "raw_depth": diagnostics.get("raw_depth"),
                    "effective_depth": diagnostics.get("effective_depth"),
                    "ground_x": float(final_snapshot.ground_position.x),
                    "ground_z": float(final_snapshot.ground_position.z),
                    "radar_x": radar_x,
                    "radar_y": radar_y,
                }
            )

    return rows


def _generate_inputs(*, frames: int, fps: float, depth_hz: float, seed: int) -> list[FrameInput]:
    randomizer = random.Random(seed)
    base_wall = time.time()
    rows: list[FrameInput] = []
    depth_stride = max(1, int(round(fps / max(0.1, depth_hz))))

    for index in range(frames):
        timestamp = index / fps
        wall_clock = base_wall + timestamp

        true_depth = 4.0 + 0.08 * math.sin(index * 0.04)
        pixel_x = 640.0 + 3.0 * math.sin(index * 0.03) + randomizer.gauss(0.0, 0.45)
        pixel_y = 500.0 + 2.0 * math.cos(index * 0.05) + randomizer.gauss(0.0, 0.35)

        occluded = (60 <= index <= 95) or (150 <= index <= 165)
        depth_available = (index % depth_stride == 0) and not occluded
        raw_depth = (true_depth + randomizer.gauss(0.0, 0.22)) if depth_available else None

        image_ground_x, image_ground_z = image_to_relative_ground(
            pixel_x,
            pixel_y,
            1280,
            720,
            MAX_GROUND_X,
            MAX_GROUND_Z,
        )

        rows.append(
            FrameInput(
                index=index,
                detection_frame_timestamp=float(timestamp),
                wall_clock_timestamp=float(wall_clock),
                pixel_x=float(pixel_x),
                pixel_y=float(pixel_y),
                image_ground_x=float(image_ground_x),
                image_ground_z=float(image_ground_z),
                true_depth=float(true_depth),
                raw_depth=(float(raw_depth) if isinstance(raw_depth, float) else None),
            )
        )

    return rows


def _build_report(*, output_dir: Path, summary: dict[str, Any]) -> str:
    scenarios = summary.get("scenario_metrics", {}) if isinstance(summary.get("scenario_metrics"), dict) else {}

    def _rms(scenario: str, axis: str) -> float | None:
        node = scenarios.get(scenario)
        if not isinstance(node, dict):
            return None
        aggregate = node.get("aggregate", {})
        if not isinstance(aggregate, dict):
            return None
        axis_node = aggregate.get(axis)
        if not isinstance(axis_node, dict):
            return None
        axis_agg = axis_node.get("aggregate")
        if not isinstance(axis_agg, dict):
            return None
        value = axis_agg.get("within_rms_weighted")
        return float(value) if isinstance(value, (int, float)) else None

    e_rms_z = _rms("E_production_hold_plus_ema", "ground_z")
    b_rms_z = _rms("B_pixel_plus_raw_depth", "ground_z")
    reduction = None
    if isinstance(e_rms_z, float) and isinstance(b_rms_z, float) and b_rms_z > 1e-12:
        reduction = (1.0 - (e_rms_z / b_rms_z)) * 100.0

    lines: list[str] = []
    lines.append("# Focused Jitter Isolation Experiment (Deterministic A–F)")
    lines.append("")
    lines.append(f"Run directory: `{output_dir}`")
    lines.append(f"Generated at: `{datetime.now().isoformat()}`")
    lines.append("")
    lines.append("## Methodology Corrections Applied")
    lines.append("- Uses within-interval residual metrics (not pooled absolute positions).")
    lines.append("- Computes consecutive displacement only inside contiguous intervals.")
    lines.append("- Reports per-track, per-interval metrics with weighted aggregates.")
    lines.append("- Emits explicit timestamp fields for detection/depth/radar/render/wall domains.")
    lines.append("")
    lines.append("## Scenario Set")
    lines.append("- A: pixel->ground projection only.")
    lines.append("- B: A + raw depth override (no hold, no EMA).")
    lines.append("- C: B + sample-and-hold.")
    lines.append("- D: B + EMA on fresh samples only.")
    lines.append("- E: production `_apply_per_track_model_depth_sample_and_hold` path.")
    lines.append("- F: E + production ground->radar mapping surface.")
    lines.append("")
    lines.append("## Key Readout")
    lines.append(f"- `ground_z` RMS (B raw depth): `{b_rms_z}`")
    lines.append(f"- `ground_z` RMS (E production hold+EMA): `{e_rms_z}`")
    lines.append(f"- Relative reduction B->E (%): `{reduction}`")
    lines.append("")
    lines.append("## Minimal Recommended Evaluation Fix")
    lines.append("- Keep this interval-residual methodology as canonical for jitter claims.")
    lines.append("- Reject pooled absolute-position variance for stationary jitter comparisons.")
    lines.append("- Keep timestamp-domain separation in diagnostics and analysis payloads.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- Summary JSON: `{output_dir / 'summary.json'}`")
    lines.append(f"- Detailed traces: `{output_dir / 'scenario_traces.jsonl'}`")
    lines.append(f"- Report: `{output_dir / 'report.md'}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic focused jitter isolation experiment (A-F).")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--frames", type=int, default=210)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--depth-hz", type=float, default=5.0)
    parser.add_argument("--ema-alpha", type=float, default=0.2)
    parser.add_argument("--display-max", type=float, default=8.0)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if isinstance(args.output_dir, Path)
        else (repo_root / "docs/experiments" / f"focused_jitter_isolation_{timestamp}")
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = max(30, int(args.frames))
    fps = max(1.0, float(args.fps))
    depth_hz = max(0.1, float(args.depth_hz))
    ema_alpha = max(0.001, min(1.0, float(args.ema_alpha)))
    display_max = max(0.001, float(args.display_max))

    inputs = _generate_inputs(frames=frames, fps=fps, depth_hz=depth_hz, seed=int(args.seed))

    scenario_rows: dict[str, list[dict[str, Any]]] = {
        "A_pixel_projection_only": _scenario_a(inputs),
        "B_pixel_plus_raw_depth": _scenario_b(inputs, display_max),
        "C_raw_depth_with_hold": _scenario_c(inputs, display_max),
        "D_raw_depth_with_ema_no_hold": _scenario_d(inputs, display_max, ema_alpha),
        "E_production_hold_plus_ema": _scenario_e_or_f(
            inputs,
            ema_alpha=ema_alpha,
            target_hz=depth_hz,
            display_max=display_max,
            scenario_name="E_production_hold_plus_ema",
        ),
        "F_production_hold_plus_ema_plus_radar": _scenario_e_or_f(
            inputs,
            ema_alpha=ema_alpha,
            target_hz=depth_hz,
            display_max=display_max,
            scenario_name="F_production_hold_plus_ema_plus_radar",
        ),
    }

    traces_path = output_dir / "scenario_traces.jsonl"
    with traces_path.open("w", encoding="utf-8") as handle:
        for scenario_name, rows in scenario_rows.items():
            for row in rows:
                handle.write(json.dumps({"scenario": scenario_name, **row}) + "\n")

    scenario_metrics: dict[str, Any] = {}
    for scenario_name, rows in scenario_rows.items():
        scenario_metrics[scenario_name] = _compute_interval_metrics(rows, fps)

    summary = {
        "schema_version": "1.0",
        "generated_at": time.time(),
        "settings": {
            "frames": frames,
            "fps": fps,
            "depth_hz": depth_hz,
            "ema_alpha": ema_alpha,
            "display_max": display_max,
            "seed": int(args.seed),
        },
        "scenario_metrics": scenario_metrics,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_text = _build_report(output_dir=output_dir, summary=summary)
    report_path = output_dir / "report.md"
    report_path.write_text(report_text, encoding="utf-8")

    print(json.dumps({"output_dir": str(output_dir), "summary": str(summary_path), "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
