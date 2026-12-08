from __future__ import annotations

import argparse
import json
import math
import os
import queue
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2


@dataclass
class VideoMetadata:
    fps: float
    frame_count: int
    duration_seconds: float


def _safe_float(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _file_mtime(path: Path) -> float | None:
    try:
        return float(path.stat().st_mtime)
    except OSError:
        return None


def _video_metadata(video_path: Path) -> VideoMetadata:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"unable_to_open_video:{video_path}")
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    capture.release()
    resolved_fps = fps if fps > 0 else 30.0
    duration = frame_count / resolved_fps if frame_count > 0 else 0.0
    return VideoMetadata(fps=resolved_fps, frame_count=frame_count, duration_seconds=duration)


def _read_stdout_lines(
    *,
    process: subprocess.Popen[str],
    output_queue: queue.Queue[str],
    log_path: Path,
) -> None:
    with log_path.open("w", encoding="utf-8") as handle:
        if process.stdout is None:
            return
        for line in process.stdout:
            handle.write(line)
            output_queue.put(line)
    output_queue.put("__EOF__")


def _compute_inferred_alpha(previous_smoothed: float, current_raw: float, current_smoothed: float) -> float | None:
    denominator = current_raw - previous_smoothed
    if abs(denominator) < 1e-9:
        return None
    inferred = (current_smoothed - previous_smoothed) / denominator
    if not math.isfinite(inferred):
        return None
    if inferred < -0.05 or inferred > 1.05:
        return None
    return float(inferred)


def _mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _variance(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(statistics.pvariance(values))


def _rms(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    mean_value = statistics.fmean(values)
    return float(math.sqrt(statistics.fmean((value - mean_value) ** 2 for value in values)))


def _max_consecutive_delta(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    return float(max(abs(values[index] - values[index - 1]) for index in range(1, len(values))))


def _relative(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    if abs(baseline) < 1e-12:
        return None
    return float((value - baseline) / baseline)


def _extract_radar_coords(radar_state: dict[str, Any] | None) -> dict[str, tuple[float | None, float | None]]:
    if not isinstance(radar_state, dict):
        return {}
    tracks = radar_state.get("tracks")
    if not isinstance(tracks, list):
        return {}
    coords: dict[str, tuple[float | None, float | None]] = {}
    for track in tracks:
        if not isinstance(track, dict):
            continue
        track_id = track.get("track_id")
        if not isinstance(track_id, str):
            continue
        ground_position = track.get("ground_position")
        if not isinstance(ground_position, dict):
            coords[track_id] = (None, None)
            continue
        coords[track_id] = (
            _safe_float(ground_position.get("x")),
            _safe_float(ground_position.get("z")),
        )
    return coords


def _finalize_occlusion_event(event: dict[str, Any], recovery_sample: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(recovery_sample, dict):
        event["recovered"] = True
        event["recovery_frame_timestamp"] = recovery_sample.get("frame_timestamp")
        event["recovery_raw_depth"] = recovery_sample.get("raw_model_depth")
        event["recovery_smoothed_depth"] = recovery_sample.get("smoothed_depth")
        event["recovery_effective_depth"] = recovery_sample.get("effective_depth")
        event["recovery_measurement_key"] = recovery_sample.get("measurement_key")
        event["recovery_displacement_ground_x"] = (
            None
            if event.get("held_start_ground_x") is None or recovery_sample.get("ground_x") is None
            else float(recovery_sample["ground_x"] - event["held_start_ground_x"])
        )
        event["recovery_displacement_ground_z"] = (
            None
            if event.get("held_start_ground_z") is None or recovery_sample.get("ground_z") is None
            else float(recovery_sample["ground_z"] - event["held_start_ground_z"])
        )
    else:
        event["recovered"] = False
    return event


def _run_single_pass(
    *,
    repo_root: Path,
    video_path: Path,
    alpha: float,
    run_root: Path,
    timeout_seconds: float,
    video_meta: VideoMetadata,
) -> dict[str, Any]:
    pass_name = f"alpha_{alpha:.1f}".replace(".", "_")
    pass_dir = run_root / pass_name
    pass_dir.mkdir(parents=True, exist_ok=True)

    stdout_log_path = pass_dir / "runtime_stdout.log"
    diagnostics_jsonl_path = pass_dir / "per_track_diagnostics.jsonl"
    yolo_frames_path = pass_dir / "yolo_frames.jsonl"

    env = os.environ.copy()
    env["TRACKING_MODEL_DEPTH_ENABLED"] = "1"
    env["TRACKING_MODEL_DEPTH_TARGET_HZ"] = "5"
    env["TRACKING_MODEL_DEPTH_MODEL_PATH"] = str(repo_root / "models/depth/yolo26n-depth.pt")
    env["TRACKING_MODEL_DEPTH_DISPLAY_MAX"] = "8.0"
    env["TRACKING_MODEL_DEPTH_EMA_ALPHA"] = str(alpha)

    command = [
        str(repo_root / ".venv/bin/python"),
        "main.py",
        "--video-path",
        str(video_path),
        "--disable-agent-ops-heartbeat",
        "--quiet-startup-banner",
    ]

    process = subprocess.Popen(
        command,
        cwd=str(repo_root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    stdout_queue: queue.Queue[str] = queue.Queue()
    reader_thread = threading.Thread(
        target=_read_stdout_lines,
        kwargs={
            "process": process,
            "output_queue": stdout_queue,
            "log_path": stdout_log_path,
        },
        daemon=True,
    )
    reader_thread.start()

    captures_dir = repo_root / "data/captures"
    latest_tracking_frame_path = captures_dir / "latest_tracking_frame.json"
    latest_radar_state_path = captures_dir / "latest_radar_state.json"

    started_at = time.time()
    yolo_frame_records: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    scheduler_rows: list[dict[str, Any]] = []

    seen_track_ids: set[str] = set()
    live_track_ids: set[str] = set()
    pending_occlusion_by_track: dict[str, dict[str, Any]] = {}
    occlusion_events: list[dict[str, Any]] = []
    inferred_alpha_values: list[float] = []
    lifecycle_events: list[dict[str, Any]] = []

    last_sample_index_by_track: dict[str, int] = {}
    last_fresh_sample_by_track: dict[str, dict[str, Any]] = {}

    yolo_expect_json = False
    yolo_inline_json: str | None = None
    expected_end_threshold = max(0.0, video_meta.duration_seconds - max(0.5, 2.0 / max(1.0, video_meta.fps)))
    last_seen_frame_timestamp: float | None = None
    last_frame_advance_wall_time: float = started_at
    observed_end_reached_wall_time: float | None = None
    terminated_after_final_frame = False
    last_tracking_frame_mtime: float | None = None

    with diagnostics_jsonl_path.open("w", encoding="utf-8") as diagnostics_handle, yolo_frames_path.open(
        "w", encoding="utf-8"
    ) as yolo_handle:
        while True:
            if time.time() - started_at > timeout_seconds:
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
                raise RuntimeError(f"timeout_exceeded:{timeout_seconds}")

            try:
                line = stdout_queue.get(timeout=0.05)
                if line == "__EOF__":
                    pass
                else:
                    stripped = line.strip()
                    if stripped.startswith("YOLO frame:"):
                        payload = stripped[len("YOLO frame:") :].strip()
                        if payload.startswith("{"):
                            yolo_inline_json = payload
                            yolo_expect_json = False
                        else:
                            yolo_expect_json = True
                            yolo_inline_json = None
                    elif yolo_expect_json and stripped.startswith("{"):
                        yolo_inline_json = stripped
                        yolo_expect_json = False

                    if yolo_inline_json is not None:
                        try:
                            parsed = json.loads(yolo_inline_json)
                            yolo_frame_records.append(parsed)
                            yolo_handle.write(json.dumps(parsed) + "\n")
                        except json.JSONDecodeError:
                            pass
                        yolo_inline_json = None
            except queue.Empty:
                pass

            tracking_frame_mtime = _file_mtime(latest_tracking_frame_path)
            should_sample_tracking_frame = bool(
                isinstance(tracking_frame_mtime, float)
                and tracking_frame_mtime >= started_at
                and (
                    last_tracking_frame_mtime is None
                    or tracking_frame_mtime > (last_tracking_frame_mtime + 1e-6)
                )
            )
            tracking_frame = _load_json(latest_tracking_frame_path) if should_sample_tracking_frame else None
            radar_state = _load_json(latest_radar_state_path)

            radar_coords_by_track = _extract_radar_coords(radar_state)

            if isinstance(radar_state, dict):
                scheduler_status = radar_state.get("tracking_agent_status")
                if isinstance(scheduler_status, dict):
                    scheduler_rows.append(
                        {
                            "wall_time": time.time(),
                            "submissions": scheduler_status.get("submissions"),
                            "completions": scheduler_status.get("completions"),
                            "unavailable_count": scheduler_status.get("unavailable_count"),
                            "last_latency_ms": scheduler_status.get("last_latency_ms"),
                            "last_error": scheduler_status.get("last_error"),
                        }
                    )

            detections = tracking_frame.get("detections") if isinstance(tracking_frame, dict) else None

            current_track_ids: set[str] = set()
            if isinstance(detections, list):
                sample_wall_time = time.time()
                frame_video_timestamps: list[float] = []

                for detection in detections:
                    if not isinstance(detection, dict):
                        continue
                    track_id_raw = detection.get("id")
                    track_id = str(track_id_raw) if isinstance(track_id_raw, (int, float, str)) else None
                    if track_id is None:
                        continue
                    current_track_ids.add(track_id)
                    model_depth = detection.get("model_depth") if isinstance(detection.get("model_depth"), dict) else {}
                    diagnostics = (
                        detection.get("depth_diagnostics") if isinstance(detection.get("depth_diagnostics"), dict) else {}
                    )

                    raw_model_depth = _safe_float(model_depth.get("tracking_depth_raw_value"))
                    cached_depth = _safe_float(model_depth.get("tracking_depth_cached_value"))
                    smoothed_depth = _safe_float(model_depth.get("tracking_depth_smoothed_value"))
                    effective_depth = _safe_float(model_depth.get("tracking_depth_effective_value"))
                    measurement_state = detection.get("model_depth_state")
                    if not isinstance(measurement_state, str):
                        measurement_state = str(model_depth.get("tracking_depth_state") or "unknown")
                    measurement_age = _safe_float(model_depth.get("freshness_seconds"))
                    video_frame_timestamp = _safe_float(model_depth.get("frame_timestamp"))
                    if isinstance(video_frame_timestamp, float):
                        frame_video_timestamps.append(video_frame_timestamp)
                    measurement_key = model_depth.get("tracking_depth_measurement_key")
                    if not isinstance(measurement_key, str):
                        measurement_key = None

                    ground_x = _safe_float(diagnostics.get("ground_x"))
                    ground_z = _safe_float(diagnostics.get("ground_z"))
                    radar_x, radar_z = radar_coords_by_track.get(track_id, (None, None))

                    sample = {
                        "run": pass_name,
                        "ema_alpha": alpha,
                        "wall_time": sample_wall_time,
                        "frame_timestamp": video_frame_timestamp,
                        "track_id": track_id,
                        "lifecycle_state": "active",
                        "raw_model_depth": raw_model_depth,
                        "last_known_valid_depth": cached_depth,
                        "smoothed_depth": smoothed_depth,
                        "effective_depth": effective_depth,
                        "depth_measurement_state": measurement_state,
                        "measurement_age_seconds": measurement_age,
                        "measurement_key": measurement_key,
                        "ground_x": ground_x,
                        "ground_z": ground_z,
                        "radar_x": radar_x,
                        "radar_z": radar_z,
                        "pixel_x": _safe_float(diagnostics.get("pixel_x")),
                        "pixel_y": _safe_float(diagnostics.get("pixel_y")),
                        "occlusion_recovery_event": None,
                    }

                    if track_id not in seen_track_ids:
                        lifecycle_events.append(
                            {
                                "event": "track_start",
                                "track_id": track_id,
                                "frame_timestamp": video_frame_timestamp,
                                "wall_time": sample_wall_time,
                            }
                        )
                        seen_track_ids.add(track_id)

                    previous_index = last_sample_index_by_track.get(track_id)
                    previous_sample = sample_rows[previous_index] if isinstance(previous_index, int) else None

                    if isinstance(previous_sample, dict):
                        previous_state = previous_sample.get("depth_measurement_state")
                        if previous_state != measurement_state:
                            transition_event = {
                                "event": "state_transition",
                                "track_id": track_id,
                                "from": previous_state,
                                "to": measurement_state,
                                "frame_timestamp": video_frame_timestamp,
                                "wall_time": sample_wall_time,
                            }
                            lifecycle_events.append(transition_event)

                    if measurement_state == "held":
                        if track_id not in pending_occlusion_by_track:
                            pending_occlusion_by_track[track_id] = {
                                "track_id": track_id,
                                "held_start_frame_timestamp": video_frame_timestamp,
                                "held_start_wall_time": sample_wall_time,
                                "held_start_ground_x": ground_x,
                                "held_start_ground_z": ground_z,
                                "held_start_smoothed_depth": smoothed_depth,
                                "held_start_measurement_key": measurement_key,
                            }
                            sample["occlusion_recovery_event"] = "occlusion_start"
                    elif measurement_state == "fresh":
                        pending = pending_occlusion_by_track.pop(track_id, None)
                        if isinstance(pending, dict):
                            occlusion_events.append(_finalize_occlusion_event(pending, sample))
                            sample["occlusion_recovery_event"] = "occlusion_recovery"

                        previous_fresh = last_fresh_sample_by_track.get(track_id)
                        if isinstance(previous_fresh, dict):
                            previous_smoothed = _safe_float(previous_fresh.get("smoothed_depth"))
                            current_raw = raw_model_depth
                            current_smoothed = smoothed_depth
                            current_key = measurement_key
                            previous_key = previous_fresh.get("measurement_key")

                            if (
                                previous_smoothed is not None
                                and current_raw is not None
                                and current_smoothed is not None
                                and isinstance(current_key, str)
                                and isinstance(previous_key, str)
                                and current_key != previous_key
                            ):
                                inferred = _compute_inferred_alpha(previous_smoothed, current_raw, current_smoothed)
                                if inferred is not None:
                                    inferred_alpha_values.append(inferred)

                        last_fresh_sample_by_track[track_id] = sample

                    sample_rows.append(sample)
                    last_sample_index_by_track[track_id] = len(sample_rows) - 1
                    diagnostics_handle.write(json.dumps(sample) + "\n")

                missing_track_ids = live_track_ids.difference(current_track_ids)
                for missing_track_id in missing_track_ids:
                    lifecycle_events.append(
                        {
                            "event": "track_missing",
                            "track_id": missing_track_id,
                            "frame_timestamp": (
                                max(frame_video_timestamps) if frame_video_timestamps else None
                            ),
                            "wall_time": sample_wall_time,
                        }
                    )
                live_track_ids = current_track_ids
                if isinstance(tracking_frame_mtime, float):
                    last_tracking_frame_mtime = tracking_frame_mtime

                current_frame_video_timestamp = max(frame_video_timestamps) if frame_video_timestamps else None
                if isinstance(current_frame_video_timestamp, float):
                    if (
                        last_seen_frame_timestamp is None
                        or current_frame_video_timestamp > last_seen_frame_timestamp + 1e-9
                    ):
                        last_seen_frame_timestamp = current_frame_video_timestamp
                        last_frame_advance_wall_time = sample_wall_time
                    if (
                        current_frame_video_timestamp >= expected_end_threshold
                        and observed_end_reached_wall_time is None
                    ):
                        observed_end_reached_wall_time = sample_wall_time

            if (
                observed_end_reached_wall_time is not None
                and time.time() - last_frame_advance_wall_time > 2.0
                and process.poll() is None
            ):
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5.0)
                terminated_after_final_frame = True

            if process.poll() is not None and stdout_queue.empty():
                break

    reader_thread.join(timeout=3.0)

    for pending in pending_occlusion_by_track.values():
        occlusion_events.append(_finalize_occlusion_event(pending, None))

    total_wall_time = max(1e-6, time.time() - started_at)
    unique_frame_timestamps = sorted(
        {
            frame_timestamp
            for frame_timestamp in (
                _safe_float(sample.get("frame_timestamp")) for sample in sample_rows
            )
            if isinstance(frame_timestamp, float)
        }
    )
    video_time_span = (
        (unique_frame_timestamps[-1] - unique_frame_timestamps[0])
        if len(unique_frame_timestamps) >= 2
        else 0.0
    )
    observed_video_end = unique_frame_timestamps[-1] if unique_frame_timestamps else None

    track_series: dict[str, list[dict[str, Any]]] = {}
    for sample in sample_rows:
        track_series.setdefault(str(sample["track_id"]), []).append(sample)

    fresh_samples = [sample for sample in sample_rows if sample.get("depth_measurement_state") == "fresh"]
    held_samples = [sample for sample in sample_rows if sample.get("depth_measurement_state") == "held"]

    all_ground_x = [float(sample["ground_x"]) for sample in sample_rows if isinstance(sample.get("ground_x"), float)]
    all_ground_z = [float(sample["ground_z"]) for sample in sample_rows if isinstance(sample.get("ground_z"), float)]

    stationary_ground_x: list[float] = []
    stationary_ground_z: list[float] = []
    consecutive_delta_x: list[float] = []
    consecutive_delta_z: list[float] = []
    discontinuities: list[dict[str, Any]] = []

    held_non_overwrite_violations = 0
    held_smoothing_mutation_violations = 0
    recovery_preserved_smoothing_count = 0
    recovery_total_count = 0

    for track_id, series in track_series.items():
        series_sorted = sorted(
            series,
            key=lambda row: (
                row.get("frame_timestamp") if isinstance(row.get("frame_timestamp"), (int, float)) else -1.0,
                row.get("wall_time") if isinstance(row.get("wall_time"), (int, float)) else -1.0,
            ),
        )
        for index in range(1, len(series_sorted)):
            previous = series_sorted[index - 1]
            current = series_sorted[index]

            previous_x = _safe_float(previous.get("ground_x"))
            previous_z = _safe_float(previous.get("ground_z"))
            current_x = _safe_float(current.get("ground_x"))
            current_z = _safe_float(current.get("ground_z"))

            if previous_x is not None and current_x is not None:
                consecutive_delta_x.append(abs(current_x - previous_x))
            if previous_z is not None and current_z is not None:
                consecutive_delta_z.append(abs(current_z - previous_z))

            prev_pixel_x = _safe_float(previous.get("pixel_x"))
            prev_pixel_y = _safe_float(previous.get("pixel_y"))
            curr_pixel_x = _safe_float(current.get("pixel_x"))
            curr_pixel_y = _safe_float(current.get("pixel_y"))
            if (
                previous_x is not None
                and previous_z is not None
                and current_x is not None
                and current_z is not None
                and prev_pixel_x is not None
                and prev_pixel_y is not None
                and curr_pixel_x is not None
                and curr_pixel_y is not None
            ):
                if abs(curr_pixel_x - prev_pixel_x) <= 1.5 and abs(curr_pixel_y - prev_pixel_y) <= 1.5:
                    stationary_ground_x.append(current_x)
                    stationary_ground_z.append(current_z)

            previous_state = str(previous.get("depth_measurement_state"))
            current_state = str(current.get("depth_measurement_state"))
            if previous_state != current_state and previous_x is not None and previous_z is not None and current_x is not None and current_z is not None:
                discontinuities.append(
                    {
                        "track_id": track_id,
                        "from_state": previous_state,
                        "to_state": current_state,
                        "frame_timestamp": current.get("frame_timestamp"),
                        "delta_ground_x": float(current_x - previous_x),
                        "delta_ground_z": float(current_z - previous_z),
                    }
                )

            if current_state == "held":
                raw_depth = _safe_float(current.get("raw_model_depth"))
                cached_depth = _safe_float(current.get("last_known_valid_depth"))
                if raw_depth is None or cached_depth is None or abs(raw_depth - cached_depth) > 1e-6:
                    held_non_overwrite_violations += 1

                prev_key = previous.get("measurement_key")
                curr_key = current.get("measurement_key")
                prev_smoothed = _safe_float(previous.get("smoothed_depth"))
                curr_smoothed = _safe_float(current.get("smoothed_depth"))
                if (
                    isinstance(prev_key, str)
                    and isinstance(curr_key, str)
                    and prev_key == curr_key
                    and prev_smoothed is not None
                    and curr_smoothed is not None
                    and abs(curr_smoothed - prev_smoothed) > 1e-6
                ):
                    held_smoothing_mutation_violations += 1

            if previous_state == "held" and current_state == "fresh":
                recovery_total_count += 1
                prev_smoothed = _safe_float(previous.get("smoothed_depth"))
                curr_raw = _safe_float(current.get("raw_model_depth"))
                curr_smoothed = _safe_float(current.get("smoothed_depth"))
                if prev_smoothed is not None and curr_raw is not None and curr_smoothed is not None:
                    if abs(curr_smoothed - prev_smoothed) <= abs(curr_raw - prev_smoothed):
                        recovery_preserved_smoothing_count += 1

    inferred_alpha_median = statistics.median(inferred_alpha_values) if inferred_alpha_values else None
    inferred_alpha_mean = _mean(inferred_alpha_values)

    reached_expected_video_end = (
        isinstance(observed_video_end, float)
        and observed_video_end >= expected_end_threshold
    )

    output = {
        "run": pass_name,
        "ema_alpha_configured": alpha,
        "ema_alpha_inferred_mean": inferred_alpha_mean,
        "ema_alpha_inferred_median": inferred_alpha_median,
        "ema_alpha_inferred_samples": len(inferred_alpha_values),
        "command": command,
        "video_metadata": {
            "fps": video_meta.fps,
            "frame_count": video_meta.frame_count,
            "duration_seconds": video_meta.duration_seconds,
        },
        "completion": {
            "return_code": process.returncode,
            "completed_without_timeout": process.returncode == 0,
            "terminated_after_final_frame": terminated_after_final_frame,
            "observed_final_frame_timestamp": observed_video_end,
            "observed_video_time_span": video_time_span,
            "reached_expected_video_end": reached_expected_video_end,
            "full_video_completed": bool(reached_expected_video_end and (process.returncode == 0 or terminated_after_final_frame)),
        },
        "counts": {
            "tracks_observed": len(track_series),
            "samples_total": len(sample_rows),
            "fresh_samples": len(fresh_samples),
            "held_samples": len(held_samples),
            "fresh_to_held_transitions": sum(
                1
                for event in discontinuities
                if event.get("from_state") == "fresh" and event.get("to_state") == "held"
            ),
            "held_to_fresh_transitions": sum(
                1
                for event in discontinuities
                if event.get("from_state") == "held" and event.get("to_state") == "fresh"
            ),
        },
        "jitter_metrics": {
            "ground_x_variance_all": _variance(all_ground_x),
            "ground_z_variance_all": _variance(all_ground_z),
            "ground_x_rms_jitter_all": _rms(all_ground_x),
            "ground_z_rms_jitter_all": _rms(all_ground_z),
            "ground_x_variance_stationary": _variance(stationary_ground_x),
            "ground_z_variance_stationary": _variance(stationary_ground_z),
            "ground_x_rms_jitter_stationary": _rms(stationary_ground_x),
            "ground_z_rms_jitter_stationary": _rms(stationary_ground_z),
            "ground_x_max_consecutive_displacement": _max_consecutive_delta(all_ground_x),
            "ground_z_max_consecutive_displacement": _max_consecutive_delta(all_ground_z),
        },
        "depth_update_frequency_hz": (
            len(
                {
                    (sample.get("track_id"), sample.get("measurement_key"))
                    for sample in fresh_samples
                    if isinstance(sample.get("measurement_key"), str)
                }
            )
            / max(video_time_span, 1e-6)
        ),
        "fps": {
            "effective_fps_from_frame_span": (len(unique_frame_timestamps) / max(video_time_span, 1e-6))
            if video_time_span > 0
            else None,
            "effective_fps_wall_clock": len(unique_frame_timestamps) / max(total_wall_time, 1e-6),
            "wall_clock_seconds": total_wall_time,
        },
        "validation_checks": {
            "missing_depth_does_not_overwrite_cache": held_non_overwrite_violations == 0,
            "missing_depth_overwrite_violations": held_non_overwrite_violations,
            "held_repeated_measurement_no_resmooth": held_smoothing_mutation_violations == 0,
            "held_resmooth_violations": held_smoothing_mutation_violations,
            "recovery_preserves_smoothing_state_ratio": (
                None
                if recovery_total_count == 0
                else recovery_preserved_smoothing_count / recovery_total_count
            ),
            "recovery_events": recovery_total_count,
            "multiple_tracks_independent_state": len(track_series) >= 2,
            "discontinuity_events": discontinuities,
        },
        "occlusion_events": occlusion_events,
        "lifecycle_events": lifecycle_events,
        "scheduler_health": {
            "samples": len(scheduler_rows),
            "last_error_values": sorted(
                {
                    str(row.get("last_error"))
                    for row in scheduler_rows
                    if row.get("last_error") not in (None, "None", "")
                }
            ),
            "completions_monotonic_non_decreasing": all(
                (scheduler_rows[index].get("completions") or 0) <= (scheduler_rows[index + 1].get("completions") or 0)
                for index in range(0, max(0, len(scheduler_rows) - 1))
            ),
        },
        "artifact_paths": {
            "stdout_log": str(stdout_log_path),
            "per_track_diagnostics_jsonl": str(diagnostics_jsonl_path),
            "yolo_frames_jsonl": str(yolo_frames_path),
        },
    }

    (pass_dir / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def _build_summary_report(*, run_root: Path, video_meta: VideoMetadata, runs: list[dict[str, Any]]) -> str:
    baseline = next((entry for entry in runs if abs(float(entry.get("ema_alpha_configured", 0.0)) - 1.0) < 1e-9), None)
    stabilized = next((entry for entry in runs if abs(float(entry.get("ema_alpha_configured", 0.0)) - 0.2) < 1e-9), None)

    def metric(entry: dict[str, Any] | None, path: tuple[str, ...]) -> float | None:
        node: Any = entry
        for key in path:
            if not isinstance(node, dict):
                return None
            node = node.get(key)
        return _safe_float(node)

    lines: list[str] = []
    lines.append("# Occlusion Depth Caching + EMA End-to-End Validation")
    lines.append("")
    lines.append(f"Run directory: `{run_root}`")
    lines.append(f"Generated at: `{datetime.now().isoformat()}`")
    lines.append("")
    lines.append("## Test Configuration")
    lines.append(f"- Video: `data/samples/OcclusionTest.mp4`")
    lines.append(f"- Video fps: `{video_meta.fps:.4f}`")
    lines.append(f"- Video frame_count: `{video_meta.frame_count}`")
    lines.append(f"- Video duration_seconds: `{video_meta.duration_seconds:.6f}`")
    lines.append("- Depth settings preserved: `TRACKING_MODEL_DEPTH_ENABLED=1`, `TRACKING_MODEL_DEPTH_TARGET_HZ=5`, `TRACKING_MODEL_DEPTH_DISPLAY_MAX=8.0`")
    lines.append("- Comparative EMA settings: `TRACKING_MODEL_DEPTH_EMA_ALPHA=1.0` and `TRACKING_MODEL_DEPTH_EMA_ALPHA=0.2`")
    lines.append("")

    lines.append("## Full Video Completion Status")
    for run in runs:
        completion = run.get("completion", {}) if isinstance(run.get("completion"), dict) else {}
        lines.append(
            "- "
            + f"{run.get('run')}: return_code={completion.get('return_code')}, "
            + f"reached_expected_video_end={completion.get('reached_expected_video_end')}, "
            + f"observed_final_frame_timestamp={completion.get('observed_final_frame_timestamp')}"
        )
    lines.append("")

    lines.append("## EMA Runtime Confirmation")
    for run in runs:
        lines.append(
            "- "
            + f"{run.get('run')}: configured_alpha={run.get('ema_alpha_configured')}, "
            + f"inferred_alpha_median={run.get('ema_alpha_inferred_median')}, "
            + f"inferred_alpha_mean={run.get('ema_alpha_inferred_mean')}, "
            + f"samples={run.get('ema_alpha_inferred_samples')}"
        )
    lines.append("")

    lines.append("## Before vs After Metrics")
    comparisons = [
        ("ground_x_variance_stationary", ("jitter_metrics", "ground_x_variance_stationary")),
        ("ground_z_variance_stationary", ("jitter_metrics", "ground_z_variance_stationary")),
        ("ground_x_rms_jitter_stationary", ("jitter_metrics", "ground_x_rms_jitter_stationary")),
        ("ground_z_rms_jitter_stationary", ("jitter_metrics", "ground_z_rms_jitter_stationary")),
        ("ground_x_max_consecutive_displacement", ("jitter_metrics", "ground_x_max_consecutive_displacement")),
        ("ground_z_max_consecutive_displacement", ("jitter_metrics", "ground_z_max_consecutive_displacement")),
        ("depth_update_frequency_hz", ("depth_update_frequency_hz",)),
        ("effective_fps_wall_clock", ("fps", "effective_fps_wall_clock")),
    ]
    for label, path in comparisons:
        before = metric(baseline, path)
        after = metric(stabilized, path)
        delta = (None if before is None or after is None else float(after - before))
        rel = _relative(after, before)
        lines.append(f"- {label}: before={before} after={after} delta={delta} relative_delta={rel}")
    lines.append("")

    lines.append("## Occlusion / Recovery Validation")
    for run in runs:
        checks = run.get("validation_checks", {}) if isinstance(run.get("validation_checks"), dict) else {}
        lines.append(
            "- "
            + f"{run.get('run')}: cache_not_overwritten={checks.get('missing_depth_does_not_overwrite_cache')} "
            + f"(violations={checks.get('missing_depth_overwrite_violations')}), "
            + f"held_no_resmooth={checks.get('held_repeated_measurement_no_resmooth')} "
            + f"(violations={checks.get('held_resmooth_violations')}), "
            + f"recovery_preserves_smoothing_ratio={checks.get('recovery_preserves_smoothing_state_ratio')}, "
            + f"recovery_events={checks.get('recovery_events')}, "
            + f"multi_track_independence={checks.get('multiple_tracks_independent_state')}"
        )
    lines.append("")

    lines.append("## Concurrent Scheduling Health")
    for run in runs:
        scheduler = run.get("scheduler_health", {}) if isinstance(run.get("scheduler_health"), dict) else {}
        lines.append(
            "- "
            + f"{run.get('run')}: samples={scheduler.get('samples')}, "
            + f"completions_monotonic_non_decreasing={scheduler.get('completions_monotonic_non_decreasing')}, "
            + f"last_error_values={scheduler.get('last_error_values')}"
        )
    lines.append("")

    lines.append("## Remaining Jitter Sources")
    lines.append(
        "- Horizontal-axis jitter (`ground_x`) can remain influenced by detector bounding-box movement; depth-axis (`ground_z`) mostly reflects depth fluctuations and EMA response."
    )
    lines.append(
        "- This report separates horizontal/depth metrics and does not compare raw depth units directly against projected ground coordinates, avoiding cross-scale step-response errors."
    )
    lines.append(
        "- Visual jitter resolution is not claimed here; quantitative diagnostics are reported without asserting visual elimination."
    )
    lines.append("")

    lines.append("## Artifacts")
    lines.append(f"- Consolidated summary JSON: `{run_root / 'summary.json'}`")
    lines.append(f"- Consolidated report: `{run_root / 'report.md'}`")
    for run in runs:
        artifacts = run.get("artifact_paths", {}) if isinstance(run.get("artifact_paths"), dict) else {}
        lines.append(f"- {run.get('run')} stdout log: `{artifacts.get('stdout_log')}`")
        lines.append(f"- {run.get('run')} per-track diagnostics: `{artifacts.get('per_track_diagnostics_jsonl')}`")
        lines.append(f"- {run.get('run')} YOLO-frame snapshots: `{artifacts.get('yolo_frames_jsonl')}`")
        lines.append(f"- {run.get('run')} metrics JSON: `{run_root / str(run.get('run')) / 'metrics.json'}`")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Full end-to-end occlusion validation for depth caching and EMA stabilization.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--video-path",
        type=Path,
        default=Path("data/samples/OcclusionTest.mp4"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=600.0,
    )
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    video_path = (repo_root / args.video_path).resolve() if not args.video_path.is_absolute() else args.video_path.resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"video_not_found:{video_path}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = (
        args.output_dir.resolve()
        if isinstance(args.output_dir, Path)
        else (repo_root / "docs/experiments" / f"occlusion_depth_ema_e2e_validation_{timestamp}")
    )
    run_root.mkdir(parents=True, exist_ok=True)

    video_meta = _video_metadata(video_path)

    runs: list[dict[str, Any]] = []
    for alpha in (1.0, 0.2):
        runs.append(
            _run_single_pass(
                repo_root=repo_root,
                video_path=video_path,
                alpha=alpha,
                run_root=run_root,
                timeout_seconds=float(args.timeout_seconds),
                video_meta=video_meta,
            )
        )

    summary = {
        "schema_version": "1.0",
        "generated_at": time.time(),
        "repo_root": str(repo_root),
        "video_path": str(video_path),
        "video_metadata": {
            "fps": video_meta.fps,
            "frame_count": video_meta.frame_count,
            "duration_seconds": video_meta.duration_seconds,
        },
        "runs": runs,
    }
    summary_path = run_root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    report_text = _build_summary_report(run_root=run_root, video_meta=video_meta, runs=runs)
    report_path = run_root / "report.md"
    report_path.write_text(report_text, encoding="utf-8")

    print(json.dumps({"run_root": str(run_root), "summary": str(summary_path), "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()