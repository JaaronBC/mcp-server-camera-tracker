from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    ratio = max(0.0, min(1.0, percentile / 100.0))
    index = int(round((len(sorted_values) - 1) * ratio))
    return sorted_values[index]


def _summary(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"avg": None, "median": None, "p95": None, "p99": None, "max": None}
    return {
        "avg": sum(values) / len(values),
        "median": _percentile(values, 50.0),
        "p95": _percentile(values, 95.0),
        "p99": _percentile(values, 99.0),
        "max": max(values),
    }


def _safe_source_timestamp_seconds(capture: Any) -> float | None:
    try:
        pos_msec = capture.get(cv2.CAP_PROP_POS_MSEC)
    except Exception:
        return None
    if not isinstance(pos_msec, (int, float)):
        return None
    if pos_msec < 0.0:
        return None
    value = float(pos_msec) / 1000.0
    if value != value or value in {float("inf"), float("-inf")}:
        return None
    return value


def run_probe(
    *,
    video_path: Path,
    resize_width: int,
    resize_height: int,
    display: bool,
    stall_timeout_ms: float,
) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"unable_to_open_video:{video_path}")

    source_fps_raw = capture.get(cv2.CAP_PROP_FPS)
    source_fps = float(source_fps_raw) if isinstance(source_fps_raw, (int, float)) and source_fps_raw > 0 else None
    source_frame_interval = (1.0 / source_fps) if isinstance(source_fps, float) and source_fps > 0 else None
    source_frame_count_raw = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    source_frame_count = int(source_frame_count_raw) if isinstance(source_frame_count_raw, (int, float)) and source_frame_count_raw > 0 else None

    decode_latencies_ms: list[float] = []
    resize_latencies_ms: list[float] = []
    pacing_sleep_ms: list[float] = []
    source_delta_ms: list[float] = []
    presentation_delta_ms: list[float] = []
    presentation_lag_ms: list[float] = []

    successful_frames = 0
    read_failures = 0
    stall_timeout_count = 0
    source_timestamp_present_count = 0

    first_source_timestamp: float | None = None
    previous_source_timestamp: float | None = None
    previous_present_perf: float | None = None

    playback_wall_start = time.time()
    playback_perf_start = time.perf_counter()

    try:
        while True:
            decode_start = time.perf_counter()
            ok, frame = capture.read()
            decode_done = time.perf_counter()
            decode_latencies_ms.append((decode_done - decode_start) * 1000.0)

            if not ok:
                read_failures += 1
                break

            source_timestamp = _safe_source_timestamp_seconds(capture)
            if isinstance(source_timestamp, float):
                source_timestamp_present_count += 1
                if first_source_timestamp is None:
                    first_source_timestamp = source_timestamp
                if isinstance(previous_source_timestamp, float):
                    source_delta_ms.append((source_timestamp - previous_source_timestamp) * 1000.0)
                previous_source_timestamp = source_timestamp

            resize_start = time.perf_counter()
            _ = cv2.resize(frame, (resize_width, resize_height), interpolation=cv2.INTER_LINEAR)
            resize_done = time.perf_counter()
            resize_latencies_ms.append((resize_done - resize_start) * 1000.0)

            if isinstance(first_source_timestamp, float) and isinstance(source_timestamp, float):
                target_offset_seconds = max(0.0, source_timestamp - first_source_timestamp)
            elif isinstance(source_frame_interval, float):
                target_offset_seconds = float(successful_frames) * source_frame_interval
            else:
                target_offset_seconds = 0.0

            target_present_perf = playback_perf_start + target_offset_seconds
            sleep_seconds = max(0.0, target_present_perf - resize_done)
            if sleep_seconds > 0.0:
                time.sleep(sleep_seconds)
            pacing_sleep_ms.append(sleep_seconds * 1000.0)

            if display:
                cv2.imshow("recorded_video_playback_probe", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            present_perf = time.perf_counter()
            successful_frames += 1

            if isinstance(previous_present_perf, float):
                delta_ms = (present_perf - previous_present_perf) * 1000.0
                presentation_delta_ms.append(delta_ms)
                if delta_ms > stall_timeout_ms:
                    stall_timeout_count += 1
            previous_present_perf = present_perf

            lag_ms = max(0.0, (present_perf - target_present_perf) * 1000.0)
            presentation_lag_ms.append(lag_ms)
    finally:
        capture.release()
        if display:
            cv2.destroyAllWindows()

    playback_perf_end = time.perf_counter()
    playback_wall_end = time.time()

    wall_duration_seconds = max(0.0, playback_wall_end - playback_wall_start)
    active_processing_seconds = max(0.0, sum(decode_latencies_ms) / 1000.0 + sum(resize_latencies_ms) / 1000.0)
    presentation_duration_seconds = max(0.0, playback_perf_end - playback_perf_start)

    report: dict[str, Any] = {
        "video_path": str(video_path),
        "source": {
            "fps": source_fps,
            "frame_count": source_frame_count,
            "timestamp_samples": source_timestamp_present_count,
        },
        "counts": {
            "successful_frames": successful_frames,
            "read_failures": read_failures,
            "stall_timeouts_over_threshold": stall_timeout_count,
            "stall_timeout_threshold_ms": float(stall_timeout_ms),
        },
        "durations_seconds": {
            "wall_clock_playback_duration": wall_duration_seconds,
            "presentation_duration": presentation_duration_seconds,
            "active_processing_duration": active_processing_seconds,
        },
        "rates_fps": {
            "presentation_fps_wall_clock": (
                successful_frames / wall_duration_seconds if wall_duration_seconds > 0 else None
            ),
            "processing_throughput_fps_active_processing": (
                successful_frames / active_processing_seconds if active_processing_seconds > 0 else None
            ),
        },
        "latency_ms": {
            "decode": _summary(decode_latencies_ms),
            "resize": _summary(resize_latencies_ms),
            "pacing_sleep": _summary(pacing_sleep_ms),
            "source_timestamp_delta": _summary(source_delta_ms),
            "presentation_delta": _summary(presentation_delta_ms),
            "presentation_lag": _summary(presentation_lag_ms),
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Recorded-video playback timing probe")
    parser.add_argument("--video-path", type=Path, required=True)
    parser.add_argument("--resize-width", type=int, default=1280)
    parser.add_argument("--resize-height", type=int, default=720)
    parser.add_argument("--display", action="store_true", help="Enable GUI presentation via cv2.imshow")
    parser.add_argument("--stall-timeout-ms", type=float, default=100.0)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    report = run_probe(
        video_path=args.video_path.expanduser().resolve(),
        resize_width=max(1, int(args.resize_width)),
        resize_height=max(1, int(args.resize_height)),
        display=bool(args.display),
        stall_timeout_ms=max(1.0, float(args.stall_timeout_ms)),
    )

    if isinstance(args.output_json, Path):
        output_path = args.output_json.expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
