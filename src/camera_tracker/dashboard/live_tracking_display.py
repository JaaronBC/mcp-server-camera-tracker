from __future__ import annotations

import argparse
import threading
import sys
from pathlib import Path

from camera_tracker.core.config import resolve_project_root

PROJECT_ROOT = resolve_project_root(Path(__file__))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera_tracker.perception.runtime_support import (
    apply_tracking_observation_update,
    apply_tracking_agent_updates_to_tracks,
    build_relative_depth_coverage_text,
    build_tracking_detection_id,
    compute_relative_depth_coverage,
    estimate_relative_depth_from_image_geometry,
    normalize_position_metadata,
    summarize_tracking_agent_observation_metrics,
)
from camera_tracker.core.observability.state_publisher import build_tracking_frame_message
from camera_tracker.agents.tracking.status_runtime import (
    build_tracking_agent_health_legend_text,
    build_tracking_agent_status_text,
    build_tracking_debug_toggle_hint,
    classify_tracking_agent_health,
    tracking_agent_health_color,
)

from .config import CAPTURES_DIR
from .radar_loop import run_radar_loop
from .rendering import render_dashboard
from .state import SharedDashboardState
from .timing_trace import timing_trace
from .tracking_loop import resolve_model_path, run_live_tracking_loop

__all__ = [
    "apply_tracking_observation_update",
    "apply_tracking_agent_updates_to_tracks",
    "build_relative_depth_coverage_text",
    "build_tracking_detection_id",
    "compute_relative_depth_coverage",
    "estimate_relative_depth_from_image_geometry",
    "normalize_position_metadata",
    "summarize_tracking_agent_observation_metrics",
    "build_tracking_agent_health_legend_text",
    "build_tracking_agent_status_text",
    "build_tracking_debug_toggle_hint",
    "classify_tracking_agent_health",
    "tracking_agent_health_color",
    "resolve_model_path",
    "run_live_tracking_loop",
    "run_radar_loop",
    "build_tracking_message",
    "main",
]


def build_tracking_message(timestamp: float, detections: list[dict]) -> dict:
    return build_tracking_frame_message(timestamp, detections)


def main(video_path: str | None = None) -> None:
    CAPTURES_DIR.mkdir(parents=True, exist_ok=True)

    state = SharedDashboardState(video_path=video_path)

    tracking_thread = threading.Thread(
        target=run_live_tracking_loop,
        args=(state, video_path),
        daemon=True,
    )
    radar_thread = threading.Thread(target=run_radar_loop, args=(state,), daemon=True)

    tracking_thread.start()
    radar_thread.start()

    try:
        render_dashboard(state)
    finally:
        with state.lock:
            state.running = False

        tracking_thread.join(timeout=2.0)
        radar_thread.join(timeout=2.0)
        timing_trace.finalize(
            context={
                "video_path": video_path,
                "source": "live_tracking_display.main",
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the live tracking dashboard")
    parser.add_argument("--video-path", help="Path to a video file to track")
    main(video_path=parser.parse_args().video_path)
