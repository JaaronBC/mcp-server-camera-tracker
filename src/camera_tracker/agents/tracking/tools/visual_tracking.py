"""Tracking tool registration for visual association simulation."""

from __future__ import annotations

from typing import Any

from camera_tracker.mcp.registry import mcp
from .. import visual_tracking_runtime


@mcp.tool()
def simulate_visual_tracking_association(
    detections: list[dict[str, Any]],
    frame_reference: str | None = None,
    event_reasons: list[str] | None = None,
    timeout_seconds: float = 1.0,
) -> dict[str, Any]:
    return visual_tracking_runtime.simulate_visual_tracking_association(
        detections=detections,
        frame_reference=frame_reference,
        event_reasons=event_reasons,
        timeout_seconds=timeout_seconds,
    )
