# MCP tool that reads latest UDP tracking payloads and returns normalized detection frames.
import json
import socket
import time
from pathlib import Path
from typing import Any

from ..process import dashboard_process_status
from camera_tracker.core.config import resolve_captures_dir
from camera_tracker.mcp.registry import mcp

FRAME_RECEIVE_TIMEOUT_SECONDS = 4
CAPTURES_DIR = resolve_captures_dir(Path(__file__))
LATEST_RADAR_STATE_PATH = CAPTURES_DIR / "latest_radar_state.json"


def _read_latest_radar_state() -> dict[str, Any] | None:
    if not LATEST_RADAR_STATE_PATH.is_file():
        return None
    try:
        payload = json.loads(LATEST_RADAR_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


@mcp.tool()
def detect_objects(address: list[str | int]) -> str:
    # Implements detect objects behavior for this module.
    """Return the newest available tracking frame from a UDP address."""
    if (
        len(address) != 2
        or not isinstance(address[0], str)
        or not address[0]
        or not isinstance(address[1], int)
        or isinstance(address[1], bool)
        or not 1 <= address[1] <= 65535
    ):
        raise ValueError(
            "address must contain a non-empty host string and a UDP port "
            "integer between 1 and 65535"
        )

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind((address[0], address[1]))
        sock.settimeout(FRAME_RECEIVE_TIMEOUT_SECONDS)
        try:
            data, _ = sock.recvfrom(65535)
        except TimeoutError:
            process_status = dashboard_process_status()
            running = bool(process_status.get("running", False))
            radar_state = _read_latest_radar_state()
            camera_status = radar_state.get("camera_status") if isinstance(radar_state, dict) else None
            detector_status = radar_state.get("detector_status") if isinstance(radar_state, dict) else None
            radar_timestamp = radar_state.get("timestamp") if isinstance(radar_state, dict) else None

            runtime_stopped = (
                isinstance(camera_status, str)
                and camera_status.strip().lower() == "stopped"
            ) or (
                isinstance(detector_status, str)
                and detector_status.strip().lower() == "stopped"
            )

            effective_running = bool(running and not runtime_stopped)
            status_payload = {
                "time": time.time(),
                "detections": [],
                "status": "frame_timeout" if effective_running else "dashboard_stopped",
                "error": "udp_frame_timeout" if effective_running else "dashboard_not_running",
                "dashboard_running": effective_running,
                "process_running": running,
                "runtime_stopped": runtime_stopped,
                "camera_status": camera_status,
                "detector_status": detector_status,
                "radar_state_timestamp": radar_timestamp,
            }
            return json.dumps(status_payload)

        # Ignore queued older frames and return the most recent one available.
        sock.setblocking(False)
        while True:
            try:
                data, _ = sock.recvfrom(65535)
            except BlockingIOError:
                break

    message = json.loads(data.decode("utf-8"))
    return json.dumps(message)
