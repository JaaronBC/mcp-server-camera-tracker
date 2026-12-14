from __future__ import annotations

import os
from pathlib import Path

from camera_tracker.core.config import (
    resolve_captures_dir,
    resolve_depth_models_dir,
    resolve_project_root,
)

PROJECT_ROOT = resolve_project_root(Path(__file__))
CAPTURES_DIR = resolve_captures_dir(Path(__file__))
LATEST_TRACKING_FRAME_PATH = CAPTURES_DIR / "latest_tracking_frame.json"
LATEST_RADAR_STATE_PATH = CAPTURES_DIR / "latest_radar_state.json"
LATEST_TRACKING_ESTIMATE_DIAGNOSTICS_PATH = CAPTURES_DIR / "latest_tracking_estimate_diagnostics.json"
LATEST_TRACKING_IDENTITY_SNAPSHOT_PATH = CAPTURES_DIR / "latest_tracking_identity_snapshot.json"
LATEST_TRACKING_PREDICTION_DETECTION_ADVISORIES_PATH = (
    CAPTURES_DIR / "latest_tracking_prediction_detection_advisories.json"
)
RADAR_DEPTH_COVERAGE_HISTORY_PATH = CAPTURES_DIR / "radar_depth_coverage_history.jsonl"
GROUND_CALIBRATION_PATH = CAPTURES_DIR / "ground_plane_calibration.json"

WINDOW_NAME = "Counter-UAS Dashboard Demo"
RADAR_TRAIL_LENGTH = 20
RADAR_STALE_SECONDS = 1.5
RADAR_LOST_SECONDS = 3.5
LIVE_DATA_STALE_FOR_SIM_SECONDS = 2.0
SIM_UPDATE_HZ = 10.0
RENDER_HZ = 20.0
MAX_GROUND_X = 10.0
AGENT_GROUND_BLEND_FACTOR = 0.35
AGENT_GROUND_MAX_CORRECTION = 1.5


def _env_positive_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        parsed = float(raw)
    except ValueError:
        return default
    if parsed <= 0:
        return default
    return parsed


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None:
        return default
    value = raw.strip()
    if not value:
        return default
    return Path(value).expanduser()


def _env_positive_int(
    name: str,
    default: int,
    *,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    raw = os.getenv(name)
    if raw is None:
        value = int(default)
    else:
        try:
            value = int(float(raw))
        except ValueError:
            value = int(default)
    if maximum is not None:
        value = min(maximum, value)
    return max(minimum, value)


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    normalized = raw.strip().lower()
    return normalized in {"1", "true", "yes", "on"}


TRACKING_FEEDBACK_CONSUMER_DECISIONS_PATH = _env_path(
    "PHASE16E_TRACKING_FEEDBACK_CONSUMER_DECISIONS_PATH",
    CAPTURES_DIR / "tracking_feedback_consumer_decisions.jsonl",
)
TRACKING_ESTIMATE_DIAGNOSTICS_HISTORY_PATH = _env_path(
    "PHASE16E_TRACKING_ESTIMATE_DIAGNOSTICS_HISTORY_PATH",
    CAPTURES_DIR / "tracking_estimate_diagnostics_history.jsonl",
)
TRACKING_PREDICTION_DETECTION_ADVISORY_HISTORY_PATH = _env_path(
    "PHASE16E_TRACKING_PREDICTION_ADVISORY_HISTORY_PATH",
    CAPTURES_DIR / "tracking_prediction_detection_advisories_history.jsonl",
)
TRACKING_DECISION_IPC_ENABLED = _env_flag_enabled(
    "PHASE2D_TRACKING_DECISION_IPC_ENABLED",
    False,
)
TRACKING_DECISION_TOOL_REQUESTS_PATH = _env_path(
    "PHASE2D_TRACKING_DECISION_TOOL_REQUESTS_PATH",
    CAPTURES_DIR / "tracking_decision_tool_requests.jsonl",
)
TRACKING_DECISION_TOOL_RESULTS_PATH = _env_path(
    "PHASE2D_TRACKING_DECISION_TOOL_RESULTS_PATH",
    CAPTURES_DIR / "tracking_decision_tool_results.jsonl",
)
TRACKING_TERMINAL_FOLLOW_UP_DECISIONS_PATH = _env_path(
    "PHASE2D_TRACKING_TERMINAL_FOLLOW_UP_DECISIONS_PATH",
    CAPTURES_DIR / "tracking_terminal_follow_up_decisions.jsonl",
)
LATEST_TRACKING_DECISION_REQUEST_INDEX_PATH = _env_path(
    "PHASE2D_TRACKING_DECISION_REQUEST_INDEX_PATH",
    CAPTURES_DIR / "latest_tracking_decision_request_index.json",
)
LATEST_TRACKING_DECISION_RESULT_INDEX_PATH = _env_path(
    "PHASE2D_TRACKING_DECISION_RESULT_INDEX_PATH",
    CAPTURES_DIR / "latest_tracking_decision_result_index.json",
)
TRACKING_DECISION_IPC_MAX_RESULTS_PER_POLL = int(
    _env_positive_int("PHASE2D_TRACKING_DECISION_IPC_MAX_RESULTS_PER_POLL", 8)
)
LATEST_OPERATOR_TRACKING_FEEDBACK_PATH = _env_path(
    "PHASE16E_OPERATOR_FEEDBACK_PATH",
    CAPTURES_DIR / "operator_tracking_feedback.json",
)
LATEST_TRACKING_IDENTITY_REASSOCIATION_INTENTS_PATH = _env_path(
    "PHASE2D_IDENTITY_REASSOCIATION_INTENTS_PATH",
    CAPTURES_DIR / "tracking_identity_reassociation_intents.json",
)
LATEST_TRACKING_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH = _env_path(
    "PHASE2D_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH",
    CAPTURES_DIR / "tracking_identity_reassociation_ack_ledger.json",
)
TRACKING_IDENTITY_REASSOCIATION_ENABLED = _env_flag_enabled(
    "PHASE2D_IDENTITY_REASSOCIATION_ENABLED",
    False,
)
TRACKING_IDENTITY_REASSOCIATION_MAX_INTENTS_PER_POLL = int(
    _env_positive_int("PHASE2D_IDENTITY_REASSOCIATION_MAX_INTENTS_PER_POLL", 8)
)
TRACKING_IDENTITY_REASSOCIATION_MAX_ACK_ENTRIES = int(
    _env_positive_int("PHASE2D_IDENTITY_REASSOCIATION_MAX_ACK_ENTRIES", 2048)
)
TRACKING_IDENTITY_REASSOCIATION_POLL_INTERVAL_SECONDS = _env_positive_float(
    "PHASE2D_IDENTITY_REASSOCIATION_POLL_INTERVAL_SECONDS",
    0.25,
)
MAX_GROUND_Z = _env_positive_float("DASHBOARD_MAX_GROUND_Z", 20.0)
TRACKING_MISSING_TRACK_GRACE_SECONDS = _env_positive_float(
    "TRACKING_MISSING_TRACK_GRACE_SECONDS",
    1.5,
)
TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS = _env_positive_float(
    "TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS",
    0.5,
)
TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS = _env_positive_float(
    "TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS",
    6.0,
)
TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED = _env_flag_enabled(
    "TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED",
    False,
)
TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS = int(
    _env_positive_int("TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS", 1, maximum=4)
)
TRACKING_EXPERIMENTAL_QUEUE_CAPACITY = int(
    _env_positive_int("TRACKING_EXPERIMENTAL_QUEUE_CAPACITY", 64)
)
TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS = _env_positive_float(
    "TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS",
    8.0,
)
TRACKING_EXPERIMENTAL_MAX_NONTERMINAL_INVESTIGATIONS = int(
    _env_positive_int("TRACKING_EXPERIMENTAL_MAX_NONTERMINAL_INVESTIGATIONS", 256)
)
TRACKING_EXPERIMENTAL_MAX_FOLLOW_UP_PENDING = int(
    _env_positive_int("TRACKING_EXPERIMENTAL_MAX_FOLLOW_UP_PENDING", 128)
)
IDENTITY_REGISTRY_ENABLED = _env_flag_enabled(
    "IDENTITY_REGISTRY_ENABLED",
    False,
)
IDENTITY_REGISTRY_HISTORY_LIMIT = _env_positive_int("IDENTITY_REGISTRY_HISTORY_LIMIT", 20)
IDENTITY_REGISTRY_TEMPORARY_LOSS_SECONDS = _env_positive_float(
    "IDENTITY_REGISTRY_TEMPORARY_LOSS_SECONDS",
    1.5,
)
IDENTITY_REGISTRY_RETIREMENT_SECONDS = _env_positive_float(
    "IDENTITY_REGISTRY_RETIREMENT_SECONDS",
    8.0,
)
IDENTITY_REGISTRY_MAX_RETIRED = _env_positive_int("IDENTITY_REGISTRY_MAX_RETIRED", 256)
IDENTITY_SNAPSHOT_BRIDGE_ENABLED = _env_flag_enabled(
    "IDENTITY_SNAPSHOT_BRIDGE_ENABLED",
    False,
)
TRACKING_STABLE_IDENTITY_VISUALIZATION_ENABLED = _env_flag_enabled(
    "PHASE2E_STABLE_IDENTITY_VISUALIZATION_ENABLED",
    False,
)
TRACKING_MODEL_DEPTH_ENABLED = _env_flag_enabled(
    "TRACKING_MODEL_DEPTH_ENABLED",
    False,
)
TRACKING_MODEL_DEPTH_TARGET_HZ = _env_positive_float(
    "TRACKING_MODEL_DEPTH_TARGET_HZ",
    5.0,
)
TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS = _env_positive_float(
    "TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS",
    0.6,
)
TRACKING_MODEL_DEPTH_SAMPLE_MARGIN_RATIO = _env_positive_float(
    "TRACKING_MODEL_DEPTH_SAMPLE_MARGIN_RATIO",
    0.15,
)
TRACKING_MODEL_DEPTH_MIN_FINITE_RATIO = _env_positive_float(
    "TRACKING_MODEL_DEPTH_MIN_FINITE_RATIO",
    0.95,
)
TRACKING_MODEL_DEPTH_MIN_POSITIVE_RATIO = _env_positive_float(
    "TRACKING_MODEL_DEPTH_MIN_POSITIVE_RATIO",
    0.95,
)
TRACKING_MODEL_DEPTH_MODEL_PATH = _env_path(
    "TRACKING_MODEL_DEPTH_MODEL_PATH",
    resolve_depth_models_dir(Path(__file__)) / "yolo26n-depth.pt",
)
TRACKING_MODEL_DEPTH_DEVICE = os.getenv("TRACKING_MODEL_DEPTH_DEVICE", "auto").strip().lower() or "auto"
TRACKING_MODEL_DEPTH_DISPLAY_MAX = _env_positive_float(
    "TRACKING_MODEL_DEPTH_DISPLAY_MAX",
    8.0,
)
TRACKING_MODEL_DEPTH_EMA_ALPHA = _env_positive_float(
    "TRACKING_MODEL_DEPTH_EMA_ALPHA",
    0.2,
)
IDENTITY_SNAPSHOT_FRESHNESS_SECONDS = _env_positive_float(
    "IDENTITY_SNAPSHOT_FRESHNESS_SECONDS",
    3.0,
)
IDENTITY_SNAPSHOT_MAX_IDENTITIES = _env_positive_int("IDENTITY_SNAPSHOT_MAX_IDENTITIES", 64)
IDENTITY_SNAPSHOT_MAX_HISTORY_PER_IDENTITY = int(
    _env_positive_int("IDENTITY_SNAPSHOT_MAX_HISTORY_PER_IDENTITY", 12)
)
IDENTITY_SNAPSHOT_MAX_HISTORICAL_TRACK_IDS = int(
    _env_positive_int("IDENTITY_SNAPSHOT_MAX_HISTORICAL_TRACK_IDS", 12)
)
IDENTITY_SNAPSHOT_MAX_PAYLOAD_BYTES = int(
    _env_positive_int("IDENTITY_SNAPSHOT_MAX_PAYLOAD_BYTES", 262144, minimum=1024)
)
UDP_TRACKING_HOST = "127.0.0.1"
UDP_TRACKING_PORT = 5005
