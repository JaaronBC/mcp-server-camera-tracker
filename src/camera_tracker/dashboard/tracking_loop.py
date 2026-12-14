from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
import socket
import time
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

from camera_tracker.core.config import resolve_detection_models_dir, resolve_project_root
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.dashboard.config import CAPTURES_DIR
from camera_tracker.perception.calibration import GroundPlaneCalibration, load_ground_plane_calibration
from camera_tracker.agents.orchestration.coordinator import AgentCoordinator
from camera_tracker.agents.tracking.agent_tracking import (
    AsyncVisualTrackingRuntime,
    LLMVisualTrackingAgent,
    _validate_tracking_decision_payload,
    encode_frame_as_data_url,
)
from camera_tracker.core.evidence.evidence_packaging import TrackingEvidencePackager
from camera_tracker.agents.tracking.estimate_proposals import TrackingEstimateProposalEngine
from camera_tracker.core.evidence.evidence_store import TrackingEvidenceStore
from camera_tracker.perception.frame_transformer import build_tracking_frame_outputs
from camera_tracker.perception.model_depth_runtime import ModelDepthRuntime
from camera_tracker.core.communication.observation_feedback import TrackingObservationFeedbackConsumer
from camera_tracker.perception.runtime_support import (
    apply_tracking_agent_metric_update_to_state,
    apply_tracking_observation_update,
    commit_live_tracking_frame_state,
    summarize_tracking_agent_observation_metrics,
    submit_tracking_runtime_candidates,
)
from camera_tracker.core.runtime.identity_registry import PersistentIdentityRegistry
from camera_tracker.core.observability.state_publisher import (
    build_tracking_frame_message,
    publish_tracking_frame_message,
    write_json_payload,
)
from camera_tracker.agents.orchestration.runtime.tracking_decision_ipc import TrackingDecisionIpcTransport
from . import tracking_prediction_runtime
from .identity_reassociation_consumer import IdentityReassociationIntentConsumer
from .demo_model_depth_contract import build_demonstration_model_depth_measurement

from .config import (
    GROUND_CALIBRATION_PATH,
    LATEST_TRACKING_ESTIMATE_DIAGNOSTICS_PATH,
    LATEST_TRACKING_FRAME_PATH,
    LATEST_TRACKING_PREDICTION_DETECTION_ADVISORIES_PATH,
    TRACKING_ESTIMATE_DIAGNOSTICS_HISTORY_PATH,
    TRACKING_PREDICTION_DETECTION_ADVISORY_HISTORY_PATH,
    LATEST_OPERATOR_TRACKING_FEEDBACK_PATH,
    TRACKING_FEEDBACK_CONSUMER_DECISIONS_PATH,
    TRACKING_DECISION_IPC_ENABLED,
    TRACKING_DECISION_TOOL_REQUESTS_PATH,
    TRACKING_DECISION_TOOL_RESULTS_PATH,
    TRACKING_TERMINAL_FOLLOW_UP_DECISIONS_PATH,
    LATEST_TRACKING_DECISION_REQUEST_INDEX_PATH,
    LATEST_TRACKING_DECISION_RESULT_INDEX_PATH,
    TRACKING_DECISION_IPC_MAX_RESULTS_PER_POLL,
    TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED,
    TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS,
    TRACKING_EXPERIMENTAL_QUEUE_CAPACITY,
    TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS,
    TRACKING_EXPERIMENTAL_MAX_NONTERMINAL_INVESTIGATIONS,
    TRACKING_EXPERIMENTAL_MAX_FOLLOW_UP_PENDING,
    MAX_GROUND_X,
    MAX_GROUND_Z,
    TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS,
    TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS,
    RADAR_TRAIL_LENGTH,
    TRACKING_MISSING_TRACK_GRACE_SECONDS,
    UDP_TRACKING_HOST,
    UDP_TRACKING_PORT,
    IDENTITY_REGISTRY_ENABLED,
    IDENTITY_REGISTRY_HISTORY_LIMIT,
    IDENTITY_REGISTRY_TEMPORARY_LOSS_SECONDS,
    IDENTITY_REGISTRY_RETIREMENT_SECONDS,
    IDENTITY_REGISTRY_MAX_RETIRED,
    IDENTITY_SNAPSHOT_BRIDGE_ENABLED,
    TRACKING_IDENTITY_REASSOCIATION_ENABLED,
    TRACKING_IDENTITY_REASSOCIATION_MAX_INTENTS_PER_POLL,
    TRACKING_IDENTITY_REASSOCIATION_MAX_ACK_ENTRIES,
    TRACKING_IDENTITY_REASSOCIATION_POLL_INTERVAL_SECONDS,
    LATEST_TRACKING_IDENTITY_REASSOCIATION_INTENTS_PATH,
    LATEST_TRACKING_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH,
    TRACKING_STABLE_IDENTITY_VISUALIZATION_ENABLED,
    TRACKING_MODEL_DEPTH_ENABLED,
    TRACKING_MODEL_DEPTH_TARGET_HZ,
    TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
    TRACKING_MODEL_DEPTH_SAMPLE_MARGIN_RATIO,
    TRACKING_MODEL_DEPTH_MODEL_PATH,
    TRACKING_MODEL_DEPTH_DEVICE,
    TRACKING_MODEL_DEPTH_MIN_FINITE_RATIO,
    TRACKING_MODEL_DEPTH_MIN_POSITIVE_RATIO,
    TRACKING_MODEL_DEPTH_DISPLAY_MAX,
    TRACKING_MODEL_DEPTH_EMA_ALPHA,
)
from .state import SharedDashboardState
from .timing_trace import timing_trace

PROJECT_ROOT = resolve_project_root(Path(__file__))
FOLLOW_UP_INVESTIGATION_PREFIX = "followup_investigation_id:"
FOLLOW_UP_REQUEST_PREFIX = "followup_request_id:"
FOLLOW_UP_RESULT_KEY_PREFIX = "followup_result_key:"
FOLLOW_UP_RESULT_STATUS_PREFIX = "followup_result_status:"
RUNTIME_INVESTIGATION_ID_PREFIX = "runtime_investigation_id:"
EVIDENCE_SNAPSHOT_VERSION_PREFIX = "evidence_snapshot_version:"
INVESTIGATION_GROUP_KEY_PREFIX = "investigation_group_key:"
DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON = "explicit_visual_evidence_request"
UNSUCCESSFUL_DECISION_RESULT_STATUSES = {
    "timeout",
    "unavailable",
    "stale",
    "incompatible",
    "expired",
    "terminal",
    "rejected",
}
FOLLOW_UP_TIMEOUT_GRACE_SECONDS = max(5.0, float(TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS) * 2.0)
TRACKING_INVESTIGATION_STATE_QUEUED = "queued"
TRACKING_INVESTIGATION_STATE_ACTIVE_INFERENCE = "active_inference"
TRACKING_INVESTIGATION_STATE_AWAITING_EVIDENCE = "awaiting_evidence"
TRACKING_INVESTIGATION_STATE_FOLLOW_UP_PENDING = "follow_up_pending"
TRACKING_INVESTIGATION_STATE_COMPLETED = "completed"
TRACKING_INVESTIGATION_STATE_REJECTED = "rejected"
TRACKING_INVESTIGATION_STATE_INCONCLUSIVE = "inconclusive"
TRACKING_INVESTIGATION_STATE_EXPIRED = "expired"
TRACKING_INVESTIGATION_STATE_SUPERSEDED = "superseded"
TRACKING_INVESTIGATION_STATE_CANCELLED = "cancelled"
TRACKING_INVESTIGATION_STATE_DROPPED_QUEUE_CAPACITY = "dropped_queue_capacity"
TRACKING_INVESTIGATION_TERMINAL_DISPOSITIONS = {
    TRACKING_INVESTIGATION_STATE_COMPLETED,
    TRACKING_INVESTIGATION_STATE_REJECTED,
    TRACKING_INVESTIGATION_STATE_INCONCLUSIVE,
    TRACKING_INVESTIGATION_STATE_EXPIRED,
    TRACKING_INVESTIGATION_STATE_SUPERSEDED,
    TRACKING_INVESTIGATION_STATE_CANCELLED,
    TRACKING_INVESTIGATION_STATE_DROPPED_QUEUE_CAPACITY,
}


@dataclass(frozen=True)
class TrackingRuntimeResources:
    model: YOLO
    camera: Any
    calibration: GroundPlaneCalibration | None
    udp_socket: socket.socket
    tracking_runtime: AsyncVisualTrackingRuntime
    model_depth_runtime: ModelDepthRuntime | None
    partner_identification_runtime: Any | None = None


def _extract_investigation_context(investigation_id: str | None, investigation_state: dict[str, Any]) -> dict[str, Any]:
    result_payload = investigation_state.get("result_payload")
    if not isinstance(result_payload, dict):
        result_payload = {}
    return {
        "investigation_id": investigation_id,
        "request_id": _nonempty_str(investigation_state.get("request_id")),
        "result_key": _nonempty_str(investigation_state.get("result_key")),
        "result_status": _nonempty_str(investigation_state.get("result_status")),
        "tool_name": _nonempty_str(investigation_state.get("tool_name")),
        "correlation_id": _nonempty_str(investigation_state.get("correlation_id")),
        "initial_decision": (
            dict(investigation_state.get("initial_decision"))
            if isinstance(investigation_state.get("initial_decision"), dict)
            else None
        ),
        "evidence_references": (
            dict(investigation_state.get("evidence_references"))
            if isinstance(investigation_state.get("evidence_references"), dict)
            else None
        ),
        "mcp_result": dict(result_payload),
    }


def _build_inconclusive_from_investigation(
    *,
    investigation_id: str,
    investigation_state: dict[str, Any],
    reason: str,
    request_id: str | None = None,
    result_key: str | None = None,
    result_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context = _extract_investigation_context(investigation_id, investigation_state)
    return _build_inconclusive_follow_up_decision(
        investigation_id=investigation_id,
        reason=reason,
        correlation_id=context["correlation_id"],
        request_id=request_id or context["request_id"],
        result_key=result_key or context["result_key"],
        initial_decision=context["initial_decision"],
        evidence_references=context["evidence_references"],
        result_payload=result_payload if isinstance(result_payload, dict) else context["mcp_result"],
    )


def _build_follow_up_context_from_investigation(
    *,
    investigation_id: str,
    investigation_state: dict[str, Any],
    request_id: str | None,
    idempotency_key: str | None,
    result_status: str | None,
    result_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    context = _extract_investigation_context(investigation_id, investigation_state)
    return {
        "investigation_id": investigation_id,
        "request_id": request_id or context["request_id"],
        "idempotency_key": idempotency_key,
        "result_status": result_status or context["result_status"],
        "tool_name": context["tool_name"],
        "correlation_id": context["correlation_id"],
        "initial_decision": dict(context["initial_decision"] or {}),
        "evidence_references": dict(context["evidence_references"] or {}),
        "visual_evidence_requested": bool(investigation_state.get("visual_evidence_requested", False)),
        "visual_evidence_request_reason": _nonempty_str(
            investigation_state.get("visual_evidence_request_reason")
        ),
        "visual_evidence_request_source": _nonempty_str(
            investigation_state.get("visual_evidence_request_source")
        ),
        "visual_evidence_request_decision_action": _nonempty_str(
            investigation_state.get("visual_evidence_request_decision_action")
        ),
        "visual_evidence_request_decision_reason": _nonempty_str(
            investigation_state.get("visual_evidence_request_decision_reason")
        ),
        "investigation_started_at": (
            float(investigation_state.get("created_at"))
            if isinstance(investigation_state.get("created_at"), (int, float))
            else None
        ),
        "mcp_result": dict(result_payload) if isinstance(result_payload, dict) else dict(context["mcp_result"]),
    }


def _mark_follow_up_submitted_locked(
    state: SharedDashboardState,
    *,
    investigation_state: dict[str, Any],
    now: float,
    lifecycle_reason: str,
) -> None:
    investigation_state["follow_up_submitted"] = True
    investigation_state["follow_up_submit_pending"] = False
    investigation_state["iterations"] = int(investigation_state.get("iterations", 1)) + 1
    result_key = _nonempty_str(investigation_state.get("result_key"))
    if result_key is not None:
        state.tracking_decision_followup_result_keys.add(result_key)
    _set_investigation_lifecycle_locked(
        investigation_state,
        lifecycle_state=TRACKING_INVESTIGATION_STATE_ACTIVE_INFERENCE,
        now=now,
        reason=lifecycle_reason,
    )
    investigation_state["updated_at"] = now


def _mark_follow_up_pending_locked(
    investigation_state: dict[str, Any],
    *,
    now: float,
    lifecycle_reason: str,
) -> None:
    investigation_state["follow_up_submit_pending"] = True
    _set_investigation_lifecycle_locked(
        investigation_state,
        lifecycle_state=TRACKING_INVESTIGATION_STATE_FOLLOW_UP_PENDING,
        now=now,
        reason=lifecycle_reason,
    )
    investigation_state["updated_at"] = now


def _dispatch_follow_up_context(
    *,
    state: SharedDashboardState,
    tracking_runtime: AsyncVisualTrackingRuntime,
    scheduler_enabled: bool,
    now: float,
    frame: Any,
    tracking_candidates,
    follow_up_context: dict[str, Any],
    evidence_snapshot_version: int | None,
) -> bool:
    marker = _tracking_hybrid_visual_event_reason_marker()
    event_reasons = ["tracking_decision_follow_up"]
    if bool(follow_up_context.get("visual_evidence_requested")):
        event_reasons.append(marker)

    if scheduler_enabled:
        with state.lock:
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=now,
                frame=frame,
                tracking_candidates=tracking_candidates,
                event_reasons=event_reasons,
                evidence_snapshot_version=evidence_snapshot_version,
                follow_up_context=follow_up_context,
                prioritize_follow_up=True,
            )
            scheduled_count = _scheduler_dispatch_locked(
                state,
                tracking_runtime=tracking_runtime,
                now=now,
            )
        return scheduled_count > 0

    return submit_tracking_runtime_candidates(
        runtime=tracking_runtime,
        now=now,
        frame=frame,
        detections=tracking_candidates,
        event_reasons=event_reasons,
        follow_up_context=follow_up_context,
        encode_frame=encode_frame_as_data_url,
        request_timeout_seconds=TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS,
    )


def _nonempty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized if normalized else None


def _tracking_hybrid_visual_event_reason_marker() -> str:
    configured = os.getenv("TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON")
    if isinstance(configured, str):
        normalized = configured.strip()
        if normalized:
            return normalized
    return DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON


def _extract_visual_evidence_request_from_decision_payload(
    decision_payload: dict[str, Any] | None,
    *,
    source: str,
) -> dict[str, str | bool | None]:
    marker = _tracking_hybrid_visual_event_reason_marker()
    marker_lower = marker.lower()
    default = {
        "visual_evidence_requested": False,
        "visual_evidence_request_reason": None,
        "visual_evidence_request_source": None,
        "visual_evidence_request_decision_action": None,
        "visual_evidence_request_decision_reason": None,
    }
    if not isinstance(decision_payload, dict):
        return default

    action = _nonempty_str(decision_payload.get("action"))
    if action != "request_additional_tracking_evidence":
        return default

    decision_reason = _nonempty_str(decision_payload.get("reason"))
    structured_reason = None
    provenance = decision_payload.get("provenance")
    if isinstance(provenance, dict):
        candidate = _nonempty_str(provenance.get("visual_evidence_request_reason"))
        if candidate is not None and candidate.lower() == marker_lower:
            structured_reason = candidate

    if decision_reason is not None and decision_reason.lower() == marker_lower:
        resolved_reason = decision_reason
    elif structured_reason is not None:
        resolved_reason = structured_reason
    else:
        return default

    return {
        "visual_evidence_requested": True,
        "visual_evidence_request_reason": marker,
        "visual_evidence_request_source": source,
        "visual_evidence_request_decision_action": action,
        "visual_evidence_request_decision_reason": resolved_reason,
    }


def _extract_visual_evidence_request_from_result_payload(
    result_payload: dict[str, Any] | None,
) -> dict[str, str | bool | None]:
    default = {
        "visual_evidence_requested": False,
        "visual_evidence_request_reason": None,
        "visual_evidence_request_source": None,
        "visual_evidence_request_decision_action": None,
        "visual_evidence_request_decision_reason": None,
    }
    if not isinstance(result_payload, dict):
        return default

    assessment = result_payload.get("observation_llm_follow_up_assessment")
    if not isinstance(assessment, dict):
        return default

    decision = assessment.get("decision")
    if not isinstance(decision, dict):
        return default

    return _extract_visual_evidence_request_from_decision_payload(
        decision,
        source="observation_follow_up_assessment_decision",
    )


def _extract_follow_up_metadata_from_observation(observation: Any) -> dict[str, str | None]:
    uncertainties = getattr(observation, "uncertainties", None)
    if not isinstance(uncertainties, list):
        uncertainties = []

    investigation_id = None
    request_id = None
    result_key = None
    result_status = None

    for item in uncertainties:
        if not isinstance(item, str):
            continue
        if item.startswith(FOLLOW_UP_INVESTIGATION_PREFIX):
            investigation_id = _nonempty_str(item[len(FOLLOW_UP_INVESTIGATION_PREFIX):])
        elif item.startswith(FOLLOW_UP_REQUEST_PREFIX):
            request_id = _nonempty_str(item[len(FOLLOW_UP_REQUEST_PREFIX):])
        elif item.startswith(FOLLOW_UP_RESULT_KEY_PREFIX):
            result_key = _nonempty_str(item[len(FOLLOW_UP_RESULT_KEY_PREFIX):])
        elif item.startswith(FOLLOW_UP_RESULT_STATUS_PREFIX):
            result_status = _nonempty_str(item[len(FOLLOW_UP_RESULT_STATUS_PREFIX):])

    return {
        "investigation_id": investigation_id,
        "request_id": request_id,
        "result_key": result_key,
        "result_status": result_status,
    }


def _decision_requests_additional_evidence(decision_payload: dict[str, Any] | None) -> bool:
    if not isinstance(decision_payload, dict):
        return False
    action = _nonempty_str(decision_payload.get("action"))
    has_tool_requests = isinstance(decision_payload.get("tool_requests"), list) and bool(
        decision_payload.get("tool_requests")
    )
    return action in {"request_identity_snapshot", "request_additional_tracking_evidence"} or has_tool_requests


def _build_inconclusive_follow_up_decision(
    *,
    investigation_id: str,
    reason: str,
    correlation_id: str | None,
    request_id: str | None,
    result_key: str | None,
    initial_decision: dict[str, Any] | None,
    evidence_references: dict[str, Any] | None,
    result_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    decision: dict[str, Any] = {
        "action": "inconclusive",
        "investigation_id": investigation_id,
        "reason": reason,
        "follow_up": {
            "status": "failed",
            "request_id": request_id,
            "result_key": result_key,
        },
    }
    if correlation_id is not None:
        decision["correlation_id"] = correlation_id
    if isinstance(initial_decision, dict):
        decision["initial_decision"] = dict(initial_decision)
    if isinstance(evidence_references, dict):
        decision["evidence_references"] = dict(evidence_references)
    if isinstance(result_payload, dict):
        decision["mcp_result"] = dict(result_payload)
    return decision


def _append_jsonl_record(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _persist_terminal_follow_up_decision_event(
    *,
    now: float,
    observation: Any,
    follow_up_meta: dict[str, str | None],
    decision_payload: dict[str, Any] | None,
    validation_errors: list[str],
    status: str,
    reason: str,
    investigation_state: dict[str, Any] | None,
) -> None:
    record: dict[str, Any] = {
        "schema_version": "1.0",
        "event_type": "tracking_terminal_follow_up_decision",
        "timestamp": float(now),
        "status": status,
        "reason": reason,
        "observation_id": _nonempty_str(getattr(observation, "observation_id", None)),
        "llm_correlation_id": _nonempty_str(getattr(observation, "llm_correlation_id", None)),
        "investigation_id": _nonempty_str(follow_up_meta.get("investigation_id")),
        "request_id": _nonempty_str(follow_up_meta.get("request_id")),
        "result_key": _nonempty_str(follow_up_meta.get("result_key")),
        "result_status": _nonempty_str(follow_up_meta.get("result_status")),
        "validation": {
            "valid": len(validation_errors) == 0,
            "errors": list(validation_errors),
        },
    }

    if isinstance(decision_payload, dict):
        record["decision"] = dict(decision_payload)
        record["action"] = _nonempty_str(decision_payload.get("action"))
        record["decision_reason"] = _nonempty_str(decision_payload.get("reason"))
        uncertainty = decision_payload.get("uncertainty")
        if isinstance(uncertainty, list):
            record["decision_uncertainty"] = [
                str(item) for item in uncertainty if isinstance(item, (str, int, float, bool)) or item is None
            ]
        provenance = decision_payload.get("provenance")
        if isinstance(provenance, dict):
            attempt_id = _nonempty_str(provenance.get("attempt_id"))
            if attempt_id is not None:
                record["llm_attempt_id"] = attempt_id
        evidence_references = decision_payload.get("evidence_references")
        if isinstance(evidence_references, dict):
            record["evidence_references"] = dict(evidence_references)

    if isinstance(investigation_state, dict):
        if "evidence_references" not in record and isinstance(investigation_state.get("evidence_references"), dict):
            record["evidence_references"] = dict(investigation_state.get("evidence_references"))
        if record.get("request_id") is None:
            record["request_id"] = _nonempty_str(investigation_state.get("request_id"))
        if record.get("result_key") is None:
            record["result_key"] = _nonempty_str(investigation_state.get("result_key"))
        if record.get("investigation_id") is None:
            record["investigation_id"] = _nonempty_str(investigation_state.get("investigation_id"))
        if record.get("llm_correlation_id") is None:
            record["llm_correlation_id"] = _nonempty_str(investigation_state.get("correlation_id"))

    _append_jsonl_record(TRACKING_TERMINAL_FOLLOW_UP_DECISIONS_PATH, record)


def _snapshot_constraints_satisfied(
    *,
    tool_name: str,
    result_payload: dict[str, Any],
    initial_decision: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    if tool_name != "get_identity_snapshot":
        return True, None

    if bool(result_payload.get("stale_snapshot", False)):
        return False, "identity_snapshot_stale"

    compatibility = result_payload.get("compatibility")
    if isinstance(compatibility, dict) and compatibility.get("compatible") is False:
        return False, "snapshot_incompatible_with_minimum_requirements"

    constraints = None
    if isinstance(initial_decision, dict):
        constraints = initial_decision.get("snapshot_constraints")
    if not isinstance(constraints, dict):
        return True, None

    min_generation = constraints.get("min_source_generation")
    min_version = constraints.get("min_source_version")
    source_generation = result_payload.get("source_generation")
    source_version = result_payload.get("source_version")

    if isinstance(min_generation, int):
        if not isinstance(source_generation, int) or source_generation < min_generation:
            return False, "snapshot_generation_mismatch"

    if isinstance(min_version, int):
        if not isinstance(source_version, int) or source_version < min_version:
            return False, "snapshot_version_mismatch"

    return True, None


def _pending_investigation_follow_up_context_locked(
    state: SharedDashboardState,
    *,
    now: float,
) -> tuple[str | None, dict[str, Any] | None]:
    selected_id: str | None = None
    selected_state: dict[str, Any] | None = None

    for investigation_id, investigation_state in state.tracking_decision_investigations.items():
        if not isinstance(investigation_state, dict):
            continue
        if bool(investigation_state.get("terminal", False)):
            continue

        result_status = _nonempty_str(investigation_state.get("result_status"))
        follow_up_completed = bool(investigation_state.get("follow_up_completed", False))
        follow_up_submitted = bool(investigation_state.get("follow_up_submitted", False))

        if result_status is None or follow_up_completed or follow_up_submitted:
            continue

        selected_id = _nonempty_str(investigation_id)
        selected_state = investigation_state
        break

    if selected_id is None or not isinstance(selected_state, dict):
        return None, None

    context = _extract_investigation_context(selected_id, selected_state)
    return selected_id, {
        "investigation_id": context["investigation_id"],
        "request_id": context["request_id"],
        "idempotency_key": context["result_key"],
        "result_status": context["result_status"],
        "tool_name": context["tool_name"],
        "correlation_id": context["correlation_id"],
        "initial_decision": dict(context["initial_decision"] or {}),
        "evidence_references": dict(context["evidence_references"] or {}),
        "visual_evidence_requested": bool(selected_state.get("visual_evidence_requested", False)),
        "visual_evidence_request_reason": _nonempty_str(selected_state.get("visual_evidence_request_reason")),
        "visual_evidence_request_source": _nonempty_str(selected_state.get("visual_evidence_request_source")),
        "visual_evidence_request_decision_action": _nonempty_str(
            selected_state.get("visual_evidence_request_decision_action")
        ),
        "visual_evidence_request_decision_reason": _nonempty_str(
            selected_state.get("visual_evidence_request_decision_reason")
        ),
        "investigation_started_at": (
            float(selected_state.get("created_at"))
            if isinstance(selected_state.get("created_at"), (int, float))
            else None
        ),
        "mcp_result": dict(context["mcp_result"]),
    }


def _enforce_investigation_follow_up_timeout_locked(
    state: SharedDashboardState,
    *,
    now: float,
) -> None:
    for investigation_id, investigation_state in state.tracking_decision_investigations.items():
        if not isinstance(investigation_state, dict):
            continue
        if bool(investigation_state.get("terminal", False)):
            continue

        result_status = _nonempty_str(investigation_state.get("result_status"))
        follow_up_completed = bool(investigation_state.get("follow_up_completed", False))
        if follow_up_completed:
            continue

        updated_at = investigation_state.get("updated_at")
        if not isinstance(updated_at, (int, float)):
            continue

        if (float(now) - float(updated_at)) < FOLLOW_UP_TIMEOUT_GRACE_SECONDS:
            continue

        timeout_reason = "follow_up_timeout"
        if result_status is None:
            timeout_reason = "mcp_result_timeout"

        normalized_investigation_id = _nonempty_str(investigation_id) or str(investigation_id)
        timeout_decision = _build_inconclusive_from_investigation(
            investigation_id=normalized_investigation_id,
            investigation_state=investigation_state,
            reason=timeout_reason,
        )
        _transition_investigation_terminal_locked(
            investigation_state,
            disposition=TRACKING_INVESTIGATION_STATE_EXPIRED,
            now=now,
            final_decision=timeout_decision,
            reason=timeout_reason,
        )


def _active_nonterminal_investigation_locked(state: SharedDashboardState) -> tuple[str | None, dict[str, Any] | None]:
    for investigation_id, investigation_state in state.tracking_decision_investigations.items():
        if not isinstance(investigation_state, dict):
            continue
        if bool(investigation_state.get("terminal", False)):
            continue

        selected_id = _nonempty_str(investigation_id)
        if selected_id is not None:
            return selected_id, investigation_state
    return None, None


def _set_investigation_lifecycle_locked(
    investigation_state: dict[str, Any],
    *,
    lifecycle_state: str,
    now: float,
    reason: str | None = None,
) -> None:
    investigation_state["lifecycle_state"] = lifecycle_state
    investigation_state["lifecycle_updated_at"] = float(now)
    if isinstance(reason, str) and reason:
        investigation_state["lifecycle_reason"] = reason


def _transition_investigation_terminal_locked(
    investigation_state: dict[str, Any],
    *,
    disposition: str,
    now: float,
    final_decision: dict[str, Any] | None = None,
    reason: str | None = None,
) -> bool:
    if bool(investigation_state.get("terminal", False)):
        return False

    if disposition not in TRACKING_INVESTIGATION_TERMINAL_DISPOSITIONS:
        disposition = TRACKING_INVESTIGATION_STATE_REJECTED

    investigation_state["terminal"] = True
    investigation_state["terminal_disposition"] = disposition
    investigation_state["follow_up_completed"] = True
    _set_investigation_lifecycle_locked(
        investigation_state,
        lifecycle_state=disposition,
        now=now,
        reason=reason,
    )
    if isinstance(final_decision, dict):
        investigation_state["final_decision"] = dict(final_decision)
    investigation_state["updated_at"] = float(now)
    return True


def _count_nonterminal_investigations_locked(state: SharedDashboardState) -> int:
    count = 0
    for investigation_state in state.tracking_decision_investigations.values():
        if not isinstance(investigation_state, dict):
            continue
        if bool(investigation_state.get("terminal", False)):
            continue
        count += 1
    return count


def _count_pending_follow_ups_locked(state: SharedDashboardState) -> int:
    count = 0
    for investigation_state in state.tracking_decision_investigations.values():
        if not isinstance(investigation_state, dict):
            continue
        if bool(investigation_state.get("terminal", False)):
            continue
        if bool(investigation_state.get("follow_up_submit_pending", False)):
            count += 1
            continue
        result_status = _nonempty_str(investigation_state.get("result_status"))
        if result_status is not None and not bool(investigation_state.get("follow_up_submitted", False)):
            count += 1
    return count


def _extract_follow_up_owned_track_ids(follow_up_context: dict[str, Any] | None) -> set[str]:
    track_ids: set[str] = set()
    if not isinstance(follow_up_context, dict):
        return track_ids

    initial_decision = follow_up_context.get("initial_decision")
    if isinstance(initial_decision, dict):
        tool_requests = initial_decision.get("tool_requests")
        first_request = tool_requests[0] if isinstance(tool_requests, list) and tool_requests else None
        if isinstance(first_request, dict):
            arguments = first_request.get("arguments")
            if isinstance(arguments, dict):
                track_id = _nonempty_str(arguments.get("track_id"))
                if track_id is not None:
                    track_ids.add(track_id)

    mcp_result = follow_up_context.get("mcp_result")
    if isinstance(mcp_result, dict):
        messages = mcp_result.get("messages")
        if isinstance(messages, list):
            for item in messages:
                if not isinstance(item, dict):
                    continue
                track_id = _nonempty_str(item.get("track_id"))
                if track_id is not None:
                    track_ids.add(track_id)

    return track_ids


def _extract_runtime_scheduler_metadata_from_observation(observation: Any) -> dict[str, str | None]:
    uncertainties = getattr(observation, "uncertainties", None)
    if not isinstance(uncertainties, list):
        uncertainties = []

    runtime_investigation_id = None
    evidence_snapshot_version = None
    investigation_group_key = None

    for item in uncertainties:
        if not isinstance(item, str):
            continue
        if item.startswith(RUNTIME_INVESTIGATION_ID_PREFIX):
            runtime_investigation_id = _nonempty_str(item[len(RUNTIME_INVESTIGATION_ID_PREFIX):])
        elif item.startswith(EVIDENCE_SNAPSHOT_VERSION_PREFIX):
            evidence_snapshot_version = _nonempty_str(item[len(EVIDENCE_SNAPSHOT_VERSION_PREFIX):])
        elif item.startswith(INVESTIGATION_GROUP_KEY_PREFIX):
            investigation_group_key = _nonempty_str(item[len(INVESTIGATION_GROUP_KEY_PREFIX):])

    return {
        "runtime_investigation_id": runtime_investigation_id,
        "evidence_snapshot_version": evidence_snapshot_version,
        "investigation_group_key": investigation_group_key,
    }


def _extract_tracking_candidate_track_ids(tracking_candidates: list[Any]) -> set[str]:
    track_ids: set[str] = set()
    for candidate in tracking_candidates:
        candidate_track_id = _nonempty_str(getattr(candidate, "yolo_track_id", None))
        if candidate_track_id is not None:
            track_ids.add(candidate_track_id)
    return track_ids


def _extract_association_candidate_ids_from_observation(observation: Any) -> set[str]:
    candidate_ids: set[str] = set()
    updates = getattr(observation, "updates", None)
    if isinstance(updates, list):
        for update in updates:
            resolved_track_id = _nonempty_str(getattr(update, "resolved_track_id", None))
            if resolved_track_id is not None:
                candidate_ids.add(resolved_track_id)
            for value in getattr(update, "uncertainties", []):
                if isinstance(value, str) and value.startswith("vlm_association_candidate:"):
                    extracted = _nonempty_str(value.split(":", 1)[1] if ":" in value else None)
                    if extracted is not None:
                        candidate_ids.add(extracted)
    return candidate_ids


def _scheduler_entries_compatible(entry_a: dict[str, Any], entry_b: dict[str, Any]) -> bool:
    track_ids_a = set(entry_a.get("track_ids", []))
    track_ids_b = set(entry_b.get("track_ids", []))
    if track_ids_a.intersection(track_ids_b):
        return False
    association_ids_a = set(entry_a.get("association_candidate_ids", []))
    association_ids_b = set(entry_b.get("association_candidate_ids", []))
    if association_ids_a.intersection(association_ids_b):
        return False
    return True


def _scheduler_drop_expired_queue_entries_locked(state: SharedDashboardState, now: float) -> None:
    if not isinstance(state.tracking_scheduler_queue, list):
        state.tracking_scheduler_queue = []
    next_queue: list[dict[str, Any]] = []
    ttl = max(0.1, float(state.tracking_scheduler_queue_ttl_seconds))
    for entry in state.tracking_scheduler_queue:
        if not isinstance(entry, dict):
            continue
        created_at = entry.get("created_at")
        if not isinstance(created_at, (int, float)):
            state.tracking_scheduler_accounting["expired"] += 1
            continue
        if (float(now) - float(created_at)) > ttl:
            state.tracking_scheduler_accounting["expired"] += 1
            continue
        next_queue.append(entry)
    state.tracking_scheduler_queue = next_queue


def _scheduler_mark_observation_completed_locked(
    state: SharedDashboardState,
    *,
    observation: Any,
    now: float,
) -> None:
    metadata = _extract_runtime_scheduler_metadata_from_observation(observation)
    runtime_investigation_id = _nonempty_str(metadata.get("runtime_investigation_id"))
    matched_entry: dict[str, Any] | None = None

    if runtime_investigation_id is not None:
        candidate = state.tracking_scheduler_active.get(runtime_investigation_id)
        if isinstance(candidate, dict):
            matched_entry = candidate
    else:
        decision_payload = getattr(observation, "decision", None)
        decision_investigation_id = (
            _nonempty_str(decision_payload.get("investigation_id"))
            if isinstance(decision_payload, dict)
            else None
        )
        if decision_investigation_id is not None:
            for entry in state.tracking_scheduler_active.values():
                if not isinstance(entry, dict):
                    continue
                if _nonempty_str(entry.get("decision_investigation_id")) == decision_investigation_id:
                    matched_entry = entry
                    runtime_investigation_id = _nonempty_str(entry.get("runtime_investigation_id"))
                    break

    if not isinstance(matched_entry, dict) or runtime_investigation_id is None:
        state.tracking_scheduler_accounting["rejected_late"] += 1
        return

    expected_snapshot_version = _nonempty_str(matched_entry.get("evidence_snapshot_version"))
    observed_snapshot_version = _nonempty_str(metadata.get("evidence_snapshot_version"))
    expected_group_key = _nonempty_str(matched_entry.get("investigation_group_key"))
    observed_group_key = _nonempty_str(metadata.get("investigation_group_key"))

    snapshot_metadata_invalid = (
        expected_snapshot_version is not None
        and (
            observed_snapshot_version is None
            or expected_snapshot_version != observed_snapshot_version
        )
    )
    group_metadata_invalid = (
        expected_group_key is not None
        and (
            observed_group_key is None
            or expected_group_key != observed_group_key
        )
    )

    if snapshot_metadata_invalid or group_metadata_invalid:
        state.tracking_scheduler_active.pop(runtime_investigation_id, None)
        state.tracking_scheduler_accounting["rejected_snapshot_mismatch"] += 1
        state.tracking_scheduler_last_summary = {
            "event": "rejected_snapshot_mismatch",
            "runtime_investigation_id": runtime_investigation_id,
            "expected_snapshot_version": expected_snapshot_version,
            "observed_snapshot_version": observed_snapshot_version,
            "expected_investigation_group_key": expected_group_key,
            "observed_investigation_group_key": observed_group_key,
            "reason": (
                "missing_or_mismatched_metadata"
                if observed_snapshot_version is None or observed_group_key is None
                else "metadata_mismatch"
            ),
            "completed_at": now,
        }
        return

    state.tracking_scheduler_active.pop(runtime_investigation_id, None)
    uncertainties = list(getattr(observation, "uncertainties", []) or [])
    has_provider_error = any(isinstance(item, str) and item.startswith("vlm_") for item in uncertainties)
    decision_payload = getattr(observation, "decision", None)
    decision_action = (
        _nonempty_str(decision_payload.get("action"))
        if isinstance(decision_payload, dict)
        else None
    )

    if has_provider_error:
        state.tracking_scheduler_accounting["rejected"] += 1
        terminal_state = TRACKING_INVESTIGATION_STATE_REJECTED
    elif decision_action == "inconclusive":
        state.tracking_scheduler_accounting["inconclusive"] += 1
        terminal_state = TRACKING_INVESTIGATION_STATE_INCONCLUSIVE
    else:
        state.tracking_scheduler_accounting["completed"] += 1
        terminal_state = TRACKING_INVESTIGATION_STATE_COMPLETED

    state.tracking_scheduler_last_summary = {
        "event": terminal_state,
        "runtime_investigation_id": runtime_investigation_id,
        "completed_at": now,
    }


def _scheduler_enqueue_or_coalesce_locked(
    state: SharedDashboardState,
    *,
    now: float,
    frame: Any,
    tracking_candidates,
    event_reasons: list[str],
    evidence_snapshot_version: int | None = None,
    follow_up_context: dict[str, Any] | None = None,
    prioritize_follow_up: bool = False,
) -> None:
    _scheduler_drop_expired_queue_entries_locked(state, now)

    track_ids = _extract_tracking_candidate_track_ids(tracking_candidates)
    track_ids.update(_extract_follow_up_owned_track_ids(follow_up_context))
    association_candidate_ids = set(track_ids)
    if not track_ids:
        return

    nonterminal_cap = max(1, int(state.tracking_scheduler_max_nonterminal_investigations))
    current_nonterminal = len(state.tracking_scheduler_queue) + len(state.tracking_scheduler_active)
    if current_nonterminal >= nonterminal_cap:
        state.tracking_scheduler_accounting["dropped_overflow"] += 1
        state.tracking_scheduler_last_summary = {
            "event": TRACKING_INVESTIGATION_STATE_DROPPED_QUEUE_CAPACITY,
            "at": now,
            "reason": "max_nonterminal_investigations_reached",
        }
        return

    state.tracking_scheduler_last_seq += 1
    follow_up_investigation_id = (
        _nonempty_str(follow_up_context.get("investigation_id"))
        if isinstance(follow_up_context, dict)
        else None
    )
    queue_entry: dict[str, Any] = {
        "seq": int(state.tracking_scheduler_last_seq),
        "created_at": float(now),
        "updated_at": float(now),
        "frame": frame,
        "detections": list(tracking_candidates),
        "event_reasons": list(event_reasons),
        "track_ids": sorted(track_ids),
        "association_candidate_ids": sorted(association_candidate_ids),
        "runtime_investigation_id": f"runtime_sched_{int(state.tracking_scheduler_last_seq)}",
        "investigation_group_key": "|".join(sorted(track_ids)),
        "evidence_snapshot_version": (
            str(evidence_snapshot_version)
            if isinstance(evidence_snapshot_version, int)
            else None
        ),
        "decision_investigation_id": follow_up_investigation_id,
        "follow_up_context": (dict(follow_up_context) if isinstance(follow_up_context, dict) else None),
        "is_follow_up": bool(prioritize_follow_up or isinstance(follow_up_context, dict)),
        "lifecycle_state": TRACKING_INVESTIGATION_STATE_QUEUED,
    }

    for existing in state.tracking_scheduler_queue:
        if not isinstance(existing, dict):
            continue
        if (
            follow_up_investigation_id is not None
            and _nonempty_str(existing.get("decision_investigation_id")) == follow_up_investigation_id
        ):
            existing.update(
                {
                    "updated_at": float(now),
                    "frame": frame,
                    "detections": list(tracking_candidates),
                    "event_reasons": list(dict.fromkeys([*(existing.get("event_reasons", []) or []), *event_reasons])),
                    "track_ids": sorted(track_ids),
                    "association_candidate_ids": sorted(association_candidate_ids),
                    "investigation_group_key": "|".join(sorted(track_ids)),
                    "evidence_snapshot_version": (
                        str(evidence_snapshot_version)
                        if isinstance(evidence_snapshot_version, int)
                        else existing.get("evidence_snapshot_version")
                    ),
                    "follow_up_context": (dict(follow_up_context) if isinstance(follow_up_context, dict) else existing.get("follow_up_context")),
                    "is_follow_up": True,
                }
            )
            state.tracking_scheduler_accounting["superseded"] += 1
            return
        existing_track_ids = set(existing.get("track_ids", []))
        existing_association_ids = set(existing.get("association_candidate_ids", []))
        if existing_track_ids.intersection(track_ids) or existing_association_ids.intersection(association_candidate_ids):
            merged_track_ids = existing_track_ids.union(track_ids)
            merged_association_ids = existing_association_ids.union(association_candidate_ids)
            merged_reasons = list(dict.fromkeys([*(existing.get("event_reasons", []) or []), *event_reasons]))
            existing.update(
                {
                    "updated_at": float(now),
                    "frame": frame,
                    "detections": list(tracking_candidates),
                    "event_reasons": merged_reasons,
                    "track_ids": sorted(merged_track_ids),
                    "association_candidate_ids": sorted(merged_association_ids),
                    "investigation_group_key": "|".join(sorted(merged_track_ids)),
                    "evidence_snapshot_version": (
                        str(evidence_snapshot_version)
                        if isinstance(evidence_snapshot_version, int)
                        else existing.get("evidence_snapshot_version")
                    ),
                }
            )
            state.tracking_scheduler_accounting["coalesced"] += 1
            return

    queue_capacity = max(1, int(state.tracking_scheduler_queue_capacity))
    while len(state.tracking_scheduler_queue) >= queue_capacity:
        dropped = state.tracking_scheduler_queue.pop(0)
        state.tracking_scheduler_accounting["dropped_overflow"] += 1
        if isinstance(dropped, dict):
            dropped["lifecycle_state"] = TRACKING_INVESTIGATION_STATE_DROPPED_QUEUE_CAPACITY

    state.tracking_scheduler_queue.append(queue_entry)
    state.tracking_scheduler_accounting["queued"] += 1


def _scheduler_dispatch_locked(
    state: SharedDashboardState,
    *,
    tracking_runtime: AsyncVisualTrackingRuntime,
    now: float,
) -> int:
    _scheduler_drop_expired_queue_entries_locked(state, now)
    max_concurrent = max(1, min(4, int(state.tracking_scheduler_max_concurrent_investigations)))
    dispatched_count = 0
    active_count = int(getattr(tracking_runtime, "active_request_count", lambda: 0)())

    if active_count >= max_concurrent:
        return 0

    pending_queue = [entry for entry in state.tracking_scheduler_queue if isinstance(entry, dict)]
    retained_queue: list[dict[str, Any]] = []
    active_entries = [entry for entry in state.tracking_scheduler_active.values() if isinstance(entry, dict)]
    follow_up_max_streak = max(1, int(getattr(state, "tracking_scheduler_follow_up_max_streak", 2)))

    while active_count < max_concurrent and pending_queue:
        compatible_follow_up_indices: list[int] = []
        compatible_normal_indices: list[int] = []

        for index, entry in enumerate(pending_queue):
            is_compatible = True
            for active_entry in active_entries:
                if not _scheduler_entries_compatible(entry, active_entry):
                    is_compatible = False
                    break
            if not is_compatible:
                continue
            if bool(entry.get("is_follow_up", False)):
                compatible_follow_up_indices.append(index)
            else:
                compatible_normal_indices.append(index)

        selected_index: int | None = None
        if compatible_follow_up_indices and compatible_normal_indices:
            if int(getattr(state, "tracking_scheduler_follow_up_streak", 0)) >= follow_up_max_streak:
                selected_index = compatible_normal_indices[0]
            else:
                selected_index = compatible_follow_up_indices[0]
        elif compatible_follow_up_indices:
            selected_index = compatible_follow_up_indices[0]
        elif compatible_normal_indices:
            selected_index = compatible_normal_indices[0]

        if selected_index is None:
            for entry in pending_queue:
                retained_queue.append(entry)
                state.tracking_scheduler_accounting["rejected_conflict"] += 1
            pending_queue = []
            break

        entry = pending_queue.pop(selected_index)
        metadata = {
            "runtime_investigation_id": entry.get("runtime_investigation_id"),
            "evidence_snapshot_version": entry.get("evidence_snapshot_version"),
            "investigation_group_key": entry.get("investigation_group_key"),
        }
        follow_up_context = entry.get("follow_up_context") if isinstance(entry.get("follow_up_context"), dict) else None
        did_submit = submit_tracking_runtime_candidates(
            runtime=tracking_runtime,
            now=now,
            frame=entry.get("frame"),
            detections=entry.get("detections") or [],
            event_reasons=entry.get("event_reasons") or ["periodic_visual_continuity_check"],
            follow_up_context=follow_up_context,
            submission_metadata=metadata,
            encode_frame=encode_frame_as_data_url,
            request_timeout_seconds=TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS,
        )
        if not did_submit:
            retained_queue.append(entry)
            continue

        runtime_investigation_id = _nonempty_str(entry.get("runtime_investigation_id"))
        if runtime_investigation_id is not None:
            active_entry = dict(entry)
            active_entry["lifecycle_state"] = TRACKING_INVESTIGATION_STATE_ACTIVE_INFERENCE
            active_entry["dispatched_at"] = float(now)
            state.tracking_scheduler_active[runtime_investigation_id] = active_entry
            active_entries.append(active_entry)
        state.tracking_scheduler_accounting["dispatched"] += 1
        dispatched_count += 1
        active_count += 1

        if bool(entry.get("is_follow_up", False)):
            state.tracking_scheduler_follow_up_streak = int(getattr(state, "tracking_scheduler_follow_up_streak", 0)) + 1
        else:
            state.tracking_scheduler_follow_up_streak = 0

    retained_queue.extend(pending_queue)
    state.tracking_scheduler_queue = retained_queue
    return dispatched_count


def resolve_model_path() -> str:
    candidates: list[Path] = []

    override_raw = os.getenv("TRACKING_DETECTION_MODEL_PATH", "").strip()
    if override_raw:
        candidates.append(Path(override_raw).expanduser())

    detection_models_dir = resolve_detection_models_dir(Path(__file__))
    candidates.extend(
        [
            detection_models_dir / "droneModel.pt",
            Path(__file__).resolve().parent / "droneModel.pt",
            Path(__file__).resolve().parent / "yolo11n.pt",
            detection_models_dir / "yolo11n.pt",
            Path("yolov8n.pt"),
        ]
    )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "yolov8n.pt"


def build_tracking_message(timestamp: float, detections: list[dict]) -> dict:
    return build_tracking_frame_message(timestamp, detections)


def _capture_frame_or_mark_error(state: SharedDashboardState, camera) -> tuple[bool, object | None]:
    ok, frame = camera.read()
    if not ok:
        with state.lock:
            state.camera_status = "frame_error"
        time.sleep(0.1)
        return False, None

    with state.lock:
        state.camera_status = "connected"
    return True, frame


def _read_video_source_timestamp_seconds(camera: Any) -> float | None:
    try:
        pos_msec = camera.get(cv2.CAP_PROP_POS_MSEC)
    except Exception:
        return None

    if not isinstance(pos_msec, (int, float)):
        return None
    if pos_msec < 0.0:
        return None
    source_seconds = float(pos_msec) / 1000.0
    if source_seconds != source_seconds:
        return None
    if source_seconds == float("inf") or source_seconds == float("-inf"):
        return None
    return source_seconds


def _resolve_recorded_frame_timestamp_seconds(
    *,
    source_timestamp_seconds: float | None,
    fallback_elapsed_seconds: float,
    previous_timestamp_seconds: float | None,
) -> float:
    candidate = source_timestamp_seconds
    if not isinstance(candidate, (int, float)):
        candidate = float(max(0.0, fallback_elapsed_seconds))

    resolved = float(candidate)
    if isinstance(previous_timestamp_seconds, (int, float)):
        resolved = max(float(previous_timestamp_seconds), resolved)
    return resolved


def _run_detection_or_mark_error(state: SharedDashboardState, model: YOLO, frame):
    try:
        result = model.track(
            source=frame,
            tracker="bytetrack.yaml",
            classes=[0],
            persist=True,
            verbose=False,
            conf=0.65,
        )[0]
    except Exception as error:
        with state.lock:
            state.camera_status = "frame_error"
            state.detector_status = "error"
            state.input_error = f"{type(error).__name__}: {error}"
        time.sleep(0.15)
        return None, True

    with state.lock:
        state.detector_status = "running"
    return result, False


def _apply_tracking_agent_runtime_cycle(
    *,
    state: SharedDashboardState,
    tracking_runtime: AsyncVisualTrackingRuntime,
    now: float,
    frame,
    tracks,
    tracking_candidates,
    selected_event_reasons,
) -> object | None:
    did_submit = False
    suppress_generic_submit_for_cycle = False
    scheduler_dispatched = 0
    with state.lock:
        scheduler_enabled = bool(state.tracking_scheduler_enabled)
    with state.lock:
        track_trails_snapshot = dict(state.track_trails)
    tracking_agent_observation = tracking_runtime.poll_latest_observation()
    if tracking_agent_observation is not None:
        if scheduler_enabled:
            with state.lock:
                _scheduler_mark_observation_completed_locked(
                    state,
                    observation=tracking_agent_observation,
                    now=now,
                )
        follow_up_terminalization_blocked = False
        follow_up_meta = _extract_follow_up_metadata_from_observation(tracking_agent_observation)
        follow_up_investigation_id = _nonempty_str(follow_up_meta.get("investigation_id"))
        follow_up_request_id = _nonempty_str(follow_up_meta.get("request_id"))
        follow_up_result_key = _nonempty_str(follow_up_meta.get("result_key"))

        should_apply_updates = True
        if follow_up_investigation_id is not None:
            with state.lock:
                investigation_state = state.tracking_decision_investigations.get(follow_up_investigation_id)

            if not isinstance(investigation_state, dict):
                should_apply_updates = False
                follow_up_terminalization_blocked = True
            else:
                expected_request_id = _nonempty_str(investigation_state.get("request_id"))
                expected_result_key = _nonempty_str(investigation_state.get("result_key"))
                is_terminal = bool(investigation_state.get("terminal", False))

                if is_terminal:
                    should_apply_updates = False
                    follow_up_terminalization_blocked = True
                elif (
                    follow_up_request_id is not None
                    and expected_request_id is not None
                    and follow_up_request_id != expected_request_id
                ):
                    should_apply_updates = False
                    follow_up_terminalization_blocked = True
                elif (
                    follow_up_result_key is not None
                    and expected_result_key is not None
                    and follow_up_result_key != expected_result_key
                ):
                    should_apply_updates = False
                    follow_up_terminalization_blocked = True

            if should_apply_updates:
                decision_payload = getattr(tracking_agent_observation, "decision", None)
                if _decision_requests_additional_evidence(decision_payload):
                    should_apply_updates = False
        else:
            decision_payload = getattr(tracking_agent_observation, "decision", None)
            if _decision_requests_additional_evidence(decision_payload):
                suppress_generic_submit_for_cycle = True

        update_summary = {
            "accepted": 0,
            "rejected": 0,
            "unmatched": 0,
            "fallback_used": 0,
            "llm_applied": 0,
        }
        if should_apply_updates:
            update_summary = apply_tracking_observation_update(
                tracks,
                tracking_agent_observation,
                track_trails=track_trails_snapshot,
            )
        metric_update = summarize_tracking_agent_observation_metrics(
            tracking_agent_observation,
            update_summary,
        )

        if follow_up_investigation_id is not None and not follow_up_terminalization_blocked:
            with state.lock:
                investigation_state = state.tracking_decision_investigations.get(follow_up_investigation_id)
                if isinstance(investigation_state, dict):
                    final_decision_payload = (
                        dict(getattr(tracking_agent_observation, "decision", {}))
                        if isinstance(getattr(tracking_agent_observation, "decision", None), dict)
                        else None
                    )
                    if isinstance(final_decision_payload, dict):
                        if _decision_requests_additional_evidence(final_decision_payload):
                            final_decision_payload = _build_inconclusive_from_investigation(
                                investigation_id=follow_up_investigation_id,
                                investigation_state=investigation_state,
                                reason="follow_up_tool_request_not_allowed",
                                request_id=follow_up_request_id,
                                result_key=follow_up_result_key,
                            )
                            should_apply_updates = False

                    if final_decision_payload is None:
                        if update_summary.get("llm_applied", 0) > 0:
                            final_decision_payload = {
                                "action": "propose_identity_association",
                                "investigation_id": follow_up_investigation_id,
                                "follow_up": {
                                    "status": "completed",
                                    "request_id": follow_up_request_id,
                                    "result_key": follow_up_result_key,
                                },
                            }
                            correlation_id = _nonempty_str(investigation_state.get("correlation_id"))
                            if correlation_id is not None:
                                final_decision_payload["correlation_id"] = correlation_id
                        else:
                            final_decision_payload = _build_inconclusive_from_investigation(
                                investigation_id=follow_up_investigation_id,
                                investigation_state=investigation_state,
                                reason="follow_up_no_supported_association",
                                request_id=follow_up_request_id,
                                result_key=follow_up_result_key,
                            )

                    validated_terminal_decision, terminal_decision_errors = _validate_tracking_decision_payload(
                        final_decision_payload
                    )
                    terminal_action = (
                        _nonempty_str(validated_terminal_decision.get("action"))
                        if isinstance(validated_terminal_decision, dict)
                        else None
                    )
                    if terminal_action not in {"inconclusive", "propose_identity_association"}:
                        final_decision_payload = _build_inconclusive_from_investigation(
                            investigation_id=follow_up_investigation_id,
                            investigation_state=investigation_state,
                            reason=(
                                "follow_up_invalid_terminal_decision"
                                if terminal_decision_errors
                                else "follow_up_invalid_terminal_action"
                            ),
                            request_id=follow_up_request_id,
                            result_key=follow_up_result_key,
                        )
                    else:
                        final_decision_payload = validated_terminal_decision

                    disposition = (
                        TRACKING_INVESTIGATION_STATE_INCONCLUSIVE
                        if _nonempty_str(final_decision_payload.get("action")) == "inconclusive"
                        else TRACKING_INVESTIGATION_STATE_COMPLETED
                    )
                    transitioned = _transition_investigation_terminal_locked(
                        investigation_state,
                        disposition=disposition,
                        now=now,
                        final_decision=final_decision_payload,
                        reason="follow_up_terminal_decision",
                    )
                    if transitioned:
                        investigation_state["follow_up_submitted"] = True

        apply_tracking_agent_metric_update_to_state(
            state=state,
            metric_update=metric_update,
        )

        _submit_tracking_decision_request_if_enabled(
            state=state,
            tracking_agent_observation=tracking_agent_observation,
            now=now,
        )

    with state.lock:
        _enforce_investigation_follow_up_timeout_locked(state, now=now)
        active_investigation_id, active_investigation_state = _active_nonterminal_investigation_locked(state)
        pending_investigation_id, pending_follow_up_context = _pending_investigation_follow_up_context_locked(
            state,
            now=now,
        )

    if scheduler_enabled:
        with state.lock:
            snapshot_version = state.latest_tracking_identity_snapshot_source_version
            if isinstance(snapshot_version, int):
                state.tracking_scheduler_last_summary = {
                    "snapshot_version": snapshot_version,
                    "updated_at": now,
                }

    if isinstance(pending_follow_up_context, dict):
        follow_up_snapshot_version = None
        if scheduler_enabled:
            can_dispatch_follow_up = False
            with state.lock:
                pending_follow_up_count = _count_pending_follow_ups_locked(state)
                if pending_follow_up_count >= int(state.tracking_scheduler_max_follow_up_pending):
                    if pending_investigation_id is not None:
                        active_state = state.tracking_decision_investigations.get(pending_investigation_id)
                        if isinstance(active_state, dict):
                            rejected_decision = _build_inconclusive_from_investigation(
                                investigation_id=_nonempty_str(pending_investigation_id) or str(pending_investigation_id),
                                investigation_state=active_state,
                                reason="follow_up_pending_limit_exceeded",
                            )
                            _transition_investigation_terminal_locked(
                                active_state,
                                disposition=TRACKING_INVESTIGATION_STATE_REJECTED,
                                now=now,
                                final_decision=rejected_decision,
                                reason="follow_up_pending_limit_exceeded",
                            )
                    did_submit = False
                else:
                    snapshot_version = state.latest_tracking_identity_snapshot_source_version
                    follow_up_snapshot_version = snapshot_version if isinstance(snapshot_version, int) else None
                    can_dispatch_follow_up = True

            if can_dispatch_follow_up:
                did_submit = _dispatch_follow_up_context(
                    state=state,
                    tracking_runtime=tracking_runtime,
                    scheduler_enabled=True,
                    now=now,
                    frame=frame,
                    tracking_candidates=tracking_candidates,
                    follow_up_context=pending_follow_up_context,
                    evidence_snapshot_version=follow_up_snapshot_version,
                )
                scheduler_dispatched += 1 if did_submit else 0
        else:
            did_submit = _dispatch_follow_up_context(
                state=state,
                tracking_runtime=tracking_runtime,
                scheduler_enabled=False,
                now=now,
                frame=frame,
                tracking_candidates=tracking_candidates,
                follow_up_context=pending_follow_up_context,
                evidence_snapshot_version=follow_up_snapshot_version,
            )

        if did_submit and pending_investigation_id is not None:
            with state.lock:
                investigation_state = state.tracking_decision_investigations.get(pending_investigation_id)
                if isinstance(investigation_state, dict):
                    _mark_follow_up_submitted_locked(
                        state,
                        investigation_state=investigation_state,
                        now=now,
                        lifecycle_reason="follow_up_dispatched",
                    )
    elif active_investigation_id is not None and isinstance(active_investigation_state, dict) and not scheduler_enabled:
        did_submit = False
    elif suppress_generic_submit_for_cycle:
        did_submit = False
    elif scheduler_enabled:
        with state.lock:
            snapshot_version = state.latest_tracking_identity_snapshot_source_version
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=now,
                frame=frame,
                tracking_candidates=tracking_candidates,
                event_reasons=selected_event_reasons,
                evidence_snapshot_version=(snapshot_version if isinstance(snapshot_version, int) else None),
            )
            scheduler_dispatched = _scheduler_dispatch_locked(
                state,
                tracking_runtime=tracking_runtime,
                now=now,
            )
        did_submit = scheduler_dispatched > 0
    else:
        did_submit = submit_tracking_runtime_candidates(
            runtime=tracking_runtime,
            now=now,
            frame=frame,
            detections=tracking_candidates,
            event_reasons=selected_event_reasons,
            encode_frame=encode_frame_as_data_url,
            request_timeout_seconds=TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS,
        )
    if did_submit:
        with state.lock:
            state.tracking_agent_submissions += max(1, scheduler_dispatched)

    return tracking_agent_observation


def _publish_tracking_outputs(
    *,
    state: SharedDashboardState,
    result,
    now: float,
    tracks,
    tracking_candidates,
    tracking_agent_observation,
    trail_length: int,
    detections_for_file: list[dict],
    udp_socket,
    stable_identity_visualization_enabled: bool,
    display_identity_by_track: dict[str, dict[str, Any]] | None = None,
) -> None:
    publish_io_start = time.perf_counter()
    if stable_identity_visualization_enabled:
        annotated = result.plot(labels=False)
        _apply_stable_identity_webcam_overlays(
            frame=annotated,
            tracking_candidates=tracking_candidates,
            stable_identity_visualization_enabled=stable_identity_visualization_enabled,
            display_identity_by_track=display_identity_by_track,
            result_names=getattr(result, "names", None),
        )
    else:
        annotated = result.plot()
    commit_live_tracking_frame_state(
        state=state,
        now=now,
        annotated_frame=annotated,
        tracks=tracks,
        tracking_agent_observation=tracking_agent_observation,
        trail_length=trail_length,
        display_identity_by_track=display_identity_by_track,
    )

    publish_tracking_frame_message(
        tracking_frame_path=LATEST_TRACKING_FRAME_PATH,
        timestamp=now,
        detections=detections_for_file,
        udp_socket=udp_socket,
        udp_host=UDP_TRACKING_HOST,
        udp_port=UDP_TRACKING_PORT,
    )
    if timing_trace.enabled:
        setattr(state, "_timing_trace_last_publish_io_ms", max(0.0, (time.perf_counter() - publish_io_start) * 1000.0))


def _extract_depth_timestamp_from_metadata(model_depth: dict[str, Any] | None) -> float | None:
    if not isinstance(model_depth, dict):
        return None
    timestamp = model_depth.get("frame_timestamp")
    if isinstance(timestamp, (int, float)) and math.isfinite(float(timestamp)):
        return float(timestamp)
    produced_at = model_depth.get("produced_at")
    if isinstance(produced_at, (int, float)) and math.isfinite(float(produced_at)):
        return float(produced_at)
    return None


def _extract_depth_value_from_metadata(model_depth: dict[str, Any] | None) -> float | None:
    if not isinstance(model_depth, dict):
        return None
    value = model_depth.get("value")
    if not isinstance(value, (int, float)):
        return None
    numeric = float(value)
    if not math.isfinite(numeric):
        return None
    return numeric


def _extract_depth_effective_value_from_metadata(model_depth: dict[str, Any] | None) -> float | None:
    if not isinstance(model_depth, dict):
        return None
    effective = model_depth.get("tracking_depth_effective_value")
    if isinstance(effective, (int, float)) and math.isfinite(float(effective)):
        return float(effective)
    return _extract_depth_value_from_metadata(model_depth)


def _resolve_model_depth_ema_alpha(*, base_alpha: float, dt_seconds: float | None, nominal_dt_seconds: float) -> float:
    bounded_base = max(0.001, min(1.0, float(base_alpha)))
    if not isinstance(dt_seconds, (int, float)) or not math.isfinite(float(dt_seconds)) or float(dt_seconds) <= 0.0:
        return bounded_base

    bounded_nominal_dt = max(0.001, float(nominal_dt_seconds))
    if bounded_base >= 1.0:
        return 1.0
    tau = -bounded_nominal_dt / math.log(max(1e-6, 1.0 - bounded_base))
    dynamic_alpha = 1.0 - math.exp(-max(0.0, float(dt_seconds)) / max(1e-6, tau))
    return max(0.001, min(1.0, float(dynamic_alpha)))


def _build_depth_measurement_key(model_depth: dict[str, Any], fallback_timestamp: float) -> str:
    frame_reference = model_depth.get("frame_reference")
    frame_timestamp = model_depth.get("frame_timestamp")
    produced_at = model_depth.get("produced_at")
    value = model_depth.get("value")
    return "|".join(
        [
            str(frame_reference) if frame_reference is not None else "none",
            str(frame_timestamp) if frame_timestamp is not None else str(fallback_timestamp),
            str(produced_at) if produced_at is not None else "none",
            str(value) if value is not None else "none",
        ]
    )


def _build_depth_never_acquired_metadata(reason: str) -> dict[str, Any]:
    return {
        "value": None,
        "provenance": None,
        "frame_reference": None,
        "frame_timestamp": None,
        "produced_at": None,
        "freshness_seconds": None,
        "device": None,
        "requested_device": None,
        "device_fallback_reason": None,
        "inference_latency_ms": None,
        "finite_ratio": None,
        "positive_ratio": None,
        "quality_flags": [],
        "association_mode": None,
        "association_iou": None,
        "target_frame_reference": None,
        "tracking_depth_state": "never_acquired",
        "tracking_depth_reason": reason,
        "tracking_depth_raw_value": None,
        "tracking_depth_effective_value": None,
        "tracking_depth_smoothed_value": None,
        "tracking_depth_measurement_key": None,
    }


def _apply_depth_to_tracking_entities(
    *,
    snapshot,
    candidate: DetectionCandidate | None,
    detection_for_file: dict[str, Any] | None,
    model_depth: dict[str, Any],
    max_ground_z: float,
    model_depth_display_max: float,
    held: bool,
    frame_timestamp: float,
) -> None:
    model_depth_value = _extract_depth_effective_value_from_metadata(model_depth)
    if model_depth_value is None:
        return

    bounded_display_max = max(0.001, float(model_depth_display_max))
    depth_ratio = max(0.0, min(model_depth_value / bounded_display_max, 1.0))
    ground_z = depth_ratio * float(max_ground_z)

    snapshot.ground_position.z = ground_z
    snapshot.model_depth = model_depth

    quality_flags = list(snapshot.quality_flags)
    quality_flags = [flag for flag in quality_flags if not (isinstance(flag, str) and flag.startswith("model_depth_state:"))]
    quality_flags.append("estimated_ground_from_model_depth_display_scaled")
    quality_flags.append("model_depth_state:held" if held else "model_depth_state:fresh")
    if held:
        quality_flags = [flag for flag in quality_flags if flag != "model_depth_unavailable_for_ground_estimation"]
        quality_flags.append("estimated_ground_from_model_depth_sample_hold")
    snapshot.quality_flags = quality_flags

    if candidate is not None:
        candidate.ground_z = float(ground_z)
        candidate.model_depth = model_depth

    if isinstance(detection_for_file, dict):
        detection_timestamp = (
            float(frame_timestamp)
            if isinstance(frame_timestamp, (int, float))
            else None
        )
        tracking_frame_timestamp = (
            float(frame_timestamp)
            if isinstance(frame_timestamp, (int, float))
            else None
        )
        depth_measurement_timestamp = (
            float(model_depth.get("frame_timestamp"))
            if isinstance(model_depth.get("frame_timestamp"), (int, float))
            else None
        )
        depth_produced_at = (
            float(model_depth.get("produced_at"))
            if isinstance(model_depth.get("produced_at"), (int, float))
            else None
        )

        detection_for_file["model_depth"] = model_depth
        detection_for_file["model_depth_state"] = "held" if held else "fresh"
        detection_for_file["model_depth_effective_value"] = float(model_depth_value)
        detection_for_file["depth_diagnostics"] = {
            "state": "held" if held else "fresh",
            "detection_frame_timestamp": detection_timestamp,
            "tracking_frame_timestamp": tracking_frame_timestamp,
            "depth_measurement_timestamp": depth_measurement_timestamp,
            "depth_measurement_produced_at": depth_produced_at,
            "wall_clock_timestamp": time.time(),
            "radar_state_timestamp": None,
            "render_timestamp": None,
            "raw_depth": model_depth.get("tracking_depth_raw_value"),
            "cached_depth": model_depth.get("tracking_depth_cached_value"),
            "smoothed_depth": model_depth.get("tracking_depth_smoothed_value"),
            "effective_depth": model_depth.get("tracking_depth_effective_value"),
            "measurement_key": model_depth.get("tracking_depth_measurement_key"),
            "measurement_timestamp": depth_measurement_timestamp,
            "source": model_depth.get("association_mode"),
            "ground_x": float(snapshot.ground_position.x),
            "ground_z": float(snapshot.ground_position.z),
            "pixel_x": float(candidate.pixel_center_x) if candidate is not None else None,
            "pixel_y": float(candidate.pixel_center_y) if candidate is not None else None,
        }


def _apply_per_track_model_depth_sample_and_hold(
    *,
    state: SharedDashboardState,
    tracks: dict[str, Any],
    tracking_candidates: list[DetectionCandidate],
    detections_for_file: list[dict[str, Any]],
    frame_timestamp: float,
    max_ground_z: float,
    model_depth_display_max: float,
) -> None:
    if not TRACKING_MODEL_DEPTH_ENABLED:
        return

    candidates_by_track: dict[str, DetectionCandidate] = {}
    for candidate in tracking_candidates:
        track_id = getattr(candidate, "yolo_track_id", None)
        if isinstance(track_id, str) and track_id:
            candidates_by_track[track_id] = candidate

    detections_by_track: dict[str, dict[str, Any]] = {}
    for detection in detections_for_file:
        if not isinstance(detection, dict):
            continue
        detection_id = detection.get("id")
        if isinstance(detection_id, (int, float, str)):
            detections_by_track[str(detection_id)] = detection

    now_ts = float(frame_timestamp)
    with state.lock:
        cache_by_track = state.tracking_model_depth_cache_by_track
        smoothing_by_track = state.tracking_model_depth_smoothing_by_track
        grace_seconds = min(
            10.0,
            max(0.1, float(getattr(state, "tracking_missing_track_grace_seconds", 1.5))),
        )
        nominal_dt_seconds = 1.0 / max(0.1, float(TRACKING_MODEL_DEPTH_TARGET_HZ))
        ema_alpha = max(0.001, min(1.0, float(TRACKING_MODEL_DEPTH_EMA_ALPHA)))
        visible_track_ids = set(tracks.keys())

        for track_id in list(set([*cache_by_track.keys(), *smoothing_by_track.keys()])):
            if track_id in visible_track_ids:
                continue
            cache_entry = cache_by_track.get(track_id)
            last_seen_at = cache_entry.get("last_seen_at") if isinstance(cache_entry, dict) else None
            if not isinstance(last_seen_at, (int, float)):
                cache_by_track.pop(track_id, None)
                smoothing_by_track.pop(track_id, None)
                continue
            if (now_ts - float(last_seen_at)) > grace_seconds:
                cache_by_track.pop(track_id, None)
                smoothing_by_track.pop(track_id, None)

        for track_id, snapshot in tracks.items():
            current_depth = snapshot.model_depth if isinstance(snapshot.model_depth, dict) else None
            measurement = build_demonstration_model_depth_measurement(
                current_depth,
                max_freshness_seconds=TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
            )
            current_depth_timestamp = _extract_depth_timestamp_from_metadata(current_depth)
            current_is_valid = bool(measurement.available and measurement.value is not None)

            cached_entry = cache_by_track.get(track_id)
            smoothing_entry = smoothing_by_track.get(track_id)
            use_held_depth = False
            selected_depth: dict[str, Any] | None = None

            if current_is_valid and isinstance(current_depth, dict):
                incoming_timestamp = (
                    float(current_depth_timestamp)
                    if isinstance(current_depth_timestamp, (int, float))
                    else now_ts
                )
                cached_timestamp = (
                    float(cached_entry.get("depth_timestamp"))
                    if isinstance(cached_entry, dict)
                    and isinstance(cached_entry.get("depth_timestamp"), (int, float))
                    else None
                )

                if isinstance(cached_timestamp, float) and incoming_timestamp < cached_timestamp:
                    use_held_depth = True
                    selected_depth = dict(cached_entry.get("model_depth", {})) if isinstance(cached_entry, dict) else None
                    if isinstance(selected_depth, dict):
                        selected_depth["tracking_depth_rejected_update_reason"] = "out_of_order_measurement"
                else:
                    measurement_key = _build_depth_measurement_key(current_depth, incoming_timestamp)
                    raw_value = _extract_depth_value_from_metadata(current_depth)
                    prior_smoothed = (
                        float(smoothing_entry.get("smoothed_depth_value"))
                        if isinstance(smoothing_entry, dict)
                        and isinstance(smoothing_entry.get("smoothed_depth_value"), (int, float))
                        and math.isfinite(float(smoothing_entry.get("smoothed_depth_value")))
                        else None
                    )
                    prior_key = (
                        str(smoothing_entry.get("last_measurement_key"))
                        if isinstance(smoothing_entry, dict)
                        and isinstance(smoothing_entry.get("last_measurement_key"), str)
                        else None
                    )
                    prior_timestamp = (
                        float(smoothing_entry.get("last_update_timestamp"))
                        if isinstance(smoothing_entry, dict)
                        and isinstance(smoothing_entry.get("last_update_timestamp"), (int, float))
                        else None
                    )

                    if raw_value is None:
                        smoothed_value = prior_smoothed
                    elif prior_smoothed is None:
                        smoothed_value = float(raw_value)
                    elif prior_key == measurement_key:
                        smoothed_value = float(prior_smoothed)
                    else:
                        delta_t = (
                            max(0.0, float(incoming_timestamp) - float(prior_timestamp))
                            if isinstance(prior_timestamp, float)
                            else None
                        )
                        adaptive_alpha = _resolve_model_depth_ema_alpha(
                            base_alpha=ema_alpha,
                            dt_seconds=delta_t,
                            nominal_dt_seconds=nominal_dt_seconds,
                        )
                        smoothed_value = float(prior_smoothed) + adaptive_alpha * (float(raw_value) - float(prior_smoothed))

                    selected_depth = dict(current_depth)
                    selected_depth["tracking_depth_state"] = "fresh"
                    selected_depth["tracking_depth_reason"] = None
                    selected_depth["tracking_depth_raw_value"] = raw_value
                    selected_depth["tracking_depth_effective_value"] = smoothed_value if smoothed_value is not None else raw_value
                    selected_depth["tracking_depth_smoothed_value"] = smoothed_value
                    selected_depth["tracking_depth_cached_value"] = raw_value
                    selected_depth["tracking_depth_measurement_key"] = measurement_key
                    cache_by_track[track_id] = {
                        "model_depth": dict(selected_depth),
                        "depth_timestamp": incoming_timestamp,
                        "last_seen_at": now_ts,
                    }
                    smoothing_by_track[track_id] = {
                        "smoothed_depth_value": (
                            None
                            if smoothed_value is None
                            else float(smoothed_value)
                        ),
                        "last_measurement_key": measurement_key,
                        "last_update_timestamp": float(incoming_timestamp),
                        "last_seen_at": now_ts,
                    }
            elif isinstance(cached_entry, dict) and isinstance(cached_entry.get("model_depth"), dict):
                use_held_depth = True
                selected_depth = dict(cached_entry.get("model_depth", {}))
                selected_depth["tracking_depth_state"] = "held"
                selected_depth["tracking_depth_reason"] = "sample_and_hold"
                if isinstance(measurement.reason, str) and measurement.reason:
                    selected_depth["tracking_depth_unavailable_reason"] = measurement.reason
                cache_by_track[track_id]["last_seen_at"] = now_ts
                if isinstance(smoothing_entry, dict):
                    smoothing_entry["last_seen_at"] = now_ts
            else:
                missing_reason = measurement.reason if isinstance(measurement.reason, str) and measurement.reason else "measurement_missing"
                selected_depth = _build_depth_never_acquired_metadata(missing_reason)

            candidate = candidates_by_track.get(track_id)
            detection_for_file = detections_by_track.get(track_id)

            if isinstance(selected_depth, dict):
                depth_state = selected_depth.get("tracking_depth_state")
                if depth_state == "never_acquired":
                    snapshot.model_depth = selected_depth
                    quality_flags = [
                        flag
                        for flag in snapshot.quality_flags
                        if not (isinstance(flag, str) and flag.startswith("model_depth_state:"))
                    ]
                    quality_flags.append("model_depth_state:never_acquired")
                    snapshot.quality_flags = quality_flags
                    if candidate is not None:
                        candidate.model_depth = selected_depth
                    if isinstance(detection_for_file, dict):
                        detection_for_file["model_depth"] = selected_depth
                        detection_for_file["model_depth_state"] = "never_acquired"
                        detection_for_file["depth_diagnostics"] = {
                            "state": "never_acquired",
                            "detection_frame_timestamp": (
                                float(frame_timestamp)
                                if isinstance(frame_timestamp, (int, float))
                                else None
                            ),
                            "tracking_frame_timestamp": (
                                float(frame_timestamp)
                                if isinstance(frame_timestamp, (int, float))
                                else None
                            ),
                            "depth_measurement_timestamp": None,
                            "depth_measurement_produced_at": None,
                            "wall_clock_timestamp": time.time(),
                            "radar_state_timestamp": None,
                            "render_timestamp": None,
                            "raw_depth": None,
                            "cached_depth": None,
                            "smoothed_depth": None,
                            "effective_depth": None,
                            "measurement_key": None,
                            "measurement_timestamp": None,
                            "source": None,
                            "ground_x": float(snapshot.ground_position.x),
                            "ground_z": float(snapshot.ground_position.z),
                            "pixel_x": float(candidate.pixel_center_x) if candidate is not None else None,
                            "pixel_y": float(candidate.pixel_center_y) if candidate is not None else None,
                        }
                else:
                    if use_held_depth:
                        selected_depth["tracking_depth_state"] = "held"
                    else:
                        selected_depth["tracking_depth_state"] = "fresh"
                    _apply_depth_to_tracking_entities(
                        snapshot=snapshot,
                        candidate=candidate,
                        detection_for_file=detection_for_file,
                        model_depth=selected_depth,
                        max_ground_z=max_ground_z,
                        model_depth_display_max=model_depth_display_max,
                        held=use_held_depth,
                        frame_timestamp=frame_timestamp,
                    )


def _build_stable_identity_display_map(
    *,
    registry: PersistentIdentityRegistry | None,
    tracking_candidates,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if registry is None:
        return {}, {
            "enabled": True,
            "available": False,
            "reason": "registry_unavailable",
            "mapped_count": 0,
            "conflict_count": 0,
            "fallback_count": len(tracking_candidates),
        }

    visible_tracks = set()
    for candidate in tracking_candidates:
        track_id = getattr(candidate, "yolo_track_id", None)
        if isinstance(track_id, str) and track_id.strip():
            visible_tracks.add(track_id.strip())

    display_map: dict[str, dict[str, Any]] = {}
    provisional_count = 0
    non_visible_status_count = 0

    for track_id in sorted(visible_tracks):
        app_identity_id = registry.get_identity_for_yolo_track(track_id)
        if not isinstance(app_identity_id, str) or not app_identity_id:
            continue

        record = registry.get_record(app_identity_id)
        if record is None:
            continue
        if record.status != "visible":
            non_visible_status_count += 1
            continue

        provisional = bool(record.provisional)
        if provisional:
            provisional_count += 1
        display_label = f"{app_identity_id} (P)" if provisional else app_identity_id
        display_map[track_id] = {
            "display_label": display_label,
            "app_identity_id": app_identity_id,
            "status": record.status,
            "provisional": provisional,
        }

    owners: dict[str, str] = {}
    conflicting_app_ids: set[str] = set()
    for yolo_track_id, metadata in display_map.items():
        app_identity_id = metadata.get("app_identity_id")
        if not isinstance(app_identity_id, str) or not app_identity_id:
            continue
        prior_owner = owners.get(app_identity_id)
        if prior_owner is None:
            owners[app_identity_id] = yolo_track_id
            continue
        if prior_owner != yolo_track_id:
            conflicting_app_ids.add(app_identity_id)

    if conflicting_app_ids:
        for yolo_track_id in list(display_map.keys()):
            app_identity_id = display_map[yolo_track_id].get("app_identity_id")
            if app_identity_id in conflicting_app_ids:
                display_map.pop(yolo_track_id, None)

    summary = {
        "enabled": True,
        "available": True,
        "mapped_count": len(display_map),
        "visible_track_count": len(visible_tracks),
        "provisional_count": provisional_count,
        "conflict_count": len(conflicting_app_ids),
        "non_visible_status_count": non_visible_status_count,
        "fallback_count": max(0, len(visible_tracks) - len(display_map)),
    }
    return display_map, summary


def _update_stable_identity_display_mapping_if_enabled(
    *,
    state: SharedDashboardState,
    tracking_candidates,
) -> dict[str, dict[str, Any]]:
    with state.lock:
        enabled = bool(state.tracking_stable_identity_visualization_enabled)
        registry_enabled = bool(state.tracking_identity_registry_enabled)
        registry = state.tracking_identity_registry

    if not enabled:
        with state.lock:
            state.latest_tracking_display_identity_by_track = {}
            state.latest_tracking_display_identity_summary = {
                "enabled": False,
                "available": False,
                "reason": "feature_disabled",
            }
        return {}

    if not registry_enabled:
        with state.lock:
            state.latest_tracking_display_identity_by_track = {}
            state.latest_tracking_display_identity_summary = {
                "enabled": True,
                "available": False,
                "reason": "identity_registry_disabled",
            }
        return {}

    display_map, summary = _build_stable_identity_display_map(
        registry=registry,
        tracking_candidates=tracking_candidates,
    )
    with state.lock:
        state.latest_tracking_display_identity_by_track = display_map
        state.latest_tracking_display_identity_summary = summary
    return display_map


def _apply_stable_identity_webcam_overlays(
    *,
    frame,
    tracking_candidates,
    stable_identity_visualization_enabled: bool,
    display_identity_by_track: dict[str, dict[str, Any]] | None,
    result_names: dict[int, str] | None = None,
) -> None:
    if not stable_identity_visualization_enabled:
        return

    annotator = Annotator(frame, line_width=None, font_size=None, pil=False)
    class_index_by_name: dict[str, int] = {}
    if isinstance(result_names, dict):
        for class_index, class_name in result_names.items():
            if isinstance(class_index, int) and isinstance(class_name, str):
                class_index_by_name[class_name] = class_index

    for candidate in tracking_candidates:
        track_id = getattr(candidate, "yolo_track_id", None)
        if not isinstance(track_id, str):
            continue
        metadata = (
            display_identity_by_track.get(track_id)
            if isinstance(display_identity_by_track, dict)
            else None
        )

        persistent_id = "?"
        if isinstance(metadata, dict):
            mapped_identity = metadata.get("app_identity_id")
            if isinstance(mapped_identity, str) and mapped_identity.strip():
                persistent_id = mapped_identity

        class_name_raw = getattr(candidate, "label", None)
        class_name = class_name_raw.strip() if isinstance(class_name_raw, str) and class_name_raw.strip() else "object"
        normalized_class_name = class_name.lower()
        model_label = (
            "unknown model"
            if normalized_class_name in {"object", "drone", "unknown"}
            else class_name
        )
        class_index = class_index_by_name.get(class_name, 0)

        confidence_value = getattr(candidate, "detection_confidence", None)
        confidence_text = (
            f"{float(confidence_value):.2f}"
            if isinstance(confidence_value, (int, float))
            else None
        )

        identity_label = f"BT: {track_id} | P: {persistent_id}"

        label_parts = [model_label, identity_label]
        if isinstance(confidence_text, str):
            label_parts.append(confidence_text)
        rendered_label = " ".join(label_parts)

        pixel_bbox = getattr(candidate, "pixel_bbox", None)
        if pixel_bbox is None:
            continue

        frame_height, frame_width = frame.shape[:2]
        x1 = int(max(0.0, float(pixel_bbox.x1)))
        y1 = int(max(0.0, float(pixel_bbox.y1)))
        x1 = min(max(0, x1), max(0, frame_width - 1))
        y_text = max(2, y1 - 2)
        y_text = min(y_text, max(0, frame_height - 1))

        label_color = colors(class_index, True)
        annotator.text(
            (x1, y_text),
            rendered_label,
            txt_color=(255, 255, 255),
            anchor="bottom",
            box_color=label_color,
        )


def _update_identity_registry_if_enabled(
    *,
    state: SharedDashboardState,
    now: float,
    tracking_candidates,
) -> None:
    with state.lock:
        registry_enabled = bool(state.tracking_identity_registry_enabled)
        registry = state.tracking_identity_registry

    if not registry_enabled or registry is None:
        return

    try:
        summary = registry.process_detections(
            now=now,
            detections=tracking_candidates,
        )
    except Exception:
        summary = {
            "enabled": True,
            "error": "identity_registry_update_failed",
        }

    with state.lock:
        state.latest_tracking_identity_registry_summary = summary
        if isinstance(summary, dict):
            generation = summary.get("generation")
            if isinstance(generation, int):
                state.tracking_identity_registry_generation = generation
            version = summary.get("version")
            if isinstance(version, int):
                state.tracking_identity_registry_version = version


def _build_prediction_detection_advisories(
    *,
    state: SharedDashboardState,
    now: float,
    tracking_candidates,
) -> None:
    tracking_prediction_runtime.build_prediction_detection_advisories(
        state=state,
        now=now,
        tracking_candidates=tracking_candidates,
        publish_snapshot_fn=_publish_prediction_detection_advisory_snapshot,
    )


def _publish_prediction_detection_advisory_snapshot(
    *,
    state: SharedDashboardState,
    now: float,
    available: bool,
    summary: dict[str, Any],
    advisories: list[dict[str, Any]],
) -> None:
    tracking_prediction_runtime.publish_prediction_detection_advisory_snapshot(
        state=state,
        now=now,
        available=available,
        summary=summary,
        advisories=advisories,
        advisory_path=LATEST_TRACKING_PREDICTION_DETECTION_ADVISORIES_PATH,
        history_path=TRACKING_PREDICTION_DETECTION_ADVISORY_HISTORY_PATH,
        write_json_payload_fn=write_json_payload,
    )


def _package_tracking_evidence_if_enabled(
    *,
    state: SharedDashboardState,
    frame,
    now: float,
    tracking_candidates,
    tracking_agent_observation,
) -> None:
    evidence_store = state.tracking_evidence_store
    evidence_packager = state.tracking_evidence_packager
    if evidence_store is None or evidence_packager is None:
        return

    frame_height, frame_width = frame.shape[:2]
    frame_evidence = evidence_store.register_frame(
        frame=frame,
        timestamp=now,
        width=frame_width,
        height=frame_height,
    )

    updates_by_detection: dict[str, dict] = {}
    if tracking_agent_observation is not None:
        updates = tracking_agent_observation.to_dict().get("updates")
        if isinstance(updates, list):
            for item in updates:
                if not isinstance(item, dict):
                    continue
                detection_id = item.get("detection_id")
                if isinstance(detection_id, str):
                    updates_by_detection[detection_id] = item

    for candidate in tracking_candidates:
        update_payload = updates_by_detection.get(candidate.detection_id)
        packaged = evidence_packager.package_detection(
            detection=candidate,
            timestamp=now,
            frame_evidence=frame_evidence,
            update_payload=update_payload,
        )
        if bool(packaged.validation.get("valid", False)):
            with state.lock:
                state.latest_tracking_evidence_message_by_track[packaged.envelope.track_id] = packaged.envelope.message_id


def _package_historical_model_depth_evidence_if_enabled(
    *,
    state: SharedDashboardState,
    model_depth_measurement,
) -> None:
    evidence_packager = state.tracking_evidence_packager
    if evidence_packager is None or model_depth_measurement is None:
        return

    historical_samples = getattr(model_depth_measurement, "historical_depth_samples", None)
    if not isinstance(historical_samples, list) or not historical_samples:
        return

    for sample in historical_samples:
        if not isinstance(sample, dict):
            continue

        source_track_id = sample.get("source_track_id")
        source_detection_id = sample.get("source_detection_id")
        pixel_bbox = sample.get("pixel_bbox")
        if not isinstance(source_track_id, str) or not source_track_id.strip():
            continue
        if not isinstance(source_detection_id, str) or not source_detection_id.strip():
            continue
        if not isinstance(sample.get("value"), (int, float)):
            continue
        if not isinstance(pixel_bbox, dict):
            continue
        if not all(isinstance(pixel_bbox.get(coord), (int, float)) for coord in ("x1", "y1", "x2", "y2")):
            continue

        x1 = float(pixel_bbox["x1"])
        y1 = float(pixel_bbox["y1"])
        x2 = float(pixel_bbox["x2"])
        y2 = float(pixel_bbox["y2"])

        source_detection_timestamp = sample.get("source_detection_timestamp")
        historical_timestamp = (
            float(source_detection_timestamp)
            if isinstance(source_detection_timestamp, (int, float))
            else float(getattr(model_depth_measurement, "frame_timestamp", 0.0))
        )

        model_depth_metadata = {
            "value": float(sample["value"]),
            "measurement_scope": "historical_source_observation",
            "association_mode": "historical_source_observation",
            "provenance": sample.get("provenance"),
            "source_track_id": source_track_id,
            "source_detection_id": source_detection_id,
            "source_detection_reference": sample.get("source_detection_reference"),
            "source_app_identity_id": sample.get("source_app_identity_id"),
            "source_detection_timestamp": source_detection_timestamp,
            "source_frame_reference": sample.get("source_frame_reference"),
            "source_frame_timestamp": sample.get("source_frame_timestamp"),
            "produced_at": sample.get("produced_at"),
            "inference_latency_ms": sample.get("inference_latency_ms"),
            "device": sample.get("device"),
            "finite_ratio": sample.get("finite_ratio"),
            "positive_ratio": sample.get("positive_ratio"),
            "quality_flags": sample.get("quality_flags"),
        }

        candidate = DetectionCandidate(
            detection_id=str(source_detection_id),
            timestamp=historical_timestamp,
            yolo_track_id=str(source_track_id),
            label="person",
            detection_confidence=None,
            pixel_bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            pixel_center_x=(x1 + x2) / 2.0,
            pixel_center_y=y2,
            relative_depth=None,
            ground_x=None,
            ground_z=None,
            ground_coordinate_unit=None,
            position_kind="relative_ground_estimate",
            motion_history=[],
            app_identity_id=(
                str(sample.get("source_app_identity_id"))
                if isinstance(sample.get("source_app_identity_id"), str)
                else None
            ),
            detection_reference=(
                str(sample.get("source_detection_reference"))
                if isinstance(sample.get("source_detection_reference"), str)
                else None
            ),
            model_depth=model_depth_metadata,
        )

        packaged = evidence_packager.package_detection(
            detection=candidate,
            timestamp=historical_timestamp,
            frame_evidence=None,
            update_payload=None,
            source_frame_reference=(
                str(sample.get("source_frame_reference"))
                if isinstance(sample.get("source_frame_reference"), str)
                else None
            ),
        )
        if bool(packaged.validation.get("valid", False)):
            with state.lock:
                state.latest_tracking_evidence_message_by_track[packaged.envelope.track_id] = packaged.envelope.message_id


def _consume_identity_reassociation_if_enabled(
    *,
    state: SharedDashboardState,
    now: float,
    tracking_candidates,
) -> None:
    with state.lock:
        consumer = state.tracking_identity_reassociation_consumer
        enabled = bool(state.tracking_identity_reassociation_enabled)
        registry = state.tracking_identity_registry

    if not enabled or consumer is None:
        return

    try:
        summary = consumer.poll_and_apply(
            registry=registry,
            tracking_candidates=tracking_candidates,
            now_timestamp=now,
        )
    except Exception:
        summary = {
            "enabled": True,
            "skipped": True,
            "reason": "reassociation_consumer_failed",
            "error": "reassociation_consumer_failed",
        }

    with state.lock:
        state.latest_tracking_identity_reassociation_summary = summary


def _submit_tracking_decision_request_if_enabled(
    *,
    state: SharedDashboardState,
    tracking_agent_observation,
    now: float,
) -> None:
    with state.lock:
        transport = state.tracking_decision_ipc_transport
        enabled = bool(state.tracking_decision_ipc_enabled)
        scheduler_enabled = bool(state.tracking_scheduler_enabled)

    if not enabled or transport is None or tracking_agent_observation is None:
        return

    decision_payload = getattr(tracking_agent_observation, "decision", None)
    if not isinstance(decision_payload, dict):
        return

    follow_up_meta = _extract_follow_up_metadata_from_observation(tracking_agent_observation)
    follow_up_investigation_id = _nonempty_str(follow_up_meta.get("investigation_id"))
    is_follow_up_observation = follow_up_investigation_id is not None

    if is_follow_up_observation:
        with state.lock:
            investigation_state = state.tracking_decision_investigations.get(follow_up_investigation_id)

        if not isinstance(investigation_state, dict):
            _persist_terminal_follow_up_decision_event(
                now=now,
                observation=tracking_agent_observation,
                follow_up_meta=follow_up_meta,
                decision_payload=(dict(decision_payload) if isinstance(decision_payload, dict) else None),
                validation_errors=[],
                status="rejected",
                reason="unknown_follow_up_investigation",
                investigation_state=None,
            )
            return

        if bool(investigation_state.get("terminal", False)) and bool(
            investigation_state.get("terminal_follow_up_persisted", False)
        ):
            _persist_terminal_follow_up_decision_event(
                now=now,
                observation=tracking_agent_observation,
                follow_up_meta=follow_up_meta,
                decision_payload=(dict(decision_payload) if isinstance(decision_payload, dict) else None),
                validation_errors=[],
                status="rejected",
                reason="late_follow_up_after_investigation_closed",
                investigation_state=investigation_state,
            )
            return

        expected_request_id = _nonempty_str(investigation_state.get("request_id"))
        expected_result_key = _nonempty_str(investigation_state.get("result_key"))
        follow_up_request_id = _nonempty_str(follow_up_meta.get("request_id"))
        follow_up_result_key = _nonempty_str(follow_up_meta.get("result_key"))
        if (
            (expected_request_id is not None and follow_up_request_id is not None and expected_request_id != follow_up_request_id)
            or (expected_result_key is not None and follow_up_result_key is not None and expected_result_key != follow_up_result_key)
        ):
            _persist_terminal_follow_up_decision_event(
                now=now,
                observation=tracking_agent_observation,
                follow_up_meta=follow_up_meta,
                decision_payload=(dict(decision_payload) if isinstance(decision_payload, dict) else None),
                validation_errors=[],
                status="rejected",
                reason="follow_up_context_mismatch",
                investigation_state=investigation_state,
            )
            return

        terminal_candidate = (
            dict(decision_payload)
            if isinstance(decision_payload, dict)
            else (
                dict(investigation_state.get("final_decision"))
                if isinstance(investigation_state.get("final_decision"), dict)
                else None
            )
        )
        validated_terminal_decision, terminal_decision_errors = _validate_tracking_decision_payload(terminal_candidate)
        terminal_action = (
            _nonempty_str(validated_terminal_decision.get("action"))
            if isinstance(validated_terminal_decision, dict)
            else None
        )
        if terminal_action not in {"inconclusive", "propose_identity_association"}:
            fallback_inconclusive = _build_inconclusive_from_investigation(
                investigation_id=follow_up_investigation_id,
                investigation_state=investigation_state,
                reason=(
                    "follow_up_invalid_terminal_decision"
                    if terminal_decision_errors
                    else "follow_up_invalid_terminal_action"
                ),
                request_id=follow_up_request_id,
                result_key=follow_up_result_key,
            )
            with state.lock:
                active_state = state.tracking_decision_investigations.get(follow_up_investigation_id)
                if isinstance(active_state, dict):
                    _transition_investigation_terminal_locked(
                        active_state,
                        disposition=TRACKING_INVESTIGATION_STATE_INCONCLUSIVE,
                        now=now,
                        final_decision=fallback_inconclusive,
                        reason="follow_up_invalid_terminal_payload",
                    )
                    active_state["terminal_follow_up_persisted"] = True
            _persist_terminal_follow_up_decision_event(
                now=now,
                observation=tracking_agent_observation,
                follow_up_meta=follow_up_meta,
                decision_payload=fallback_inconclusive,
                validation_errors=(
                    terminal_decision_errors
                    if isinstance(terminal_decision_errors, list)
                    else ["follow_up_invalid_terminal_decision"]
                ),
                status="accepted",
                reason="terminal_follow_up_normalized_to_inconclusive",
                investigation_state=investigation_state,
            )
            return

        with state.lock:
            active_state = state.tracking_decision_investigations.get(follow_up_investigation_id)
            if isinstance(active_state, dict):
                disposition = (
                    TRACKING_INVESTIGATION_STATE_INCONCLUSIVE
                    if terminal_action == "inconclusive"
                    else TRACKING_INVESTIGATION_STATE_COMPLETED
                )
                _transition_investigation_terminal_locked(
                    active_state,
                    disposition=disposition,
                    now=now,
                    final_decision=dict(validated_terminal_decision),
                    reason="terminal_follow_up_persisted",
                )
                active_state["terminal_follow_up_persisted"] = True
        _persist_terminal_follow_up_decision_event(
            now=now,
            observation=tracking_agent_observation,
            follow_up_meta=follow_up_meta,
            decision_payload=dict(validated_terminal_decision),
            validation_errors=[],
            status="accepted",
            reason="terminal_follow_up_persisted",
            investigation_state=investigation_state,
        )
        return

    if not is_follow_up_observation:
        visual_request = _extract_visual_evidence_request_from_decision_payload(
            decision_payload,
            source="tracking_decision_initial_observation",
        )
        investigation_id = _nonempty_str(decision_payload.get("investigation_id"))
        with state.lock:
            scheduler_enabled = bool(state.tracking_scheduler_enabled)
            active_investigation_id, _ = _active_nonterminal_investigation_locked(state)
        if (
            not scheduler_enabled
            and
            active_investigation_id is not None
            and investigation_id is not None
            and investigation_id != active_investigation_id
        ):
            with state.lock:
                state.latest_tracking_decision_ipc_summary = {
                    "request": {
                        "accepted": False,
                        "duplicate": False,
                        "rejected": True,
                        "reason": "non_selected_investigation_rejected",
                        "selected_investigation_id": active_investigation_id,
                        "rejected_investigation_id": investigation_id,
                    },
                    "results": None,
                    "updated_at": now,
                }
            return

    try:
        summary = transport.dashboard_submit_decision_request(
            decision=decision_payload,
            llm_correlation_id=getattr(tracking_agent_observation, "llm_correlation_id", None),
            now_timestamp=now,
        )
    except Exception:
        summary = {
            "accepted": False,
            "duplicate": False,
            "rejected": True,
            "reason": "decision_ipc_request_submit_failed",
        }

    if bool(summary.get("accepted", False)) or bool(summary.get("duplicate", False)):
        investigation_id = _nonempty_str(decision_payload.get("investigation_id"))
        tool_requests = decision_payload.get("tool_requests")
        tool_request = tool_requests[0] if isinstance(tool_requests, list) and tool_requests else None
        request_id = _nonempty_str(tool_request.get("request_id")) if isinstance(tool_request, dict) else None
        tool_name = _nonempty_str(tool_request.get("tool_name")) if isinstance(tool_request, dict) else None
        if investigation_id is not None and request_id is not None and tool_name is not None and not is_follow_up_observation:
            with state.lock:
                existing = state.tracking_decision_investigations.get(investigation_id)
                investigation_state = existing if isinstance(existing, dict) else {}
                snapshot_version = state.latest_tracking_identity_snapshot_source_version
                investigation_state.update(
                    {
                        "investigation_id": investigation_id,
                        "request_id": request_id,
                        "tool_name": tool_name,
                        "correlation_id": _nonempty_str(decision_payload.get("correlation_id"))
                        or _nonempty_str(getattr(tracking_agent_observation, "llm_correlation_id", None)),
                        "initial_decision": dict(decision_payload),
                        "evidence_references": (
                            dict(decision_payload.get("evidence_references"))
                            if isinstance(decision_payload.get("evidence_references"), dict)
                            else {}
                        ),
                        "tool_calls": 1,
                        "iterations": 1,
                        "terminal": False,
                        "follow_up_submitted": False,
                        "follow_up_completed": False,
                        "created_at": (
                            float(investigation_state.get("created_at"))
                            if isinstance(investigation_state.get("created_at"), (int, float))
                            else float(now)
                        ),
                        "evidence_snapshot_version": (
                            str(snapshot_version)
                            if isinstance(snapshot_version, int)
                            else investigation_state.get("evidence_snapshot_version")
                        ),
                        "updated_at": now,
                        "visual_evidence_requested": bool(
                            visual_request.get("visual_evidence_requested", False)
                        ),
                        "visual_evidence_request_reason": _nonempty_str(
                            visual_request.get("visual_evidence_request_reason")
                        ),
                        "visual_evidence_request_source": _nonempty_str(
                            visual_request.get("visual_evidence_request_source")
                        ),
                        "visual_evidence_request_decision_action": _nonempty_str(
                            visual_request.get("visual_evidence_request_decision_action")
                        ),
                        "visual_evidence_request_decision_reason": _nonempty_str(
                            visual_request.get("visual_evidence_request_decision_reason")
                        ),
                    }
                )
                _set_investigation_lifecycle_locked(
                    investigation_state,
                    lifecycle_state=TRACKING_INVESTIGATION_STATE_AWAITING_EVIDENCE,
                    now=now,
                    reason="tool_request_submitted",
                )
                state.tracking_decision_investigations[investigation_id] = investigation_state

    with state.lock:
        state.latest_tracking_decision_ipc_summary = {
            "request": summary,
            "results": None,
            "updated_at": now,
        }


def _consume_tracking_decision_results_if_enabled(
    *,
    state: SharedDashboardState,
    tracking_runtime: AsyncVisualTrackingRuntime,
    frame,
    tracking_candidates,
    now: float,
) -> None:
    with state.lock:
        transport = state.tracking_decision_ipc_transport
        enabled = bool(state.tracking_decision_ipc_enabled)
        scheduler_enabled = bool(state.tracking_scheduler_enabled)

    if not enabled or transport is None:
        return

    try:
        results_summary = transport.dashboard_poll_results(now_timestamp=now)
    except Exception:
        results_summary = {
            "available": False,
            "result_count": 0,
            "results": [],
            "error": "decision_ipc_result_poll_failed",
        }

    processed_count = 0
    duplicate_count = 0
    mismatch_count = 0
    follow_up_submitted_count = 0
    failed_count = 0
    terminal_count = 0

    result_items = results_summary.get("results") if isinstance(results_summary, dict) else None
    if not isinstance(result_items, list):
        result_items = []

    for result_event in result_items:
        if not isinstance(result_event, dict):
            continue

        delivery_kind = _nonempty_str(result_event.get("delivery_kind")) or "mcp_result"
        is_observation_assessment_delivery = delivery_kind == "observation_follow_up_assessment"
        idempotency_key = _nonempty_str(result_event.get("idempotency_key"))
        investigation_id = _nonempty_str(result_event.get("investigation_id"))
        request_id = _nonempty_str(result_event.get("request_id"))
        tool_name = _nonempty_str(result_event.get("tool_name"))
        status = _nonempty_str(result_event.get("status")) or "rejected"
        result_payload = result_event.get("result_payload")
        if not isinstance(result_payload, dict):
            result_payload = {}

        assessment_follow_up_context: dict[str, Any] | None = None
        assessment_follow_up_already_submitted = False
        assessment_event_recorded = False
        assessment_snapshot_version: int | None = None
        defer_follow_up_until_assessment = False

        with state.lock:
            if idempotency_key is not None and idempotency_key in state.tracking_decision_consumed_result_keys:
                duplicate_count += 1
                continue

            investigation_state = (
                state.tracking_decision_investigations.get(investigation_id)
                if investigation_id is not None
                else None
            )
            if not isinstance(investigation_state, dict):
                mismatch_count += 1
                if idempotency_key is not None:
                    state.tracking_decision_consumed_result_keys.add(idempotency_key)
                continue

            expected_request_id = _nonempty_str(investigation_state.get("request_id"))
            expected_tool_name = _nonempty_str(investigation_state.get("tool_name"))
            if (
                expected_request_id is None
                or request_id is None
                or expected_request_id != request_id
                or expected_tool_name is None
                or tool_name is None
                or expected_tool_name != tool_name
            ):
                mismatch_count += 1
                if idempotency_key is not None:
                    state.tracking_decision_consumed_result_keys.add(idempotency_key)
                continue

            if is_observation_assessment_delivery:
                if idempotency_key is not None:
                    state.tracking_decision_consumed_result_keys.add(idempotency_key)

                if bool(investigation_state.get("terminal", False)):
                    terminal_count += 1
                    continue

                existing_payload = investigation_state.get("result_payload")
                merged_payload = (
                    dict(existing_payload)
                    if isinstance(existing_payload, dict)
                    else {}
                )
                merged_payload.update(dict(result_payload))
                expected_snapshot_version = _nonempty_str(investigation_state.get("evidence_snapshot_version"))
                observed_snapshot_version = _nonempty_str(
                    merged_payload.get("source_version")
                    or merged_payload.get("snapshot_source_version")
                )
                if (
                    expected_snapshot_version is not None
                    and observed_snapshot_version is not None
                    and expected_snapshot_version != observed_snapshot_version
                ):
                    rejected_decision = _build_inconclusive_from_investigation(
                        investigation_id=investigation_id,
                        investigation_state=investigation_state,
                        reason="follow_up_snapshot_mismatch",
                        request_id=request_id,
                        result_key=idempotency_key,
                        result_payload=dict(merged_payload),
                    )
                    _transition_investigation_terminal_locked(
                        investigation_state,
                        disposition=TRACKING_INVESTIGATION_STATE_REJECTED,
                        now=now,
                        final_decision=rejected_decision,
                        reason="follow_up_snapshot_mismatch",
                    )
                    failed_count += 1
                    processed_count += 1
                    continue
                investigation_state["result_payload"] = merged_payload
                visual_request = _extract_visual_evidence_request_from_result_payload(merged_payload)
                if bool(visual_request.get("visual_evidence_requested", False)):
                    investigation_state["visual_evidence_requested"] = True
                    investigation_state["visual_evidence_request_reason"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_reason")
                    )
                    investigation_state["visual_evidence_request_source"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_source")
                    )
                    investigation_state["visual_evidence_request_decision_action"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_decision_action")
                    )
                    investigation_state["visual_evidence_request_decision_reason"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_decision_reason")
                    )
                if _nonempty_str(investigation_state.get("result_status")) is None:
                    investigation_state["result_status"] = status
                investigation_state["updated_at"] = now

                assessment_follow_up_already_submitted = bool(investigation_state.get("follow_up_submitted", False))
                assessment_follow_up_context = _build_follow_up_context_from_investigation(
                    investigation_id=investigation_id,
                    investigation_state=investigation_state,
                    request_id=request_id,
                    idempotency_key=idempotency_key,
                    result_status=_nonempty_str(investigation_state.get("result_status")) or status,
                    result_payload=merged_payload,
                )
                assessment_follow_up_context["visual_evidence_requested"] = False
                assessment_follow_up_context["visual_evidence_request_reason"] = None
                assessment_follow_up_context["visual_evidence_request_source"] = None
                assessment_follow_up_context["visual_evidence_request_decision_action"] = None
                assessment_follow_up_context["visual_evidence_request_decision_reason"] = None
                assessment_follow_up_context["visual_evidence_result_available"] = True
                if expected_snapshot_version is not None and expected_snapshot_version.isdigit():
                    assessment_snapshot_version = int(expected_snapshot_version)
                assessment_event_recorded = True

            if not assessment_event_recorded and idempotency_key is not None:
                state.tracking_decision_consumed_result_keys.add(idempotency_key)

            if not assessment_event_recorded and bool(investigation_state.get("terminal", False)):
                terminal_count += 1
                continue

            if (
                not assessment_event_recorded
                and idempotency_key is not None
                and idempotency_key in state.tracking_decision_followup_result_keys
            ):
                duplicate_count += 1
                continue

            if not assessment_event_recorded:
                investigation_state["result_status"] = status
                investigation_state["result_payload"] = dict(result_payload)
                visual_request = _extract_visual_evidence_request_from_result_payload(result_payload)
                if bool(visual_request.get("visual_evidence_requested", False)):
                    investigation_state["visual_evidence_requested"] = True
                    investigation_state["visual_evidence_request_reason"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_reason")
                    )
                    investigation_state["visual_evidence_request_source"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_source")
                    )
                    investigation_state["visual_evidence_request_decision_action"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_decision_action")
                    )
                    investigation_state["visual_evidence_request_decision_reason"] = _nonempty_str(
                        visual_request.get("visual_evidence_request_decision_reason")
                    )
                investigation_state["result_key"] = idempotency_key
                investigation_state["updated_at"] = now

        if is_observation_assessment_delivery:
            if assessment_follow_up_already_submitted:
                duplicate_count += 1
                processed_count += 1
                continue
            if not isinstance(assessment_follow_up_context, dict):
                mismatch_count += 1
                processed_count += 1
                continue

            did_submit = _dispatch_follow_up_context(
                state=state,
                tracking_runtime=tracking_runtime,
                scheduler_enabled=scheduler_enabled,
                now=now,
                frame=frame,
                tracking_candidates=tracking_candidates,
                follow_up_context=assessment_follow_up_context,
                evidence_snapshot_version=assessment_snapshot_version,
            )

            with state.lock:
                active_state = state.tracking_decision_investigations.get(investigation_id)
                if isinstance(active_state, dict):
                    if did_submit:
                        _mark_follow_up_submitted_locked(
                            state,
                            investigation_state=active_state,
                            now=now,
                            lifecycle_reason="assessment_follow_up_dispatched",
                        )
                    else:
                        _mark_follow_up_pending_locked(
                            active_state,
                            now=now,
                            lifecycle_reason="assessment_follow_up_pending_dispatch",
                        )

            if did_submit:
                if idempotency_key is not None:
                    with state.lock:
                        state.tracking_decision_followup_result_keys.add(idempotency_key)
                follow_up_submitted_count += 1
            processed_count += 1
            continue

        if status in UNSUCCESSFUL_DECISION_RESULT_STATUSES:
            with state.lock:
                active_state = state.tracking_decision_investigations.get(investigation_id)
                if isinstance(active_state, dict):
                    rejected_decision = _build_inconclusive_from_investigation(
                        investigation_id=investigation_id,
                        investigation_state=active_state,
                        reason=f"tool_result_{status}",
                        request_id=request_id,
                        result_key=idempotency_key,
                        result_payload=dict(result_payload),
                    )
                    _transition_investigation_terminal_locked(
                        active_state,
                        disposition=TRACKING_INVESTIGATION_STATE_REJECTED,
                        now=now,
                        final_decision=rejected_decision,
                        reason=f"tool_result_{status}",
                    )
            failed_count += 1
            processed_count += 1
            continue

        with state.lock:
            active_state = state.tracking_decision_investigations.get(investigation_id)
            if not isinstance(active_state, dict):
                mismatch_count += 1
                continue
            if bool(active_state.get("follow_up_submitted", False)):
                duplicate_count += 1
                continue

            already_used_tool_calls = int(active_state.get("tool_calls", 0))
            already_used_iterations = int(active_state.get("iterations", 1))
            if already_used_tool_calls > 1 or already_used_iterations >= 2:
                rejected_decision = _build_inconclusive_from_investigation(
                    investigation_id=investigation_id,
                    investigation_state=active_state,
                    reason="follow_up_iteration_or_tool_limit_reached",
                    request_id=request_id,
                    result_key=idempotency_key,
                    result_payload=dict(result_payload),
                )
                _transition_investigation_terminal_locked(
                    active_state,
                    disposition=TRACKING_INVESTIGATION_STATE_REJECTED,
                    now=now,
                    final_decision=rejected_decision,
                    reason="follow_up_iteration_or_tool_limit_reached",
                )
                failed_count += 1
                processed_count += 1
                continue

            expected_snapshot_version = _nonempty_str(active_state.get("evidence_snapshot_version"))
            observed_snapshot_version = _nonempty_str(
                result_payload.get("source_version")
                or result_payload.get("snapshot_source_version")
            )
            if (
                expected_snapshot_version is not None
                and observed_snapshot_version is not None
                and expected_snapshot_version != observed_snapshot_version
            ):
                rejected_decision = _build_inconclusive_from_investigation(
                    investigation_id=investigation_id,
                    investigation_state=active_state,
                    reason="follow_up_snapshot_mismatch",
                    request_id=request_id,
                    result_key=idempotency_key,
                    result_payload=dict(result_payload),
                )
                _transition_investigation_terminal_locked(
                    active_state,
                    disposition=TRACKING_INVESTIGATION_STATE_REJECTED,
                    now=now,
                    final_decision=rejected_decision,
                    reason="follow_up_snapshot_mismatch",
                )
                failed_count += 1
                processed_count += 1
                continue

            constraints_ok, constraint_reason = _snapshot_constraints_satisfied(
                tool_name=tool_name or "",
                result_payload=result_payload,
                initial_decision=(
                    dict(active_state.get("initial_decision"))
                    if isinstance(active_state.get("initial_decision"), dict)
                    else None
                ),
            )
            if not constraints_ok:
                rejected_decision = _build_inconclusive_from_investigation(
                    investigation_id=investigation_id,
                    investigation_state=active_state,
                    reason=constraint_reason or "snapshot_constraints_not_satisfied",
                    request_id=request_id,
                    result_key=idempotency_key,
                    result_payload=dict(result_payload),
                )
                _transition_investigation_terminal_locked(
                    active_state,
                    disposition=TRACKING_INVESTIGATION_STATE_REJECTED,
                    now=now,
                    final_decision=rejected_decision,
                    reason=constraint_reason or "snapshot_constraints_not_satisfied",
                )
                failed_count += 1
                processed_count += 1
                continue

            follow_up_context = _build_follow_up_context_from_investigation(
                investigation_id=investigation_id,
                investigation_state=active_state,
                request_id=request_id,
                idempotency_key=idempotency_key,
                result_status=status,
                result_payload=result_payload,
            )

            assessment_attached = isinstance(
                result_payload.get("observation_llm_follow_up_assessment"),
                dict,
            )
            if assessment_attached:
                follow_up_context["visual_evidence_requested"] = False
                follow_up_context["visual_evidence_request_reason"] = None
                follow_up_context["visual_evidence_request_source"] = None
                follow_up_context["visual_evidence_request_decision_action"] = None
                follow_up_context["visual_evidence_request_decision_reason"] = None
                follow_up_context["visual_evidence_result_available"] = True

            if bool(active_state.get("visual_evidence_requested", False)) and not assessment_attached:
                defer_follow_up_until_assessment = True

        if defer_follow_up_until_assessment:
            with state.lock:
                active_state = state.tracking_decision_investigations.get(investigation_id)
                if isinstance(active_state, dict):
                    _mark_follow_up_pending_locked(
                        active_state,
                        now=now,
                        lifecycle_reason="awaiting_observation_follow_up_assessment",
                    )
            processed_count += 1
            continue

        follow_up_snapshot_version = None
        with state.lock:
            active_state = state.tracking_decision_investigations.get(investigation_id)
            if isinstance(active_state, dict):
                expected_snapshot_version = _nonempty_str(active_state.get("evidence_snapshot_version"))
                if expected_snapshot_version is not None and expected_snapshot_version.isdigit():
                    follow_up_snapshot_version = int(expected_snapshot_version)

        did_submit = _dispatch_follow_up_context(
            state=state,
            tracking_runtime=tracking_runtime,
            scheduler_enabled=scheduler_enabled,
            now=now,
            frame=frame,
            tracking_candidates=tracking_candidates,
            follow_up_context=follow_up_context,
            evidence_snapshot_version=follow_up_snapshot_version,
        )

        with state.lock:
            active_state = state.tracking_decision_investigations.get(investigation_id)
            if isinstance(active_state, dict):
                if did_submit:
                    _mark_follow_up_submitted_locked(
                        state,
                        investigation_state=active_state,
                        now=now,
                        lifecycle_reason="follow_up_dispatched",
                    )
                else:
                    _mark_follow_up_pending_locked(
                        active_state,
                        now=now,
                        lifecycle_reason="follow_up_pending_dispatch",
                    )

        if did_submit:
            if idempotency_key is not None:
                with state.lock:
                    state.tracking_decision_followup_result_keys.add(idempotency_key)
            follow_up_submitted_count += 1
        processed_count += 1

    with state.lock:
        prior = state.latest_tracking_decision_ipc_summary
        prior_request = prior.get("request") if isinstance(prior, dict) else None
        state.latest_tracking_decision_ipc_summary = {
            "request": prior_request,
            "results": {
                **(results_summary if isinstance(results_summary, dict) else {}),
                "processed_count": processed_count,
                "duplicate_count": duplicate_count,
                "mismatch_count": mismatch_count,
                "failed_count": failed_count,
                "terminal_count": terminal_count,
                "follow_up_submitted_count": follow_up_submitted_count,
            },
            "updated_at": now,
        }


def _consume_tracking_observation_feedback(
    *,
    state: SharedDashboardState,
    now: float,
    tracks: dict,
) -> None:
    with state.lock:
        consumer = state.tracking_feedback_consumer
        current_track_ids = set(tracks.keys())
        bounded_grace_seconds = min(
            10.0,
            max(0.1, float(getattr(state, "tracking_missing_track_grace_seconds", 1.5))),
        )
        state.tracking_missing_track_grace_seconds = bounded_grace_seconds

        lost_message_by_track = state.latest_tracking_lost_evidence_message_by_track
        lost_expires_by_track = state.latest_tracking_lost_track_expires_at_by_track

        for track_id in list(lost_expires_by_track.keys()):
            expires_at = lost_expires_by_track.get(track_id)
            if track_id in current_track_ids or not isinstance(expires_at, (int, float)) or float(expires_at) <= float(now):
                lost_expires_by_track.pop(track_id, None)
                lost_message_by_track.pop(track_id, None)

        active_message_by_track = state.latest_tracking_evidence_message_by_track
        for track_id in list(active_message_by_track.keys()):
            if track_id in current_track_ids:
                lost_expires_by_track.pop(track_id, None)
                lost_message_by_track.pop(track_id, None)
                continue
            message_id = active_message_by_track.pop(track_id, None)
            if not isinstance(message_id, str) or not message_id:
                continue
            lost_message_by_track[track_id] = message_id
            lost_expires_by_track[track_id] = float(now) + bounded_grace_seconds

        temporarily_lost_track_ids = {
            track_id
            for track_id, expires_at in lost_expires_by_track.items()
            if isinstance(expires_at, (int, float)) and float(expires_at) > float(now)
        }

        latest_message_id_by_track = dict(active_message_by_track)
        for track_id in temporarily_lost_track_ids:
            message_id = lost_message_by_track.get(track_id)
            if isinstance(message_id, str) and message_id:
                latest_message_id_by_track[track_id] = message_id

    if consumer is None:
        return

    try:
        feedback_summary = consumer.poll(
            current_track_ids=current_track_ids,
            temporarily_lost_track_ids=temporarily_lost_track_ids,
            latest_message_id_by_track=latest_message_id_by_track,
            now_timestamp=now,
        )
    except Exception:
        feedback_summary = {
            "accepted": [],
            "accepted_count": 0,
            "rejected_count": 0,
            "error": "feedback_poll_failed",
        }

    _append_tracking_feedback_consumer_decisions(
        feedback_summary=feedback_summary,
        now=now,
    )

    with state.lock:
        state.latest_tracking_observation_feedback = feedback_summary


def _generate_tracking_estimate_proposals(
    *,
    state: SharedDashboardState,
    now: float,
    tracks: dict,
) -> None:
    with state.lock:
        estimate_engine = state.tracking_estimate_engine
        feedback_summary = state.latest_tracking_observation_feedback
        tracks_snapshot = dict(tracks)
        lost_message_by_track = dict(state.latest_tracking_lost_evidence_message_by_track)
        lost_expires_by_track = dict(state.latest_tracking_lost_track_expires_at_by_track)

    if estimate_engine is None:
        return

    accepted_feedback = []
    if isinstance(feedback_summary, dict):
        accepted_payload = feedback_summary.get("accepted")
        if isinstance(accepted_payload, list):
            accepted_feedback = accepted_payload

    accepted_feedback = [
        *accepted_feedback,
        *_build_disappearance_trigger_feedback_records(
            accepted_feedback_records=accepted_feedback,
            lost_message_by_track=lost_message_by_track,
            lost_expires_by_track=lost_expires_by_track,
            now=now,
        ),
    ]

    try:
        proposal_summary = estimate_engine.generate(
            accepted_feedback_records=accepted_feedback,
            current_tracks=tracks_snapshot,
            now_timestamp=now,
        )
    except Exception:
        proposal_summary = {
            "accepted": [],
            "accepted_count": 0,
            "rejected": [],
            "rejected_count": 0,
            "generated_at": now,
            "error": "estimate_generation_failed",
        }

    with state.lock:
        state.latest_tracking_estimate_proposals = proposal_summary


def _build_disappearance_trigger_feedback_records(
    *,
    accepted_feedback_records: list[dict[str, Any]],
    lost_message_by_track: dict[str, str],
    lost_expires_by_track: dict[str, float],
    now: float,
) -> list[dict[str, Any]]:
    existing_pairs: set[tuple[str, str]] = set()
    for payload in accepted_feedback_records:
        if not isinstance(payload, dict):
            continue
        track_id = payload.get("track_id")
        message_id = payload.get("evidence_message_id")
        if isinstance(track_id, str) and track_id and isinstance(message_id, str) and message_id:
            existing_pairs.add((track_id, message_id))

    synthesized_records: list[dict[str, Any]] = []
    for track_id, message_id in sorted(lost_message_by_track.items()):
        if not isinstance(track_id, str) or not track_id:
            continue
        if not isinstance(message_id, str) or not message_id:
            continue

        expires_at = lost_expires_by_track.get(track_id)
        if not isinstance(expires_at, (int, float)) or float(expires_at) <= float(now):
            continue

        pair = (track_id, message_id)
        if pair in existing_pairs:
            continue

        synthesized_records.append(
            {
                "schema_version": "1.0",
                "feedback_id": f"disappear-{track_id}-{message_id}",
                "verification_request_id": f"disappear-req-{track_id}-{message_id}",
                "track_id": track_id,
                "evidence_message_id": message_id,
                "verification_observation_id": f"disappear-obs-{track_id}-{message_id}",
                "verification_message_id": message_id,
                "verification_timestamp": float(now),
                "source": "tracking_runtime_disappearance_trigger",
                "current_applicability": "current",
                "historical_observation": False,
                "stale_for_current_decisions": False,
                "coordinator_valid": True,
                "validation_outcome": "accepted",
                "submitted_at": float(now),
                "started_at": float(now),
                "finished_at": float(now),
                "published_at": float(now),
                "expires_at": float(expires_at),
                "provenance": {
                    "publisher": "tracking_loop",
                    "source": "track_disappearance",
                },
                "details": {
                    "verification_status": "supported",
                    "identity_consistency": "consistent",
                    "visibility_status": "not_visible",
                    "possible_id_switch": False,
                    "confidence": 1.0,
                    "visual_content_inspected": True,
                    "source_evidence_refs": [f"evidence://tracking/message/{message_id}"],
                    "supporting_evidence_refs": [f"evidence://tracking/message/{message_id}"],
                    "contradicting_evidence_refs": [],
                    "uncertainty": ["track_disappeared"],
                    "limitations": [],
                },
            }
        )

    return synthesized_records


def _resolve_tracking_feedback_run_id() -> str | None:
    value = os.getenv("PHASE16E_RUN_ID", "").strip()
    return value if value else None


def _append_tracking_feedback_consumer_decisions(
    *,
    feedback_summary: dict[str, Any],
    now: float,
    diagnostics_path: Path = TRACKING_FEEDBACK_CONSUMER_DECISIONS_PATH,
) -> None:
    evaluated_payload = feedback_summary.get("evaluated_records") if isinstance(feedback_summary, dict) else None
    evaluated_records = [item for item in evaluated_payload if isinstance(item, dict)] if isinstance(evaluated_payload, list) else []

    outcome_payload = feedback_summary.get("consumer_outcome") if isinstance(feedback_summary, dict) else None
    consumer_outcome = outcome_payload if isinstance(outcome_payload, dict) else {}
    poll_error = feedback_summary.get("error") if isinstance(feedback_summary, dict) else None
    run_id = _resolve_tracking_feedback_run_id()

    rows: list[dict[str, Any]] = []
    if evaluated_records:
        for item in evaluated_records:
            rows.append(
                {
                    "schema_version": "1.0",
                    "logged_at": float(now),
                    "run_id": run_id,
                    "feedback_id": item.get("feedback_id"),
                    "verification_request_id": item.get("verification_request_id"),
                    "track_id": item.get("track_id"),
                    "evidence_message_id": item.get("evidence_message_id"),
                    "verification_observation_id": item.get("verification_observation_id"),
                    "decision": item.get("decision"),
                    "reason": item.get("reason"),
                    "consumer_outcome": consumer_outcome,
                    "poll_error": poll_error,
                }
            )
    elif isinstance(poll_error, str) and poll_error:
        rows.append(
            {
                "schema_version": "1.0",
                "logged_at": float(now),
                "run_id": run_id,
                "feedback_id": None,
                "verification_request_id": None,
                "track_id": None,
                "evidence_message_id": None,
                "verification_observation_id": None,
                "decision": "error",
                "reason": poll_error,
                "consumer_outcome": consumer_outcome,
                "poll_error": poll_error,
            }
        )

    if not rows:
        return

    try:
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        with diagnostics_path.open("a", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    except OSError:
        return


def _safe_shutdown_tracking_runtime_resources(
    *,
    evidence_store: TrackingEvidenceStore | None = None,
    model_depth_runtime: ModelDepthRuntime | None = None,
    tracking_runtime: AsyncVisualTrackingRuntime | None = None,
    partner_identification_runtime: Any | None = None,
    udp_socket: socket.socket | None = None,
    camera: Any | None = None,
) -> None:
    if evidence_store is not None:
        evidence_store.shutdown()
    if model_depth_runtime is not None:
        model_depth_runtime.shutdown()
    if tracking_runtime is not None:
        tracking_runtime.shutdown()
    if partner_identification_runtime is not None:
        partner_identification_runtime.shutdown()
    if udp_socket is not None:
        udp_socket.close()
    if camera is not None:
        camera.release()


def _resolve_partner_identification_enabled() -> bool:
    raw = os.getenv("PARTNER_IDENTIFICATION_ENABLED")
    if raw is None:
        return True
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _initialize_partner_identification_runtime_if_enabled() -> tuple[Any | None, dict[str, Any] | None]:
    if not _resolve_partner_identification_enabled():
        return None, {
            "enabled": False,
            "available": False,
            "reason": "disabled_by_env",
        }

    try:
        from camera_tracker.research.identification import AsyncDroneIdentificationRuntime
    except Exception as error:
        return None, {
            "enabled": True,
            "available": False,
            "reason": "runtime_import_failed",
            "error": f"{type(error).__name__}:{error}",
        }

    try:
        runtime = AsyncDroneIdentificationRuntime()
    except Exception as error:
        return None, {
            "enabled": True,
            "available": False,
            "reason": "runtime_init_failed",
            "error": f"{type(error).__name__}:{error}",
        }

    return runtime, {
        "enabled": True,
        "available": True,
        "reason": None,
    }


def _apply_partner_identification_labels(
    *,
    tracking_candidates,
    detections_for_file: list[dict[str, Any]],
    labels_by_track: dict[str, str],
) -> None:
    normalized_labels_by_track = _normalize_partner_identification_labels_by_track(
        labels_by_track
    )
    if not normalized_labels_by_track:
        return

    for candidate in tracking_candidates:
        track_id = getattr(candidate, "yolo_track_id", None)
        if not isinstance(track_id, str):
            continue
        label = normalized_labels_by_track.get(track_id)
        if not isinstance(label, str) or not label.strip():
            continue
        candidate.label = label.strip()

    for detection in detections_for_file:
        if not isinstance(detection, dict):
            continue
        track_id = detection.get("track_id")
        if not isinstance(track_id, str):
            continue
        label = normalized_labels_by_track.get(track_id)
        if not isinstance(label, str) or not label.strip():
            continue
        detection["label"] = label.strip()


def _normalize_partner_identification_labels_by_track(labels_by_track: Any) -> dict[str, str]:
    if not isinstance(labels_by_track, dict):
        return {}

    normalized: dict[str, str] = {}
    for raw_track_id, raw_label in labels_by_track.items():
        if not isinstance(raw_label, str):
            continue
        label = raw_label.strip()
        if not label:
            continue

        if isinstance(raw_track_id, str):
            track_id = raw_track_id.strip()
        elif isinstance(raw_track_id, (int, float)):
            track_id = str(int(raw_track_id))
        else:
            continue

        if not track_id:
            continue
        normalized[track_id] = label

    return normalized


def _reset_tracking_runtime_state_locked(state: SharedDashboardState) -> TrackingEvidenceStore | None:
    if state.detector_status != "error":
        state.camera_status = "stopped"
        state.detector_status = "stopped"

    evidence_store = state.tracking_evidence_store
    state.tracking_evidence_store = None
    state.tracking_evidence_packager = None
    state.tracking_feedback_consumer = None
    state.tracking_estimate_engine = None
    state.latest_tracking_evidence_message_by_track = {}
    state.latest_tracking_lost_evidence_message_by_track = {}
    state.latest_tracking_lost_track_expires_at_by_track = {}
    state.latest_tracking_estimate_proposals = None
    state.latest_tracking_prediction_evidence_by_identity = {}
    state.latest_tracking_prediction_evidence_unresolved = []
    state.latest_tracking_prediction_evidence_summary = None
    state.tracking_prediction_last_calibration_status = None
    state.tracking_prediction_last_mapping_mode = None
    state.latest_tracking_prediction_detection_advisories = []
    state.latest_tracking_prediction_detection_advisory_summary = None
    state.tracking_identity_registry_enabled = False
    state.tracking_identity_registry = None
    state.tracking_identity_registry_generation = 0
    state.tracking_identity_registry_version = 0
    state.latest_tracking_identity_registry_summary = None
    state.tracking_identity_snapshot_bridge_enabled = False
    state.latest_tracking_identity_snapshot_metadata = None
    state.latest_tracking_identity_snapshot_source_version = None
    state.latest_tracking_identity_snapshot_published_at = 0.0
    state.tracking_identity_reassociation_enabled = False
    state.tracking_identity_reassociation_consumer = None
    state.latest_tracking_identity_reassociation_summary = None
    state.tracking_stable_identity_visualization_enabled = False
    state.latest_tracking_display_identity_by_track = {}
    state.latest_tracking_display_identity_summary = None
    state.tracking_decision_ipc_enabled = False
    state.tracking_decision_ipc_transport = None
    state.latest_tracking_decision_ipc_summary = None
    state.tracking_decision_investigations = {}
    state.tracking_decision_consumed_result_keys = set()
    state.tracking_decision_followup_result_keys = set()
    state.tracking_scheduler_queue = []
    state.tracking_scheduler_active = {}
    state.tracking_scheduler_last_seq = 0
    state.tracking_scheduler_follow_up_streak = 0
    state.tracking_scheduler_accounting = {
        "queued": 0,
        "dispatched": 0,
        "completed": 0,
        "inconclusive": 0,
        "rejected": 0,
        "coalesced": 0,
        "expired": 0,
        "dropped_overflow": 0,
        "superseded": 0,
        "rejected_conflict": 0,
        "rejected_late": 0,
        "rejected_snapshot_mismatch": 0,
        "cancelled": 0,
    }
    state.tracking_scheduler_last_summary = None
    state.active_tracks = {}
    state.track_trails = {}
    state.track_trail_stale_since_by_track = {}
    state.tracking_model_depth_cache_by_track = {}
    state.tracking_model_depth_smoothing_by_track = {}
    state.tracking_partner_identification_enabled = False
    state.latest_tracking_partner_identification_by_track = {}
    state.latest_tracking_partner_identification_summary = None
    state.selected_track_id = None
    return evidence_store


def _initialize_tracking_runtime(
    state: SharedDashboardState,
    video_path: str | None = None,
) -> TrackingRuntimeResources | None:
    configured_video_path = video_path if video_path is not None else state.video_path

    source: str | int = (
        str(Path(configured_video_path).expanduser())
        if configured_video_path is not None
        else 0
    )

    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        camera.release()
        with state.lock:
            state.video_path = configured_video_path
            state.camera_status = "unavailable"
            state.detector_status = "idle"
            input_name = (
                f"video file '{source}'"
                if configured_video_path is not None
                else "webcam (camera index 0)"
            )
            state.input_error = f"Could not open {input_name}."
        return None

    model_path = resolve_model_path()
    try:
        model = YOLO(model_path)
    except Exception as error:
        camera.release()
        with state.lock:
            state.video_path = configured_video_path
            state.detector_status = "error"
            state.camera_status = "error"
            state.input_error = f"{type(error).__name__}: {error}"
        return None

    with state.lock:
        state.video_path = configured_video_path
        state.camera_status = "connected"
        state.detector_status = "running"
        state.input_error = None

    calibration: GroundPlaneCalibration | None = None
    try:
        calibration = load_ground_plane_calibration(GROUND_CALIBRATION_PATH)
        calibration_status = "loaded" if calibration is not None else "missing"
    except Exception:
        calibration = None
        calibration_status = "invalid"

    with state.lock:
        state.calibration_status = calibration_status

    udp_socket: socket.socket | None = None
    tracking_runtime: AsyncVisualTrackingRuntime | None = None
    model_depth_runtime: ModelDepthRuntime | None = None
    partner_identification_runtime: Any | None = None
    evidence_store: TrackingEvidenceStore | None = None
    try:
        udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        tracking_coordinator = AgentCoordinator()
        tracking_agent = LLMVisualTrackingAgent()
        tracking_runtime = AsyncVisualTrackingRuntime(
            coordinator=tracking_coordinator,
            agent=tracking_agent,
            min_invoke_interval_seconds=0.75,
            max_active_requests=(
                TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS
                if TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED
                else 1
            ),
        )
        evidence_store = TrackingEvidenceStore(
            root_dir=CAPTURES_DIR / "tracking_evidence",
            max_age_seconds=60.0,
            max_frame_records=240,
            max_detection_records=6000,
            max_envelope_records=12000,
        )
        evidence_packager = TrackingEvidencePackager(
            coordinator=tracking_coordinator,
            evidence_store=evidence_store,
            max_history_per_track=20,
        )
        feedback_consumer = TrackingObservationFeedbackConsumer(
            artifact_path=LATEST_OPERATOR_TRACKING_FEEDBACK_PATH,
            max_seen_feedback_ids=1024,
            max_artifact_bytes=512_000,
        )
        estimate_engine = TrackingEstimateProposalEngine(
            coordinator=tracking_coordinator,
            evidence_root_dir=CAPTURES_DIR / "tracking_evidence",
            prediction_horizon_seconds=0.5,
            proposal_ttl_seconds=1.0,
            max_feedback_items=32,
            max_history_points=12,
            max_verification_age_seconds=5.0,
            max_evidence_age_seconds=5.0,
            max_effective_horizon_seconds=min(
                10.0,
                max(0.1, TRACKING_MAX_EFFECTIVE_HORIZON_SECONDS),
            ),
        )
        identity_registry = None
        if IDENTITY_REGISTRY_ENABLED:
            identity_registry = PersistentIdentityRegistry(
                max_history_per_identity=IDENTITY_REGISTRY_HISTORY_LIMIT,
                temporary_loss_seconds=IDENTITY_REGISTRY_TEMPORARY_LOSS_SECONDS,
                retirement_seconds=IDENTITY_REGISTRY_RETIREMENT_SECONDS,
                max_retired_records=IDENTITY_REGISTRY_MAX_RETIRED,
            )
        identity_reassociation_consumer = IdentityReassociationIntentConsumer(
            intents_path=LATEST_TRACKING_IDENTITY_REASSOCIATION_INTENTS_PATH,
            ack_ledger_path=LATEST_TRACKING_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH,
            evidence_root_dir=CAPTURES_DIR / "tracking_evidence",
            enabled=TRACKING_IDENTITY_REASSOCIATION_ENABLED,
            max_intents_per_poll=TRACKING_IDENTITY_REASSOCIATION_MAX_INTENTS_PER_POLL,
            max_ack_entries=TRACKING_IDENTITY_REASSOCIATION_MAX_ACK_ENTRIES,
            min_poll_interval_seconds=TRACKING_IDENTITY_REASSOCIATION_POLL_INTERVAL_SECONDS,
        )
        decision_transport = TrackingDecisionIpcTransport(
            requests_path=TRACKING_DECISION_TOOL_REQUESTS_PATH,
            results_path=TRACKING_DECISION_TOOL_RESULTS_PATH,
            request_index_path=LATEST_TRACKING_DECISION_REQUEST_INDEX_PATH,
            result_index_path=LATEST_TRACKING_DECISION_RESULT_INDEX_PATH,
            max_dashboard_results_per_poll=TRACKING_DECISION_IPC_MAX_RESULTS_PER_POLL,
            writer_role="dashboard",
        )
        model_depth_runtime = ModelDepthRuntime(
            enabled=TRACKING_MODEL_DEPTH_ENABLED,
            model_path=TRACKING_MODEL_DEPTH_MODEL_PATH,
            target_hz=TRACKING_MODEL_DEPTH_TARGET_HZ,
            max_frame_age_seconds=TRACKING_MODEL_DEPTH_MAX_FRAME_AGE_SECONDS,
            min_finite_ratio=TRACKING_MODEL_DEPTH_MIN_FINITE_RATIO,
            min_positive_ratio=TRACKING_MODEL_DEPTH_MIN_POSITIVE_RATIO,
            device_preference=TRACKING_MODEL_DEPTH_DEVICE,
        )
        (
            partner_identification_runtime,
            partner_identification_summary,
        ) = _initialize_partner_identification_runtime_if_enabled()
        with state.lock:
            state.tracking_agent_model = tracking_agent.model
            state.tracking_evidence_store = evidence_store
            state.tracking_evidence_packager = evidence_packager
            state.tracking_feedback_consumer = feedback_consumer
            state.tracking_estimate_engine = estimate_engine
            state.tracking_identity_registry_enabled = IDENTITY_REGISTRY_ENABLED
            state.tracking_identity_registry = identity_registry
            state.tracking_identity_registry_generation = 0
            state.tracking_identity_registry_version = 0
            state.latest_tracking_identity_registry_summary = None
            state.tracking_identity_snapshot_bridge_enabled = IDENTITY_SNAPSHOT_BRIDGE_ENABLED
            state.latest_tracking_identity_snapshot_metadata = None
            state.latest_tracking_identity_snapshot_source_version = None
            state.latest_tracking_identity_snapshot_published_at = 0.0
            state.tracking_identity_reassociation_enabled = TRACKING_IDENTITY_REASSOCIATION_ENABLED
            state.tracking_identity_reassociation_consumer = identity_reassociation_consumer
            state.latest_tracking_identity_reassociation_summary = None
            state.tracking_stable_identity_visualization_enabled = (
                TRACKING_STABLE_IDENTITY_VISUALIZATION_ENABLED
            )
            state.latest_tracking_display_identity_by_track = {}
            state.latest_tracking_display_identity_summary = None
            state.tracking_decision_ipc_enabled = TRACKING_DECISION_IPC_ENABLED
            state.tracking_decision_ipc_transport = decision_transport
            state.latest_tracking_decision_ipc_summary = None
            state.tracking_decision_investigations = {}
            state.tracking_decision_consumed_result_keys = set()
            state.tracking_decision_followup_result_keys = set()
            state.tracking_scheduler_enabled = TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED
            state.tracking_scheduler_max_concurrent_investigations = TRACKING_EXPERIMENTAL_MAX_CONCURRENT_INVESTIGATIONS
            state.tracking_scheduler_queue_capacity = TRACKING_EXPERIMENTAL_QUEUE_CAPACITY
            state.tracking_scheduler_queue_ttl_seconds = TRACKING_EXPERIMENTAL_QUEUE_TTL_SECONDS
            state.tracking_scheduler_max_nonterminal_investigations = TRACKING_EXPERIMENTAL_MAX_NONTERMINAL_INVESTIGATIONS
            state.tracking_scheduler_max_follow_up_pending = TRACKING_EXPERIMENTAL_MAX_FOLLOW_UP_PENDING
            state.tracking_scheduler_queue = []
            state.tracking_scheduler_active = {}
            state.tracking_scheduler_last_seq = 0
            state.tracking_scheduler_accounting = {
                "queued": 0,
                "dispatched": 0,
                "completed": 0,
                "inconclusive": 0,
                "rejected": 0,
                "coalesced": 0,
                "expired": 0,
                "dropped_overflow": 0,
                "superseded": 0,
                "rejected_conflict": 0,
                "rejected_late": 0,
                "rejected_snapshot_mismatch": 0,
                "cancelled": 0,
            }
            state.tracking_scheduler_last_summary = None
            state.tracking_missing_track_grace_seconds = min(
                10.0,
                max(0.1, TRACKING_MISSING_TRACK_GRACE_SECONDS),
            )
            state.tracking_partner_identification_enabled = bool(
                isinstance(partner_identification_summary, dict)
                and partner_identification_summary.get("enabled", False)
            )
            state.latest_tracking_partner_identification_by_track = {}
            state.latest_tracking_partner_identification_summary = partner_identification_summary
    except Exception:
        _safe_shutdown_tracking_runtime_resources(
            evidence_store=evidence_store,
            model_depth_runtime=model_depth_runtime,
            tracking_runtime=tracking_runtime,
            partner_identification_runtime=partner_identification_runtime,
            udp_socket=udp_socket,
            camera=camera,
        )
        raise

    return TrackingRuntimeResources(
        model=model,
        camera=camera,
        calibration=calibration,
        udp_socket=udp_socket,
        tracking_runtime=tracking_runtime,
        model_depth_runtime=model_depth_runtime,
        partner_identification_runtime=partner_identification_runtime,
    )


def run_live_tracking_loop(
    state: SharedDashboardState,
    video_path: str | None = None,
) -> None:
    resources = _initialize_tracking_runtime(state, video_path=video_path)
    if resources is None:
        return

    with state.lock:
        configured_video_path = state.video_path
    source: str | int = (
        str(Path(configured_video_path).expanduser())
        if configured_video_path is not None
        else 0
    )
    is_video_file = configured_video_path is not None
    model = resources.model
    camera = resources.camera
    calibration = resources.calibration
    udp_socket = resources.udp_socket
    tracking_runtime = resources.tracking_runtime
    model_depth_runtime = resources.model_depth_runtime
    partner_identification_runtime = resources.partner_identification_runtime
    recorded_fallback_monotonic_start: float | None = None
    recorded_previous_timestamp: float | None = None

    try:
        while True:
            frame_cycle_start = time.perf_counter()
            with state.lock:
                if not state.running:
                    break

            frame_read_start = time.perf_counter()
            if is_video_file:
                ok, frame = camera.read()
                if not ok:
                    frame_count = camera.get(cv2.CAP_PROP_FRAME_COUNT)
                    frame_position = camera.get(cv2.CAP_PROP_POS_FRAMES)
                    is_video_end = frame_count > 0 and frame_position >= frame_count
                    with state.lock:
                        if is_video_end:
                            state.camera_status = "stopped"
                            state.detector_status = "stopped"
                            state.input_error = None
                        else:
                            state.camera_status = "frame_error"
                            state.detector_status = "error"
                            state.input_error = f"Unable to read a frame from {source!r}."
                    break
            else:
                ok, frame = _capture_frame_or_mark_error(state, camera)
                if not ok:
                    continue
            assert frame is not None
            frame_read_done = time.perf_counter()

            wall_clock_now = time.time()
            monotonic_now = time.perf_counter()

            if is_video_file:
                source_frame_timestamp = _read_video_source_timestamp_seconds(camera)
                if recorded_fallback_monotonic_start is None:
                    recorded_fallback_monotonic_start = monotonic_now
                fallback_elapsed = monotonic_now - recorded_fallback_monotonic_start
                frame_timestamp = _resolve_recorded_frame_timestamp_seconds(
                    source_timestamp_seconds=source_frame_timestamp,
                    fallback_elapsed_seconds=fallback_elapsed,
                    previous_timestamp_seconds=recorded_previous_timestamp,
                )
                recorded_previous_timestamp = frame_timestamp
            else:
                frame_timestamp = wall_clock_now

            now = wall_clock_now
            frame_reference = f"frame-{int(wall_clock_now * 1_000_000)}"
            with state.lock:
                state.camera_status = "connected"
                state.detector_status = "running"
                state.input_error = None
                state.frame_height, state.frame_width = frame.shape[:2]
                state.last_live_frame_time = now

            model_depth_measurement = None
            model_depth_freshness_seconds = None
            model_depth_meta: dict[str, Any] | None = None

            detection_start = time.perf_counter()
            detection_result = _run_detection_or_mark_error(state, model, frame)
            detection_done = time.perf_counter()
            if isinstance(detection_result, tuple) and len(detection_result) == 2:
                result, should_break = detection_result
            else:
                result, should_break = detection_result, False
            if result is None:
                if should_break:
                    break
                continue

            now = time.time()
            if model_depth_runtime is not None:
                model_depth_measurement, model_depth_meta = model_depth_runtime.pop_measurement_for_frame(
                    frame_reference=frame_reference,
                    now=frame_timestamp,
                )
                if model_depth_measurement is None:
                    model_depth_measurement, model_depth_meta = model_depth_runtime.pop_latest_measurement(
                        now=frame_timestamp,
                    )
                if isinstance(model_depth_meta, dict):
                    freshness_value = model_depth_meta.get("freshness_seconds")
                    if isinstance(freshness_value, (int, float)):
                        model_depth_freshness_seconds = float(freshness_value)
            with state.lock:
                track_trails_snapshot = dict(state.track_trails)
            tracks, detections_for_file, tracking_candidates, selected_event_reasons = build_tracking_frame_outputs(
                boxes=result.boxes,
                model_names=model.names,
                now=now,
                frame_shape=frame.shape,
                calibration=calibration,
                track_trails=track_trails_snapshot,
                max_ground_x=MAX_GROUND_X,
                max_ground_z=MAX_GROUND_Z,
                frame_reference=frame_reference,
                model_depth_measurement=model_depth_measurement,
                model_depth_freshness_seconds=model_depth_freshness_seconds,
                model_depth_sample_margin_ratio=TRACKING_MODEL_DEPTH_SAMPLE_MARGIN_RATIO,
                enable_relative_depth_estimation=(not TRACKING_MODEL_DEPTH_ENABLED),
                prefer_model_depth_for_ground_estimation=TRACKING_MODEL_DEPTH_ENABLED,
                model_depth_display_max=TRACKING_MODEL_DEPTH_DISPLAY_MAX,
            )
            if partner_identification_runtime is not None:
                try:
                    partner_identification_runtime.submit_new_tracks(frame, tracking_candidates)
                    partner_labels_raw = partner_identification_runtime.labels_snapshot()
                    partner_labels = _normalize_partner_identification_labels_by_track(
                        partner_labels_raw
                    )
                except Exception as error:
                    partner_labels = {}
                    with state.lock:
                        previous_summary = state.latest_tracking_partner_identification_summary
                        state.latest_tracking_partner_identification_summary = {
                            **(dict(previous_summary) if isinstance(previous_summary, dict) else {}),
                            "enabled": True,
                            "available": False,
                            "reason": "runtime_cycle_failed",
                            "error": f"{type(error).__name__}:{error}",
                            "updated_at": now,
                            "labels_count": 0,
                        }
                else:
                    with state.lock:
                        previous_summary = state.latest_tracking_partner_identification_summary
                        state.latest_tracking_partner_identification_summary = {
                            **(dict(previous_summary) if isinstance(previous_summary, dict) else {}),
                            "enabled": True,
                            "available": True,
                            "reason": None,
                            "error": None,
                            "updated_at": now,
                            "labels_count": len(partner_labels),
                        }

                _apply_partner_identification_labels(
                    tracking_candidates=tracking_candidates,
                    detections_for_file=detections_for_file,
                    labels_by_track=partner_labels,
                )
                with state.lock:
                    state.latest_tracking_partner_identification_by_track = dict(partner_labels)
            for candidate in tracking_candidates:
                candidate.timestamp = float(frame_timestamp)
            _apply_per_track_model_depth_sample_and_hold(
                state=state,
                tracks=tracks,
                tracking_candidates=tracking_candidates,
                detections_for_file=detections_for_file,
                frame_timestamp=float(frame_timestamp),
                max_ground_z=float(MAX_GROUND_Z),
                model_depth_display_max=float(TRACKING_MODEL_DEPTH_DISPLAY_MAX),
            )
            if model_depth_measurement is None and isinstance(model_depth_meta, dict):
                reason = model_depth_meta.get("reason")
                if isinstance(reason, str) and reason:
                    selected_event_reasons.append(reason)

            if model_depth_runtime is not None:
                model_depth_runtime.maybe_submit_frame(
                    frame_reference=frame_reference,
                    frame_timestamp=frame_timestamp,
                    frame=frame,
                    detection_snapshots=[
                        {
                            "track_id": str(candidate.yolo_track_id),
                            "detection_id": str(candidate.detection_id),
                            "timestamp": float(frame_timestamp),
                            "pixel_bbox": candidate.pixel_bbox.to_dict(),
                            "detection_reference": candidate.detection_reference,
                            "app_identity_id": candidate.app_identity_id,
                        }
                        for candidate in tracking_candidates
                        if isinstance(candidate.yolo_track_id, str)
                    ],
                    now=now,
                )

            _build_prediction_detection_advisories(
                state=state,
                now=now,
                tracking_candidates=tracking_candidates,
            )

            _consume_identity_reassociation_if_enabled(
                state=state,
                now=now,
                tracking_candidates=tracking_candidates,
            )

            _update_identity_registry_if_enabled(
                state=state,
                now=now,
                tracking_candidates=tracking_candidates,
            )

            display_identity_by_track = _update_stable_identity_display_mapping_if_enabled(
                state=state,
                tracking_candidates=tracking_candidates,
            )

            _consume_tracking_decision_results_if_enabled(
                state=state,
                tracking_runtime=tracking_runtime,
                frame=frame,
                tracking_candidates=tracking_candidates,
                now=now,
            )

            tracking_agent_observation = _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=tracking_runtime,
                now=now,
                frame=frame,
                tracks=tracks,
                tracking_candidates=tracking_candidates,
                selected_event_reasons=selected_event_reasons,
            )

            _package_tracking_evidence_if_enabled(
                state=state,
                frame=frame,
                now=now,
                tracking_candidates=tracking_candidates,
                tracking_agent_observation=tracking_agent_observation,
            )

            _package_historical_model_depth_evidence_if_enabled(
                state=state,
                model_depth_measurement=model_depth_measurement,
            )

            _consume_tracking_observation_feedback(
                state=state,
                now=now,
                tracks=tracks,
            )

            _generate_tracking_estimate_proposals(
                state=state,
                now=now,
                tracks=tracks,
            )

            tracking_prediction_runtime.promote_and_prune_tracking_prediction_evidence(
                state=state,
                now=now,
                tracks=tracks,
            )

            tracking_prediction_runtime.publish_tracking_estimate_diagnostics(
                state=state,
                now=now,
            )

            publish_start = time.perf_counter()
            _publish_tracking_outputs(
                state=state,
                result=result,
                now=now,
                tracks=tracks,
                tracking_candidates=tracking_candidates,
                tracking_agent_observation=tracking_agent_observation,
                trail_length=RADAR_TRAIL_LENGTH,
                detections_for_file=detections_for_file,
                udp_socket=udp_socket,
                stable_identity_visualization_enabled=bool(
                    TRACKING_STABLE_IDENTITY_VISUALIZATION_ENABLED
                ),
                display_identity_by_track=display_identity_by_track,
            )
            publish_done = time.perf_counter()

            if timing_trace.enabled:
                publish_io_ms = float(getattr(state, "_timing_trace_last_publish_io_ms", 0.0) or 0.0)
                timing_trace.record_frame_produced(
                    produced_monotonic=publish_done,
                    aggregate_processing_ms=max(0.0, (publish_done - frame_cycle_start) * 1000.0),
                    frame_read_ms=max(0.0, (frame_read_done - frame_read_start) * 1000.0),
                    frame_detection_ms=max(0.0, (detection_done - detection_start) * 1000.0),
                    frame_publish_ms=max(0.0, (publish_done - publish_start) * 1000.0),
                    frame_publish_io_ms=max(0.0, publish_io_ms),
                )
                if timing_trace.should_request_stop():
                    with state.lock:
                        state.running = False
                    break
    except Exception as error:
        with state.lock:
            state.camera_status = "frame_error"
            state.detector_status = "error"
            state.input_error = f"{type(error).__name__}: {error}"
    finally:
        shutdown_timestamp = float(time.time())
        try:
            tracking_prediction_runtime.publish_tracking_estimate_runtime_stopped_snapshot(
                state=state,
                now=shutdown_timestamp,
                diagnostics_path=LATEST_TRACKING_ESTIMATE_DIAGNOSTICS_PATH,
                history_path=TRACKING_ESTIMATE_DIAGNOSTICS_HISTORY_PATH,
            )
            tracking_prediction_runtime.publish_prediction_detection_advisory_runtime_stopped_snapshot(
                state=state,
                now=shutdown_timestamp,
                advisory_path=LATEST_TRACKING_PREDICTION_DETECTION_ADVISORIES_PATH,
                history_path=TRACKING_PREDICTION_DETECTION_ADVISORY_HISTORY_PATH,
                write_json_payload_fn=write_json_payload,
            )
        except OSError:
            pass
        with state.lock:
            evidence_store = _reset_tracking_runtime_state_locked(state)
        if evidence_store is not None:
            evidence_store.shutdown()
        _safe_shutdown_tracking_runtime_resources(
            model_depth_runtime=model_depth_runtime,
            tracking_runtime=tracking_runtime,
            partner_identification_runtime=partner_identification_runtime,
            udp_socket=udp_socket,
            camera=camera,
        )
