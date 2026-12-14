# Runtime entrypoint for initialization/bootstrap and runtime lifecycle wiring.
import argparse
import asyncio
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import stdio_client

from camera_tracker.agents.orchestration.runtime import app as runtime_app
from camera_tracker.agents.orchestration.runtime import config as runtime_config
from camera_tracker.agents.orchestration.runtime import core as runtime_agent
from camera_tracker.agents.orchestration.runtime import flow as runtime_flow
from camera_tracker.agents.orchestration.runtime.identity_reassociation_intents import IdentityReassociationIntentPublisher
from camera_tracker.agents.orchestration.runtime.tracking_decision_ipc import TrackingDecisionIpcTransport
from camera_tracker.agents.orchestration.runtime.verification_feedback import VerificationFeedbackPublisher
from camera_tracker.agents.orchestration.runtime.verification_queue import VerificationQueueManager
from camera_tracker.agents.observation.tools.track_evidence_history_contract import (
    validate_track_evidence_history_arguments,
)
from camera_tracker.core.config import resolve_captures_dir
from camera_tracker.core.providers import llm_call

PROJECT_ROOT = Path(__file__).resolve().parent
CAPTURES_DIR = resolve_captures_dir(Path(__file__))
SERVER_PATH = PROJECT_ROOT / "server.py"
ANALYSIS_INTERVAL_SECONDS = runtime_agent.ANALYSIS_INTERVAL_SECONDS
VERIFICATION_QUEUE_CAPACITY = 32
VERIFICATION_MAX_CONCURRENCY = 2
VERIFICATION_RESULTS_CAPACITY = 512
LATEST_VERIFICATION_QUEUE_RESULTS_PATH = CAPTURES_DIR / "latest_verification_queue_results.json"
LATEST_VERIFICATION_QUEUE_SUBMISSIONS_PATH = CAPTURES_DIR / "latest_verification_queue_submissions.json"
LATEST_OPERATOR_TRACKING_FEEDBACK_PATH = CAPTURES_DIR / "operator_tracking_feedback.json"
LATEST_IDENTITY_REASSOCIATION_INTENTS_PATH = CAPTURES_DIR / "tracking_identity_reassociation_intents.json"
LATEST_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH = CAPTURES_DIR / "tracking_identity_reassociation_ack_ledger.json"
LATEST_TRACKING_DECISION_TOOL_REQUESTS_PATH = CAPTURES_DIR / "tracking_decision_tool_requests.jsonl"
LATEST_TRACKING_DECISION_TOOL_RESULTS_PATH = CAPTURES_DIR / "tracking_decision_tool_results.jsonl"
LATEST_TRACKING_DECISION_REQUEST_INDEX_PATH = CAPTURES_DIR / "latest_tracking_decision_request_index.json"
LATEST_TRACKING_DECISION_RESULT_INDEX_PATH = CAPTURES_DIR / "latest_tracking_decision_result_index.json"
LATEST_TRACKING_DECISION_STARTUP_DIAGNOSTICS_PATH = CAPTURES_DIR / "latest_tracking_decision_startup_diagnostics.json"
TRACKING_DECISION_TOOL_ALLOWLIST = {
    "get_identity_snapshot",
    "get_track_evidence_history",
}
AUTHORITATIVE_LLM_MODEL = "gemini-3.5-flash-lite"
AUTHORITATIVE_TRACKING_MODEL_ENV = "TRACKING_AGENT_MODEL"
AUTHORITATIVE_OBSERVATION_MODEL_ENV = "OBSERVATION_AGENT_MODEL"
AUTHORITATIVE_REASONING_MODEL_ENV = "REASONING_AGENT_MODEL"
AUTHORITATIVE_OBSERVATION_VISUAL_MODEL_ENV = "OBSERVATION_AGENT_VISUAL_MODEL"
AUTHORITATIVE_OBSERVATION_VISUAL_LEGACY_MODEL_ENV = "OBSERVATION_VISUAL_AGENT_MODEL"
AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV = "TRACKING_DETECTION_MODEL_PATH"
AUTHORITATIVE_TRACKING_DETECTION_MODEL_DEFAULT_PATH = PROJECT_ROOT / "models" / "detection" / "droneModel.pt"
AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV = "PARTNER_IDENTIFICATION_ENABLED"
STARTUP_COMPONENT_FLAG_DEFAULTS: dict[str, bool] = {
    "PHASE2D_TRACKING_DECISION_IPC_ENABLED": True,
    "PHASE2D_TRACKING_DECISION_REQUEST_ENABLED": True,
    "OBSERVATION_TOOL_REQUESTS_ENABLED": True,
    "IDENTITY_REASSOCIATION_INTENT_ENABLED": True,
    "PHASE2D_IDENTITY_REASSOCIATION_ENABLED": True,
    "IDENTITY_REGISTRY_ENABLED": True,
    "IDENTITY_SNAPSHOT_BRIDGE_ENABLED": True,
    "TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED": True,
    "PHASE2E_STABLE_IDENTITY_VISUALIZATION_ENABLED": True,
    "PARTNER_IDENTIFICATION_ENABLED": True,
}
AUTHORITATIVE_ENV_PROPAGATION_KEYS: tuple[str, ...] = (
    AUTHORITATIVE_TRACKING_MODEL_ENV,
    AUTHORITATIVE_OBSERVATION_MODEL_ENV,
    AUTHORITATIVE_REASONING_MODEL_ENV,
    AUTHORITATIVE_OBSERVATION_VISUAL_MODEL_ENV,
    AUTHORITATIVE_OBSERVATION_VISUAL_LEGACY_MODEL_ENV,
    AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV,
    AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV,
    "PHASE2D_TRACKING_DECISION_REQUEST_ENABLED",
    "OBSERVATION_TOOL_REQUESTS_ENABLED",
    "PHASE2D_TRACKING_DECISION_IPC_ENABLED",
    "IDENTITY_REASSOCIATION_INTENT_ENABLED",
    "PHASE2D_IDENTITY_REASSOCIATION_ENABLED",
    "IDENTITY_REGISTRY_ENABLED",
    "IDENTITY_SNAPSHOT_BRIDGE_ENABLED",
    "TRACKING_EXPERIMENTAL_SCHEDULER_ENABLED",
    "PHASE2E_STABLE_IDENTITY_VISUALIZATION_ENABLED",
)

DEFAULT_TRACKING_AGENT_MODEL = "qwen-3.8-27b"
DEFAULT_TRACKING_AGENT_MAX_OUTPUT_TOKENS = 384
DEFAULT_OBSERVATION_AGENT_MODEL = "gpt-oss-120b"
DEFAULT_OBSERVATION_AGENT_MAX_OUTPUT_TOKENS = 1536
PARTNER_IDENTIFICATION_LEGACY_DATA_DIR = PROJECT_ROOT / "data" / "partner_identification"
PARTNER_IDENTIFICATION_RECOVERED_DATA_DIR = PROJECT_ROOT / "data" / "identification"
PARTNER_IDENTIFICATION_REFERENCE_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp"}
PARTNER_IDENTIFICATION_DEMO_MODEL_IDS = (
    "dji_mini_4_pro",
    "dji_air_3",
    "dji_mavic_3",
    "dji_phantom_3_pro",
    "dji_phantom_4",
    "dji_fpv",
    "autel_evo",
    "parrot_anafi",
    "unknown",
)


def _env_flag_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _resolve_verification_request_timeout_seconds() -> float:
    raw = os.getenv("VERIFICATION_REQUEST_TIMEOUT_SECONDS")
    if raw is None:
        return 8.0
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(
            "Invalid configuration for VERIFICATION_REQUEST_TIMEOUT_SECONDS: "
            f"expected a positive finite float, got {raw!r}"
        ) from error
    if not math.isfinite(value) or value <= 0:
        raise ValueError(
            "Invalid configuration for VERIFICATION_REQUEST_TIMEOUT_SECONDS: "
            f"expected a positive finite float, got {raw!r}"
        )
    return value


VERIFICATION_REQUEST_TIMEOUT_SECONDS = _resolve_verification_request_timeout_seconds()

get_result_text = runtime_agent.get_result_text
get_result_json_object = runtime_agent.get_result_json_object
format_agent_ops_cycle = runtime_agent.format_agent_ops_cycle
format_agent_ops_cycle_evidence = runtime_agent.format_agent_ops_cycle_evidence
format_agent_ops_health_summary = runtime_agent.format_agent_ops_health_summary
_format_agent_error_digest = runtime_agent._format_agent_error_digest
_format_agent_error_trends = runtime_agent._format_agent_error_trends
_format_handoff_validation_trend = runtime_agent._format_handoff_validation_trend
_format_handoff_status_summary = runtime_agent._format_handoff_status_summary
_format_handoff_degraded_rate = runtime_agent._format_handoff_degraded_rate
_classify_handoff_severity = runtime_agent._classify_handoff_severity
_format_handoff_severity = runtime_agent._format_handoff_severity
_is_agent_health_payload_fresh = runtime_agent._is_agent_health_payload_fresh
format_depth_coverage_summary = runtime_agent.format_depth_coverage_summary
format_runtime_config_banner = runtime_agent.format_runtime_config_banner
print_depth_coverage_startup_snapshot = runtime_agent.print_depth_coverage_startup_snapshot
print_pipeline_contract_startup_snapshot = runtime_agent.print_pipeline_contract_startup_snapshot
verify_required_tools = runtime_agent.verify_required_tools
start_live_tracking = runtime_agent.start_live_tracking
start_orchestration_agents = runtime_agent.start_orchestration_agents
run_agent_ops_cycle = runtime_agent.run_agent_ops_cycle
run_agent_ops_health_summary = runtime_agent.run_agent_ops_health_summary
run_depth_coverage_summary = runtime_agent.run_depth_coverage_summary


def _persist_json_artifact(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temp_path.replace(path)


def _resolve_artifact_path(default_path: Path, env_var_name: str) -> Path:
    raw = os.getenv(env_var_name, "").strip()
    if not raw:
        return default_path
    return Path(raw).expanduser().resolve()


def _resolve_verification_artifact_paths() -> tuple[Path, Path, Path, Path, Path]:
    results_path = _resolve_artifact_path(
        LATEST_VERIFICATION_QUEUE_RESULTS_PATH,
        "PHASE16E_VERIFICATION_RESULTS_PATH",
    )
    submissions_path = _resolve_artifact_path(
        LATEST_VERIFICATION_QUEUE_SUBMISSIONS_PATH,
        "PHASE16E_VERIFICATION_SUBMISSIONS_PATH",
    )
    feedback_path = _resolve_artifact_path(
        LATEST_OPERATOR_TRACKING_FEEDBACK_PATH,
        "PHASE16E_OPERATOR_FEEDBACK_PATH",
    )
    identity_intents_path = _resolve_artifact_path(
        LATEST_IDENTITY_REASSOCIATION_INTENTS_PATH,
        "PHASE2D_IDENTITY_REASSOCIATION_INTENTS_PATH",
    )
    identity_intents_ack_ledger_path = _resolve_artifact_path(
        LATEST_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH,
        "PHASE2D_IDENTITY_REASSOCIATION_ACK_LEDGER_PATH",
    )
    return results_path, submissions_path, feedback_path, identity_intents_path, identity_intents_ack_ledger_path


def _resolve_tracking_decision_ipc_artifact_paths() -> tuple[Path, Path, Path, Path]:
    requests_path = _resolve_artifact_path(
        LATEST_TRACKING_DECISION_TOOL_REQUESTS_PATH,
        "PHASE2D_TRACKING_DECISION_TOOL_REQUESTS_PATH",
    )
    results_path = _resolve_artifact_path(
        LATEST_TRACKING_DECISION_TOOL_RESULTS_PATH,
        "PHASE2D_TRACKING_DECISION_TOOL_RESULTS_PATH",
    )
    request_index_path = _resolve_artifact_path(
        LATEST_TRACKING_DECISION_REQUEST_INDEX_PATH,
        "PHASE2D_TRACKING_DECISION_REQUEST_INDEX_PATH",
    )
    result_index_path = _resolve_artifact_path(
        LATEST_TRACKING_DECISION_RESULT_INDEX_PATH,
        "PHASE2D_TRACKING_DECISION_RESULT_INDEX_PATH",
    )
    return requests_path, results_path, request_index_path, result_index_path


def _resolve_tracking_decision_startup_diagnostics_path() -> Path:
    return _resolve_artifact_path(
        LATEST_TRACKING_DECISION_STARTUP_DIAGNOSTICS_PATH,
        "PHASE2D_TRACKING_DECISION_STARTUP_DIAGNOSTICS_PATH",
    )


def _resolve_tracking_decision_request_enabled(default: bool = True) -> tuple[bool, str, str | None, str | None]:
    explicit = os.getenv("PHASE2D_TRACKING_DECISION_REQUEST_ENABLED")
    legacy = os.getenv("OBSERVATION_TOOL_REQUESTS_ENABLED")
    if explicit is not None:
        return _env_flag_enabled("PHASE2D_TRACKING_DECISION_REQUEST_ENABLED", default), "phase2d_request_enabled", explicit, legacy
    if legacy is not None:
        return _env_flag_enabled("OBSERVATION_TOOL_REQUESTS_ENABLED", default), "observation_tool_requests_enabled", explicit, legacy
    return default, "default", explicit, legacy


def _resolve_authoritative_server_environment() -> tuple[dict[str, str], dict[str, Any]]:
    resolved_env = dict(os.environ)
    diagnostics: dict[str, Any] = {
        "timestamp": time.time(),
        "authoritative_model": AUTHORITATIVE_LLM_MODEL,
        "models": {},
        "feature_flags": {},
    }

    def _resolve_model_env(key: str) -> str:
        raw = resolved_env.get(key)
        if isinstance(raw, str) and raw.strip():
            value = raw.strip()
            diagnostics["models"][key] = {"value": value, "source": "environment"}
            return value

        resolved_env[key] = AUTHORITATIVE_LLM_MODEL
        diagnostics["models"][key] = {
            "value": AUTHORITATIVE_LLM_MODEL,
            "source": "authoritative_default",
        }
        return AUTHORITATIVE_LLM_MODEL

    _resolve_model_env(AUTHORITATIVE_TRACKING_MODEL_ENV)
    _resolve_model_env(AUTHORITATIVE_OBSERVATION_MODEL_ENV)
    _resolve_model_env(AUTHORITATIVE_REASONING_MODEL_ENV)

    preferred_visual = _resolve_model_env(AUTHORITATIVE_OBSERVATION_VISUAL_MODEL_ENV)
    legacy_visual_raw = resolved_env.get(AUTHORITATIVE_OBSERVATION_VISUAL_LEGACY_MODEL_ENV)
    legacy_visual = legacy_visual_raw.strip() if isinstance(legacy_visual_raw, str) and legacy_visual_raw.strip() else None
    if legacy_visual is None or legacy_visual != preferred_visual:
        resolved_env[AUTHORITATIVE_OBSERVATION_VISUAL_LEGACY_MODEL_ENV] = preferred_visual
        diagnostics["models"][AUTHORITATIVE_OBSERVATION_VISUAL_LEGACY_MODEL_ENV] = {
            "value": preferred_visual,
            "source": "normalized_to_preferred_visual_model",
        }
    else:
        diagnostics["models"][AUTHORITATIVE_OBSERVATION_VISUAL_LEGACY_MODEL_ENV] = {
            "value": legacy_visual,
            "source": "environment",
        }

    detection_model_raw = resolved_env.get(AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV)
    if isinstance(detection_model_raw, str) and detection_model_raw.strip():
        detection_model = str(Path(detection_model_raw.strip()).expanduser())
        resolved_env[AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV] = detection_model
        diagnostics["models"][AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV] = {
            "value": detection_model,
            "source": "environment",
        }
    else:
        detection_model_default = str(AUTHORITATIVE_TRACKING_DETECTION_MODEL_DEFAULT_PATH.resolve())
        if AUTHORITATIVE_TRACKING_DETECTION_MODEL_DEFAULT_PATH.is_file():
            resolved_env[AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV] = detection_model_default
            diagnostics["models"][AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV] = {
                "value": detection_model_default,
                "source": "authoritative_default",
            }
        else:
            diagnostics["models"][AUTHORITATIVE_TRACKING_DETECTION_MODEL_ENV] = {
                "value": detection_model_default,
                "source": "authoritative_default_missing_artifact",
            }

    partner_identification_raw = resolved_env.get(AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV)
    if isinstance(partner_identification_raw, str) and partner_identification_raw.strip():
        normalized = partner_identification_raw.strip().lower()
        enabled = normalized in {"1", "true", "yes", "on"}
        resolved_env[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV] = "1" if enabled else "0"
        diagnostics["models"][AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV] = {
            "value": resolved_env[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV],
            "source": "environment",
        }
    else:
        resolved_env[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV] = "1"
        diagnostics["models"][AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV] = {
            "value": "1",
            "source": "authoritative_default",
        }

    for flag_name, enabled_default in STARTUP_COMPONENT_FLAG_DEFAULTS.items():
        raw = resolved_env.get(flag_name)
        if isinstance(raw, str) and raw.strip():
            enabled = raw.strip().lower() in {"1", "true", "yes", "on"}
            resolved_env[flag_name] = "1" if enabled else "0"
            diagnostics["feature_flags"][flag_name] = {
                "value": resolved_env[flag_name],
                "source": "environment",
            }
        else:
            resolved_env[flag_name] = "1" if enabled_default else "0"
            diagnostics["feature_flags"][flag_name] = {
                "value": resolved_env[flag_name],
                "source": "authoritative_default",
            }

    return resolved_env, diagnostics


def _read_json_artifact(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, "missing"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None, "invalid_json"
    if not isinstance(payload, dict):
        return None, "not_object"
    return payload, None


def _propagate_effective_environment(
    effective_env: dict[str, str],
    *,
    keys: tuple[str, ...] = AUTHORITATIVE_ENV_PROPAGATION_KEYS,
) -> dict[str, str]:
    propagated: dict[str, str] = {}
    for key in keys:
        value = effective_env.get(key)
        if not isinstance(value, str):
            continue
        os.environ[key] = value
        propagated[key] = value
    return propagated


def _resolve_startup_feature_flags() -> dict[str, dict[str, Any]]:
    states: dict[str, dict[str, Any]] = {}
    for name, default in STARTUP_COMPONENT_FLAG_DEFAULTS.items():
        raw = os.getenv(name)
        if isinstance(raw, str):
            enabled = raw.strip().lower() in {"1", "true", "yes", "on"}
            source = "environment"
            raw_value = raw
        else:
            enabled = bool(default)
            source = "default"
            raw_value = None
        states[name] = {
            "enabled": enabled,
            "source": source,
            "default": bool(default),
            "raw": raw_value,
        }
    return states


async def _call_tool_payload(
    session: ClientSession,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        result = await session.call_tool(tool_name, arguments=arguments or {})
    except Exception as error:
        return None, f"call_failed:{type(error).__name__}:{error}"

    payload = _extract_mcp_result_payload(result)
    if isinstance(payload, dict):
        return payload, None
    return None, "malformed_payload"


def _component_status(
    *,
    state: str,
    configured: bool,
    initialized: bool,
    reason: str | None = None,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "state": state,
        "configured": configured,
        "initialized": initialized,
    }
    if reason is not None:
        payload["reason"] = reason
    if isinstance(details, dict) and details:
        payload["details"] = details
    return payload


async def _collect_startup_component_statuses(
    *,
    session: ClientSession,
    startup_diagnostics: dict[str, Any],
    startup_runtime_report: dict[str, Any] | None,
    model_diagnostics: dict[str, Any],
) -> dict[str, Any]:
    feature_flags = _resolve_startup_feature_flags()

    tool_names: set[str] = set()
    tool_list_error: str | None = None
    try:
        tool_list = await session.list_tools()
        tool_names = {tool.name for tool in tool_list.tools}
    except Exception as error:
        tool_list_error = f"list_tools_failed:{type(error).__name__}:{error}"

    required_tools = {
        "live_tracking",
        "detect_objects",
        "dashboard_health_status",
        "verify_dashboard_pipeline_contract",
        "run_reasoning_cycle_and_log",
    }
    optional_tools = {
        "summarize_agent_event_health",
        "dashboard_depth_coverage_metrics",
        "dashboard_demo_status",
    }

    missing_required_tools = sorted(tool for tool in required_tools if tool not in tool_names)
    available_optional_tools = sorted(tool for tool in optional_tools if tool in tool_names)

    health_payload, health_error = await _call_tool_payload(session, "dashboard_health_status")
    contract_payload, contract_error = await _call_tool_payload(
        session,
        "verify_dashboard_pipeline_contract",
        {"max_observation_age_seconds": 3.0, "require_live_pipeline": False},
    )
    process_payload, process_error = await _call_tool_payload(session, "dashboard_demo_status")

    latest_radar_state_path = CAPTURES_DIR / "latest_radar_state.json"
    latest_radar_state, latest_radar_state_error = _read_json_artifact(latest_radar_state_path)
    advisory_path = CAPTURES_DIR / "latest_tracking_prediction_detection_advisories.json"
    advisory_payload, advisory_error = _read_json_artifact(advisory_path)

    request_enabled = bool(startup_diagnostics.get("phase2d_tracking_decision_request_enabled", False))
    ipc_enabled = bool(startup_diagnostics.get("phase2d_tracking_decision_ipc_enabled", False))

    components: dict[str, dict[str, Any]] = {
        "mcp_server_connection": _component_status(
            state="active",
            configured=True,
            initialized=True,
            details={
                "python_executable": sys.executable,
                "server_path": str(SERVER_PATH),
            },
        ),
        "required_tool_contract": _component_status(
            state="active" if not missing_required_tools else "unavailable",
            configured=True,
            initialized=not missing_required_tools,
            reason=(None if not missing_required_tools else "required_tools_missing"),
            details={
                "missing_required_tools": missing_required_tools,
                "available_optional_tools": available_optional_tools,
                "tool_list_error": tool_list_error,
            },
        ),
        "dashboard_process": _component_status(
            state=(
                "active"
                if isinstance(process_payload, dict) and bool(process_payload.get("running", False))
                else "unavailable"
            ),
            configured=True,
            initialized=bool(isinstance(process_payload, dict) and process_payload.get("running", False)),
            reason=(
                process_error
                if process_error is not None
                else (
                    None
                    if isinstance(process_payload, dict) and process_payload.get("running", False)
                    else "dashboard_not_running"
                )
            ),
            details=process_payload if isinstance(process_payload, dict) else None,
        ),
        "live_tracking_pipeline": _component_status(
            state=(
                "active"
                if isinstance(health_payload, dict) and bool(health_payload.get("available", False))
                else "unavailable"
            ),
            configured=True,
            initialized=bool(isinstance(health_payload, dict) and health_payload.get("available", False)),
            reason=health_error,
            details=health_payload if isinstance(health_payload, dict) else None,
        ),
        "pipeline_contract": _component_status(
            state=(
                "active"
                if isinstance(contract_payload, dict) and bool(contract_payload.get("ready", False))
                else "degraded"
            ),
            configured=True,
            initialized=bool(isinstance(contract_payload, dict)),
            reason=(
                contract_error
                if contract_error is not None
                else (
                    None
                    if isinstance(contract_payload, dict) and bool(contract_payload.get("ready", False))
                    else "contract_not_ready"
                )
            ),
            details=contract_payload if isinstance(contract_payload, dict) else None,
        ),
        "agent_ops_startup_activation": _component_status(
            state=(
                "active"
                if bool(startup_runtime_report and startup_runtime_report.get("startup_agent_ops_enabled", False))
                else "degraded"
            ),
            configured=True,
            initialized=bool(startup_runtime_report is not None),
            reason=(
                None
                if bool(startup_runtime_report and startup_runtime_report.get("startup_agent_ops_enabled", False))
                else "startup_activation_pending"
            ),
            details=startup_runtime_report if isinstance(startup_runtime_report, dict) else None,
        ),
        "verification_queue": _component_status(
            state="active",
            configured=True,
            initialized=True,
        ),
        "verification_feedback_publisher": _component_status(
            state="active",
            configured=True,
            initialized=True,
        ),
        "identity_reassociation_intent_publisher": _component_status(
            state=("active" if feature_flags["IDENTITY_REASSOCIATION_INTENT_ENABLED"]["enabled"] else "disabled"),
            configured=True,
            initialized=bool(feature_flags["IDENTITY_REASSOCIATION_INTENT_ENABLED"]["enabled"]),
            reason=(None if feature_flags["IDENTITY_REASSOCIATION_INTENT_ENABLED"]["enabled"] else "feature_flag_disabled"),
            details=feature_flags["IDENTITY_REASSOCIATION_INTENT_ENABLED"],
        ),
        "tracking_decision_ipc_dispatcher": _component_status(
            state=("active" if ipc_enabled else "disabled"),
            configured=True,
            initialized=ipc_enabled,
            reason=(None if ipc_enabled else "feature_flag_disabled"),
            details={
                **feature_flags["PHASE2D_TRACKING_DECISION_IPC_ENABLED"],
                "request_enabled": request_enabled,
            },
        ),
        "tracking_decision_request_path": _component_status(
            state=(
                "active"
                if request_enabled and ipc_enabled
                else ("conflict" if request_enabled and not ipc_enabled else "disabled")
            ),
            configured=True,
            initialized=request_enabled and ipc_enabled,
            reason=(
                "request_producer_disabled_because_ipc_consumer_disabled"
                if request_enabled and not ipc_enabled
                else (None if request_enabled else "feature_flag_disabled")
            ),
            details={
                "startup_diagnostics": startup_diagnostics,
                "flag_state": feature_flags["PHASE2D_TRACKING_DECISION_REQUEST_ENABLED"],
            },
        ),
        "identity_registry": _component_status(
            state=(
                "active"
                if isinstance(latest_radar_state, dict)
                and isinstance(latest_radar_state.get("latest_tracking_identity_registry_summary"), dict)
                and bool(latest_radar_state["latest_tracking_identity_registry_summary"].get("available", False))
                else ("disabled" if not feature_flags["IDENTITY_REGISTRY_ENABLED"]["enabled"] else "unavailable")
            ),
            configured=True,
            initialized=bool(
                isinstance(latest_radar_state, dict)
                and isinstance(latest_radar_state.get("latest_tracking_identity_registry_summary"), dict)
                and latest_radar_state["latest_tracking_identity_registry_summary"].get("available", False)
            ),
            reason=(
                "feature_flag_disabled"
                if not feature_flags["IDENTITY_REGISTRY_ENABLED"]["enabled"]
                else (
                    latest_radar_state_error
                    if latest_radar_state_error is not None
                    else "identity_registry_unavailable"
                )
            ),
            details=(
                latest_radar_state.get("latest_tracking_identity_registry_summary")
                if isinstance(latest_radar_state, dict)
                else {"artifact_error": latest_radar_state_error}
            ),
        ),
        "prediction_detection_advisories": _component_status(
            state=(
                "active"
                if isinstance(advisory_payload, dict) and bool(advisory_payload.get("available", False))
                else "unavailable"
            ),
            configured=True,
            initialized=bool(isinstance(advisory_payload, dict)),
            reason=(
                advisory_error
                if advisory_error is not None
                else (
                    advisory_payload.get("summary", {}).get("reason")
                    if isinstance(advisory_payload, dict)
                    and isinstance(advisory_payload.get("summary"), dict)
                    else "advisory_unavailable"
                )
            ),
            details=advisory_payload if isinstance(advisory_payload, dict) else None,
        ),
        "partner_identification": _component_status(
            state=("active" if feature_flags[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV]["enabled"] else "disabled"),
            configured=True,
            initialized=bool(feature_flags[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV]["enabled"]),
            reason=(
                None
                if feature_flags[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV]["enabled"]
                else "restricted_default_disabled"
            ),
            details=feature_flags[AUTHORITATIVE_PARTNER_IDENTIFICATION_ENABLED_ENV],
        ),
    }

    return {
        "generated_at": time.time(),
        "feature_flags": feature_flags,
        "components": components,
        "artifacts": {
            "latest_radar_state_path": str(latest_radar_state_path),
            "latest_radar_state_error": latest_radar_state_error,
            "prediction_advisory_path": str(advisory_path),
            "prediction_advisory_error": advisory_error,
            "tracking_decision_startup_diagnostics_path": startup_diagnostics.get("diagnostics_path"),
        },
        "model_defaults": model_diagnostics,
    }


def _normalize_tracking_decision_startup_configuration() -> dict[str, Any]:
    ipc_enabled = _env_flag_enabled("PHASE2D_TRACKING_DECISION_IPC_ENABLED", False)
    request_enabled_raw, request_source, explicit_raw, legacy_raw = _resolve_tracking_decision_request_enabled(True)
    normalized_request_enabled = request_enabled_raw
    compatibility_status = "compatible"
    diagnostics: list[str] = []

    if request_enabled_raw and not ipc_enabled:
        normalized_request_enabled = False
        compatibility_status = "normalized_request_disabled_without_ipc"
        diagnostics.append("request_producer_disabled_because_ipc_consumer_disabled")

    normalized_flag = "1" if normalized_request_enabled else "0"
    os.environ["PHASE2D_TRACKING_DECISION_REQUEST_ENABLED"] = normalized_flag
    os.environ["OBSERVATION_TOOL_REQUESTS_ENABLED"] = normalized_flag

    payload: dict[str, Any] = {
        "timestamp": time.time(),
        "phase2d_tracking_decision_ipc_enabled": ipc_enabled,
        "phase2d_tracking_decision_ipc_enabled_env": os.getenv("PHASE2D_TRACKING_DECISION_IPC_ENABLED"),
        "phase2d_tracking_decision_request_enabled": normalized_request_enabled,
        "phase2d_tracking_decision_request_enabled_source": request_source,
        "phase2d_tracking_decision_request_enabled_env": explicit_raw,
        "observation_tool_requests_enabled_env": legacy_raw,
        "compatibility_status": compatibility_status,
        "diagnostics": diagnostics,
        "runtime_structured_response_contracts": _resolve_runtime_structured_response_contracts(),
    }

    diagnostics_path = _resolve_tracking_decision_startup_diagnostics_path()
    _persist_json_artifact(diagnostics_path, payload)
    payload["diagnostics_path"] = str(diagnostics_path)
    return payload


def _resolve_runtime_structured_response_contracts() -> dict[str, Any]:
    tracking_model_raw = os.getenv("TRACKING_AGENT_MODEL")
    observation_model_raw = os.getenv("OBSERVATION_AGENT_MODEL")

    tracking_compact_mode = _env_flag_enabled("TRACKING_AGENT_COMPACT_DECISION_MODE", False)
    tracking_decision_required_raw = os.getenv("TRACKING_AGENT_REQUIRE_DECISION")
    if isinstance(tracking_decision_required_raw, str):
        tracking_decision_required = tracking_decision_required_raw.strip().lower() in {"1", "true", "yes", "on"}
        tracking_decision_required_source = "TRACKING_AGENT_REQUIRE_DECISION"
    else:
        tracking_decision_required = tracking_compact_mode
        tracking_decision_required_source = "TRACKING_AGENT_COMPACT_DECISION_MODE"

    tracking_model = llm_call.resolve_model("TRACKING_AGENT_MODEL", DEFAULT_TRACKING_AGENT_MODEL)
    observation_model = llm_call.resolve_model("OBSERVATION_AGENT_MODEL", DEFAULT_OBSERVATION_AGENT_MODEL)

    tracking_max_output_tokens = llm_call.resolve_max_output_tokens(
        "TRACKING_AGENT_MAX_OUTPUT_TOKENS",
        DEFAULT_TRACKING_AGENT_MAX_OUTPUT_TOKENS,
    )
    observation_max_output_tokens = llm_call.resolve_max_output_tokens(
        "OBSERVATION_AGENT_MAX_OUTPUT_TOKENS",
        DEFAULT_OBSERVATION_AGENT_MAX_OUTPUT_TOKENS,
    )

    return {
        "tracking": {
            "model_identifier": tracking_model,
            "model_identifier_source": (
                "environment"
                if isinstance(tracking_model_raw, str) and tracking_model_raw.strip()
                else "default"
            ),
            "max_output_tokens": tracking_max_output_tokens,
            "max_output_tokens_source": (
                "environment"
                if isinstance(os.getenv("TRACKING_AGENT_MAX_OUTPUT_TOKENS"), str)
                and os.getenv("TRACKING_AGENT_MAX_OUTPUT_TOKENS", "").strip()
                else "default"
            ),
            "response_format": None,
            "response_format_source": "runtime_default_none",
            "schema_enforcement_mode": "decision_contract_and_evidence_reference_validation",
            "decision_contract_validation_enabled": True,
            "decision_evidence_reference_validation_enabled": True,
            "compact_decision_mode_enabled": tracking_compact_mode,
            "decision_required": tracking_decision_required,
            "decision_required_source": tracking_decision_required_source,
        },
        "observation": {
            "model_identifier": observation_model,
            "model_identifier_source": (
                "environment"
                if isinstance(observation_model_raw, str) and observation_model_raw.strip()
                else "default"
            ),
            "max_output_tokens": observation_max_output_tokens,
            "max_output_tokens_source": (
                "environment"
                if isinstance(os.getenv("OBSERVATION_AGENT_MAX_OUTPUT_TOKENS"), str)
                and os.getenv("OBSERVATION_AGENT_MAX_OUTPUT_TOKENS", "").strip()
                else "default"
            ),
            "response_format": None,
            "response_format_source": "runtime_default_none",
            "schema_enforcement_mode": "normalize_and_validate_observation_decision_contract",
            "decision_contract_validation_enabled": True,
        },
    }


def _resolve_bounded_int_env(name: str, *, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        parsed = int(float(raw))
    except ValueError:
        parsed = default
    return max(minimum, min(maximum, parsed))


def _resolve_bounded_positive_float_env(name: str, *, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        parsed = float(raw)
    except ValueError:
        parsed = default
    if not math.isfinite(parsed) or parsed <= 0:
        parsed = default
    return max(minimum, min(maximum, parsed))


def _resolve_tracking_decision_ipc_max_requests_per_cycle(default: int = 32) -> int:
    return _resolve_bounded_int_env(
        "PHASE2D_TRACKING_DECISION_IPC_MAX_REQUESTS_PER_CYCLE",
        default=default,
        minimum=1,
        maximum=64,
    )


def _resolve_tracking_decision_ipc_tool_timeout_seconds(default: float = 1.5) -> float:
    return _resolve_bounded_positive_float_env(
        "PHASE2D_TRACKING_DECISION_IPC_TOOL_TIMEOUT_SECONDS",
        default=default,
        minimum=0.1,
        maximum=30.0,
    )


def _resolve_tracking_decision_ipc_interval_seconds(default: float = 0.50) -> float:
    return _resolve_bounded_positive_float_env(
        "PHASE2D_TRACKING_DECISION_IPC_INTERVAL_SECONDS",
        default=default,
        minimum=0.01,
        maximum=10.0,
    )


def _nonempty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized if normalized else None


def _extract_mcp_result_payload(result: Any) -> dict[str, Any] | None:
    def _item_get(item: Any, key: str) -> Any:
        if isinstance(item, dict):
            return item.get(key)
        return getattr(item, key, None)

    def _coerce_payload_dict(value: Any) -> dict[str, Any] | None:
        if isinstance(value, dict):
            if isinstance(value.get("payload"), dict):
                return value.get("payload")
            if isinstance(value.get("result"), dict):
                return value.get("result")
            return value
        return None

    content = getattr(result, "content", None)
    if not isinstance(content, list):
        return None
    for item in content:
        for key in ("json", "data", "value"):
            value = _item_get(item, key)
            payload = _coerce_payload_dict(value)
            if isinstance(payload, dict):
                return payload
        text = _item_get(item, "text")
        if not isinstance(text, str):
            continue
        raw_text = text.strip()
        if not raw_text:
            continue
        try:
            decoded = json.loads(raw_text)
        except json.JSONDecodeError:
            continue
        payload = _coerce_payload_dict(decoded)
        if isinstance(payload, dict):
            return payload
    return None


def _validate_identity_snapshot_arguments(arguments: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    allowed_keys = {
        "app_identity_id",
        "detection_reference",
        "include_history",
        "max_history_entries",
        "max_candidates",
        "min_source_generation",
        "min_source_version",
        "stale_after_seconds",
        "investigation_id",
        "correlation_id",
    }
    unknown = [key for key in arguments.keys() if key not in allowed_keys]
    if unknown:
        errors.append("identity_snapshot_unknown_arguments")

    app_identity_id = _nonempty_str(arguments.get("app_identity_id"))
    detection_reference = _nonempty_str(arguments.get("detection_reference"))
    if int(app_identity_id is not None) + int(detection_reference is not None) != 1:
        errors.append("identity_snapshot_selector_required")

    include_history = arguments.get("include_history")
    if include_history is not None and not isinstance(include_history, bool):
        errors.append("identity_snapshot_include_history_invalid")

    for key in ("max_history_entries", "max_candidates"):
        value = arguments.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or value <= 0:
            errors.append(f"identity_snapshot_{key}_invalid")

    for key in ("min_source_generation", "min_source_version"):
        value = arguments.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or value < 0:
            errors.append(f"identity_snapshot_{key}_invalid")

    stale_after_seconds = arguments.get("stale_after_seconds")
    if stale_after_seconds is not None and (
        not isinstance(stale_after_seconds, (int, float)) or float(stale_after_seconds) <= 0
    ):
        errors.append("identity_snapshot_stale_after_seconds_invalid")

    for key in ("investigation_id", "correlation_id"):
        value = arguments.get(key)
        if value is None:
            continue
        if _nonempty_str(value) is None:
            errors.append(f"identity_snapshot_{key}_invalid")

    return sorted(set(errors))


def _validate_track_evidence_history_arguments(arguments: dict[str, Any]) -> list[str]:
    validation = validate_track_evidence_history_arguments(
        arguments,
        require_track_id=True,
        validate_track_id_value=True,
    )
    errors = validation.get("errors")
    return list(errors) if isinstance(errors, list) else []


def _validate_tracking_decision_request_for_dispatch(request_event: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    tool_name = _nonempty_str(request_event.get("tool_name"))
    arguments = request_event.get("arguments")

    if tool_name not in TRACKING_DECISION_TOOL_ALLOWLIST:
        errors.append("tool_name_not_allowed")
    if not isinstance(arguments, dict):
        errors.append("arguments_invalid")
        arguments = {}

    if tool_name == "get_identity_snapshot":
        errors.extend(_validate_identity_snapshot_arguments(arguments))
    elif tool_name == "get_track_evidence_history":
        errors.extend(_validate_track_evidence_history_arguments(arguments))

    request_id = _nonempty_str(request_event.get("request_id"))
    investigation_id = _nonempty_str(request_event.get("investigation_id"))
    iteration_index = request_event.get("iteration_index")
    if request_id is None:
        errors.append("request_id_required")
    if investigation_id is None:
        errors.append("investigation_id_required")
    if not isinstance(iteration_index, int) or iteration_index < 1 or iteration_index > 2:
        errors.append("iteration_index_invalid")

    return sorted(set(errors))


def _classify_tracking_decision_tool_result_status(
    *,
    tool_name: str,
    payload: dict[str, Any],
) -> tuple[str, str | None, str | None]:
    if tool_name == "get_identity_snapshot":
        available = bool(payload.get("available", False))
        state = _nonempty_str(payload.get("state"))
        stale_snapshot = bool(payload.get("stale_snapshot", False))
        if available:
            return "ok", None, None
        if state == "incompatible_snapshot":
            return "incompatible", "snapshot_incompatible", "snapshot_incompatible_with_minimum_requirements"
        if state == "stale" or stale_snapshot:
            return "stale", "snapshot_stale", "identity_snapshot_stale"
        return "unavailable", _nonempty_str(payload.get("error")) or "identity_snapshot_unavailable", "identity_snapshot_unavailable"

    if tool_name == "get_track_evidence_history":
        available = bool(payload.get("available", False))
        if available:
            return "ok", None, None
        return "unavailable", _nonempty_str(payload.get("error")) or "track_evidence_unavailable", "track_evidence_unavailable"

    return "rejected", "tool_name_not_allowed", "tool_name_not_allowed"


async def _run_tracking_decision_ipc_mcp_cycle(
    *,
    session: ClientSession,
    transport: TrackingDecisionIpcTransport,
    max_requests_per_cycle: int,
    tool_timeout_seconds: float,
) -> dict[str, Any]:
    pending = transport.orchestration_poll_pending_requests(
        max_requests=max_requests_per_cycle,
    )
    requests = pending.get("pending_requests")
    if not isinstance(requests, list):
        requests = []

    published_count = 0
    duplicate_count = 0
    rejected_count = 0
    timeout_count = 0
    processed_investigations: set[str] = set()

    def _persist_tool_budget_exhaustion_if_needed(
        *,
        investigation_id: str | None,
        reason: str,
    ) -> None:
        if investigation_id is None:
            return
        try:
            transport.mark_tool_budget_exhausted_investigation(
                investigation_id=investigation_id,
                reason=reason,
            )
        except Exception:
            pass

    def _mark_terminal_investigation_if_needed(
        *,
        investigation_id: str | None,
        reason: str,
    ) -> None:
        if investigation_id is None:
            return
        try:
            transport.mark_terminal_investigation(
                investigation_id=investigation_id,
                state="resolved",
                reason=reason,
            )
        except Exception:
            pass

    for request in requests:
        request_id = _nonempty_str(request.get("request_id"))
        investigation_id = _nonempty_str(request.get("investigation_id"))
        tool_name = _nonempty_str(request.get("tool_name"))

        validation = transport.validate_pending_request_for_dispatch(request)
        validation_errors = list(validation.get("errors", []))
        if validation_errors:
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="rejected",
                result_payload={"available": False, "errors": validation_errors},
                error_code="invalid_request_event",
                error="invalid_request_event",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        request_errors = _validate_tracking_decision_request_for_dispatch(request)
        if request_errors:
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="rejected",
                result_payload={"available": False, "errors": request_errors},
                error_code="invalid_tool_arguments",
                error="invalid_tool_arguments",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        if investigation_id is not None and investigation_id in processed_investigations:
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="rejected",
                result_payload={
                    "available": False,
                    "error": "max_one_tool_call_per_investigation_per_cycle",
                },
                error_code="per_investigation_call_limit",
                error="max_one_tool_call_per_investigation_per_cycle",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        if investigation_id is not None:
            processed_investigations.add(investigation_id)

        if request_id is None or tool_name is None:
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="rejected",
                result_payload={"available": False, "error": "invalid_request_identity"},
                error_code="invalid_request_identity",
                error="invalid_request_identity",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        expires_at = request.get("expires_at")
        if isinstance(expires_at, (int, float)) and float(expires_at) <= time.time():
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="expired",
                result_payload={"available": False, "error": "request_expired_before_dispatch"},
                error_code="request_expired",
                error="request_expired_before_dispatch",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        started_at = time.time()
        try:
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments=dict(request.get("arguments") or {})),
                timeout=tool_timeout_seconds,
            )
        except asyncio.TimeoutError:
            timeout_count += 1
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="timeout",
                result_payload={
                    "available": False,
                    "error": "tool_timeout",
                    "timeout_seconds": tool_timeout_seconds,
                },
                error_code="tool_timeout",
                error="tool_timeout",
                now_timestamp=time.time(),
            )
            _persist_tool_budget_exhaustion_if_needed(
                investigation_id=investigation_id,
                reason="tool_timeout",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            continue
        except Exception as error:
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="unavailable",
                result_payload={
                    "available": False,
                    "error": "tool_execution_failed",
                    "exception": type(error).__name__,
                },
                error_code="tool_execution_failed",
                error="tool_execution_failed",
                now_timestamp=time.time(),
            )
            _persist_tool_budget_exhaustion_if_needed(
                investigation_id=investigation_id,
                reason="tool_execution_failed",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        payload = _extract_mcp_result_payload(result)
        finished_at = time.time()
        if not isinstance(payload, dict):
            publish = transport.orchestration_publish_fixture_result(
                request_event=request,
                status="rejected",
                result_payload={"available": False, "error": "malformed_tool_response"},
                error_code="malformed_tool_response",
                error="malformed_tool_response",
                now_timestamp=finished_at,
            )
            _persist_tool_budget_exhaustion_if_needed(
                investigation_id=investigation_id,
                reason="malformed_tool_response",
            )
            if bool(publish.get("duplicate", False)):
                duplicate_count += 1
            elif bool(publish.get("published", False)):
                rejected_count += 1
            continue

        status, error_code, error_message = _classify_tracking_decision_tool_result_status(
            tool_name=tool_name,
            payload=payload,
        )
        publish = transport.orchestration_publish_fixture_result(
            request_event=request,
            status=status,
            result_payload={
                **payload,
                "request_id": request_id,
                "tool_name": tool_name,
                "started_at": started_at,
                "finished_at": finished_at,
                "execution_mode": "bounded_mcp_dispatch",
            },
            error_code=error_code,
            error=error_message,
            now_timestamp=finished_at,
        )
        if bool(publish.get("duplicate", False)):
            duplicate_count += 1
        elif bool(publish.get("published", False)):
            published_count += 1
            terminal_reason = error_code or status
            if status == "ok":
                _mark_terminal_investigation_if_needed(
                    investigation_id=investigation_id,
                    reason=terminal_reason,
                )
            else:
                _persist_tool_budget_exhaustion_if_needed(
                    investigation_id=investigation_id,
                    reason=terminal_reason,
                )

    return {
        "pending_count": int(pending.get("pending_count", 0)),
        "published_count": published_count,
        "duplicate_count": duplicate_count,
        "expired_count": int(pending.get("expired_count", 0)),
        "terminal_rejections": int(pending.get("terminal_rejections", 0)),
        "timeout_count": timeout_count,
        "rejected_count": rejected_count,
        "execution": "bounded_mcp_dispatch",
        "tool_timeout_seconds": tool_timeout_seconds,
    }

def load_config(args: list[str] | None = None) -> runtime_app.RuntimeConfig:
    """Build runtime configuration from CLI args and environment defaults."""
    raw_args = args if args is not None else sys.argv[1:]
    options = parse_cli_args(raw_args)
    return runtime_app.RuntimeConfig(
        show_startup_banner=not options.quiet_startup_banner,
        show_startup_depth_snapshot=not options.no_startup_depth_snapshot,
        show_startup_pipeline_contract_snapshot=True,
        enable_agent_ops_heartbeat=not options.disable_agent_ops_heartbeat,
        agent_ops_interval_seconds=options.agent_ops_interval_seconds,
        agent_ops_max_tracks=options.agent_ops_max_tracks,
        agent_ops_summary_every_cycles=options.agent_ops_summary_every_cycles,
        agent_ops_summary_window_size=options.agent_ops_summary_window_size,
        handoff_degraded_warn_rate=options.handoff_degraded_warn_rate,
        handoff_degraded_critical_rate=options.handoff_degraded_critical_rate,
        depth_coverage_summary_enabled=not options.disable_depth_coverage_summary,
        depth_coverage_summary_every_cycles=options.depth_coverage_summary_every_cycles,
        depth_coverage_sample_limit=options.depth_coverage_sample_limit,
        video_path=options.video_path,
    )


async def initialize_runtime_services(session: ClientSession, config: runtime_app.RuntimeConfig) -> dict[str, Any]:
    """Run startup checks and activate required runtime services/tools."""
    async def start_tracking(session: ClientSession) -> None:
        await start_live_tracking(session, video_path=config.video_path)

    return await runtime_flow.start_runtime_services(
        session,
        config,
        format_runtime_config_banner_fn=format_runtime_config_banner,
        print_depth_coverage_startup_snapshot_fn=print_depth_coverage_startup_snapshot,
        print_pipeline_contract_startup_snapshot_fn=print_pipeline_contract_startup_snapshot,
        verify_required_tools_fn=verify_required_tools,
        start_live_tracking_fn=start_tracking,
        start_orchestration_agents_fn=start_orchestration_agents,
        emit=lambda message: print(message, flush=True),
    )


async def run_operator_loop(session: ClientSession, config: runtime_app.RuntimeConfig) -> None:
    """Execute the long-running operator monitoring loop."""
    await runtime_flow.run_operator_loop(
        session,
        config,
        monitor_movement_fn=monitor_movement,
    )


def _resolve_handoff_severity_thresholds_from_env() -> tuple[float, float]:
    """Resolve handoff degradation thresholds from environment variables."""
    return runtime_config.resolve_handoff_severity_thresholds(
        os.getenv("HANDOFF_DEGRADED_WARN_RATE"),
        os.getenv("HANDOFF_DEGRADED_CRITICAL_RATE"),
        default_warn_rate=runtime_agent.HANDOFF_DEGRADED_WARN_RATE,
        default_critical_rate=runtime_agent.HANDOFF_DEGRADED_CRITICAL_RATE,
    )


def parse_cli_args(args: list[str]) -> argparse.Namespace:
    """Parse and validate CLI controls for orchestration runtime behavior."""
    env_warn_rate, env_critical_rate = _resolve_handoff_severity_thresholds_from_env()
    return runtime_config.parse_cli_args(
        args,
        description="Run object behavior MCP agent",
        agent_ops_interval_seconds_default=runtime_agent.AGENT_OPS_INTERVAL_SECONDS,
        agent_ops_max_tracks_default=runtime_agent.AGENT_OPS_MAX_TRACKS,
        agent_ops_summary_every_cycles_default=runtime_agent.AGENT_OPS_SUMMARY_EVERY_CYCLES,
        agent_ops_summary_window_size_default=runtime_agent.AGENT_OPS_SUMMARY_WINDOW_SIZE,
        depth_coverage_summary_every_cycles_default=runtime_agent.DEPTH_COVERAGE_SUMMARY_EVERY_CYCLES,
        depth_coverage_sample_limit_default=runtime_agent.DEPTH_COVERAGE_SAMPLE_LIMIT,
        handoff_degraded_warn_rate_default=env_warn_rate,
        handoff_degraded_critical_rate_default=env_critical_rate,
    )


async def _run_agent_ops_pipeline(
    session: ClientSession,
    *,
    cycle_number: int,
    max_tracks: int,
    agent_ops_summary_enabled: bool,
    agent_ops_summary_every_cycles: int,
    agent_ops_summary_window_size: int,
    handoff_degraded_warn_rate: float,
    handoff_degraded_critical_rate: float,
    depth_summary_enabled: bool,
    depth_coverage_summary_every_cycles: int,
    depth_coverage_sample_limit: int,
) -> dict[str, Any]:
    """Run one agent-ops heartbeat cycle plus optional summary follow-ups."""
    return await runtime_agent.run_agent_ops_pipeline(
        session,
        cycle_number=cycle_number,
        max_tracks=max_tracks,
        agent_ops_summary_enabled=agent_ops_summary_enabled,
        agent_ops_summary_every_cycles=agent_ops_summary_every_cycles,
        agent_ops_summary_window_size=agent_ops_summary_window_size,
        handoff_degraded_warn_rate=handoff_degraded_warn_rate,
        handoff_degraded_critical_rate=handoff_degraded_critical_rate,
        depth_summary_enabled=depth_summary_enabled,
        depth_coverage_summary_every_cycles=depth_coverage_summary_every_cycles,
        depth_coverage_sample_limit=depth_coverage_sample_limit,
        run_cycle_fn=run_agent_ops_cycle,
        run_health_summary_fn=run_agent_ops_health_summary,
        run_depth_summary_fn=run_depth_coverage_summary,
    )


async def monitor_movement(
    session: ClientSession,
    enable_agent_ops_heartbeat: bool = True,
    agent_ops_interval_seconds: float = runtime_agent.AGENT_OPS_INTERVAL_SECONDS,
    agent_ops_max_tracks: int = runtime_agent.AGENT_OPS_MAX_TRACKS,
    agent_ops_summary_every_cycles: int = runtime_agent.AGENT_OPS_SUMMARY_EVERY_CYCLES,
    agent_ops_summary_window_size: int = runtime_agent.AGENT_OPS_SUMMARY_WINDOW_SIZE,
    handoff_degraded_warn_rate: float = runtime_agent.HANDOFF_DEGRADED_WARN_RATE,
    handoff_degraded_critical_rate: float = runtime_agent.HANDOFF_DEGRADED_CRITICAL_RATE,
    depth_coverage_summary_enabled: bool = True,
    depth_coverage_summary_every_cycles: int = runtime_agent.DEPTH_COVERAGE_SUMMARY_EVERY_CYCLES,
    depth_coverage_sample_limit: int = runtime_agent.DEPTH_COVERAGE_SAMPLE_LIMIT,
    enable_visual_verification_queue: bool = True,
    verification_request_source_fn: Any | None = None,
) -> None:
    """Run movement analysis loop and trigger periodic agent-ops heartbeats."""
    monitor_impl = runtime_agent.make_monitor_movement(
        run_agent_ops_pipeline_fn=_run_agent_ops_pipeline,
        analysis_interval_seconds=ANALYSIS_INTERVAL_SECONDS,
    )
    run_id = os.getenv("PHASE16E_RUN_ID", "").strip() or None
    results_path, submissions_path, feedback_path, identity_intents_path, identity_intents_ack_ledger_path = _resolve_verification_artifact_paths()

    def persist_results(results: list[dict[str, Any]]) -> None:
        _persist_json_artifact(results_path, results)

    def persist_submissions(submissions: list[dict[str, Any]]) -> None:
        _persist_json_artifact(submissions_path, submissions)

    verification_manager: VerificationQueueManager | None = None
    verification_feedback_publisher: VerificationFeedbackPublisher | None = None
    identity_reassociation_intent_publisher: IdentityReassociationIntentPublisher | None = None
    tracking_decision_ipc_transport: TrackingDecisionIpcTransport | None = None
    identity_reassociation_intent_enabled = _env_flag_enabled(
        "IDENTITY_REASSOCIATION_INTENT_ENABLED",
        False,
    )
    tracking_decision_ipc_enabled = _env_flag_enabled(
        "PHASE2D_TRACKING_DECISION_IPC_ENABLED",
        False,
    )
    tracking_decision_ipc_max_requests_per_cycle = _resolve_tracking_decision_ipc_max_requests_per_cycle(32)
    tracking_decision_ipc_tool_timeout_seconds = _resolve_tracking_decision_ipc_tool_timeout_seconds(1.5)
    tracking_decision_ipc_interval_seconds = _resolve_tracking_decision_ipc_interval_seconds(0.50)
    if enable_visual_verification_queue:
        verification_manager = VerificationQueueManager(
            evidence_root_dir=CAPTURES_DIR / "tracking_evidence",
            run_id=run_id,
            queue_capacity=VERIFICATION_QUEUE_CAPACITY,
            max_concurrency=VERIFICATION_MAX_CONCURRENCY,
            request_timeout_seconds=VERIFICATION_REQUEST_TIMEOUT_SECONDS,
            result_registry_capacity=VERIFICATION_RESULTS_CAPACITY,
        )
        verification_feedback_publisher = VerificationFeedbackPublisher(
            artifact_path=feedback_path,
            max_records=256,
            record_ttl_seconds=45.0,
        )
        if identity_reassociation_intent_enabled:
            identity_reassociation_intent_publisher = IdentityReassociationIntentPublisher(
                artifact_path=identity_intents_path,
                ack_ledger_path=identity_intents_ack_ledger_path,
                evidence_root_dir=CAPTURES_DIR / "tracking_evidence",
                max_intents=256,
                max_decisions=1024,
                intent_ttl_seconds=45.0,
            )
        await verification_manager.start(session=session)

    if tracking_decision_ipc_enabled:
        (
            tracking_decision_requests_path,
            tracking_decision_results_path,
            tracking_decision_request_index_path,
            tracking_decision_result_index_path,
        ) = _resolve_tracking_decision_ipc_artifact_paths()
        tracking_decision_ipc_transport = TrackingDecisionIpcTransport(
            requests_path=tracking_decision_requests_path,
            results_path=tracking_decision_results_path,
            request_index_path=tracking_decision_request_index_path,
            result_index_path=tracking_decision_result_index_path,
            writer_role="orchestration",
        )

    def publish_verification_outputs(recent_results: list[dict[str, Any]]) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        if verification_feedback_publisher is not None:
            summary["feedback"] = verification_feedback_publisher.publish_from_results(recent_results)
        if identity_reassociation_intent_publisher is not None:
            summary["identity_reassociation_intents"] = identity_reassociation_intent_publisher.publish_from_results(
                recent_results
            )
        return summary

    async def run_tracking_decision_ipc_mcp_cycle() -> dict[str, Any]:
        if tracking_decision_ipc_transport is None:
            return {
                "pending_count": 0,
                "published_count": 0,
                "duplicate_count": 0,
                "expired_count": 0,
                "terminal_rejections": 0,
            }
        return await _run_tracking_decision_ipc_mcp_cycle(
            session=session,
            transport=tracking_decision_ipc_transport,
            max_requests_per_cycle=tracking_decision_ipc_max_requests_per_cycle,
            tool_timeout_seconds=tracking_decision_ipc_tool_timeout_seconds,
        )

    try:
        monitor_kwargs: dict[str, Any] = {
            "enable_agent_ops_heartbeat": enable_agent_ops_heartbeat,
            "agent_ops_interval_seconds": agent_ops_interval_seconds,
            "agent_ops_max_tracks": agent_ops_max_tracks,
            "agent_ops_summary_every_cycles": agent_ops_summary_every_cycles,
            "agent_ops_summary_window_size": agent_ops_summary_window_size,
            "handoff_degraded_warn_rate": handoff_degraded_warn_rate,
            "handoff_degraded_critical_rate": handoff_degraded_critical_rate,
            "depth_coverage_summary_enabled": depth_coverage_summary_enabled,
            "depth_coverage_summary_every_cycles": depth_coverage_summary_every_cycles,
            "depth_coverage_sample_limit": depth_coverage_sample_limit,
            "verification_manager": verification_manager,
            "verification_request_source_fn": verification_request_source_fn,
            "verification_results_persist_fn": (
                None
                if verification_manager is None
                else persist_results
            ),
            "verification_submissions_persist_fn": (
                None
                if verification_manager is None
                else persist_submissions
            ),
            "verification_feedback_publish_fn": (
                None
                if verification_feedback_publisher is None and identity_reassociation_intent_publisher is None
                else publish_verification_outputs
            ),
        }
        if "decision_ipc_fixture_cycle_fn" in inspect.signature(monitor_impl).parameters:
            monitor_kwargs["decision_ipc_fixture_cycle_fn"] = (
                run_tracking_decision_ipc_mcp_cycle
                if tracking_decision_ipc_enabled
                else None
            )
        if "decision_ipc_interval_seconds" in inspect.signature(monitor_impl).parameters:
            monitor_kwargs["decision_ipc_interval_seconds"] = (
                tracking_decision_ipc_interval_seconds
                if tracking_decision_ipc_enabled
                else None
            )
        await monitor_impl(session, **monitor_kwargs)
    finally:
        if verification_manager is not None:
            await verification_manager.stop()


async def run_agent(
    show_startup_banner: bool = True,
    show_startup_depth_snapshot: bool = True,
    show_startup_pipeline_contract_snapshot: bool = True,
    enable_agent_ops_heartbeat: bool = True,
    agent_ops_interval_seconds: float = runtime_agent.AGENT_OPS_INTERVAL_SECONDS,
    agent_ops_max_tracks: int = runtime_agent.AGENT_OPS_MAX_TRACKS,
    agent_ops_summary_every_cycles: int = runtime_agent.AGENT_OPS_SUMMARY_EVERY_CYCLES,
    agent_ops_summary_window_size: int = runtime_agent.AGENT_OPS_SUMMARY_WINDOW_SIZE,
    handoff_degraded_warn_rate: float = runtime_agent.HANDOFF_DEGRADED_WARN_RATE,
    handoff_degraded_critical_rate: float = runtime_agent.HANDOFF_DEGRADED_CRITICAL_RATE,
    depth_coverage_summary_enabled: bool = True,
    depth_coverage_summary_every_cycles: int = runtime_agent.DEPTH_COVERAGE_SUMMARY_EVERY_CYCLES,
    depth_coverage_sample_limit: int = runtime_agent.DEPTH_COVERAGE_SAMPLE_LIMIT,
) -> None:
    """Public runtime entry for tests/scripts using explicit startup options."""
    await runtime_agent.run_agent(
        run_with_runtime_config_fn=run_system_with_config,
        show_startup_banner=show_startup_banner,
        show_startup_depth_snapshot=show_startup_depth_snapshot,
        show_startup_pipeline_contract_snapshot=show_startup_pipeline_contract_snapshot,
        enable_agent_ops_heartbeat=enable_agent_ops_heartbeat,
        agent_ops_interval_seconds=agent_ops_interval_seconds,
        agent_ops_max_tracks=agent_ops_max_tracks,
        agent_ops_summary_every_cycles=agent_ops_summary_every_cycles,
        agent_ops_summary_window_size=agent_ops_summary_window_size,
        handoff_degraded_warn_rate=handoff_degraded_warn_rate,
        handoff_degraded_critical_rate=handoff_degraded_critical_rate,
        depth_coverage_summary_enabled=depth_coverage_summary_enabled,
        depth_coverage_summary_every_cycles=depth_coverage_summary_every_cycles,
        depth_coverage_sample_limit=depth_coverage_sample_limit,
    )


async def run_system_with_config(config: runtime_app.RuntimeConfig) -> None:
    """Connect MCP runtime, wire agents/coordinator, run, and ensure cleanup."""
    logger = runtime_app.configure_logging(config)
    server_env, model_diagnostics = _resolve_authoritative_server_environment()
    propagated_env = _propagate_effective_environment(server_env)
    startup_diagnostics = _normalize_tracking_decision_startup_configuration()
    print(
        "[phase2d_tracking_decision_startup] "
        f"{json.dumps(startup_diagnostics, sort_keys=True)}",
        flush=True,
    )
    print(
        "[runtime_model_defaults] "
        f"{json.dumps(model_diagnostics, sort_keys=True)}",
        flush=True,
    )
    print(
        "[runtime_environment_propagation] "
        f"{json.dumps({'propagated_keys': sorted(propagated_env.keys())}, sort_keys=True)}",
        flush=True,
    )

    services = await runtime_app.initialize_services(
        config,
        logger,
        server_path=SERVER_PATH,
        python_executable=sys.executable,
        server_env=server_env,
        stdio_client_fn=stdio_client,
        client_session_cls=ClientSession,
        startup_runner=initialize_runtime_services,
    )

    coordinator = runtime_app.RuntimeLoopCoordinator(
        tracking_agent=services.tracking_agent,
        observation_agent=services.observation_agent,
        reasoning_agent=services.reasoning_agent,
        services=services,
        run_loop=run_operator_loop,
    )

    operator = runtime_app.OrchestrationAgent(
        coordinator=coordinator,
        observation_source=services.observation_source,
    )

    try:
        await services.start()
        if services.session is None:
            raise RuntimeError("Runtime services session became unavailable after startup")
        startup_component_summary = await _collect_startup_component_statuses(
            session=services.session,
            startup_diagnostics=startup_diagnostics,
            startup_runtime_report=services.startup_report,
            model_diagnostics=model_diagnostics,
        )
        print(
            "[runtime_startup_summary] "
            f"{json.dumps(startup_component_summary, sort_keys=True)}",
            flush=True,
        )
        await operator.run()
    finally:
        await _stop_operator_and_services(operator=operator, services=services)


async def _stop_operator_and_services(*, operator: runtime_app.OrchestrationAgent, services: Any) -> None:
    operator_stop_error: Exception | None = None
    services_stop_error: Exception | None = None

    try:
        await operator.stop()
    except Exception as error:  # pragma: no cover - exercised via lifecycle tests
        operator_stop_error = error

    try:
        await services.stop()
    except Exception as error:  # pragma: no cover - exercised via lifecycle tests
        services_stop_error = error

    if operator_stop_error is not None:
        raise operator_stop_error
    if services_stop_error is not None:
        raise services_stop_error


async def main(args: list[str] | None = None) -> None:
    """Resolve configuration and start the orchestrated runtime system."""
    config = load_config(args)
    await run_system_with_config(config)


def cli_main(args: list[str] | None = None) -> None:
    """Synchronous CLI wrapper for async runtime startup and shutdown handling."""
    try:
        asyncio.run(main(args))
    except KeyboardInterrupt:
        print("\nStopping movement analysis.", flush=True)
    except Exception as error:
        print(
            f"Startup failed ({type(error).__name__}): {error}",
            flush=True,
        )
        raise SystemExit(1) from error


def _resolve_partner_identification_data_dir() -> Path:
    override_path = os.getenv("PARTNER_IDENTIFICATION_DATA_DIR", "").strip()
    if override_path:
        return Path(override_path).expanduser().resolve()
    if PARTNER_IDENTIFICATION_RECOVERED_DATA_DIR.is_dir():
        return PARTNER_IDENTIFICATION_RECOVERED_DATA_DIR
    return PARTNER_IDENTIFICATION_LEGACY_DATA_DIR


def _resolve_partner_identification_demo_fixtures(reference_images_dir: Path) -> list[tuple[str, Path]]:
    fixtures: list[tuple[str, Path]] = []
    for model_id in PARTNER_IDENTIFICATION_DEMO_MODEL_IDS:
        model_dir = reference_images_dir / model_id
        if not model_dir.is_dir():
            continue
        candidates = sorted(
            path
            for path in model_dir.iterdir()
            if path.is_file() and path.suffix.lower() in PARTNER_IDENTIFICATION_REFERENCE_IMAGE_SUFFIXES
        )
        if not candidates:
            continue
        fixtures.append((model_id, candidates[0]))
    return fixtures


def _run_partner_identification_demo() -> int:
    print("[partner_identification_demo] Starting offline partner identification demo.", flush=True)
    allow_downloads = _env_flag_enabled("PARTNER_IDENTIFICATION_DEMO_ALLOW_DOWNLOADS", False)
    if not allow_downloads and "HF_HUB_OFFLINE" not in os.environ:
        os.environ["HF_HUB_OFFLINE"] = "1"

    data_dir = _resolve_partner_identification_data_dir()
    prompts_path = data_dir / "prompts" / "drone_prompts.json"
    reference_images_dir = data_dir / "reference" / "images"
    prototype_cache_path = data_dir / "reference" / "cache" / "prototypes.pt"

    print(
        "[partner_identification_demo] "
        f"data_dir={data_dir} prompts_exists={prompts_path.is_file()} "
        f"reference_images_exists={reference_images_dir.is_dir()} "
        f"downloads_allowed={allow_downloads}",
        flush=True,
    )

    if not reference_images_dir.is_dir():
        print(
            "[partner_identification_demo] unavailable: reference image directory is missing. "
            "Recover identification assets under data/identification/reference/images.",
            flush=True,
        )
        return 1

    fixtures = _resolve_partner_identification_demo_fixtures(reference_images_dir)
    if not fixtures:
        print(
            "[partner_identification_demo] unavailable: no fixed reference fixtures were found.",
            flush=True,
        )
        return 1

    try:
        import numpy as np
        from PIL import Image, ImageOps
        from camera_tracker.research.identification.drone_identification import DroneIdentifier, open_clip
    except Exception as error:
        print(
            "[partner_identification_demo] unavailable: partner identification dependencies "
            f"are not importable ({type(error).__name__}): {error}",
            flush=True,
        )
        return 1

    if open_clip is None:
        print(
            "[partner_identification_demo] unavailable: open_clip is not installed.",
            flush=True,
        )
        return 1

    try:
        identifier = DroneIdentifier(
            prompts_path=(prompts_path if prompts_path.is_file() else None),
            reference_dir=reference_images_dir,
            prototype_cache=prototype_cache_path,
        )
    except Exception as error:
        print(
            "[partner_identification_demo] unavailable: runtime initialization failed "
            f"({type(error).__name__}): {error}",
            flush=True,
        )
        return 1

    print(
        "[partner_identification_demo] initialized: "
        f"fixtures={len(fixtures)} device={getattr(identifier, 'device', 'unknown')}",
        flush=True,
    )
    print("[partner_identification_demo] Results:", flush=True)

    for expected_model_id, fixture_path in fixtures:
        try:
            with Image.open(fixture_path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
                image_bgr = np.asarray(image, dtype=np.uint8)[:, :, ::-1].copy()
        except Exception as error:
            print(
                f"- {expected_model_id}: {fixture_path.name} -> unavailable "
                f"(read_error={type(error).__name__}:{error})",
                flush=True,
            )
            continue

        try:
            result = identifier.identify(image_bgr)
        except Exception as error:
            print(
                f"- {expected_model_id}: {fixture_path.name} -> unavailable "
                f"(inference_error={type(error).__name__}:{error})",
                flush=True,
            )
            continue

        manufacturer = result.get("manufacturer")
        model_id = result.get("model_id")
        identification_level = result.get("identification_level")
        confidence = result.get("confidence")
        if model_id is None or identification_level == "unknown":
            state = "uncertain"
        else:
            state = "classified"

        confidence_label = f"{float(confidence):.3f}" if isinstance(confidence, (int, float)) else "n/a"
        print(
            f"- {expected_model_id}: {fixture_path.name} -> {state} "
            f"(manufacturer={manufacturer}, model_id={model_id}, "
            f"level={identification_level}, confidence={confidence_label})",
            flush=True,
        )

    return 0

def user_main() -> None:
    """Choose webcam or video-file input before starting the runtime."""
    args = sys.argv[1:]
    if "--partner-identification-demo" in args:
        runtime_args = [arg for arg in args if arg != "--partner-identification-demo"]
        if "--video-path" in runtime_args:
            print("Error: --partner-identification-demo cannot be combined with --video-path.")
            sys.exit(2)
        exit_code = _run_partner_identification_demo()
        if exit_code != 0:
            sys.exit(exit_code)
        return

    if "--direct-startup" in args:
        args = [arg for arg in args if arg != "--direct-startup"]
        cli_main(args)
        return

    args = [arg for arg in args if arg != "--interactive-startup"]

    if "--video-path" in args:
        cli_main(args)
        return

    print("Type 0 for webcam or 1 for video:")
    try:
        choice = input().strip()
    except EOFError:
        print(
            "Error: No input available. Use --video-path <path> or run "
            "interactively to choose webcam or video."
        )
        sys.exit(2)

    if choice == "1":
        print("Enter the path to the video file:")
        try:
            video_path = input().strip()
        except EOFError:
            print("Error: No video path was provided.")
            sys.exit(2)

        video_file = Path(video_path).expanduser()
        if not video_file.is_file():
            print(f"Error: File '{video_path}' does not exist.")
            sys.exit(1)
        cli_main(["--video-path", str(video_file), *args])
    elif choice == "0":
        cli_main(args)
    else:
        print(f"Error: Invalid input choice '{choice}'. Enter 0 or 1.")
        sys.exit(2)


if __name__ == "__main__":
    user_main()