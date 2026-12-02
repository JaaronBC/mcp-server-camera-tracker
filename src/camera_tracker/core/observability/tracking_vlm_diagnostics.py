from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from camera_tracker.core.config import resolve_captures_dir, resolve_project_root
from camera_tracker.core.contracts import VisualAssociationProposal

PROJECT_ROOT = resolve_project_root(Path(__file__))
CAPTURES_DIR = resolve_captures_dir(Path(__file__))
DEFAULT_TRACKING_VLM_DIAGNOSTICS_PATH = (
    CAPTURES_DIR / "diagnostics" / "tracking_vlm_attempt_diagnostics.jsonl"
)

_PROVIDER_ERROR_CODE_ALLOWED_PATTERN = re.compile(r"[^a-z0-9._:-]+")
_SENSITIVE_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(sk-[a-z0-9_-]{8,})\b"), "[REDACTED]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b\s*[:=]\s*[^\s,;]+"), r"\1=[REDACTED]"),
)


def sanitize_provider_error_code(raw_code: object) -> str | None:
    if not isinstance(raw_code, str):
        return None
    normalized = raw_code.strip().lower()
    if not normalized:
        return None
    normalized = _PROVIDER_ERROR_CODE_ALLOWED_PATTERN.sub("_", normalized)
    normalized = normalized.strip("_")
    if not normalized:
        return None
    return normalized[:64]


def append_tracking_vlm_attempt_diagnostic_record(payload: dict[str, object]) -> None:
    path = resolve_tracking_vlm_diagnostics_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, separators=(",", ":")) + "\n")


def resolve_tracking_vlm_diagnostics_path() -> Path:
    configured = os.getenv("TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH")
    if isinstance(configured, str) and configured.strip():
        candidate = Path(configured.strip()).expanduser()
        if not candidate.is_absolute():
            return (PROJECT_ROOT / candidate).resolve()
        return candidate.resolve()
    return DEFAULT_TRACKING_VLM_DIAGNOSTICS_PATH


def _is_usable_identity_proposal(proposal: VisualAssociationProposal) -> bool:
    if not isinstance(proposal.proposed_app_identity_id, str) or not proposal.proposed_app_identity_id.strip():
        return False
    if not isinstance(proposal.detection_reference, str) or not proposal.detection_reference.strip():
        return False
    if not isinstance(proposal.identity_snapshot_generation, int):
        return False
    if not isinstance(proposal.identity_snapshot_version, int):
        return False
    if not isinstance(proposal.identity_resolution_status, str) or not proposal.identity_resolution_status.strip():
        return False
    if proposal.identity_resolution_status.strip().lower().startswith("unresolved"):
        return False
    return True


def collect_identity_diagnostic_details(
    *,
    raw_proposals: list[object] | None,
    normalized_proposals: list[VisualAssociationProposal] | None,
) -> dict[str, object]:
    raw_items = raw_proposals if isinstance(raw_proposals, list) else []
    normalized_items = normalized_proposals if isinstance(normalized_proposals, list) else []

    raw_identity_candidate_count = sum(1 for item in raw_items if isinstance(item, dict))
    normalized_identity_candidate_count = len(normalized_items)
    usable_identity_proposal_count = sum(1 for item in normalized_items if _is_usable_identity_proposal(item))

    normalized_by_detection_id: dict[str, VisualAssociationProposal] = {}
    for proposal in normalized_items:
        detection_id = proposal.detection_id
        if isinstance(detection_id, str) and detection_id and detection_id not in normalized_by_detection_id:
            normalized_by_detection_id[detection_id] = proposal

    rejected_identity_candidate_count = 0
    rejection_reasons: set[str] = set()

    for raw_item in raw_items:
        if not isinstance(raw_item, dict):
            continue
        has_identity_keys = any(
            key in raw_item
            for key in (
                "proposed_app_identity_id",
                "identity_evidence_refs",
                "identity_snapshot_generation",
                "identity_snapshot_version",
                "identity_resolution_status",
                "rejected_app_identity_ids",
            )
        )
        if not has_identity_keys:
            continue

        detection_id = raw_item.get("detection_id")
        normalized = (
            normalized_by_detection_id.get(detection_id)
            if isinstance(detection_id, str)
            else None
        )

        if normalized is None:
            rejected_identity_candidate_count += 1
            rejection_reasons.add("identity_candidate_failed_normalization")
            continue

        if _is_usable_identity_proposal(normalized):
            continue

        rejected_identity_candidate_count += 1
        if not isinstance(normalized.proposed_app_identity_id, str) or not normalized.proposed_app_identity_id.strip():
            rejection_reasons.add("missing_proposed_app_identity_id")
        if not isinstance(normalized.identity_snapshot_generation, int):
            rejection_reasons.add("missing_identity_snapshot_generation")
        if not isinstance(normalized.identity_snapshot_version, int):
            rejection_reasons.add("missing_identity_snapshot_version")
        if isinstance(normalized.identity_resolution_status, str) and normalized.identity_resolution_status:
            if normalized.identity_resolution_status.startswith("unresolved"):
                rejection_reasons.add(normalized.identity_resolution_status)
        for uncertainty in normalized.uncertainties:
            if isinstance(uncertainty, str) and uncertainty.startswith("identity_claim_"):
                rejection_reasons.add(uncertainty)

    return {
        "raw_identity_candidate_count": raw_identity_candidate_count,
        "normalized_identity_candidate_count": normalized_identity_candidate_count,
        "usable_identity_proposal_count": usable_identity_proposal_count,
        "rejected_identity_candidate_count": rejected_identity_candidate_count,
        "rejection_reasons": sorted(rejection_reasons),
    }


def sanitize_runtime_exception_class_name(error: Exception) -> str | None:
    return sanitize_provider_error_code(type(error).__name__)


def classify_runtime_exception_category(error: Exception) -> str:
    status_code = getattr(error, "status_code", None)
    if isinstance(status_code, int):
        if status_code in {401, 403}:
            return "auth_error"
        if status_code == 429:
            return "rate_limit"
        if 500 <= status_code <= 599:
            return "provider_server_error"
        return "provider_http_error"

    provider_code = sanitize_provider_error_code(getattr(error, "code", None))
    if provider_code is not None:
        if "timeout" in provider_code:
            return "provider_timeout"
        if "rate" in provider_code and "limit" in provider_code:
            return "rate_limit"
        return "provider_error"

    if isinstance(error, ConnectionError):
        return "network_error"
    if isinstance(error, OSError):
        return "io_error"
    return "runtime_exception"


def sanitize_runtime_exception_message(error: Exception) -> str | None:
    message = str(error)
    if not isinstance(message, str):
        return None
    trimmed = message.strip()
    if not trimmed:
        return None
    redacted = trimmed
    for pattern, replacement in _SENSITIVE_VALUE_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted[:256]


def runtime_exception_traceback_origin(error: Exception) -> str | None:
    import traceback

    tb = error.__traceback__
    if tb is None:
        return None
    frames = traceback.extract_tb(tb)
    if not frames:
        return None
    last = frames[-1]
    return f"{last.filename}:{last.lineno}:{last.name}"[:512]


def sanitize_validation_error_codes(error_codes: list[str] | None) -> list[str]:
    if not isinstance(error_codes, list):
        return []

    output: list[str] = []
    seen: set[str] = set()
    for item in error_codes:
        sanitized = sanitize_provider_error_code(item)
        if sanitized is None or sanitized in seen:
            continue
        seen.add(sanitized)
        output.append(sanitized)
    return output


def coerce_timestamp(value: Any) -> float | None:
    if not isinstance(value, (int, float)):
        return None
    return float(value)


def sanitize_timing_markers(payload: dict[str, Any] | None) -> dict[str, float | None] | None:
    if not isinstance(payload, dict):
        return None

    output: dict[str, float | None] = {}
    for key in (
        "runtime_candidate_submitted_at",
        "runtime_worker_started_at",
        "provider_request_started_at",
        "provider_response_completed_at",
        "provider_timeout_at",
        "provider_error_at",
        "observation_published_at",
    ):
        output[key] = coerce_timestamp(payload.get(key))

    if any(value is not None for value in output.values()):
        return output
    return None


def sanitize_request_metadata(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None

    output: dict[str, Any] = {}
    model_identifier = payload.get("model_identifier")
    if isinstance(model_identifier, str) and model_identifier.strip():
        output["model_identifier"] = model_identifier.strip()

    for key in (
        "image_count",
        "detection_count",
        "output_token_limit",
        "request_size_estimate_bytes",
    ):
        value = payload.get(key)
        if isinstance(value, int):
            output[key] = value

    configured_timeout_seconds = payload.get("configured_timeout_seconds")
    if isinstance(configured_timeout_seconds, (int, float)):
        output["configured_timeout_seconds"] = float(configured_timeout_seconds)

    for key in (
        "follow_up_mcp_result_present",
        "follow_up_evidence_refs_present",
    ):
        value = payload.get(key)
        if isinstance(value, bool):
            output[key] = value

    for key in (
        "follow_up_investigation_id",
        "follow_up_request_id",
        "follow_up_result_status",
    ):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            output[key] = value.strip()

    return output if output else None


def _sanitize_reference_value(value: Any, *, max_length: int = 384) -> str | None:
    normalized = value.strip() if isinstance(value, str) and value.strip() else None
    if normalized is None:
        return None
    if normalized.startswith("data:image/"):
        header = normalized.split(",", 1)[0]
        return f"{header},[REDACTED]"
    return normalized[:max_length]


def sanitize_decision_evidence_references(payload: Any) -> dict[str, str] | None:
    if not isinstance(payload, dict):
        return None

    output: dict[str, str] = {}
    for key in ("frame_reference", "detection_reference", "tracking_message_id"):
        sanitized = _sanitize_reference_value(payload.get(key))
        if sanitized is not None:
            output[key] = sanitized
    return output if output else None


def sanitize_evidence_reference_context(payload: Any) -> dict[str, Any] | None:
    if not isinstance(payload, dict):
        return None

    provided_payload = payload.get("provided")
    provided = sanitize_decision_evidence_references(provided_payload)

    allowed_payload = payload.get("allowed")
    allowed_output: dict[str, list[str]] = {}
    if isinstance(allowed_payload, dict):
        for key in ("frame_reference", "detection_reference", "tracking_message_id"):
            values = allowed_payload.get(key)
            if not isinstance(values, list):
                continue
            sanitized_values = [
                sanitized
                for item in values
                if (sanitized := _sanitize_reference_value(item)) is not None
            ]
            deduped = sorted(set(sanitized_values))
            if deduped:
                allowed_output[key] = deduped

    removed_payload = payload.get("removed")
    removed_values: list[str] = []
    if isinstance(removed_payload, list):
        removed_values = sorted(
            set(
                sanitized
                for item in removed_payload
                if (sanitized := _sanitize_reference_value(item)) is not None
            )
        )

    rejected_fields_payload = payload.get("rejected_fields")
    rejected_fields: list[str] = []
    if isinstance(rejected_fields_payload, list):
        rejected_fields = [
            str(item)
            for item in rejected_fields_payload
            if isinstance(item, str)
            and item in {"frame_reference", "detection_reference", "tracking_message_id"}
        ]
    rejected_fields = sorted(set(rejected_fields))

    output: dict[str, Any] = {
        "provided": provided,
        "allowed": allowed_output if allowed_output else None,
        "removed": removed_values if removed_values else None,
        "rejected_fields": rejected_fields if rejected_fields else None,
    }
    return output


def emit_tracking_vlm_attempt_diagnostic(
    *,
    attempt_id: str | None,
    llm_correlation_id: str | None,
    provider_outcome: str,
    parse_status: str,
    parse_error_code: str | None,
    schema_status: str,
    result_available: bool,
    result_error_code: str | None,
    finish_reason: str | None = None,
    latency_ms: float | None = None,
    usage: dict[str, int] | None = None,
    raw_proposals: list[object] | None = None,
    normalized_proposals: list[VisualAssociationProposal] | None = None,
    decision_validation_error_codes: list[str] | None = None,
    runtime_exception_class: str | None = None,
    runtime_exception_category: str | None = None,
    runtime_exception_message: str | None = None,
    runtime_exception_traceback: str | None = None,
    http_status_code: int | None = None,
    timing_markers: dict[str, Any] | None = None,
    request_metadata: dict[str, Any] | None = None,
    provider_attempt_count: int | None = 1,
    retry_count: int | None = 0,
    fallback_executed: bool | None = None,
    evidence_reference_validation_errors: list[str] | None = None,
    evidence_reference_validation_performed: bool | None = None,
    functional_fixture_validation_success: bool | None = None,
    decision_action: str | None = None,
    decision_evidence_references: dict[str, Any] | None = None,
    evidence_reference_context: dict[str, Any] | None = None,
) -> None:
    identity_metrics = collect_identity_diagnostic_details(
        raw_proposals=raw_proposals,
        normalized_proposals=normalized_proposals,
    )
    parse_success: bool | None
    if parse_status == "parsed":
        parse_success = True
    elif parse_status in {"parse_failed", "not_attempted"}:
        parse_success = False
    else:
        parse_success = None

    schema_validation_success: bool | None
    if schema_status == "complete":
        schema_validation_success = True
    elif schema_status in {"invalid", "incomplete"}:
        schema_validation_success = False
    else:
        schema_validation_success = None

    if evidence_reference_validation_performed is None:
        evidence_reference_validation_performed = (
            isinstance(evidence_reference_validation_errors, list)
            and len(evidence_reference_validation_errors) > 0
        )

    evidence_reference_validation_success: bool | None
    if evidence_reference_validation_performed:
        evidence_reference_validation_success = not bool(evidence_reference_validation_errors)
    else:
        evidence_reference_validation_success = None

    input_tokens: int | None = None
    output_tokens: int | None = None
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        if isinstance(prompt_tokens, int):
            input_tokens = prompt_tokens
        if isinstance(completion_tokens, int):
            output_tokens = completion_tokens

    sanitized_request_metadata = sanitize_request_metadata(request_metadata)
    effective_configured_timeout_seconds = None
    effective_output_token_limit = None
    effective_model_identifier = None
    if isinstance(sanitized_request_metadata, dict):
        configured_timeout_seconds = sanitized_request_metadata.get("configured_timeout_seconds")
        if isinstance(configured_timeout_seconds, (int, float)):
            effective_configured_timeout_seconds = float(configured_timeout_seconds)

        output_token_limit = sanitized_request_metadata.get("output_token_limit")
        if isinstance(output_token_limit, int):
            effective_output_token_limit = int(output_token_limit)

        model_identifier = sanitized_request_metadata.get("model_identifier")
        if isinstance(model_identifier, str) and model_identifier.strip():
            effective_model_identifier = model_identifier.strip()

    payload: dict[str, object] = {
        "schema_version": "1.0",
        "event_type": "tracking_vlm_attempt_completed",
        "timestamp": time.time(),
        "attempt_id": attempt_id,
        "llm_correlation_id": llm_correlation_id,
        "provider_outcome": provider_outcome,
        "parse_status": parse_status,
        "parse_error_code": parse_error_code,
        "finish_reason": finish_reason,
        "schema_status": schema_status,
        "result_available": bool(result_available),
        "result_error_code": result_error_code,
        "latency_ms": latency_ms,
        "usage": usage,
        "decision_validation_error_codes": (
            sanitize_validation_error_codes(decision_validation_error_codes)
            if isinstance(decision_validation_error_codes, list)
            else None
        ),
        "runtime_exception_class": sanitize_provider_error_code(runtime_exception_class),
        "runtime_exception_category": sanitize_provider_error_code(runtime_exception_category),
        "runtime_exception_message": (
            runtime_exception_message[:256]
            if isinstance(runtime_exception_message, str) and runtime_exception_message.strip()
            else None
        ),
        "runtime_exception_traceback": (
            runtime_exception_traceback[:512]
            if isinstance(runtime_exception_traceback, str) and runtime_exception_traceback.strip()
            else None
        ),
        "http_status_code": (int(http_status_code) if isinstance(http_status_code, int) else None),
        "raw_identity_candidate_count": identity_metrics["raw_identity_candidate_count"],
        "normalized_identity_candidate_count": identity_metrics["normalized_identity_candidate_count"],
        "usable_identity_proposal_count": identity_metrics["usable_identity_proposal_count"],
        "rejected_identity_candidate_count": identity_metrics["rejected_identity_candidate_count"],
        "rejection_reasons": identity_metrics["rejection_reasons"],
        "timing_markers": sanitize_timing_markers(timing_markers),
        "request_metadata": sanitized_request_metadata,
        "request_timeout_seconds": effective_configured_timeout_seconds,
        "output_token_limit": effective_output_token_limit,
        "model": effective_model_identifier,
        "provider_attempt_count": provider_attempt_count,
        "retry_count": retry_count,
        "fallback_executed": fallback_executed,
        "response_completion": bool(result_available),
        "json_parsing_success": parse_success,
        "schema_validation": schema_validation_success,
        "evidence_reference_validation": {
            "performed": evidence_reference_validation_performed,
            "valid": evidence_reference_validation_success,
            "errors": (
                sorted(set(sanitize_validation_error_codes(evidence_reference_validation_errors) or []))
                if isinstance(evidence_reference_validation_errors, list)
                else None
            ),
        },
        "functional_fixture_validation": functional_fixture_validation_success,
        "provider_timeout": (result_error_code == "vlm_timeout"),
        "total_execution_duration_ms": latency_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "decision_action": sanitize_provider_error_code(decision_action),
        "decision_evidence_references": sanitize_decision_evidence_references(decision_evidence_references),
        "evidence_reference_context": sanitize_evidence_reference_context(evidence_reference_context),
    }
    try:
        append_tracking_vlm_attempt_diagnostic_record(payload)
    except Exception:
        return


def emit_tracking_vlm_observation_timing_diagnostic(
    *,
    attempt_id: str | None,
    llm_correlation_id: str | None,
    timing_markers: dict[str, Any] | None,
    request_metadata: dict[str, Any] | None,
) -> None:
    payload: dict[str, object] = {
        "schema_version": "1.0",
        "event_type": "tracking_vlm_observation_published",
        "timestamp": time.time(),
        "attempt_id": attempt_id,
        "llm_correlation_id": llm_correlation_id,
        "timing_markers": sanitize_timing_markers(timing_markers),
        "request_metadata": sanitize_request_metadata(request_metadata),
    }
    try:
        append_tracking_vlm_attempt_diagnostic_record(payload)
    except Exception:
        return
