"""Observation MCP tools for tracking-evidence retrieval and visual verification."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from camera_tracker.core.config import resolve_captures_dir, resolve_project_root
from camera_tracker.mcp.registry import mcp
from ..agent_observation import (
    DEFAULT_OBSERVATION_VISUAL_TIMEOUT_SECONDS,
    OBSERVATION_VISUAL_TIMEOUT_SECONDS_ENV,
    ObservationVisualVerificationError,
    ObservationVisualVerificationRequest,
    verify_tracking_evidence_for_observation,
)
from ..evidence_consumption import (
    ObservationEvidenceConsumptionError,
    ObservationEvidenceRequest,
    consume_tracking_evidence_by_message_id,
)

PROJECT_ROOT = resolve_project_root(Path(__file__))
CAPTURES_DIR = resolve_captures_dir(Path(__file__))
EVIDENCE_ROOT_DIR = CAPTURES_DIR / "tracking_evidence"
DEFAULT_VISUAL_VERIFICATION_TIMEOUT_SECONDS = DEFAULT_OBSERVATION_VISUAL_TIMEOUT_SECONDS
DEFAULT_VISUAL_VERIFICATION_RETRY_LIMIT = 0
VISUAL_VERIFICATION_TIMEOUT_ENV = OBSERVATION_VISUAL_TIMEOUT_SECONDS_ENV


def _resolve_visual_verification_timeout_seconds() -> float:
    raw = os.getenv(VISUAL_VERIFICATION_TIMEOUT_ENV)
    if raw is None:
        return DEFAULT_VISUAL_VERIFICATION_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_VISUAL_VERIFICATION_TIMEOUT_SECONDS
    if value <= 0:
        return DEFAULT_VISUAL_VERIFICATION_TIMEOUT_SECONDS
    return value


def _sanitize_details(payload: Any) -> Any:
    if isinstance(payload, dict):
        allowed_keys = {
            "upstream_code",
            "gate_errors",
            "missing_keys",
            "feature_flags",
            "model",
            "attempts",
            "retry_count",
            "latency_ms",
            "attempt_latency_ms",
            "configured_timeout_seconds",
            "exception_class",
            "timeout_source",
            "error_code",
            "message_id",
            "observation_id",
            "referenced_message_id",
            "validation",
        }
        sanitized: dict[str, Any] = {}
        for key, value in payload.items():
            normalized_key = str(key)
            if normalized_key not in allowed_keys:
                continue
            if normalized_key == "feature_flags" and isinstance(value, dict):
                sanitized[normalized_key] = {
                    str(flag): bool(enabled)
                    for flag, enabled in value.items()
                    if isinstance(flag, str)
                }
                continue
            sanitized[normalized_key] = _sanitize_details(value)
        return sanitized
    if isinstance(payload, list):
        return [_sanitize_details(item) for item in payload]
    if isinstance(payload, (str, int, float, bool)) or payload is None:
        return payload
    return str(payload)


def _safe_error_response(code: str, message: str, *, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "available": False,
        "error_code": code,
        "error": message,
        "details": _sanitize_details(details or {}),
    }


def _sanitize_reference_validation(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {
            "reference_results": [],
            "all_references_valid": False,
            "pending_count": 0,
            "expired_count": 0,
            "missing_count": 0,
            "no_substitution_policy": "strict_reference_only",
        }

    raw_results = payload.get("reference_results")
    sanitized_results: list[dict[str, Any]] = []
    if isinstance(raw_results, list):
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            result = item.get("result")
            status = result.get("status") if isinstance(result, dict) else None
            valid = bool(result.get("valid", False)) if isinstance(result, dict) else False
            sanitized_results.append(
                {
                    "reference": item.get("reference"),
                    "kind": item.get("kind"),
                    "result": {
                        "valid": valid,
                        "status": status,
                    },
                }
            )

    return {
        "reference_results": sanitized_results,
        "all_references_valid": bool(payload.get("all_references_valid", False)),
        "pending_count": int(payload.get("pending_count", 0)),
        "expired_count": int(payload.get("expired_count", 0)),
        "missing_count": int(payload.get("missing_count", 0)),
        "no_substitution_policy": str(payload.get("no_substitution_policy", "strict_reference_only")),
    }


@mcp.tool()
def get_tracking_visual_evidence(message_id: str) -> dict[str, Any]:
    try:
        package = consume_tracking_evidence_by_message_id(
            ObservationEvidenceRequest(
                message_id=message_id,
                require_visual_evidence=True,
            ),
            evidence_root_dir=EVIDENCE_ROOT_DIR,
        )
    except ObservationEvidenceConsumptionError as error:
        return _safe_error_response(
            "evidence_unavailable",
            "Unable to retrieve tracking visual evidence",
            details={
                "upstream_code": error.code,
                "gate_errors": (
                    error.details.get("gate_errors")
                    if isinstance(error.details, dict)
                    else None
                ),
                "message_id": message_id,
            },
        )

    image_evidence = package.image_evidence

    return {
        "available": True,
        "message_id": package.message_id,
        "track_id": package.envelope.track_id,
        "timestamp": package.envelope.timestamp,
        "frame_reference": package.envelope.frame_reference,
        "source_references": list(package.source_references),
        "preflight": {
            "preflight_passed": bool(package.preflight.get("preflight_passed", False)),
            "visual_evidence_inspectable": bool(package.preflight.get("visual_evidence_inspectable", False)),
            "gate_errors": list(package.preflight.get("gate_errors", [])),
            "evidence_reference_validation": _sanitize_reference_validation(
                package.preflight.get("evidence_reference_validation", {})
            ),
        },
        "measurement_provenance": package.measurement_provenance,
        "image_evidence": {
            "available": image_evidence is not None,
            "reference": (None if image_evidence is None else image_evidence.reference),
            "timestamp": (None if image_evidence is None else image_evidence.timestamp),
            "width": (None if image_evidence is None else image_evidence.width),
            "height": (None if image_evidence is None else image_evidence.height),
            "status": (None if image_evidence is None else image_evidence.status),
        },
        "bounded_history": [record.to_dict() for record in package.bounded_history],
    }


@mcp.tool()
def verify_tracking_visual_evidence(message_id: str) -> dict[str, Any]:
    selected_timeout_seconds = _resolve_visual_verification_timeout_seconds()
    try:
        result = verify_tracking_evidence_for_observation(
            ObservationVisualVerificationRequest(message_id=message_id),
            evidence_root_dir=EVIDENCE_ROOT_DIR,
            timeout_seconds=selected_timeout_seconds,
            retry_limit=DEFAULT_VISUAL_VERIFICATION_RETRY_LIMIT,
        )
    except ObservationVisualVerificationError as error:
        return _safe_error_response(
            error.code,
            "Visual verification failed",
            details=(error.details if isinstance(error.details, dict) else {}),
        )

    return {
        "available": True,
        "message_id": message_id,
        "envelope": result.envelope.to_dict(),
        "validation": result.validation,
        "llm_meta": {
            "status": result.llm_meta.get("status"),
            "model": result.llm_meta.get("model"),
            "latency_ms": result.llm_meta.get("latency_ms"),
            "error_code": result.llm_meta.get("error_code"),
            "attempts": result.llm_meta.get("attempts"),
            "retry_count": result.llm_meta.get("retry_count"),
        },
        "preflight": {
            "preflight_passed": bool(result.preflight.get("preflight_passed", False)),
            "visual_evidence_inspectable": bool(result.preflight.get("visual_evidence_inspectable", False)),
            "gate_errors": list(result.preflight.get("gate_errors", [])),
        },
        "measurement_provenance": result.measurement_provenance,
    }
