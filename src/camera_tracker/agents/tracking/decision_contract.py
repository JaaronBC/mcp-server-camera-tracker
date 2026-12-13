from __future__ import annotations

import json

from typing import Any

from camera_tracker.core.contracts import DetectionCandidate, VisualAssociationProposal
from .tools.capabilities import (
    TRACKING_ACTION_REQUEST_ADDITIONAL_TRACKING_EVIDENCE,
    TRACKING_ACTION_REQUEST_IDENTITY_SNAPSHOT,
    TRACKING_DECISION_ACTIONS,
    TRACKING_DECISION_REQUEST_ACTIONS,
    TRACKING_DECISION_TOOL_ALLOWLIST,
    TRACKING_REQUEST_ACTION_TO_TOOL_NAME,
    TRACKING_TOOL_GET_IDENTITY_SNAPSHOT,
    TRACKING_TOOL_GET_TRACK_EVIDENCE_HISTORY,
)


def extract_json_object(raw_text: str) -> dict | None:
    text = raw_text.strip()
    if not text:
        return None

    if text.startswith("```"):
        parts = text.split("```")
        text = ""
        for part in parts:
            candidate = part.strip()
            if candidate.startswith("json"):
                candidate = candidate[4:].strip()
            if candidate.startswith("{") and candidate.endswith("}"):
                text = candidate
                break
        if not text:
            return None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    if isinstance(payload, dict):
        return payload
    return None


def nonempty_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized if normalized else None


def runtime_fallback_investigation_id(
    *,
    request_correlation_id: str | None,
    follow_up_context: dict[str, Any] | None,
    detections: list[DetectionCandidate] | None,
) -> str | None:
    if isinstance(follow_up_context, dict):
        follow_up_investigation_id = nonempty_str(follow_up_context.get("investigation_id"))
        if follow_up_investigation_id is not None:
            return follow_up_investigation_id

    if request_correlation_id is None:
        return None

    first_detection_id: str | None = None
    if isinstance(detections, list) and detections:
        detection_id = getattr(detections[0], "detection_id", None)
        if isinstance(detection_id, str):
            first_detection_id = detection_id.strip() or None

    if first_detection_id is not None:
        return f"inv-{request_correlation_id}-{first_detection_id}"
    return f"inv-{request_correlation_id}"


def runtime_fallback_request_id(
    *,
    request_correlation_id: str | None,
    investigation_id: str | None,
    action: str | None,
    follow_up_context: dict[str, Any] | None,
) -> str | None:
    if isinstance(follow_up_context, dict):
        follow_up_request_id = nonempty_str(follow_up_context.get("request_id"))
        if follow_up_request_id is not None:
            return follow_up_request_id

    if request_correlation_id is None:
        return None

    normalized_action = action if isinstance(action, str) and action.strip() else "request"
    normalized_investigation = (
        investigation_id if isinstance(investigation_id, str) and investigation_id.strip() else "unknown"
    )
    return f"req-{request_correlation_id}-{normalized_action}-{normalized_investigation}"


def _normalize_uncertainty_for_decision(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if normalized:
            return [normalized]
    return value


def _inferred_tool_name_for_action(action: str | None) -> str | None:
    if action is None:
        return None
    return TRACKING_REQUEST_ACTION_TO_TOOL_NAME.get(action)


def _collect_semantic_selector(decision: dict[str, Any], key: str) -> Any:
    value = decision.get(key)
    if value is not None:
        return value
    target = decision.get("target")
    if isinstance(target, dict):
        return target.get(key)
    return None


def _has_semantic_selector(decision: dict[str, Any], key: str) -> bool:
    if key in decision:
        return True
    target = decision.get("target")
    if isinstance(target, dict):
        return key in target
    return False


def _collect_semantic_optional_bounds(decision: dict[str, Any], allowed_keys: set[str]) -> dict[str, Any]:
    arguments: dict[str, Any] = {}

    evidence_bounds = decision.get("evidence_bounds")
    if isinstance(evidence_bounds, dict):
        for key, value in evidence_bounds.items():
            if isinstance(key, str):
                arguments[key] = value

    for key in allowed_keys:
        if key in decision:
            arguments[key] = decision.get(key)

    return arguments


def _build_semantic_tool_arguments(
    action: str | None,
    decision: dict[str, Any],
    *,
    fallback_track_id: str | None = None,
) -> dict[str, Any] | None:
    if action == "request_identity_snapshot":
        arguments: dict[str, Any] = {}

        app_identity_id = _collect_semantic_selector(decision, "app_identity_id")
        detection_reference = _collect_semantic_selector(decision, "detection_reference")
        if app_identity_id is not None:
            arguments["app_identity_id"] = app_identity_id
        if detection_reference is not None:
            arguments["detection_reference"] = detection_reference

        target = decision.get("target")
        if isinstance(target, dict):
            for key, value in target.items():
                if not isinstance(key, str):
                    continue
                if key in {"app_identity_id", "detection_reference"}:
                    continue
                arguments[key] = value

        arguments.update(
            _collect_semantic_optional_bounds(
                decision,
                {
                    "include_history",
                    "max_history_entries",
                    "max_candidates",
                    "min_source_generation",
                    "min_source_version",
                    "stale_after_seconds",
                    "investigation_id",
                    "correlation_id",
                },
            )
        )
        return arguments

    if action == "request_additional_tracking_evidence":
        arguments = {}
        if _has_semantic_selector(decision, "track_id"):
            arguments["track_id"] = _collect_semantic_selector(decision, "track_id")
        elif fallback_track_id is not None:
            arguments["track_id"] = fallback_track_id

        target = decision.get("target")
        if isinstance(target, dict):
            for key, value in target.items():
                if not isinstance(key, str):
                    continue
                if key == "track_id":
                    continue
                arguments[key] = value

        arguments.update(
            _collect_semantic_optional_bounds(
                decision,
                {
                    "max_messages",
                    "max_history_records",
                    "max_scan_records",
                    "now_timestamp",
                    "investigation_id",
                    "correlation_id",
                },
            )
        )
        return arguments

    return None


def normalize_compact_response_payload(
    parsed: dict[str, Any],
    *,
    request_correlation_id: str | None,
    follow_up_context: dict[str, Any] | None,
    detections: list[DetectionCandidate] | None,
) -> dict[str, Any]:
    if not isinstance(parsed, dict):
        return parsed

    available_track_ids = {
        candidate
        for candidate in (
            nonempty_str(getattr(detection, "yolo_track_id", None))
            for detection in (detections or [])
        )
        if candidate is not None
    }
    available_detection_references = {
        candidate
        for candidate in (
            nonempty_str(getattr(detection, "detection_reference", None))
            for detection in (detections or [])
        )
        if candidate is not None
    }
    available_app_identity_ids = {
        candidate
        for candidate in (
            nonempty_str(getattr(detection, "app_identity_id", None))
            for detection in (detections or [])
        )
        if candidate is not None
    }
    trusted_context_track_ids = set(available_track_ids)
    if isinstance(follow_up_context, dict):
        follow_up_track_id = nonempty_str(follow_up_context.get("track_id"))
        if follow_up_track_id is not None:
            trusted_context_track_ids.add(follow_up_track_id)
        mcp_result = follow_up_context.get("mcp_result")
        if isinstance(mcp_result, dict):
            mcp_track_id = nonempty_str(mcp_result.get("track_id"))
            if mcp_track_id is not None:
                trusted_context_track_ids.add(mcp_track_id)

    fallback_track_id = next(iter(trusted_context_track_ids)) if len(trusted_context_track_ids) == 1 else None

    if isinstance(parsed.get("decision"), dict):
        output = dict(parsed)
        decision = dict(parsed.get("decision"))
        trusted_follow_up_investigation_id = (
            nonempty_str(follow_up_context.get("investigation_id"))
            if isinstance(follow_up_context, dict)
            else None
        )
        trusted_follow_up_request_id = (
            nonempty_str(follow_up_context.get("request_id"))
            if isinstance(follow_up_context, dict)
            else None
        )

        if trusted_follow_up_investigation_id is not None:
            decision["investigation_id"] = trusted_follow_up_investigation_id
        else:
            action = nonempty_str(decision.get("action"))
            if nonempty_str(decision.get("investigation_id")) is None and action in {
                "request_identity_snapshot",
                "request_additional_tracking_evidence",
            }:
                fallback_investigation_id = runtime_fallback_investigation_id(
                    request_correlation_id=request_correlation_id,
                    follow_up_context=follow_up_context,
                    detections=detections,
                )
                if fallback_investigation_id is not None:
                    decision["investigation_id"] = fallback_investigation_id
        if nonempty_str(decision.get("correlation_id")) is None and request_correlation_id is not None:
            decision["correlation_id"] = request_correlation_id

        decision_uncertainty = _normalize_uncertainty_for_decision(decision.get("uncertainty"))
        if decision_uncertainty is not None:
            decision["uncertainty"] = decision_uncertainty

        raw_evidence_references = decision.get("evidence_references")
        if raw_evidence_references is not None:
            if isinstance(raw_evidence_references, dict):
                normalized_evidence_references: dict[str, str] = {}
                for key in ("frame_reference", "detection_reference", "tracking_message_id"):
                    normalized_value = nonempty_str(raw_evidence_references.get(key))
                    if normalized_value is not None:
                        normalized_evidence_references[key] = normalized_value
                if normalized_evidence_references:
                    decision["evidence_references"] = normalized_evidence_references
                else:
                    decision.pop("evidence_references", None)
            else:
                decision.pop("evidence_references", None)

        tool_requests = decision.get("tool_requests")
        if isinstance(tool_requests, list) and tool_requests:
            action = nonempty_str(decision.get("action"))
            inferred_tool_name = _inferred_tool_name_for_action(action)
            runtime_investigation_id = nonempty_str(decision.get("investigation_id"))
            fallback_request_id = runtime_fallback_request_id(
                request_correlation_id=request_correlation_id,
                investigation_id=runtime_investigation_id,
                action=action,
                follow_up_context=follow_up_context,
            )
            normalized_requests: list[Any] = []
            for item in tool_requests:
                if not isinstance(item, dict):
                    normalized_requests.append(item)
                    continue

                explicit_tool_name = nonempty_str(item.get("tool_name"))
                compact_tool_name = nonempty_str(item.get("tool")) or nonempty_str(item.get("name"))
                supplied_tool_name = explicit_tool_name or compact_tool_name
                if inferred_tool_name is not None:
                    if supplied_tool_name is not None and supplied_tool_name != inferred_tool_name:
                        tool_name = supplied_tool_name
                    else:
                        tool_name = inferred_tool_name
                else:
                    tool_name = supplied_tool_name

                arguments = item.get("arguments")
                if not isinstance(arguments, dict):
                    arguments = item.get("tool_arguments")
                if not isinstance(arguments, dict):
                    arguments = item.get("args")
                if not isinstance(arguments, dict):
                    arguments = item.get("parameters")

                normalized_requests.append(
                    {
                        "request_id": (
                            nonempty_str(item.get("request_id"))
                            or nonempty_str(item.get("id"))
                            or nonempty_str(item.get("requestId"))
                            or trusted_follow_up_request_id
                            or fallback_request_id
                        ),
                        "tool_name": tool_name,
                        "arguments": arguments,
                    }
                )

            decision["tool_requests"] = normalized_requests
        else:
            action = nonempty_str(decision.get("action"))
            inferred_tool_name = _inferred_tool_name_for_action(action)
            semantic_arguments = _build_semantic_tool_arguments(
                action,
                decision,
                fallback_track_id=fallback_track_id,
            )
            explicit_semantic_tool_name = (
                nonempty_str(decision.get("tool_name"))
                or nonempty_str(decision.get("tool"))
                or nonempty_str(decision.get("name"))
            )

            if action in TRACKING_DECISION_REQUEST_ACTIONS and (
                isinstance(semantic_arguments, dict) or explicit_semantic_tool_name is not None
            ):
                runtime_investigation_id = nonempty_str(decision.get("investigation_id"))
                fallback_request_id = runtime_fallback_request_id(
                    request_correlation_id=request_correlation_id,
                    investigation_id=runtime_investigation_id,
                    action=action,
                    follow_up_context=follow_up_context,
                )
                if inferred_tool_name is not None:
                    if explicit_semantic_tool_name is not None and explicit_semantic_tool_name != inferred_tool_name:
                        normalized_tool_name = explicit_semantic_tool_name
                    else:
                        normalized_tool_name = inferred_tool_name
                else:
                    normalized_tool_name = explicit_semantic_tool_name

                decision["tool_requests"] = [
                    {
                        "request_id": trusted_follow_up_request_id or fallback_request_id,
                        "tool_name": normalized_tool_name,
                        "arguments": semantic_arguments,
                    }
                ]

        output["decision"] = decision
        return output

    action = nonempty_str(parsed.get("action"))
    if action is None:
        return parsed

    output: dict[str, Any] = {
        "proposals": parsed.get("proposals") if isinstance(parsed.get("proposals"), list) else [],
        "uncertainty_flags": parsed.get("uncertainty_flags") if isinstance(parsed.get("uncertainty_flags"), list) else [],
        "supporting_evidence": parsed.get("supporting_evidence") if isinstance(parsed.get("supporting_evidence"), list) else [],
    }

    if not output["uncertainty_flags"] and isinstance(parsed.get("uncertainty"), list):
        output["uncertainty_flags"] = parsed.get("uncertainty")
    if not output["supporting_evidence"] and isinstance(parsed.get("evidence"), list):
        output["supporting_evidence"] = parsed.get("evidence")

    if not output["proposals"] and isinstance(parsed.get("proposal"), dict):
        output["proposals"] = [parsed.get("proposal")]

    decision: dict[str, Any] = {
        "action": action,
    }

    for key in (
        "investigation_id",
        "correlation_id",
        "reason",
        "uncertainty",
        "evidence_references",
        "provenance",
        "snapshot_constraints",
    ):
        if key in parsed:
            decision[key] = parsed.get(key)

    if nonempty_str(decision.get("correlation_id")) is None and request_correlation_id is not None:
        decision["correlation_id"] = request_correlation_id

    decision_uncertainty = _normalize_uncertainty_for_decision(decision.get("uncertainty"))
    if decision_uncertainty is not None:
        decision["uncertainty"] = decision_uncertainty

    raw_evidence_references = decision.get("evidence_references")
    if raw_evidence_references is not None:
        if isinstance(raw_evidence_references, dict):
            normalized_evidence_references: dict[str, str] = {}
            for key in ("frame_reference", "detection_reference", "tracking_message_id"):
                normalized_value = nonempty_str(raw_evidence_references.get(key))
                if normalized_value is not None:
                    normalized_evidence_references[key] = normalized_value
            if normalized_evidence_references:
                decision["evidence_references"] = normalized_evidence_references
            else:
                decision.pop("evidence_references", None)
        else:
            decision.pop("evidence_references", None)

    trusted_follow_up_investigation_id = (
        nonempty_str(follow_up_context.get("investigation_id"))
        if isinstance(follow_up_context, dict)
        else None
    )
    if trusted_follow_up_investigation_id is not None:
        decision["investigation_id"] = trusted_follow_up_investigation_id
    elif nonempty_str(decision.get("investigation_id")) is None and action in TRACKING_DECISION_REQUEST_ACTIONS:
        fallback_investigation_id = runtime_fallback_investigation_id(
            request_correlation_id=request_correlation_id,
            follow_up_context=follow_up_context,
            detections=detections,
        )
        if fallback_investigation_id is not None:
            decision["investigation_id"] = fallback_investigation_id

    tool_request = parsed.get("tool_request")
    if not isinstance(tool_request, dict):
        maybe_name = parsed.get("tool_name")
        if maybe_name is None:
            maybe_name = parsed.get("tool")
        if maybe_name is None:
            maybe_name = parsed.get("name")
        maybe_args = parsed.get("tool_arguments")
        if maybe_args is None:
            maybe_args = parsed.get("args")
        if maybe_args is None:
            maybe_args = parsed.get("parameters")
        maybe_request_id = parsed.get("request_id")
        if maybe_request_id is None:
            maybe_request_id = parsed.get("id")
        if maybe_request_id is None:
            maybe_request_id = parsed.get("requestId")
        if maybe_name is not None or maybe_args is not None or maybe_request_id is not None:
            tool_request = {
                "request_id": maybe_request_id,
                "tool_name": maybe_name,
                "arguments": maybe_args,
            }

    if isinstance(tool_request, dict):
        tool_name = nonempty_str(tool_request.get("tool_name"))
        if tool_name is None:
            tool_name = nonempty_str(tool_request.get("tool")) or nonempty_str(tool_request.get("name"))
        inferred_tool_name = _inferred_tool_name_for_action(action)
        if inferred_tool_name is not None:
            if tool_name is not None and tool_name != inferred_tool_name:
                pass
            else:
                tool_name = inferred_tool_name
        elif tool_name is None:
            tool_name = inferred_tool_name

        runtime_investigation_id = nonempty_str(decision.get("investigation_id"))
        fallback_request_id = runtime_fallback_request_id(
            request_correlation_id=request_correlation_id,
            investigation_id=runtime_investigation_id,
            action=action,
            follow_up_context=follow_up_context,
        )
        trusted_follow_up_request_id = (
            nonempty_str(follow_up_context.get("request_id"))
            if isinstance(follow_up_context, dict)
            else None
        )

        arguments = tool_request.get("arguments")
        if not isinstance(arguments, dict):
            arguments = tool_request.get("tool_arguments")
        if not isinstance(arguments, dict):
            arguments = tool_request.get("args")
        if not isinstance(arguments, dict):
            arguments = tool_request.get("parameters")
        if not isinstance(arguments, dict):
            semantic_arguments = _build_semantic_tool_arguments(
                action,
                parsed,
                fallback_track_id=fallback_track_id,
            )
            if isinstance(semantic_arguments, dict):
                arguments = semantic_arguments

        decision["tool_requests"] = [
            {
                "request_id": (
                    nonempty_str(tool_request.get("request_id"))
                    or nonempty_str(tool_request.get("id"))
                    or nonempty_str(tool_request.get("requestId"))
                    or trusted_follow_up_request_id
                    or fallback_request_id
                ),
                "tool_name": tool_name,
                "arguments": arguments,
            }
        ]
    elif action in TRACKING_DECISION_REQUEST_ACTIONS:
        semantic_arguments = _build_semantic_tool_arguments(
            action,
            parsed,
            fallback_track_id=fallback_track_id,
        )
        explicit_semantic_tool_name = (
            nonempty_str(parsed.get("tool_name"))
            or nonempty_str(parsed.get("tool"))
            or nonempty_str(parsed.get("name"))
        )
        inferred_tool_name = _inferred_tool_name_for_action(action)
        runtime_investigation_id = nonempty_str(decision.get("investigation_id"))
        fallback_request_id = runtime_fallback_request_id(
            request_correlation_id=request_correlation_id,
            investigation_id=runtime_investigation_id,
            action=action,
            follow_up_context=follow_up_context,
        )
        trusted_follow_up_request_id = (
            nonempty_str(follow_up_context.get("request_id"))
            if isinstance(follow_up_context, dict)
            else None
        )

        if inferred_tool_name is not None:
            if explicit_semantic_tool_name is not None and explicit_semantic_tool_name != inferred_tool_name:
                normalized_tool_name = explicit_semantic_tool_name
            else:
                normalized_tool_name = inferred_tool_name
        else:
            normalized_tool_name = explicit_semantic_tool_name

        if isinstance(semantic_arguments, dict) or normalized_tool_name is not None:
            decision["tool_requests"] = [
                {
                    "request_id": trusted_follow_up_request_id or fallback_request_id,
                    "tool_name": normalized_tool_name,
                    "arguments": semantic_arguments,
                }
            ]

    output["decision"] = decision
    return output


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
    unknown = sorted(key for key in arguments.keys() if key not in allowed_keys)
    if unknown:
        errors.append("decision_identity_snapshot_unknown_arguments")

    app_identity_id = nonempty_str(arguments.get("app_identity_id"))
    detection_reference = nonempty_str(arguments.get("detection_reference"))
    if int(app_identity_id is not None) + int(detection_reference is not None) != 1:
        errors.append("decision_identity_snapshot_selector_required")

    include_history = arguments.get("include_history")
    if include_history is not None and not isinstance(include_history, bool):
        errors.append("decision_identity_snapshot_include_history_invalid")

    for key in ("max_history_entries", "max_candidates"):
        value = arguments.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or value <= 0:
            errors.append(f"decision_identity_snapshot_{key}_invalid")

    for key in ("min_source_generation", "min_source_version"):
        value = arguments.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or value < 0:
            errors.append(f"decision_identity_snapshot_{key}_invalid")

    stale_after_seconds = arguments.get("stale_after_seconds")
    if stale_after_seconds is not None:
        if not isinstance(stale_after_seconds, (int, float)) or float(stale_after_seconds) <= 0:
            errors.append("decision_identity_snapshot_stale_after_seconds_invalid")

    for key in ("investigation_id", "correlation_id"):
        value = arguments.get(key)
        if value is None:
            continue
        if nonempty_str(value) is None:
            errors.append(f"decision_identity_snapshot_{key}_invalid")

    return errors


def _validate_track_evidence_history_arguments(arguments: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    allowed_keys = {
        "track_id",
        "max_messages",
        "max_history_records",
        "max_scan_records",
        "now_timestamp",
        "investigation_id",
        "correlation_id",
    }
    unknown = sorted(key for key in arguments.keys() if key not in allowed_keys)
    if unknown:
        errors.append("decision_track_history_unknown_arguments")

    if nonempty_str(arguments.get("track_id")) is None:
        errors.append("decision_track_history_track_id_required")

    for key in ("max_messages", "max_history_records", "max_scan_records"):
        value = arguments.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or value <= 0:
            errors.append(f"decision_track_history_{key}_invalid")

    now_timestamp = arguments.get("now_timestamp")
    if now_timestamp is not None and not isinstance(now_timestamp, (int, float)):
        errors.append("decision_track_history_now_timestamp_invalid")

    for key in ("investigation_id", "correlation_id"):
        value = arguments.get(key)
        if value is None:
            continue
        if nonempty_str(value) is None:
            errors.append(f"decision_track_history_{key}_invalid")

    return errors


def validate_tracking_decision_payload(payload: Any) -> tuple[dict[str, Any] | None, list[str]]:
    if payload is None:
        return None, []
    if not isinstance(payload, dict):
        return None, ["decision_payload_not_object"]

    errors: list[str] = []
    action = nonempty_str(payload.get("action"))
    if action is None or action not in TRACKING_DECISION_ACTIONS:
        errors.append("decision_action_invalid")

    reason = nonempty_str(payload.get("reason"))
    if action == "inconclusive" and reason is None:
        errors.append("decision_inconclusive_reason_required")

    investigation_id = nonempty_str(payload.get("investigation_id"))
    correlation_id = nonempty_str(payload.get("correlation_id"))
    if payload.get("correlation_id") is not None and correlation_id is None:
        errors.append("decision_correlation_id_invalid")

    uncertainty = payload.get("uncertainty")
    if uncertainty is not None:
        if not isinstance(uncertainty, list) or any(not isinstance(item, str) or not item.strip() for item in uncertainty):
            errors.append("decision_uncertainty_invalid")

    evidence_references = payload.get("evidence_references")
    if evidence_references is not None:
        if not isinstance(evidence_references, dict):
            errors.append("decision_evidence_references_invalid")
        else:
            for key in ("frame_reference", "detection_reference", "tracking_message_id"):
                value = evidence_references.get(key)
                if value is not None and nonempty_str(value) is None:
                    errors.append(f"decision_{key}_invalid")

    provenance = payload.get("provenance")
    if provenance is not None:
        if not isinstance(provenance, dict):
            errors.append("decision_provenance_invalid")
        else:
            for key, value in provenance.items():
                if nonempty_str(key) is None:
                    errors.append("decision_provenance_key_invalid")
                    break
                if not isinstance(value, (str, int, float, bool)) and value is not None:
                    errors.append("decision_provenance_value_invalid")
                    break

    snapshot_constraints = payload.get("snapshot_constraints")
    if snapshot_constraints is not None:
        if not isinstance(snapshot_constraints, dict):
            errors.append("decision_snapshot_constraints_invalid")
        else:
            min_generation = snapshot_constraints.get("min_source_generation")
            if min_generation is not None and (not isinstance(min_generation, int) or min_generation < 0):
                errors.append("decision_min_source_generation_invalid")
            min_version = snapshot_constraints.get("min_source_version")
            if min_version is not None and (not isinstance(min_version, int) or min_version < 0):
                errors.append("decision_min_source_version_invalid")

    tool_requests = payload.get("tool_requests")
    if tool_requests is None:
        tool_requests = []
    if not isinstance(tool_requests, list):
        errors.append("decision_tool_requests_invalid")
        tool_requests = []
    if len(tool_requests) > 1:
        errors.append("decision_tool_requests_exceeds_max")

    if action in TRACKING_DECISION_REQUEST_ACTIONS:
        if len(tool_requests) != 1:
            errors.append("decision_tool_request_required")
        if investigation_id is None:
            errors.append("decision_investigation_id_required")

    for tool_request in tool_requests:
        if not isinstance(tool_request, dict):
            errors.append("decision_tool_request_invalid")
            continue

        if nonempty_str(tool_request.get("request_id")) is None:
            errors.append("decision_tool_request_id_required")

        tool_name = nonempty_str(tool_request.get("tool_name"))
        if tool_name is None:
            errors.append("decision_tool_name_required")
            continue
        if tool_name not in TRACKING_DECISION_TOOL_ALLOWLIST:
            errors.append("decision_tool_name_not_allowed")
            continue

        arguments = tool_request.get("arguments")
        if not isinstance(arguments, dict):
            errors.append("decision_tool_arguments_invalid")
            continue

        expected_tool_name = TRACKING_REQUEST_ACTION_TO_TOOL_NAME.get(action) if action is not None else None
        if expected_tool_name is not None and tool_name != expected_tool_name:
            errors.append("decision_tool_action_mismatch")

        if tool_name == TRACKING_TOOL_GET_IDENTITY_SNAPSHOT:
            errors.extend(_validate_identity_snapshot_arguments(arguments))
        elif tool_name == TRACKING_TOOL_GET_TRACK_EVIDENCE_HISTORY:
            errors.extend(_validate_track_evidence_history_arguments(arguments))

    if action in {"propose_identity_association", "inconclusive"} and len(tool_requests) > 0:
        errors.append("decision_tool_requests_not_allowed_for_action")

    if errors:
        return None, sorted(set(errors))

    return payload, []


def validate_decision_evidence_references_against_context_with_details(
    decision_payload: dict[str, Any],
    *,
    follow_up_context: dict[str, Any] | None,
    frame_reference: str | None,
    detections: list[DetectionCandidate] | None,
) -> tuple[list[str], dict[str, Any] | None]:
    evidence_references = decision_payload.get("evidence_references")
    if not isinstance(evidence_references, dict):
        return [], None

    trusted_references = (
        follow_up_context.get("evidence_references")
        if isinstance(follow_up_context, dict)
        else None
    )
    if not isinstance(trusted_references, dict):
        trusted_references = {}

    allowed_values: dict[str, set[str]] = {
        "frame_reference": set(),
        "detection_reference": set(),
        "tracking_message_id": set(),
    }

    direct_frame_reference = nonempty_str(frame_reference)
    if direct_frame_reference is not None:
        allowed_values["frame_reference"].add(direct_frame_reference)

    for key in ("frame_reference", "detection_reference", "tracking_message_id"):
        trusted_value = nonempty_str(trusted_references.get(key))
        if trusted_value is not None:
            allowed_values[key].add(trusted_value)

    if isinstance(detections, list):
        for detection in detections:
            if not isinstance(detection, DetectionCandidate):
                continue
            detection_reference = nonempty_str(getattr(detection, "detection_reference", None))
            if detection_reference is not None:
                allowed_values["detection_reference"].add(detection_reference)

    removed_reference_values: set[str] = set()

    def _collect_removed(values: Any) -> None:
        if isinstance(values, list):
            for item in values:
                normalized = nonempty_str(item)
                if normalized is not None:
                    removed_reference_values.add(normalized)

    if isinstance(follow_up_context, dict):
        _collect_removed(follow_up_context.get("removed_evidence_references"))
        mcp_result = follow_up_context.get("mcp_result")
        if isinstance(mcp_result, dict):
            _collect_removed(mcp_result.get("removed_evidence_references"))

    errors: list[str] = []
    rejected_fields: set[str] = set()
    provided_values: dict[str, str] = {}
    for key in ("frame_reference", "detection_reference", "tracking_message_id"):
        provided_value = nonempty_str(evidence_references.get(key))
        if provided_value is None:
            continue
        provided_values[key] = provided_value

        if provided_value in removed_reference_values:
            errors.append("decision_evidence_reference_removed")
            rejected_fields.add(key)

        candidates = allowed_values.get(key, set())
        if candidates and provided_value not in candidates:
            errors.append("decision_evidence_reference_unknown")
            rejected_fields.add(key)

    context: dict[str, Any] = {
        "provided": provided_values,
        "allowed": {
            key: sorted(values)
            for key, values in allowed_values.items()
            if isinstance(values, set) and values
        },
        "removed": sorted(removed_reference_values),
        "rejected_fields": sorted(rejected_fields),
    }

    return sorted(set(errors)), context


def validate_decision_evidence_references_against_context(
    decision_payload: dict[str, Any],
    *,
    follow_up_context: dict[str, Any] | None,
    frame_reference: str | None,
    detections: list[DetectionCandidate] | None,
) -> list[str]:
    errors, _ = validate_decision_evidence_references_against_context_with_details(
        decision_payload,
        follow_up_context=follow_up_context,
        frame_reference=frame_reference,
        detections=detections,
    )
    return errors


def is_actionable_proposal(item: Any) -> bool:
    if not isinstance(item, dict):
        return False

    proposed_track_id = item.get("proposed_track_id")
    if isinstance(proposed_track_id, str) and proposed_track_id.strip():
        return True

    proposed_app_identity_id = item.get("proposed_app_identity_id")
    if isinstance(proposed_app_identity_id, str) and proposed_app_identity_id.strip():
        return True

    return False


def decision_disallows_actionable_proposals(decision_payload: dict[str, Any], raw_proposals: list[Any]) -> bool:
    action = nonempty_str(decision_payload.get("action"))
    if action not in {
        TRACKING_ACTION_REQUEST_IDENTITY_SNAPSHOT,
        TRACKING_ACTION_REQUEST_ADDITIONAL_TRACKING_EVIDENCE,
        "inconclusive",
    }:
        return False
    return any(is_actionable_proposal(item) for item in raw_proposals)


def normalize_proposal(
    payload: dict,
    *,
    detection_by_id: dict[str, DetectionCandidate],
    identity_evidence_by_detection_id: dict[str, dict[str, object]] | None = None,
    evidence_snapshot_generation: int | None = None,
    evidence_snapshot_version: int | None = None,
    evidence_snapshot_available: bool | None = None,
    eligible_identity_ids: set[str] | None = None,
) -> VisualAssociationProposal | None:
    detection_id = payload.get("detection_id")
    if not isinstance(detection_id, str):
        return None

    detection = detection_by_id.get(detection_id)

    proposed_track_id = payload.get("proposed_track_id")
    if proposed_track_id is not None and not isinstance(proposed_track_id, str):
        proposed_track_id = None

    association_confidence = payload.get("association_confidence")
    if not isinstance(association_confidence, (int, float)):
        association_confidence = None

    occlusion_likelihood = payload.get("occlusion_likelihood")
    if not isinstance(occlusion_likelihood, (int, float)):
        occlusion_likelihood = None

    id_switch_risk = payload.get("id_switch_risk")
    if not isinstance(id_switch_risk, (int, float)):
        id_switch_risk = None

    uncertainties = payload.get("uncertainties")
    if not isinstance(uncertainties, list):
        uncertainties = []

    supporting_evidence = payload.get("supporting_evidence")
    if not isinstance(supporting_evidence, list):
        supporting_evidence = []

    detection_reference = payload.get("detection_reference")
    if not isinstance(detection_reference, str) or not detection_reference.strip():
        if detection is not None and isinstance(detection.detection_reference, str):
            detection_reference = detection.detection_reference
        else:
            detection_reference = None

    proposed_app_identity_id = payload.get("proposed_app_identity_id")
    if not isinstance(proposed_app_identity_id, str) or not proposed_app_identity_id.strip():
        proposed_app_identity_id = None

    rejected_app_identity_ids = payload.get("rejected_app_identity_ids")
    if not isinstance(rejected_app_identity_ids, list):
        rejected_app_identity_ids = []

    identity_evidence_refs = payload.get("identity_evidence_refs")
    if not isinstance(identity_evidence_refs, list):
        identity_evidence_refs = []

    identity_snapshot_generation = payload.get("identity_snapshot_generation")
    if not isinstance(identity_snapshot_generation, int):
        identity_snapshot_generation = None

    identity_snapshot_version = payload.get("identity_snapshot_version")
    if not isinstance(identity_snapshot_version, int):
        identity_snapshot_version = None

    identity_resolution_status = payload.get("identity_resolution_status")
    if not isinstance(identity_resolution_status, str) or not identity_resolution_status.strip():
        identity_resolution_status = None
    else:
        identity_resolution_status = identity_resolution_status.strip()

    identity_evidence_usable = False
    candidate_lookup_state: str | None = None
    detection_binding_valid = True
    candidate_ids: set[str] = set()

    if identity_evidence_by_detection_id is not None:
        identity_entry = identity_evidence_by_detection_id.get(detection_id)
        if isinstance(identity_entry, dict):
            identity_evidence_usable = bool(identity_entry.get("evidence_usable", False))
        lookup_payload = (
            identity_entry.get("lookup")
            if isinstance(identity_entry, dict)
            else None
        )
        if isinstance(lookup_payload, dict):
            state_value = lookup_payload.get("candidate_lookup_state")
            if isinstance(state_value, str) and state_value.strip():
                candidate_lookup_state = state_value.strip()

            candidates = lookup_payload.get("candidates")
            if isinstance(candidates, list):
                for item in candidates:
                    if not isinstance(item, dict):
                        continue
                    app_identity_id = item.get("app_identity_id")
                    if isinstance(app_identity_id, str) and app_identity_id.strip():
                        candidate_ids.add(app_identity_id)

            resolved_detection_reference = lookup_payload.get("resolved_detection_reference")
            if (
                isinstance(detection_reference, str)
                and detection_reference.strip()
                and isinstance(resolved_detection_reference, str)
                and resolved_detection_reference.strip()
                and detection_reference != resolved_detection_reference
            ):
                uncertainties.append("identity_claim_detection_reference_mismatch")
                identity_resolution_status = "unresolved_detection_reference_mismatch"
                detection_binding_valid = False

        if proposed_app_identity_id is not None:
            if evidence_snapshot_available is False:
                uncertainties.append("identity_claim_without_usable_evidence")
                proposed_app_identity_id = None
                identity_resolution_status = "unresolved_identity_evidence_unusable"
            elif (
                isinstance(eligible_identity_ids, set)
                and eligible_identity_ids
                and proposed_app_identity_id not in eligible_identity_ids
            ):
                uncertainties.append("identity_claim_unknown_app_identity_id")
                proposed_app_identity_id = None
                identity_resolution_status = "unresolved_unknown_app_identity_id"
            if candidate_lookup_state == "found":
                if proposed_app_identity_id not in candidate_ids:
                    uncertainties.append("identity_claim_unknown_app_identity_id")
                    proposed_app_identity_id = None
                    identity_resolution_status = "unresolved_unknown_app_identity_id"
            elif candidate_lookup_state is not None:
                uncertainties.append("identity_claim_lookup_state_invalid")
                proposed_app_identity_id = None
                identity_resolution_status = "unresolved_identity_evidence_unusable"
    elif proposed_app_identity_id is not None:
        uncertainties.append("identity_claim_without_usable_evidence")
        proposed_app_identity_id = None
        identity_resolution_status = "unresolved_identity_evidence_unusable"

    generation_conflict = (
        isinstance(evidence_snapshot_generation, int)
        and isinstance(identity_snapshot_generation, int)
        and identity_snapshot_generation != evidence_snapshot_generation
    )
    version_conflict = (
        isinstance(evidence_snapshot_version, int)
        and isinstance(identity_snapshot_version, int)
        and identity_snapshot_version != evidence_snapshot_version
    )

    if generation_conflict:
        uncertainties.append("identity_claim_snapshot_generation_mismatch")
        identity_resolution_status = "unresolved_snapshot_mismatch"

    if version_conflict:
        uncertainties.append("identity_claim_snapshot_version_mismatch")
        identity_resolution_status = "unresolved_snapshot_mismatch"

    can_backfill_snapshot = (
        identity_evidence_usable
        and detection_binding_valid
        and not generation_conflict
        and not version_conflict
    )
    if can_backfill_snapshot:
        if identity_snapshot_generation is None and isinstance(evidence_snapshot_generation, int):
            identity_snapshot_generation = evidence_snapshot_generation
        if identity_snapshot_version is None and isinstance(evidence_snapshot_version, int):
            identity_snapshot_version = evidence_snapshot_version

    return VisualAssociationProposal(
        detection_id=detection_id,
        proposed_track_id=proposed_track_id,
        association_confidence=None if association_confidence is None else float(association_confidence),
        occlusion_likelihood=None if occlusion_likelihood is None else float(occlusion_likelihood),
        id_switch_risk=None if id_switch_risk is None else float(id_switch_risk),
        depth_conflict_flag=bool(payload.get("depth_conflict_flag", False)),
        position_conflict_flag=bool(payload.get("position_conflict_flag", False)),
        uncertainties=[str(value) for value in uncertainties],
        supporting_evidence=[str(value) for value in supporting_evidence],
        detection_reference=detection_reference,
        proposed_app_identity_id=proposed_app_identity_id,
        rejected_app_identity_ids=[str(value) for value in rejected_app_identity_ids if isinstance(value, str)],
        identity_evidence_refs=[str(value) for value in identity_evidence_refs if isinstance(value, str)],
        identity_snapshot_generation=identity_snapshot_generation,
        identity_snapshot_version=identity_snapshot_version,
        identity_resolution_status=identity_resolution_status,
    )
