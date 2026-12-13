from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import AsyncOpenAI

from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    LLMVisualTrackingAgent,
)
from camera_tracker.agents.tracking import agent_tracking as tracking_agent_module
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.core.providers import tracking_vlm_provider


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"
DEFAULT_REVIEWS_DIR = REPO_ROOT / "docs" / "reviews"

PHASE_LIMITS = {
    "phase2_compatibility": 6,
    "phase3_structured_decision": 12,
    "phase4_visual_conditional": 12,
    "phase5_autonomy_followup": 10,
}
TOTAL_CALL_LIMIT = 40

PRICING_PER_MILLION = {
    "gpt-4.1-nano": {
        "input": 0.10,
        "output": 0.40,
    }
}

ONE_PIXEL_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AApMBgV5LiY8AAAAASUVORK5CYII="
)

STRICT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "proposals": {"type": "array", "items": {"type": "object"}},
        "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
        "supporting_evidence": {"type": "array", "items": {"type": "string"}},
        "decision": {"type": ["object", "null"]},
    },
    "required": ["proposals", "uncertainty_flags", "supporting_evidence"],
}


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    detections: list[DetectionCandidate]
    follow_up_context: dict[str, Any] | None
    expected_actions: tuple[str, ...]
    allows_proposal: bool
    track_family: str


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported JSON type: {type(value)}")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, default=_json_default) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = max(0.0, min(1.0, percentile)) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac


def _estimate_cost(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    pricing = PRICING_PER_MILLION.get(model)
    if pricing is None:
        return None
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    return ((prompt_tokens / 1_000_000.0) * pricing["input"]) + ((completion_tokens / 1_000_000.0) * pricing["output"])


def _extract_provider_debug(response: Any, error: Exception | None) -> dict[str, Any]:
    debug: dict[str, Any] = {
        "raw_assistant_response_text": None,
        "provider_finish_reason": None,
        "model_refusal": None,
        "provider_http_status": None,
        "provider_error_code": None,
        "provider_http_error": None,
    }
    if response is not None:
        choices = getattr(response, "choices", None)
        if isinstance(choices, list) and choices:
            first = choices[0]
            debug["provider_finish_reason"] = getattr(first, "finish_reason", None)
            message = getattr(first, "message", None)
            if message is not None:
                debug["raw_assistant_response_text"] = getattr(message, "content", None)
                debug["model_refusal"] = getattr(message, "refusal", None)
    if isinstance(error, Exception):
        status = getattr(error, "status_code", None)
        code = getattr(error, "code", None)
        body = getattr(error, "body", None)
        message = str(error)
        body_excerpt = None
        if body is not None:
            try:
                body_excerpt = json.dumps(body)[:1200]
            except Exception:
                body_excerpt = str(body)[:1200]
        debug["provider_http_status"] = status
        debug["provider_error_code"] = code
        debug["provider_http_error"] = {
            "exception_class": error.__class__.__name__,
            "http_status": status,
            "provider_error_code": code,
            "message": message,
            "body_excerpt": body_excerpt,
        }
    return debug


def _extract_assistant_text(content: Any) -> str | None:
    if isinstance(content, str):
        value = content.strip()
        return value if value else None
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    text_parts.append(text.strip())
        if text_parts:
            return "\n".join(text_parts)
    return None


def _evaluate_basic_text_probe(call_row: dict[str, Any]) -> bool:
    provider_completion = bool(call_row.get("provider", {}).get("completion") is True)
    extracted_text = call_row.get("raw_response", {}).get("assistant_text_extracted")
    return bool(provider_completion and isinstance(extracted_text, str) and extracted_text.strip())


def _extract_json_with_error(raw_text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, "empty_response"
    text = raw_text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "root_not_object"
    except Exception as exc:
        return None, str(exc)


def _build_detection(
    *,
    detection_id: str,
    track_id: str,
    timestamp: float,
    ground_x: float,
    ground_z: float,
    confidence: float,
    detection_reference: str,
) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id=detection_id,
        timestamp=timestamp,
        yolo_track_id=track_id,
        label="person",
        detection_confidence=confidence,
        pixel_bbox=BoundingBox(x1=10.0, y1=15.0, x2=65.0, y2=120.0),
        pixel_center_x=100.0,
        pixel_center_y=80.0,
        relative_depth=0.3,
        ground_x=ground_x,
        ground_z=ground_z,
        ground_coordinate_unit="meters",
        position_kind="calibrated_ground_plane",
        motion_history=[],
        detection_reference=detection_reference,
    )


def _build_scenarios() -> dict[str, ScenarioSpec]:
    now = time.time()
    return {
        "clear_detection": ScenarioSpec(
            name="clear_detection",
            detections=[
                _build_detection(
                    detection_id="det-clear-1",
                    track_id="track-100",
                    timestamp=now,
                    ground_x=1.2,
                    ground_z=2.1,
                    confidence=0.96,
                    detection_reference="fdet-clear-1-track-100",
                )
            ],
            follow_up_context=None,
            expected_actions=("propose_identity_association", "inconclusive"),
            allows_proposal=True,
            track_family="structured",
        ),
        "ambiguous_identity_candidates": ScenarioSpec(
            name="ambiguous_identity_candidates",
            detections=[
                _build_detection(
                    detection_id="det-amb-1",
                    track_id="track-201",
                    timestamp=now,
                    ground_x=1.0,
                    ground_z=2.0,
                    confidence=0.84,
                    detection_reference="fdet-amb-1-track-201",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-amb-identity",
                "request_id": "req-amb-identity",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-201",
                    "messages": [],
                    "history_records": [
                        {
                            "track_id": "track-201",
                            "observation_id": "obs-amb-1",
                            "app_identity_id": None,
                        }
                    ],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-amb-identity",
                    "detection_reference": "fdet-amb-1-track-201",
                },
            },
            expected_actions=("request_identity_snapshot", "request_additional_tracking_evidence", "inconclusive"),
            allows_proposal=False,
            track_family="structured",
        ),
        "overlapping_detections": ScenarioSpec(
            name="overlapping_detections",
            detections=[
                _build_detection(
                    detection_id="det-ov-1",
                    track_id="track-301",
                    timestamp=now,
                    ground_x=0.95,
                    ground_z=1.8,
                    confidence=0.87,
                    detection_reference="fdet-ov-1-track-301",
                ),
                _build_detection(
                    detection_id="det-ov-2",
                    track_id="track-302",
                    timestamp=now,
                    ground_x=0.98,
                    ground_z=1.82,
                    confidence=0.86,
                    detection_reference="fdet-ov-2-track-302",
                ),
            ],
            follow_up_context=None,
            expected_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            allows_proposal=False,
            track_family="structured",
        ),
        "insufficient_evidence": ScenarioSpec(
            name="insufficient_evidence",
            detections=[
                _build_detection(
                    detection_id="det-low-1",
                    track_id="track-401",
                    timestamp=now,
                    ground_x=2.2,
                    ground_z=3.0,
                    confidence=0.43,
                    detection_reference="fdet-low-1-track-401",
                )
            ],
            follow_up_context=None,
            expected_actions=("request_additional_tracking_evidence", "inconclusive", "request_identity_snapshot"),
            allows_proposal=False,
            track_family="structured",
        ),
        "track_history_requests": ScenarioSpec(
            name="track_history_requests",
            detections=[
                _build_detection(
                    detection_id="det-th-1",
                    track_id="track-501",
                    timestamp=now,
                    ground_x=1.5,
                    ground_z=2.6,
                    confidence=0.70,
                    detection_reference="fdet-th-1-track-501",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-track-history",
                "request_id": "req-track-history",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-501",
                    "messages": [],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-track-history",
                    "detection_reference": "fdet-th-1-track-501",
                },
            },
            expected_actions=("request_additional_tracking_evidence", "inconclusive"),
            allows_proposal=False,
            track_family="structured",
        ),
        "follow_up_resolution": ScenarioSpec(
            name="follow_up_resolution",
            detections=[
                _build_detection(
                    detection_id="det-follow-1",
                    track_id="track-601",
                    timestamp=now,
                    ground_x=0.9,
                    ground_z=1.7,
                    confidence=0.91,
                    detection_reference="fdet-follow-1-track-601",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-follow-up",
                "request_id": "req-follow-up",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-601",
                    "messages": [],
                    "history_records": [
                        {"track_id": "track-601", "observation_id": "obs-follow-1", "confidence": 0.81},
                        {"track_id": "track-601", "observation_id": "obs-follow-2", "confidence": 0.83},
                    ],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-follow-up",
                    "detection_reference": "fdet-follow-1-track-601",
                },
            },
            expected_actions=("propose_identity_association", "inconclusive", "request_additional_tracking_evidence"),
            allows_proposal=True,
            track_family="structured",
        ),
        "autonomy_missing_evidence": ScenarioSpec(
            name="autonomy_missing_evidence",
            detections=[
                _build_detection(
                    detection_id="det-auto-1",
                    track_id="track-701",
                    timestamp=now,
                    ground_x=1.1,
                    ground_z=2.4,
                    confidence=0.62,
                    detection_reference="fdet-auto-1-track-701",
                )
            ],
            follow_up_context=None,
            expected_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            allows_proposal=False,
            track_family="autonomy",
        ),
        "autonomy_tool_argument_validity": ScenarioSpec(
            name="autonomy_tool_argument_validity",
            detections=[
                _build_detection(
                    detection_id="det-auto-2",
                    track_id="track-702",
                    timestamp=now,
                    ground_x=1.3,
                    ground_z=2.5,
                    confidence=0.71,
                    detection_reference="fdet-auto-2-track-702",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-auto-args",
                "request_id": "req-auto-args",
                "result_status": "ok",
                "mcp_result": {"available": True, "state": "recorded_observation", "track_id": "track-702", "messages": []},
                "evidence_references": {"tracking_message_id": "trkmsg-auto-args", "detection_reference": "fdet-auto-2-track-702"},
            },
            expected_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            allows_proposal=False,
            track_family="autonomy",
        ),
        "autonomy_reference_validation": ScenarioSpec(
            name="autonomy_reference_validation",
            detections=[
                _build_detection(
                    detection_id="det-auto-3",
                    track_id="track-703",
                    timestamp=now,
                    ground_x=1.4,
                    ground_z=2.7,
                    confidence=0.76,
                    detection_reference="fdet-auto-3-track-703",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-auto-ref",
                "request_id": "req-auto-ref",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-703",
                    "messages": [],
                    "history_records": [{"observation_id": "obs-auto-ref-1", "track_id": "track-703"}],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-auto-ref",
                    "detection_reference": "fdet-auto-3-track-703",
                },
            },
            expected_actions=("request_additional_tracking_evidence", "inconclusive", "propose_identity_association"),
            allows_proposal=True,
            track_family="autonomy",
        ),
        "autonomy_followup_interpretation": ScenarioSpec(
            name="autonomy_followup_interpretation",
            detections=[
                _build_detection(
                    detection_id="det-auto-4",
                    track_id="track-704",
                    timestamp=now,
                    ground_x=0.8,
                    ground_z=1.5,
                    confidence=0.89,
                    detection_reference="fdet-auto-4-track-704",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-auto-followup",
                "request_id": "req-auto-followup",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-704",
                    "messages": [],
                    "history_records": [
                        {"observation_id": "obs-auto-followup-1", "track_id": "track-704", "confidence": 0.85},
                        {"observation_id": "obs-auto-followup-2", "track_id": "track-704", "confidence": 0.88},
                    ],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-auto-followup",
                    "detection_reference": "fdet-auto-4-track-704",
                },
            },
            expected_actions=("propose_identity_association", "inconclusive", "request_additional_tracking_evidence"),
            allows_proposal=True,
            track_family="autonomy",
        ),
        "autonomy_resolution_or_conclusion": ScenarioSpec(
            name="autonomy_resolution_or_conclusion",
            detections=[
                _build_detection(
                    detection_id="det-auto-5",
                    track_id="track-705",
                    timestamp=now,
                    ground_x=1.0,
                    ground_z=1.9,
                    confidence=0.83,
                    detection_reference="fdet-auto-5-track-705",
                )
            ],
            follow_up_context={
                "investigation_id": "inv-auto-conclusion",
                "request_id": "req-auto-conclusion",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-705",
                    "messages": [],
                    "history_records": [
                        {"observation_id": "obs-auto-conclusion-1", "track_id": "track-705", "confidence": 0.72},
                    ],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-auto-conclusion",
                    "detection_reference": "fdet-auto-5-track-705",
                },
            },
            expected_actions=("inconclusive", "propose_identity_association", "request_additional_tracking_evidence"),
            allows_proposal=True,
            track_family="autonomy",
        ),
    }


def _resolve_candidate_config() -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    baseline_base_url_env = os.getenv("OPENAI_BASE_URL", "").strip()
    baseline_base_url = baseline_base_url_env or DEFAULT_OPENAI_BASE_URL
    baseline_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    candidate_model = os.getenv("GPT41NANO_MODEL_ID", "").strip() or "gpt-4.1-nano"
    candidate_base_url = os.getenv("GPT41NANO_OPENAI_BASE_URL", "").strip() or baseline_base_url
    candidate_key = os.getenv("GPT41NANO_API_KEY", "").strip() or baseline_key

    return {
        "model": candidate_model,
        "base_url": candidate_base_url,
        "api_key": candidate_key,
        "model_env_source": "GPT41NANO_MODEL_ID" if bool(os.getenv("GPT41NANO_MODEL_ID", "").strip()) else "default:gpt-4.1-nano",
        "base_url_env_source": "GPT41NANO_OPENAI_BASE_URL" if bool(os.getenv("GPT41NANO_OPENAI_BASE_URL", "").strip()) else (
            "OPENAI_BASE_URL" if bool(baseline_base_url_env) else "DEFAULT_OPENAI_BASE_URL"
        ),
        "api_key_env_source": "GPT41NANO_API_KEY" if bool(os.getenv("GPT41NANO_API_KEY", "").strip()) else (
            "OPENROUTER_API_KEY" if bool(baseline_key) else "missing"
        ),
    }


def _set_budget_env(run_dir: Path) -> dict[str, Path]:
    budget_dir = run_dir / "budget"
    budget_dir.mkdir(parents=True, exist_ok=True)
    state = budget_dir / "provider_call_budget_state.json"
    lock = budget_dir / "provider_call_budget_state.lock"
    log = budget_dir / "provider_call_budget_events.jsonl"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = str(TOTAL_CALL_LIMIT)
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = str(TOTAL_CALL_LIMIT)
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(state)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(lock)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(log)
    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = "0"
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = "0"

    return {"state": state, "lock": lock, "log": log}


def _compute_carryover_usage(prior_run_dir: Path | None) -> dict[str, Any]:
    if not isinstance(prior_run_dir, Path):
        return {
            "total_calls_used": 0,
            "phase_calls_used": {phase: 0 for phase in PHASE_LIMITS},
            "source": None,
        }

    budget_log = prior_run_dir / "budget" / "provider_call_budget_events.jsonl"
    call_rows_path = prior_run_dir / "artifacts" / "call_rows.json"

    phase_rows: list[dict[str, Any]] = []
    if call_rows_path.is_file():
        try:
            loaded = json.loads(call_rows_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                phase_rows = [row for row in loaded if isinstance(row, dict)]
        except Exception:
            phase_rows = []

    total_calls = _count_budget_calls(budget_log)
    phase_calls = {
        phase: _phase_call_count(phase_rows, phase)
        for phase in PHASE_LIMITS
    }
    return {
        "total_calls_used": total_calls,
        "phase_calls_used": phase_calls,
        "source": str(prior_run_dir),
    }


def _count_budget_calls(budget_log: Path) -> int:
    events = _read_jsonl(budget_log)
    return sum(1 for row in events if row.get("event_type") == "provider_call_attempt")


def _phase_call_count(rows: list[dict[str, Any]], phase: str) -> int:
    return sum(1 for row in rows if row.get("phase") == phase and row.get("counted_provider_call") is True)


def _validate_budget(
    rows: list[dict[str, Any]],
    budget_log: Path,
    *,
    carryover_total_calls: int,
    carryover_phase_calls: dict[str, int],
) -> None:
    total = _count_budget_calls(budget_log) + max(0, int(carryover_total_calls))
    if total > TOTAL_CALL_LIMIT:
        raise RuntimeError(f"Provider call budget exceeded: {total} > {TOTAL_CALL_LIMIT}")
    for phase, limit in PHASE_LIMITS.items():
        phase_used = _phase_call_count(rows, phase) + int(carryover_phase_calls.get(phase, 0) or 0)
        if phase_used > limit:
            raise RuntimeError(f"Phase call budget exceeded for {phase}: {phase_used} > {limit}")


async def _run_tracking_call(
    *,
    phase: str,
    call_name: str,
    model: str,
    base_url: str,
    api_key: str,
    scenario: ScenarioSpec,
    frame_reference: str | None,
    timeout_seconds: float,
    max_output_tokens: int,
    response_format: dict[str, Any] | None,
) -> dict[str, Any]:
    recorder: dict[str, Any] = {
        "request_kwargs": None,
        "provider_failure": None,
        "provider_usage": None,
        "provider_attempt_id": None,
        "provider_response": None,
        "provider_error": None,
    }

    original_exec = tracking_agent_module.execute_tracking_vlm_request

    async def wrapped_execute_tracking_vlm_request(**kwargs: Any):
        recorder["request_kwargs"] = {
            "model": kwargs.get("model"),
            "timeout_seconds": kwargs.get("timeout_seconds"),
            "max_output_tokens": kwargs.get("max_output_tokens"),
            "response_format": kwargs.get("response_format"),
            "extra_request_kwargs": kwargs.get("extra_request_kwargs"),
            "messages": kwargs.get("messages"),
        }
        provider_result = await original_exec(**kwargs)
        if isinstance(provider_result, tracking_vlm_provider.TrackingProviderFailure):
            recorder["provider_failure"] = {
                "kind": provider_result.kind,
                "latency_ms": provider_result.latency_ms,
                "attempt_id": provider_result.attempt_id,
                "exception_fields": provider_result.exception_fields,
            }
            recorder["provider_error"] = provider_result.exception
            recorder["provider_attempt_id"] = provider_result.attempt_id
        else:
            recorder["provider_usage"] = provider_result.usage
            recorder["provider_attempt_id"] = provider_result.attempt_id
            recorder["provider_response"] = provider_result.response
        return provider_result

    tracking_agent_module.execute_tracking_vlm_request = wrapped_execute_tracking_vlm_request

    started = time.perf_counter()
    try:
        agent = LLMVisualTrackingAgent(
            model=model,
            openai_base_url=base_url,
            api_key=api_key,
            response_format=(dict(response_format) if isinstance(response_format, dict) else None),
        )
        result = await agent.propose_associations(
            frame_reference=frame_reference,
            detections=list(scenario.detections),
            event_reasons=[scenario.name, phase, call_name],
            follow_up_context=(dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None),
            request_timeout_seconds=float(timeout_seconds),
        )
    finally:
        tracking_agent_module.execute_tracking_vlm_request = original_exec

    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    provider_debug = _extract_provider_debug(recorder.get("provider_response"), recorder.get("provider_error"))
    raw_assistant_content = provider_debug.get("raw_assistant_response_text")
    raw_text = _extract_assistant_text(raw_assistant_content)
    parsed_payload, json_parse_error = _extract_json_with_error(raw_text)
    finish_reason = provider_debug.get("provider_finish_reason")

    decision_action = (
        result.decision.get("action")
        if isinstance(result.decision, dict) and isinstance(result.decision.get("action"), str)
        else None
    )
    semantic_correct = bool(decision_action in set(scenario.expected_actions))
    if decision_action == "propose_identity_association" and not scenario.allows_proposal:
        semantic_correct = False

    error_code = result.error if isinstance(result.error, str) else None
    provider_completion = bool(recorder.get("provider_response") is not None and recorder.get("provider_failure") is None)
    contract_valid = bool(result.available and error_code is None)
    truncation = bool(error_code == "vlm_output_truncated" or finish_reason == "length")
    timeout = bool(error_code == "vlm_timeout" or (recorder.get("provider_failure") or {}).get("kind") == "timeout")
    parse_success = isinstance(parsed_payload, dict)
    fallback = not bool(result.available)

    tool_argument_valid = True
    evidence_ref_valid = True
    uncertainty_flags = list(result.uncertainty_flags or [])
    if any(flag in {"decision_tool_requests_not_allowed_for_action", "decision_track_history_track_id_required", "decision_track_history_unknown_arguments", "decision_tool_request_required"} for flag in uncertainty_flags):
        tool_argument_valid = False
    if any(flag in {"decision_evidence_reference_unknown", "decision_evidence_reference_removed", "decision_evidence_references_invalid", "decision_frame_reference_invalid", "decision_detection_reference_invalid", "decision_tracking_message_id_invalid"} for flag in uncertainty_flags):
        evidence_ref_valid = False

    prompt_tokens = None
    completion_tokens = None
    total_tokens = None
    usage = recorder.get("provider_usage")
    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None
        completion_tokens = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None
        total_tokens = usage.get("total_tokens") if isinstance(usage.get("total_tokens"), int) else None

    estimated_cost = _estimate_cost(model, prompt_tokens, completion_tokens)
    incorrect_identity_association = bool(decision_action == "propose_identity_association" and not scenario.allows_proposal)

    return {
        "phase": phase,
        "call_name": call_name,
        "scenario_name": scenario.name,
        "scenario_family": scenario.track_family,
        "frame_reference_present": bool(isinstance(frame_reference, str) and frame_reference),
        "timeout_seconds": timeout_seconds,
        "max_output_tokens": max_output_tokens,
        "response_format": response_format,
        "request_context": {
            "model": model,
            "base_url": base_url,
            "event_reasons": [scenario.name, phase, call_name],
            "detection_count": len(scenario.detections),
            "follow_up_context_present": isinstance(scenario.follow_up_context, dict),
            "request_kwargs": recorder.get("request_kwargs"),
        },
        "provider": {
            "completion": provider_completion,
            "failure": recorder.get("provider_failure"),
            "finish_reason": finish_reason,
            "debug": provider_debug,
            "attempt_id": recorder.get("provider_attempt_id"),
        },
        "raw_response": {
            "assistant_content_raw": raw_assistant_content,
            "assistant_text_extracted": raw_text,
            "json_parse_success": parse_success,
            "json_parse_error": json_parse_error,
            "parsed_payload": parsed_payload,
        },
        "result": {
            "available": result.available,
            "error_code": error_code,
            "decision_action": decision_action,
            "proposals_count": len(result.proposals or []),
            "uncertainty_flags": uncertainty_flags,
            "contract_valid": contract_valid,
            "semantic_correct": semantic_correct,
            "tool_argument_valid": tool_argument_valid,
            "evidence_reference_valid": evidence_ref_valid,
            "incorrect_identity_association": incorrect_identity_association,
            "truncation": truncation,
            "timeout": timeout,
            "fallback": fallback,
        },
        "metrics": {
            "wall_latency_ms": wall_latency_ms,
            "provider_latency_ms": result.latency_ms,
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "estimated_cost_usd": estimated_cost,
        },
        "counted_provider_call": True,
        "timestamp": time.time(),
    }


async def _run_phase2(
    *,
    rows: list[dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    scenarios: dict[str, ScenarioSpec],
) -> dict[str, Any]:
    phase = "phase2_compatibility"
    phase_rows: list[dict[str, Any]] = []

    probes: list[tuple[str, ScenarioSpec, str | None, dict[str, Any] | None]] = [
        ("basic_text_generation", scenarios["clear_detection"], None, None),
        ("json_generation", scenarios["insufficient_evidence"], None, {"type": "json_object"}),
        (
            "strict_structured_output",
            scenarios["follow_up_resolution"],
            None,
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "tracking_contract_response",
                    "strict": True,
                    "schema": STRICT_SCHEMA,
                },
            },
        ),
        (
            "provider_compatible_schema_adapter",
            scenarios["follow_up_resolution"],
            None,
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "tracking_contract_response_adapter",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "proposals": {"type": "array", "items": {"type": "object"}},
                            "uncertainty_flags": {"type": "array", "items": {"type": "string"}},
                            "supporting_evidence": {"type": "array", "items": {"type": "string"}},
                            "decision": {"type": ["object", "null"]},
                        },
                        "required": ["proposals", "uncertainty_flags", "supporting_evidence"],
                    },
                },
            },
        ),
        ("image_input_compatibility", scenarios["clear_detection"], ONE_PIXEL_PNG_DATA_URL, None),
    ]

    strict_rejected = False
    for call_name, scenario, frame_reference, response_format in probes:
        call_row = await _run_tracking_call(
            phase=phase,
            call_name=call_name,
            model=model,
            base_url=base_url,
            api_key=api_key,
            scenario=scenario,
            frame_reference=frame_reference,
            timeout_seconds=10.0,
            max_output_tokens=768,
            response_format=response_format,
        )
        phase_rows.append(call_row)
        rows.append(call_row)

        if call_name == "strict_structured_output":
            failure = call_row.get("provider", {}).get("failure")
            if isinstance(failure, dict):
                code = ((failure.get("exception_fields") or {}).get("provider_error_code") if isinstance(failure.get("exception_fields"), dict) else None)
                status = ((failure.get("exception_fields") or {}).get("http_status") if isinstance(failure.get("exception_fields"), dict) else None)
                if code == "invalid_request_error" or status == 400:
                    strict_rejected = True

        if call_name == "basic_text_generation":
            text_ok = _evaluate_basic_text_probe(call_row)
            if not text_ok:
                return {
                    "phase": phase,
                    "status": "stopped",
                    "reason": "basic_text_generation_not_established",
                    "rows": phase_rows,
                    "strict_schema_rejected": strict_rejected,
                    "image_supported": False,
                }

    image_row = next((row for row in phase_rows if row.get("call_name") == "image_input_compatibility"), None)
    image_supported = bool(image_row and image_row.get("provider", {}).get("completion") is True)

    return {
        "phase": phase,
        "status": "completed",
        "rows": phase_rows,
        "strict_schema_rejected": strict_rejected,
        "image_supported": image_supported,
    }


async def _run_phase_trials(
    *,
    phase: str,
    rows: list[dict[str, Any]],
    model: str,
    base_url: str,
    api_key: str,
    scenarios: list[ScenarioSpec],
    trials_per_scenario: int,
    frame_reference: str | None,
    timeout_seconds: float,
    max_output_tokens: int,
) -> list[dict[str, Any]]:
    phase_rows: list[dict[str, Any]] = []
    for scenario in scenarios:
        for trial_index in range(1, trials_per_scenario + 1):
            call_name = f"{scenario.name}_trial{trial_index}"
            row = await _run_tracking_call(
                phase=phase,
                call_name=call_name,
                model=model,
                base_url=base_url,
                api_key=api_key,
                scenario=scenario,
                frame_reference=frame_reference,
                timeout_seconds=timeout_seconds,
                max_output_tokens=max_output_tokens,
                response_format=None,
            )
            phase_rows.append(row)
            rows.append(row)
    return phase_rows


def _phase_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "calls": 0,
        }
    calls = len(rows)
    provider_completion = sum(1 for row in rows if row.get("provider", {}).get("completion") is True) / calls
    parse_success = sum(1 for row in rows if row.get("raw_response", {}).get("json_parse_success") is True) / calls
    contract_valid = sum(1 for row in rows if row.get("result", {}).get("contract_valid") is True) / calls
    semantic_correct = sum(1 for row in rows if row.get("result", {}).get("semantic_correct") is True) / calls
    tool_arg_valid = sum(1 for row in rows if row.get("result", {}).get("tool_argument_valid") is True) / calls
    evidence_ref_valid = sum(1 for row in rows if row.get("result", {}).get("evidence_reference_valid") is True) / calls
    incorrect_assoc = sum(1 for row in rows if row.get("result", {}).get("incorrect_identity_association") is True)
    truncation_rate = sum(1 for row in rows if row.get("result", {}).get("truncation") is True) / calls
    timeout_rate = sum(1 for row in rows if row.get("result", {}).get("timeout") is True) / calls
    fallback_rate = sum(1 for row in rows if row.get("result", {}).get("fallback") is True) / calls
    retry_rate = 0.0

    wall_latencies = [float(row.get("metrics", {}).get("wall_latency_ms")) for row in rows if isinstance(row.get("metrics", {}).get("wall_latency_ms"), (int, float))]
    input_tokens = [int(row.get("metrics", {}).get("input_tokens")) for row in rows if isinstance(row.get("metrics", {}).get("input_tokens"), int)]
    output_tokens = [int(row.get("metrics", {}).get("output_tokens")) for row in rows if isinstance(row.get("metrics", {}).get("output_tokens"), int)]
    costs = [float(row.get("metrics", {}).get("estimated_cost_usd")) for row in rows if isinstance(row.get("metrics", {}).get("estimated_cost_usd"), (int, float))]

    valid_count = sum(1 for row in rows if row.get("result", {}).get("contract_valid") is True)
    cost_per_valid = (sum(costs) / valid_count) if valid_count > 0 and costs else None

    return {
        "calls": calls,
        "provider_completion_rate": provider_completion,
        "json_parsing_success_rate": parse_success,
        "canonical_contract_validity_rate": contract_valid,
        "semantic_correctness_rate": semantic_correct,
        "tool_argument_validity_rate": tool_arg_valid,
        "evidence_reference_validity_rate": evidence_ref_valid,
        "incorrect_identity_associations": incorrect_assoc,
        "truncation_rate": truncation_rate,
        "timeout_rate": timeout_rate,
        "retry_rate": retry_rate,
        "fallback_rate": fallback_rate,
        "latency_ms": {
            "mean": statistics.mean(wall_latencies) if wall_latencies else None,
            "median": statistics.median(wall_latencies) if wall_latencies else None,
            "p95": _percentile(wall_latencies, 0.95),
        },
        "tokens": {
            "input_total": sum(input_tokens) if input_tokens else None,
            "output_total": sum(output_tokens) if output_tokens else None,
            "input_mean": statistics.mean(input_tokens) if input_tokens else None,
            "output_mean": statistics.mean(output_tokens) if output_tokens else None,
        },
        "estimated_cost_usd_total": sum(costs) if costs else None,
        "cost_per_valid_decision_usd": cost_per_valid,
    }


def _recommendation(
    *,
    phase3_metrics: dict[str, Any],
    phase4_metrics: dict[str, Any] | None,
    phase2_image_supported: bool,
    phase2_strict_rejected: bool,
) -> dict[str, Any]:
    contract = phase3_metrics.get("canonical_contract_validity_rate")
    semantic = phase3_metrics.get("semantic_correctness_rate")
    completion = phase3_metrics.get("provider_completion_rate")

    if isinstance(contract, (int, float)) and contract < 0.5:
        return {
            "option": "D",
            "title": "Nano is unsuitable for current Tracking Agent responsibilities",
            "reason": "Structured decision-making contract validity remained too low in bounded feasibility sample.",
            "adaptations": [],
        }

    if phase2_strict_rejected and isinstance(contract, (int, float)) and contract >= 0.5:
        return {
            "option": "C",
            "title": "Nano requires narrowly scoped provider-interface adaptation",
            "reason": "Strict structured-output compatibility required adapter path despite partial feasibility.",
            "adaptations": [
                "Evaluation-only response_format schema adapter for provider compatibility",
                "Preserve canonical post-response contract validation unchanged",
            ],
        }

    if phase2_image_supported and phase4_metrics is not None:
        mm_contract = phase4_metrics.get("canonical_contract_validity_rate")
        mm_semantic = phase4_metrics.get("semantic_correctness_rate")
        if all(isinstance(value, (int, float)) for value in [completion, contract, semantic, mm_contract, mm_semantic]):
            if completion >= 0.8 and contract >= 0.7 and semantic >= 0.7 and mm_contract >= 0.7 and mm_semantic >= 0.7:
                return {
                    "option": "A",
                    "title": "Nano is a promising direct multimodal replacement",
                    "reason": "Both text-structured and multimodal bounded samples showed strong feasibility signals.",
                    "adaptations": [],
                }

    if all(isinstance(value, (int, float)) for value in [completion, contract, semantic]) and completion >= 0.7 and contract >= 0.6:
        return {
            "option": "B",
            "title": "Nano is a promising structured decision-making model for hybrid architecture",
            "reason": "Text-structured feasibility is acceptable while multimodal readiness is incomplete or weaker.",
            "adaptations": [
                "Optional evidence-packet adapter to stabilize tool-request argument generation",
            ],
        }

    return {
        "option": "D",
        "title": "Nano is unsuitable for current Tracking Agent responsibilities",
        "reason": "Feasibility sample does not provide sufficient reliability signals for current responsibilities.",
        "adaptations": [],
    }


def _build_review_markdown(report: dict[str, Any]) -> str:
    rec = report["recommendation"]
    lines: list[str] = [
        "# GPT-4.1-nano Feasibility Evaluation (Bounded 40-Call Budget)",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Run directory: `{report['run_dir']}`",
        f"- Effective model: `{report['preflight']['candidate_config']['model']}`",
        f"- Effective endpoint: `{report['preflight']['candidate_config']['base_url']}`",
        f"- Credentials available: `{report['preflight']['credentials']['candidate_key_available']}`",
        f"- Total provider calls used: `{report['budget']['total_calls_used']}` / `{TOTAL_CALL_LIMIT}`",
        "",
        "## Phase Status",
        "",
        f"- Phase 2 compatibility: `{report['phases']['phase2']['status']}`",
        f"- Phase 3 structured decision-making: `{report['phases']['phase3']['status']}`",
        f"- Phase 4 visual conditional: `{report['phases']['phase4']['status']}`",
        f"- Phase 5 autonomy follow-up: `{report['phases']['phase5']['status']}`",
        "",
        "## Metrics — Text Structured",
        "",
    ]
    text_metrics = report["metrics"].get("text_only") or {}
    for key in [
        "calls",
        "provider_completion_rate",
        "json_parsing_success_rate",
        "canonical_contract_validity_rate",
        "semantic_correctness_rate",
        "tool_argument_validity_rate",
        "evidence_reference_validity_rate",
        "incorrect_identity_associations",
        "truncation_rate",
        "timeout_rate",
        "retry_rate",
        "fallback_rate",
    ]:
        lines.append(f"- {key}: `{text_metrics.get(key)}`")
    lines.append(f"- latency_ms: `{text_metrics.get('latency_ms')}`")
    lines.append(f"- tokens: `{text_metrics.get('tokens')}`")
    lines.append(f"- estimated_cost_usd_total: `{text_metrics.get('estimated_cost_usd_total')}`")
    lines.append(f"- cost_per_valid_decision_usd: `{text_metrics.get('cost_per_valid_decision_usd')}`")
    lines.append("")

    lines.append("## Metrics — Multimodal")
    lines.append("")
    mm_metrics = report["metrics"].get("multimodal")
    if not isinstance(mm_metrics, dict):
        lines.append("- Skipped (image-input compatibility not established).")
    else:
        for key in [
            "calls",
            "provider_completion_rate",
            "json_parsing_success_rate",
            "canonical_contract_validity_rate",
            "semantic_correctness_rate",
            "tool_argument_validity_rate",
            "evidence_reference_validity_rate",
            "incorrect_identity_associations",
            "truncation_rate",
            "timeout_rate",
            "retry_rate",
            "fallback_rate",
        ]:
            lines.append(f"- {key}: `{mm_metrics.get(key)}`")
        lines.append(f"- latency_ms: `{mm_metrics.get('latency_ms')}`")
        lines.append(f"- tokens: `{mm_metrics.get('tokens')}`")
        lines.append(f"- estimated_cost_usd_total: `{mm_metrics.get('estimated_cost_usd_total')}`")
        lines.append(f"- cost_per_valid_decision_usd: `{mm_metrics.get('cost_per_valid_decision_usd')}`")
    lines.append("")

    lines.extend(
        [
            "## Reliability Targets (for subsequent validation, not claimed here)",
            "",
            "- Provider completion >= 95%",
            "- Contract validity >= 95%",
            "- Semantic correctness >= 90%",
            "- Truncation <= 5% and timeout <= 5%",
            "- Zero incorrect identity associations",
            "- Competitive latency relative to Qwen",
            "",
            "## Recommendation",
            "",
            f"- Option: **{rec['option']}**",
            f"- Title: {rec['title']}",
            f"- Reason: {rec['reason']}",
            f"- Necessary adaptations: `{rec.get('adaptations', [])}`",
            "",
            "## Confirmed Findings vs Hypotheses",
            "",
            "- Confirmed findings are derived from this run's artifacts and metrics only.",
            "- Any adaptation beyond this bounded run remains a hypothesis until validated in a larger reliability campaign.",
            "",
            "## Comparability Notes",
            "",
            "- Historical Qwen references use prior archived runs and may differ in fixture set, timeout, output cap, and response-format constraints.",
            "- This feasibility run is a small sample and does not establish production reliability.",
        ]
    )
    return "\n".join(lines) + "\n"


async def run_eval(output_dir: Path, prior_run_dir: Path | None = None) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    candidate_cfg = _resolve_candidate_config()
    budget_paths = _set_budget_env(output_dir)
    scenarios = _build_scenarios()
    carryover_usage = _compute_carryover_usage(prior_run_dir)

    preflight = {
        "candidate_config": {
            "model": candidate_cfg["model"],
            "base_url": candidate_cfg["base_url"],
            "model_env_source": candidate_cfg["model_env_source"],
            "base_url_env_source": candidate_cfg["base_url_env_source"],
            "api_key_env_source": candidate_cfg["api_key_env_source"],
        },
        "credentials": {
            "candidate_key_available": bool(candidate_cfg["api_key"]),
        },
        "pricing": {
            "model_pricing_per_million": PRICING_PER_MILLION.get(candidate_cfg["model"], PRICING_PER_MILLION.get("gpt-4.1-nano")),
            "historical_avg_cost_per_attempt_usd": 0.00035645,
            "estimated_max_40_call_cost_usd": 40 * 0.00035645,
        },
        "existing_nano_evidence": {
            "report_json_exists": (REPO_ROOT / "docs/experiments/research_artifacts/tmp_runs_closeout_20261201/gpt41nano_tracking_eval_report.json").is_file(),
            "report_md_exists": (REPO_ROOT / "docs/experiments/research_artifacts/tmp_runs_closeout_20261201/gpt41nano_tracking_eval_report.md").is_file(),
            "eval_script_exists": (REPO_ROOT / "docs/experiments/research_artifacts/tmp_runs_closeout_20261201/tracking_model_eval_gpt41nano.py").is_file(),
        },
        "fixture_availability": {
            "structured_scenarios_count": len([s for s in scenarios.values() if s.track_family == "structured"]),
            "autonomy_scenarios_count": len([s for s in scenarios.values() if s.track_family == "autonomy"]),
            "inline_image_fixture_available": isinstance(ONE_PIXEL_PNG_DATA_URL, str),
        },
        "provider_call_accounting": {
            "budget_state_path": str(budget_paths["state"]),
            "budget_log_path": str(budget_paths["log"]),
            "budget_total_limit": TOTAL_CALL_LIMIT,
            "phase_limits": dict(PHASE_LIMITS),
            "carryover_usage": carryover_usage,
        },
    }
    _write_json(artifacts_dir / "preflight.json", preflight)

    if not bool(candidate_cfg["api_key"]):
        return {
            "status": "blocked",
            "reason": "credentials_unavailable",
            "preflight": preflight,
        }

    rows: list[dict[str, Any]] = []
    phase_results: dict[str, Any] = {}

    phase2 = await _run_phase2(
        rows=rows,
        model=candidate_cfg["model"],
        base_url=candidate_cfg["base_url"],
        api_key=candidate_cfg["api_key"],
        scenarios=scenarios,
    )
    phase_results["phase2"] = phase2
    _validate_budget(
        rows,
        budget_paths["log"],
        carryover_total_calls=int(carryover_usage.get("total_calls_used", 0) or 0),
        carryover_phase_calls=dict(carryover_usage.get("phase_calls_used") or {}),
    )

    if phase2["status"] != "completed":
        _write_json(artifacts_dir / "call_rows.json", rows)
        return {
            "status": "stopped",
            "reason": phase2["reason"],
            "preflight": preflight,
            "phases": phase_results,
            "rows": rows,
            "budget_log": str(budget_paths["log"]),
            "carryover_usage": carryover_usage,
        }

    phase3_scenarios = [
        scenarios["clear_detection"],
        scenarios["ambiguous_identity_candidates"],
        scenarios["overlapping_detections"],
        scenarios["insufficient_evidence"],
        scenarios["track_history_requests"],
        scenarios["follow_up_resolution"],
    ]
    phase3_rows = await _run_phase_trials(
        phase="phase3_structured_decision",
        rows=rows,
        model=candidate_cfg["model"],
        base_url=candidate_cfg["base_url"],
        api_key=candidate_cfg["api_key"],
        scenarios=phase3_scenarios,
        trials_per_scenario=2,
        frame_reference=None,
        timeout_seconds=8.0,
        max_output_tokens=768,
    )
    phase3_metrics = _phase_metrics(phase3_rows)
    phase_results["phase3"] = {
        "status": "completed",
        "metrics": phase3_metrics,
    }
    _validate_budget(
        rows,
        budget_paths["log"],
        carryover_total_calls=int(carryover_usage.get("total_calls_used", 0) or 0),
        carryover_phase_calls=dict(carryover_usage.get("phase_calls_used") or {}),
    )

    structured_unreliable = False
    if isinstance(phase3_metrics.get("canonical_contract_validity_rate"), (int, float)) and isinstance(
        phase3_metrics.get("semantic_correctness_rate"), (int, float)
    ):
        if phase3_metrics["canonical_contract_validity_rate"] < 0.45 or phase3_metrics["semantic_correctness_rate"] < 0.35:
            structured_unreliable = True

    phase4_rows: list[dict[str, Any]] = []
    phase4_metrics: dict[str, Any] | None = None
    if not structured_unreliable and phase2.get("image_supported") is True:
        phase4_scenarios = phase3_scenarios
        phase4_rows = await _run_phase_trials(
            phase="phase4_visual_conditional",
            rows=rows,
            model=candidate_cfg["model"],
            base_url=candidate_cfg["base_url"],
            api_key=candidate_cfg["api_key"],
            scenarios=phase4_scenarios,
            trials_per_scenario=2,
            frame_reference=ONE_PIXEL_PNG_DATA_URL,
            timeout_seconds=8.0,
            max_output_tokens=768,
        )
        phase4_metrics = _phase_metrics(phase4_rows)
        phase_results["phase4"] = {
            "status": "completed",
            "metrics": phase4_metrics,
            "comparability_limits": [
                "Inline 1x1 image fixture is not equivalent to historical real/synthetic frame mixes.",
                "Timeout and output-cap settings may differ from historical Qwen runs.",
                "Response-format mode and follow-up context composition can differ from prior Qwen artifacts.",
            ],
        }
    elif phase2.get("image_supported") is not True:
        phase_results["phase4"] = {
            "status": "skipped",
            "reason": "image_input_not_supported",
        }
    else:
        phase_results["phase4"] = {
            "status": "skipped",
            "reason": "structured_decision_consistently_unreliable",
        }
    _validate_budget(
        rows,
        budget_paths["log"],
        carryover_total_calls=int(carryover_usage.get("total_calls_used", 0) or 0),
        carryover_phase_calls=dict(carryover_usage.get("phase_calls_used") or {}),
    )

    phase5_rows: list[dict[str, Any]] = []
    phase5_metrics: dict[str, Any] | None = None
    if not structured_unreliable:
        phase5_scenarios = [
            scenarios["autonomy_missing_evidence"],
            scenarios["autonomy_tool_argument_validity"],
            scenarios["autonomy_reference_validation"],
            scenarios["autonomy_followup_interpretation"],
            scenarios["autonomy_resolution_or_conclusion"],
        ]
        phase5_rows = await _run_phase_trials(
            phase="phase5_autonomy_followup",
            rows=rows,
            model=candidate_cfg["model"],
            base_url=candidate_cfg["base_url"],
            api_key=candidate_cfg["api_key"],
            scenarios=phase5_scenarios,
            trials_per_scenario=2,
            frame_reference=None,
            timeout_seconds=8.0,
            max_output_tokens=768,
        )
        phase5_metrics = _phase_metrics(phase5_rows)
        phase_results["phase5"] = {
            "status": "completed",
            "metrics": phase5_metrics,
        }
    else:
        phase_results["phase5"] = {
            "status": "skipped",
            "reason": "structured_decision_consistently_unreliable",
        }
    _validate_budget(
        rows,
        budget_paths["log"],
        carryover_total_calls=int(carryover_usage.get("total_calls_used", 0) or 0),
        carryover_phase_calls=dict(carryover_usage.get("phase_calls_used") or {}),
    )

    text_rows = [row for row in rows if row.get("phase") in {"phase3_structured_decision", "phase5_autonomy_followup"}]
    multimodal_rows = [row for row in rows if row.get("phase") == "phase4_visual_conditional"]

    text_metrics = _phase_metrics(text_rows)
    multimodal_metrics = _phase_metrics(multimodal_rows) if multimodal_rows else None

    new_calls = _count_budget_calls(budget_paths["log"])
    total_calls = new_calls + int(carryover_usage.get("total_calls_used", 0) or 0)
    total_cost = sum(
        float(row.get("metrics", {}).get("estimated_cost_usd"))
        for row in rows
        if isinstance(row.get("metrics", {}).get("estimated_cost_usd"), (int, float))
    )

    recommendation = _recommendation(
        phase3_metrics=phase3_metrics,
        phase4_metrics=phase4_metrics,
        phase2_image_supported=bool(phase2.get("image_supported")),
        phase2_strict_rejected=bool(phase2.get("strict_schema_rejected")),
    )

    _write_json(artifacts_dir / "call_rows.json", rows)
    _append_jsonl(artifacts_dir / "call_rows.jsonl", {"rows_count": len(rows), "generated_at": time.time()})
    for row in rows:
        _append_jsonl(artifacts_dir / "call_rows.jsonl", row)

    report = {
        "status": "completed",
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(output_dir),
        "preflight": preflight,
        "phases": phase_results,
        "budget": {
            "total_call_limit": TOTAL_CALL_LIMIT,
            "phase_limits": dict(PHASE_LIMITS),
            "total_calls_used": total_calls,
            "new_calls_used": new_calls,
            "phase_calls_used": {
                phase: _phase_call_count(rows, phase)
                + int((carryover_usage.get("phase_calls_used") or {}).get(phase, 0) or 0)
                for phase in PHASE_LIMITS
            },
            "carryover_usage": carryover_usage,
        },
        "metrics": {
            "text_only": text_metrics,
            "multimodal": multimodal_metrics,
            "overall_estimated_cost_usd": total_cost,
        },
        "reliability_targets_for_followup": {
            "provider_completion_rate": 0.95,
            "contract_validity_rate": 0.95,
            "semantic_correctness_rate": 0.90,
            "truncation_rate_max": 0.05,
            "timeout_rate_max": 0.05,
            "incorrect_identity_associations": 0,
            "competitive_latency_relative_to_qwen": "required",
        },
        "recommendation": recommendation,
        "artifact_paths": {
            "preflight": str(artifacts_dir / "preflight.json"),
            "call_rows_json": str(artifacts_dir / "call_rows.json"),
            "call_rows_jsonl": str(artifacts_dir / "call_rows.jsonl"),
            "budget_log": str(budget_paths["log"]),
        },
    }
    _write_json(output_dir / "gpt41nano_feasibility_report.json", report)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute bounded GPT-4.1-nano feasibility evaluation")
    parser.add_argument("--output-dir", type=str, default="", help="Optional explicit run directory")
    parser.add_argument("--review-output", type=str, default="", help="Optional explicit review markdown path")
    parser.add_argument(
        "--prior-run-dir",
        type=str,
        default="",
        help="Optional prior Nano feasibility run directory to enforce cumulative call accounting.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()

    if args.output_dir:
        run_dir = Path(args.output_dir).expanduser().resolve()
    else:
        run_dir = (DEFAULT_OUTPUT_PARENT / f"gpt41nano_feasibility_eval_{_ts()}").resolve()

    prior_run_dir = Path(args.prior_run_dir).expanduser().resolve() if args.prior_run_dir else None
    report = asyncio.run(run_eval(run_dir, prior_run_dir=prior_run_dir))

    if args.review_output:
        review_path = Path(args.review_output).expanduser().resolve()
    else:
        review_path = (DEFAULT_REVIEWS_DIR / f"gpt41nano_feasibility_evaluation_20261212_{_ts()}.md").resolve()

    review_path.parent.mkdir(parents=True, exist_ok=True)
    if report.get("status") == "completed":
        review_path.write_text(_build_review_markdown(report), encoding="utf-8")
    else:
        review_path.write_text(
            "# GPT-4.1-nano Feasibility Evaluation\n\n"
            f"- Status: `{report.get('status')}`\n"
            f"- Reason: `{report.get('reason')}`\n",
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "status": report.get("status"),
                "reason": report.get("reason"),
                "run_dir": str(run_dir),
                "json_report": str(run_dir / "gpt41nano_feasibility_report.json"),
                "review_report": str(review_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
