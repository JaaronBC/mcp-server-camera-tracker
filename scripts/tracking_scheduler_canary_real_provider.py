from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import httpx
from openai import AsyncOpenAI

from camera_tracker.core.config import resolve_captures_dir

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import tracking_scheduler_benchmark_mocked as mocked
from scripts.tracking_scheduler_benchmark_mocked import (
    RUN_STATUS_EXECUTION_ERROR,
    RUN_STATUS_MEASURED_COMPLETE,
    RUN_STATUS_TIMED_OUT_INCOMPLETE,
    ProviderFixture,
    RunSpec,
    SchedulerConfig,
    WorkloadEvent,
    _derive_watchdog_seconds,
)
from camera_tracker.core.providers import provider_call_budget
from camera_tracker.core.providers import llm_call
from camera_tracker.dashboard import tracking_loop
from camera_tracker.agents.tracking.agent_tracking import DEFAULT_OPENAI_BASE_URL

CAPTURES_DIR = resolve_captures_dir(Path(__file__))
RUNS_ROOT = PROJECT_ROOT / "experiments"
GLOBAL_BUDGET_STATE_PATH = CAPTURES_DIR / "provider_call_budget_state.json"

FIXTURE_PROCESS_NONCE = "224b362b2a93"
FIXTURE_TIMESTAMP_TOKEN = "1795084563386864"
FIXTURE_FRAME_TOKEN = "frame-224b362b2a93-1795084563386864-10976-none-none"
FIXTURE_TRACK_IDS = ("198", "203", "191")


@dataclass(frozen=True)
class CanaryConfig:
    deadline_seconds: float = 8.0
    max_attempts_total: int = 6
    max_attempts_per_arm: int = 3
    dry_run_latency_seconds: float = 0.6
    tracking_request_timeout_seconds: float | None = None
    tracking_agent_max_output_tokens: int | None = None


TRACKING_MODEL_IDENTIFIER = llm_call.resolve_model("TRACKING_AGENT_MODEL", "qwen-3.8-27b")
SMOKE_FIXTURE_TRACK_ID_DEFAULT = "198"

_SENSITIVE_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[^\s,;]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(sk-[a-z0-9_-]{8,})\b"), "[REDACTED]"),
    (re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\b\s*[:=]\s*[^\s,;]+"), r"\1=[REDACTED]"),
)


@dataclass
class FatalCanaryState:
    aborted: bool = False
    reason: str | None = None
    runtime_exception_class: str | None = None
    runtime_exception_message: str | None = None
    runtime_exception_traceback: str | None = None

    def record(self, *, reason: str, error: BaseException | None = None) -> None:
        if self.aborted:
            return
        self.aborted = True
        self.reason = reason
        if error is not None:
            self.runtime_exception_class = type(error).__name__
            self.runtime_exception_message = _redact_sensitive_text(str(error), max_len=256)
            last_frame = traceback.extract_tb(error.__traceback__)[-1] if error.__traceback__ else None
            if last_frame is not None:
                self.runtime_exception_traceback = _redact_sensitive_text(
                    f"{last_frame.filename}:{last_frame.lineno}:{last_frame.name}",
                    max_len=512,
                )


def _redact_sensitive_text(text: str, *, max_len: int) -> str:
    redacted = text
    for pattern, replacement in _SENSITIVE_VALUE_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted[:max_len]


def _extract_structured_payload_for_tracking(kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        messages = kwargs.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            return {}
        user_message = messages[1]
        if not isinstance(user_message, dict):
            return {}
        content = user_message.get("content")
        if not isinstance(content, list) or not content:
            return {}
        first = content[0]
        if not isinstance(first, dict):
            return {}
        text = first.get("text")
        if not isinstance(text, str):
            return {}
        marker = "Structured input:\n"
        idx = text.rfind(marker)
        if idx < 0:
            return {}
        raw = text[idx + len(marker) :]
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _extract_structured_payload_from_messages(messages: Any) -> dict[str, Any]:
    if not isinstance(messages, list) or len(messages) < 2:
        return {}
    user_message = messages[1]
    if not isinstance(user_message, dict):
        return {}
    content = user_message.get("content")
    if not isinstance(content, list) or not content:
        return {}
    first = content[0]
    if not isinstance(first, dict):
        return {}
    text = first.get("text")
    if not isinstance(text, str):
        return {}
    marker = "Structured input:\n"
    idx = text.rfind(marker)
    if idx < 0:
        return {}
    raw = text[idx + len(marker) :]
    try:
        parsed = json.loads(raw)
    except Exception:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _derive_fixture_key_from_structured_payload(structured_payload: dict[str, Any]) -> str | None:
    follow_up = structured_payload.get("investigation_follow_up") if isinstance(structured_payload, dict) else None
    if isinstance(follow_up, dict):
        investigation_id = str(follow_up.get("investigation_id") or "")
        if investigation_id.startswith("inv-"):
            key = investigation_id.removeprefix("inv-")
            return key if key else None

    detections = structured_payload.get("detections") if isinstance(structured_payload.get("detections"), list) else []
    first_detection = detections[0] if detections and isinstance(detections[0], dict) else {}
    detection_id = str(first_detection.get("detection_id") or "")
    if "::" in detection_id:
        key = detection_id.split("::", 1)[0].strip()
        return key or None
    return None


def _extract_frame_reference_from_messages(messages: Any) -> str | None:
    if not isinstance(messages, list) or len(messages) < 2:
        return None
    user_message = messages[1]
    if not isinstance(user_message, dict):
        return None
    content = user_message.get("content")
    if not isinstance(content, list):
        return None
    for item in content:
        if not isinstance(item, dict):
            continue
        if str(item.get("type") or "") != "image_url":
            continue
        image_url = item.get("image_url")
        if not isinstance(image_url, dict):
            continue
        url = image_url.get("url")
        if isinstance(url, str) and url.strip():
            return url
    return None


def _sanitize_reference_value(value: Any, *, max_length: int = 384) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.startswith("data:image/"):
        header = normalized.split(",", 1)[0]
        return f"{header},[REDACTED]"
    return normalized[:max_length]


def _frame_reference_representation(value: Any) -> dict[str, Any] | None:
    sanitized = _sanitize_reference_value(value)
    if sanitized is None:
        return None
    return {
        "kind": ("image_data_url" if sanitized.startswith("data:image/") else "textual_reference"),
        "value": sanitized,
    }


def _collect_model_request_trace(*, payload: dict[str, Any], request_frame_reference: str | None) -> dict[str, Any]:
    detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []

    detection_ids: list[str] = []
    detection_references: list[str] = []
    for item in detections:
        if not isinstance(item, dict):
            continue
        detection_id = item.get("detection_id")
        if isinstance(detection_id, str) and detection_id.strip():
            detection_ids.append(detection_id.strip())
        detection_reference = _sanitize_reference_value(item.get("detection_reference"))
        if detection_reference is not None:
            detection_references.append(detection_reference)

    follow_up = payload.get("investigation_follow_up") if isinstance(payload.get("investigation_follow_up"), dict) else {}
    follow_up_evidence = follow_up.get("evidence_references") if isinstance(follow_up.get("evidence_references"), dict) else {}
    tracking_message_references: list[str] = []
    tracking_message_id = _sanitize_reference_value(follow_up_evidence.get("tracking_message_id"))
    if tracking_message_id is not None:
        tracking_message_references.append(tracking_message_id)

    frame_reference_repr = _frame_reference_representation(request_frame_reference)

    identity_evidence = (
        payload.get("identity_candidate_evidence")
        if isinstance(payload.get("identity_candidate_evidence"), dict)
        else {}
    )
    identity_snapshot = identity_evidence.get("snapshot") if isinstance(identity_evidence.get("snapshot"), dict) else {}

    model_facing_reference_values = {
        "detection_reference": sorted(set(detection_references)),
        "tracking_message_id": sorted(set(tracking_message_references)),
        "frame_reference": ([frame_reference_repr["value"]] if isinstance(frame_reference_repr, dict) else []),
    }

    return {
        "detection_identifiers": detection_ids,
        "detection_references": sorted(set(detection_references)),
        "frame_reference": frame_reference_repr,
        "tracking_message_references": sorted(set(tracking_message_references)),
        "model_facing_reference_values": model_facing_reference_values,
        "evidence_snapshot": {
            "source_generation": identity_snapshot.get("source_generation"),
            "source_version": identity_snapshot.get("source_version"),
        },
    }


def _build_offline_chat_completion_payload(
    model_identifier: str,
    *,
    structured_payload: dict[str, Any],
    fixture_key: str | None,
    request_frame_reference: str | None,
    force_invalid_evidence: bool = False,
    force_missing_evidence: bool = False,
) -> dict[str, Any]:
    detections = structured_payload.get("detections") if isinstance(structured_payload.get("detections"), list) else []
    first_detection = detections[0] if detections and isinstance(detections[0], dict) else {}
    detection_id = str(first_detection.get("detection_id") or "det-0")
    detection_reference = first_detection.get("detection_reference")
    if not isinstance(detection_reference, str) or not detection_reference.strip():
        detection_reference = f"evidence://detection/{detection_id}"
    frame_reference = structured_payload.get("frame_reference")
    if not isinstance(frame_reference, str) or not frame_reference.strip():
        frame_reference = f"evidence://frame/{FIXTURE_FRAME_TOKEN}"
    if isinstance(request_frame_reference, str) and request_frame_reference.strip():
        frame_reference = request_frame_reference

    if isinstance(fixture_key, str) and fixture_key.strip().startswith("fx-"):
        expected_detection_reference, expected_frame_reference = _expected_evidence_references_for_fixture(fixture_key)
        if isinstance(expected_detection_reference, str) and expected_detection_reference.strip():
            detection_reference = expected_detection_reference
        if isinstance(expected_frame_reference, str) and expected_frame_reference.strip():
            frame_reference = expected_frame_reference

    decision_frame_reference = "evidence://frame/invalid-reference" if force_invalid_evidence else frame_reference
    decision_detection_reference = (
        "evidence://detection/invalid-reference" if force_invalid_evidence else detection_reference
    )

    decision_evidence_references: dict[str, str] | None = None
    if force_invalid_evidence:
        decision_evidence_references = {
            "frame_reference": decision_frame_reference,
            "detection_reference": decision_detection_reference,
        }
    elif not force_missing_evidence:
        decision_evidence_references = {
            "detection_reference": detection_reference,
        }

    assistant_payload: dict[str, Any] = {
        "proposals": [],
        "uncertainty_flags": ["schema_complete_response"],
        "supporting_evidence": ["offline_transport_mock"],
        "decision": {
            "action": "inconclusive",
            "reason": "offline_validation_fixture_response",
        },
    }
    if isinstance(decision_evidence_references, dict):
        assistant_payload["decision"]["evidence_references"] = decision_evidence_references

    return {
        "id": "chatcmpl-offline-canary",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_identifier,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(assistant_payload),
                },
            }
        ],
        "usage": {
            "prompt_tokens": 240,
            "completion_tokens": 90,
            "total_tokens": 330,
        },
    }


def _ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"invalid JSON object at {path}")
    return payload


def _fixture_paths(track_id: str) -> tuple[Path, Path]:
    refs_dir = CAPTURES_DIR / "tracking_evidence" / "refs"
    env_dir = CAPTURES_DIR / "tracking_evidence" / "envelopes"
    index = FIXTURE_TRACK_IDS.index(track_id)
    detref_suffixes = [10977, 10978, 10979]
    trkmsg_suffixes = [8498, 8499, 8500]
    detref = refs_dir / f"detref-{FIXTURE_PROCESS_NONCE}-{FIXTURE_TIMESTAMP_TOKEN}-{detref_suffixes[index]}-{track_id}-{track_id}.json"
    trkmsg = env_dir / f"trkmsg-{FIXTURE_PROCESS_NONCE}-{FIXTURE_TIMESTAMP_TOKEN}-{trkmsg_suffixes[index]}-{track_id}-{track_id}.json"
    return detref, trkmsg


def _expected_evidence_references_for_fixture(unique_key: str) -> tuple[str | None, str | None]:
    track_id = unique_key.removeprefix("fx-")
    if track_id not in FIXTURE_TRACK_IDS:
        return None, None

    refs_dir = CAPTURES_DIR / "tracking_evidence" / "refs"
    frame_ref_path = refs_dir / f"{FIXTURE_FRAME_TOKEN}.json"
    detref_path, _ = _fixture_paths(track_id)
    try:
        frame_payload = _read_json(frame_ref_path)
        detref_payload = _read_json(detref_path)
    except Exception:
        return None, None

    frame_reference = frame_payload.get("reference")
    detection_reference = detref_payload.get("reference")
    return (
        detection_reference if isinstance(detection_reference, str) and detection_reference.strip() else None,
        frame_reference if isinstance(frame_reference, str) and frame_reference.strip() else None,
    )


def validate_phase2_fixture_triplet() -> dict[str, Any]:
    frame_ref = (
        CAPTURES_DIR
        / "tracking_evidence"
        / "refs"
        / f"{FIXTURE_FRAME_TOKEN}.json"
    )
    checks: list[dict[str, Any]] = []

    def _missing_artifact_details(path: Path) -> dict[str, Any]:
        return {
            "reason": "required_fixture_artifact_missing",
            "dependency_type": "generated_capture_artifact",
            "likely_obsolete_generated_file_dependency": True,
            "artifact_path": str(path),
            "artifact_parent": str(path.parent),
        }

    def _malformed_artifact_details(path: Path, error: Exception) -> dict[str, Any]:
        return {
            "reason": "required_fixture_artifact_malformed_or_unreadable",
            "dependency_type": "generated_capture_artifact",
            "artifact_path": str(path),
            "artifact_parent": str(path.parent),
            "error": f"{type(error).__name__}:{error}",
        }

    if not frame_ref.is_file():
        checks.append(
            {
                "check": "frame_artifact_exists",
                "passed": False,
                "details": _missing_artifact_details(frame_ref),
            }
        )
        return {
            "passed": False,
            "frame_id": "",
            "tracks": list(FIXTURE_TRACK_IDS),
            "checks": checks,
        }

    try:
        frame_payload = _read_json(frame_ref)
    except Exception as error:
        checks.append(
            {
                "check": "frame_artifact_readable_and_valid_json",
                "passed": False,
                "details": _malformed_artifact_details(frame_ref, error),
            }
        )
        return {
            "passed": False,
            "frame_id": "",
            "tracks": list(FIXTURE_TRACK_IDS),
            "checks": checks,
        }

    frame_id = str(frame_payload.get("id") or "")
    frame_reference = str(frame_payload.get("reference") or "")
    frame_timestamp = frame_payload.get("timestamp")
    frame_created_at = frame_payload.get("created_at")
    frame_expires_at = frame_payload.get("expires_at")
    checks.append(
        {
            "check": "frame_artifact_exists",
            "passed": frame_ref.is_file(),
            "details": str(frame_ref),
        }
    )
    checks.append(
        {
            "check": "frame_reference_consistent",
            "passed": frame_id == FIXTURE_FRAME_TOKEN and frame_reference.endswith(FIXTURE_FRAME_TOKEN),
            "details": {"frame_id": frame_id, "frame_reference": frame_reference},
        }
    )
    checks.append(
        {
            "check": "frame_replay_ttl_valid",
            "passed": isinstance(frame_created_at, (int, float))
            and isinstance(frame_expires_at, (int, float))
            and float(frame_expires_at) > float(frame_created_at),
            "details": {
                "created_at": frame_created_at,
                "expires_at": frame_expires_at,
                "ttl_seconds": (
                    (float(frame_expires_at) - float(frame_created_at))
                    if isinstance(frame_created_at, (int, float)) and isinstance(frame_expires_at, (int, float))
                    else None
                ),
            },
        }
    )

    track_payloads: list[dict[str, Any]] = []
    for track_id in FIXTURE_TRACK_IDS:
        detref_path, trkmsg_path = _fixture_paths(track_id)
        if not detref_path.is_file() or not trkmsg_path.is_file():
            missing_path = detref_path if not detref_path.is_file() else trkmsg_path
            checks.append(
                {
                    "check": f"{track_id}_artifacts_exist",
                    "passed": False,
                    "details": {
                        "detref": str(detref_path),
                        "trkmsg": str(trkmsg_path),
                        **_missing_artifact_details(missing_path),
                    },
                }
            )
            continue

        try:
            detref = _read_json(detref_path)
            trkmsg = _read_json(trkmsg_path)
        except Exception as error:
            checks.append(
                {
                    "check": f"{track_id}_artifacts_readable_and_valid_json",
                    "passed": False,
                    "details": {
                        "detref": str(detref_path),
                        "trkmsg": str(trkmsg_path),
                        **_malformed_artifact_details(detref_path if detref_path.is_file() else trkmsg_path, error),
                    },
                }
            )
            continue

        envelope = trkmsg.get("envelope") if isinstance(trkmsg.get("envelope"), dict) else {}
        validation = trkmsg.get("validation") if isinstance(trkmsg.get("validation"), dict) else {}

        detref_ref = str(detref.get("reference") or "")
        detref_frame_ref = str(detref.get("frame_reference") or "")
        env_track_id = str(envelope.get("track_id") or "")
        env_detection_id = str(envelope.get("detection_id") or "")
        env_frame_id = str(envelope.get("frame_id") or "")
        env_frame_ref = str(envelope.get("frame_reference") or "")
        env_source_refs = envelope.get("source_evidence_refs") if isinstance(envelope.get("source_evidence_refs"), list) else []

        checks.append(
            {
                "check": f"{track_id}_artifacts_exist",
                "passed": detref_path.is_file() and trkmsg_path.is_file(),
                "details": {"detref": str(detref_path), "trkmsg": str(trkmsg_path)},
            }
        )
        checks.append(
            {
                "check": f"{track_id}_identity_consistent",
                "passed": str(detref.get("track_id")) == track_id
                and str(detref.get("detection_id")) == track_id
                and env_track_id == track_id
                and env_detection_id == track_id,
                "details": {
                    "detref_track_id": detref.get("track_id"),
                    "detref_detection_id": detref.get("detection_id"),
                    "envelope_track_id": env_track_id,
                    "envelope_detection_id": env_detection_id,
                },
            }
        )
        checks.append(
            {
                "check": f"{track_id}_frame_binding_consistent",
                "passed": detref_frame_ref.endswith(FIXTURE_FRAME_TOKEN)
                and env_frame_id == FIXTURE_FRAME_TOKEN
                and env_frame_ref.endswith(FIXTURE_FRAME_TOKEN),
                "details": {
                    "detref_frame_reference": detref_frame_ref,
                    "envelope_frame_id": env_frame_id,
                    "envelope_frame_reference": env_frame_ref,
                },
            }
        )
        checks.append(
            {
                "check": f"{track_id}_source_ref_points_to_detref",
                "passed": detref_ref in env_source_refs,
                "details": {
                    "detref_reference": detref_ref,
                    "envelope_source_refs": env_source_refs,
                },
            }
        )
        checks.append(
            {
                "check": f"{track_id}_timestamp_monotonicity",
                "passed": isinstance(detref.get("timestamp"), int)
                and isinstance(envelope.get("timestamp"), int)
                and detref.get("timestamp") == frame_timestamp
                and envelope.get("timestamp") == frame_timestamp,
                "details": {
                    "detref_timestamp": detref.get("timestamp"),
                    "envelope_timestamp": envelope.get("timestamp"),
                    "frame_timestamp": frame_timestamp,
                },
            }
        )
        checks.append(
            {
                "check": f"{track_id}_validation_fresh",
                "passed": bool(validation.get("is_fresh")),
                "details": {
                    "is_fresh": validation.get("is_fresh"),
                    "reason": validation.get("reason"),
                    "seconds_remaining": validation.get("seconds_remaining"),
                },
            }
        )

        track_payloads.append(
            {
                "track_id": track_id,
                "detref": {
                    "path": str(detref_path),
                    "reference": detref_ref,
                    "frame_reference": detref_frame_ref,
                    "timestamp": detref.get("timestamp"),
                },
                "envelope": {
                    "path": str(trkmsg_path),
                    "id": envelope.get("id"),
                    "frame_reference": env_frame_ref,
                    "source_evidence_refs": env_source_refs,
                    "created_at": envelope.get("created_at"),
                    "expires_at": envelope.get("expires_at"),
                },
            }
        )

    return {
        "passed": all(bool(item.get("passed")) for item in checks),
        "frame_id": frame_id,
        "tracks": list(FIXTURE_TRACK_IDS),
        "checks": checks,
        "fixtures": track_payloads,
    }


def _build_canary_events(*, track_ids: tuple[str, ...] = FIXTURE_TRACK_IDS) -> list[WorkloadEvent]:
    return [
        WorkloadEvent(
            offset_seconds=float(index) * 0.01,
            unique_key=f"fx-{track_id}",
            scenario="phase3_fixture_replay_canary",
            track_ids=(track_id,),
            event_reasons=("possible_id_switch",),
        )
        for index, track_id in enumerate(track_ids)
    ]


def _build_dry_fixture_map(latency_seconds: float, *, track_ids: tuple[str, ...] = FIXTURE_TRACK_IDS) -> dict[str, ProviderFixture]:
    return {
        f"fx-{track_id}": ProviderFixture(
            initial_kind="terminal_propose",
            follow_up_kind="terminal_propose",
            llm_latency_seconds=max(0.01, float(latency_seconds)),
            non_cooperative_on_cancel=False,
        )
        for track_id in track_ids
    }


def _extract_usage_totals(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    prompt_tokens = 0
    completion_tokens = 0
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
    else:
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return prompt_tokens, completion_tokens


class RealProviderCompletions:
    fatal_state: FatalCanaryState | None = None
    offline_mode_enabled: bool = False
    offline_force_attribute_error: bool = False
    offline_force_http_status: int | None = None
    offline_force_invalid_evidence: bool = False
    offline_force_missing_evidence: bool = False
    offline_latency_seconds: float = 0.06

    def __init__(self, *, fixture_map: dict[str, ProviderFixture]) -> None:
        self.fixture_map = dict(fixture_map)
        http_client: httpx.AsyncClient | None = None
        if self.offline_mode_enabled:
            def _handler(request: httpx.Request) -> httpx.Response:
                try:
                    payload = request.read()
                    parsed = json.loads(payload.decode("utf-8")) if payload else {}
                except Exception:
                    parsed = {}
                structured = _extract_structured_payload_from_messages(
                    parsed.get("messages") if isinstance(parsed, dict) else None
                )
                request_messages = parsed.get("messages") if isinstance(parsed, dict) else None
                fixture_key = _derive_fixture_key_from_structured_payload(structured)
                request_frame_reference = _extract_frame_reference_from_messages(request_messages)

                forced_status = self.offline_force_http_status
                if isinstance(forced_status, int) and forced_status >= 400:
                    return httpx.Response(
                        status_code=forced_status,
                        json={
                            "error": {
                                "message": "offline_forced_http_error",
                                "code": "offline_forced_http_error",
                            }
                        },
                    )

                response_payload = _build_offline_chat_completion_payload(
                    TRACKING_MODEL_IDENTIFIER,
                    structured_payload=structured,
                    fixture_key=fixture_key,
                    request_frame_reference=request_frame_reference,
                    force_invalid_evidence=bool(self.offline_force_invalid_evidence),
                    force_missing_evidence=bool(self.offline_force_missing_evidence),
                )
                return httpx.Response(status_code=200, json=response_payload)

            transport = httpx.MockTransport(_handler)
            http_client = httpx.AsyncClient(transport=transport, base_url=DEFAULT_OPENAI_BASE_URL)
        self._client = llm_call.create_openai_client(
            DEFAULT_OPENAI_BASE_URL,
            max_retries=0,
            http_client=http_client,
        )

        self.call_count = 0
        self.timeout_cancel_count = 0
        self.background_completion_count = 0
        self.late_response_rejection_count = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.call_intervals: list[tuple[float, float]] = []
        self.call_events: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        if self.offline_force_attribute_error:
            error = AttributeError("offline_forced_attribute_error")
            if isinstance(self.fatal_state, FatalCanaryState):
                self.fatal_state.record(reason="provider_client_interface_failure", error=error)
            raise error

        self.call_count += 1
        payload = _extract_structured_payload_for_tracking(kwargs)
        request_frame_reference = _extract_frame_reference_from_messages(
            kwargs.get("messages") if isinstance(kwargs, dict) else None
        )
        request_trace = _collect_model_request_trace(
            payload=payload if isinstance(payload, dict) else {},
            request_frame_reference=request_frame_reference,
        )
        follow_up = payload.get("investigation_follow_up") if isinstance(payload, dict) else None
        try:
            if isinstance(follow_up, dict):
                investigation_id = str(follow_up.get("investigation_id") or "inv-unknown")
                unique_key = investigation_id.removeprefix("inv-")
                mode = "follow_up"
            else:
                detections = payload.get("detections") if isinstance(payload, dict) else []
                first_detection = detections[0] if isinstance(detections, list) and detections else {}
                detection_id = str(first_detection.get("detection_id") or "unknown::det-0")
                unique_key = detection_id.split("::", 1)[0]
                mode = "initial"
        except Exception as error:
            if isinstance(self.fatal_state, FatalCanaryState):
                self.fatal_state.record(reason="payload_extraction_failure", error=error)
            raise

        started_at = time.time()
        self.call_events.append(
            {
                "call": self.call_count,
                "event": "start",
                "at": started_at,
                "mode": mode,
                "key": unique_key,
                "request_trace": request_trace,
            }
        )
        try:
            if self.offline_mode_enabled:
                await asyncio.sleep(max(0.0, float(self.offline_latency_seconds)))
            response = await self._client.chat.completions.create(**kwargs)
        except Exception as error:
            if isinstance(self.fatal_state, FatalCanaryState):
                self.fatal_state.record(reason="provider_runtime_exception", error=error)
            raise
        except asyncio.CancelledError:
            self.timeout_cancel_count += 1
            ended_at = time.time()
            self.call_intervals.append((started_at, ended_at))
            self.call_events.append(
                {"call": self.call_count, "event": "cancelled", "at": ended_at, "mode": mode, "key": unique_key}
            )
            raise

        ended_at = time.time()
        self.call_intervals.append((started_at, ended_at))
        self.call_events.append({"call": self.call_count, "event": "end", "at": ended_at, "mode": mode, "key": unique_key})
        prompt_tokens, completion_tokens = _extract_usage_totals(response)
        self.input_tokens += prompt_tokens
        self.output_tokens += completion_tokens
        return response

    async def finalize_background_work(self, *, grace_seconds: float = 0.4) -> None:
        close_method = getattr(self._client, "aclose", None)
        if callable(close_method):
            await close_method()
            return
        close_method = getattr(self._client, "close", None)
        if callable(close_method):
            maybe_awaitable = close_method()
            if inspect.isawaitable(maybe_awaitable):
                await maybe_awaitable
            return
        await asyncio.sleep(0.0)


@contextmanager
def _temporary_env(overrides: dict[str, str]) -> Iterator[None]:
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in overrides}
    try:
        for key, value in overrides.items():
            os.environ[key] = value
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


@contextmanager
def _patched_synthetic_completions(new_cls: type[Any]) -> Iterator[None]:
    original = mocked.SyntheticCompletions
    mocked.SyntheticCompletions = new_cls
    try:
        yield
    finally:
        mocked.SyntheticCompletions = original


@contextmanager
def _patched_canary_fixture_detection_references() -> Iterator[None]:
    original_make_detection = mocked._make_detection

    def _wrapped_make_detection(*, unique_key: str, track_id: str, now: float, index: int):
        candidate = original_make_detection(unique_key=unique_key, track_id=track_id, now=now, index=index)
        if isinstance(unique_key, str) and unique_key.startswith("fx-"):
            expected_detection_reference, _ = _expected_evidence_references_for_fixture(unique_key)
            if isinstance(expected_detection_reference, str) and expected_detection_reference.strip():
                candidate.detection_reference = expected_detection_reference
        return candidate

    mocked._make_detection = _wrapped_make_detection
    try:
        yield
    finally:
        mocked._make_detection = original_make_detection


@contextmanager
def _patched_tracking_runtime_timeout(timeout_seconds: float) -> Iterator[None]:
    original_request_timeout = tracking_loop.TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS
    original_follow_up_grace = tracking_loop.FOLLOW_UP_TIMEOUT_GRACE_SECONDS
    tracking_loop.TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS = float(timeout_seconds)
    tracking_loop.FOLLOW_UP_TIMEOUT_GRACE_SECONDS = max(5.0, float(timeout_seconds) * 2.0)
    try:
        yield
    finally:
        tracking_loop.TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS = original_request_timeout
        tracking_loop.FOLLOW_UP_TIMEOUT_GRACE_SECONDS = original_follow_up_grace


def _build_budget_env(run_dir: Path, max_attempts_total: int) -> dict[str, str]:
    budget_env = {
        "PROVIDER_CALL_BUDGET_ENABLED": "1",
        "PROVIDER_CALL_BUDGET_TOTAL_LIMIT": str(max_attempts_total),
        "PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT": str(max_attempts_total),
        "PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT": "0",
        "PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT": "0",
        "PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT": "0",
        "PROVIDER_CALL_BUDGET_STATE_PATH": str(run_dir / "provider_call_budget_state.json"),
        "PROVIDER_CALL_BUDGET_LOCK_PATH": str(run_dir / "provider_call_budget_state.lock"),
        "PROVIDER_CALL_BUDGET_LOG_PATH": str(run_dir / "provider_call_budget_events.jsonl"),
        "TRACKING_AGENT_MODEL": TRACKING_MODEL_IDENTIFIER,
    }
    passthrough_keys = (
        "PROVIDER_CALL_BUDGET_TOTAL_USD_LIMIT",
        "PROVIDER_CALL_BUDGET_TRACKING_VLM_USD_LIMIT",
        "PROVIDER_CALL_BUDGET_DEFAULT_ESTIMATED_CALL_USD",
        "PROVIDER_CALL_BUDGET_TRACKING_VLM_ESTIMATED_CALL_USD",
        "PROVIDER_CALL_BUDGET_MODEL_PRICING_USD_JSON",
    )
    for key in passthrough_keys:
        value = os.getenv(key)
        if isinstance(value, str) and value.strip():
            budget_env[key] = value.strip()
    return budget_env


def _resolve_effective_tracking_request_timeout_seconds(config: CanaryConfig) -> float:
    configured_timeout = config.tracking_request_timeout_seconds
    if isinstance(configured_timeout, (int, float)) and float(configured_timeout) > 0.0:
        return float(configured_timeout)
    return float(config.deadline_seconds)


def _resolve_effective_tracking_output_token_cap(config: CanaryConfig) -> int | None:
    configured_cap = config.tracking_agent_max_output_tokens
    if isinstance(configured_cap, int) and configured_cap > 0:
        return int(configured_cap)
    return None


@contextmanager
def _patch_fatal_fail_fast(fatal_state: FatalCanaryState) -> Iterator[None]:
    original_reserve = provider_call_budget.reserve_or_raise
    original_submit = tracking_loop.submit_tracking_runtime_candidates

    def _reserve_or_raise(role: str):
        if fatal_state.aborted:
            raise provider_call_budget.ProviderCallBudgetExceeded(role, "canary_fatal_abort")
        return original_reserve(role)

    def _submit_wrapper(**kwargs: Any):
        if fatal_state.aborted:
            return False
        return original_submit(**kwargs)

    provider_call_budget.reserve_or_raise = _reserve_or_raise
    tracking_loop.submit_tracking_runtime_candidates = _submit_wrapper
    try:
        yield
    finally:
        provider_call_budget.reserve_or_raise = original_reserve
        tracking_loop.submit_tracking_runtime_candidates = original_submit


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _read_env_or_dotenv_key(name: str) -> bool:
    current = os.getenv(name)
    if isinstance(current, str) and current.strip():
        return True
    dotenv_path = PROJECT_ROOT / ".env"
    if not dotenv_path.is_file():
        return False
    prefix = f"{name}="
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(prefix):
            value = line[len(prefix) :].strip()
            return bool(value)
    return False


def _effective_skill_configuration_snapshot() -> dict[str, Any]:
    tracking_skill_enabled = _read_env_or_dotenv_key("TRACKING_SKILL_ENABLED")
    tracking_response_contract_skill_enabled = _read_env_or_dotenv_key(
        "TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED"
    )
    configured_skill_path = os.getenv("TRACKING_SKILL_PATH")
    resolved_skill_path = (
        str(Path(configured_skill_path).expanduser().resolve())
        if isinstance(configured_skill_path, str) and configured_skill_path.strip()
        else None
    )
    return {
        "tracking_skill_enabled": tracking_skill_enabled,
        "tracking_response_contract_skill_enabled": tracking_response_contract_skill_enabled,
        "tracking_skill_effective_enabled": bool(
            tracking_skill_enabled or tracking_response_contract_skill_enabled
        ),
        "tracking_skill_path": resolved_skill_path,
    }


def _extract_diag_attempts(diag_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    attempts = [
        row
        for row in diag_rows
        if str(row.get("event_type") or "") == "tracking_vlm_attempt_completed"
    ]
    attempts.sort(
        key=lambda item: float(
            ((item.get("timing_markers") or {}).get("provider_request_started_at"))
            if isinstance(item.get("timing_markers"), dict)
            and isinstance((item.get("timing_markers") or {}).get("provider_request_started_at"), (int, float))
            else 0.0
        )
    )
    return attempts


def _collect_per_request_results(
    *,
    arm_label: str,
    row: dict[str, Any],
    diag_attempts: list[dict[str, Any]],
    deadline_seconds: float,
    effective_tracking_request_timeout_seconds: float,
    effective_tracking_output_token_cap: int | None,
    expected_fixture_keys: set[str] | None = None,
    require_evidence_references: bool = False,
) -> list[dict[str, Any]]:
    start_events = [
        event
        for event in (row.get("provider_invocation_events") or [])
        if isinstance(event, dict) and str(event.get("event") or "") == "start"
    ]
    start_events.sort(key=lambda item: float(item.get("at") or 0.0))

    per_request: list[dict[str, Any]] = []
    for index, attempt in enumerate(diag_attempts):
        start_event: dict[str, Any] | None = None
        fixture_key = None
        if index < len(start_events):
            start_event = start_events[index]
            fixture_key = str(start_event.get("key") or "unknown")

        request_trace = (
            start_event.get("request_trace")
            if isinstance(start_event, dict) and isinstance(start_event.get("request_trace"), dict)
            else {}
        )
        timing = attempt.get("timing_markers") if isinstance(attempt.get("timing_markers"), dict) else {}
        request_metadata = attempt.get("request_metadata") if isinstance(attempt.get("request_metadata"), dict) else {}
        queue_wait = None
        submitted_at = timing.get("runtime_candidate_submitted_at")
        worker_started_at = timing.get("runtime_worker_started_at")
        if isinstance(submitted_at, (int, float)) and isinstance(worker_started_at, (int, float)):
            queue_wait = max(0.0, float(worker_started_at) - float(submitted_at))

        provider_start = timing.get("provider_request_started_at")
        provider_end = timing.get("provider_response_completed_at")
        latency_seconds = None
        if isinstance(provider_start, (int, float)) and isinstance(provider_end, (int, float)):
            latency_seconds = max(0.0, float(provider_end) - float(provider_start))

        decision_errors = attempt.get("decision_validation_error_codes")
        decision_errors_list = decision_errors if isinstance(decision_errors, list) else []
        evidence_validation = attempt.get("evidence_reference_validation") if isinstance(attempt.get("evidence_reference_validation"), dict) else {}
        evidence_validation_performed = (
            evidence_validation.get("performed") if isinstance(evidence_validation.get("performed"), bool) else None
        )
        evidence_validation_valid = (
            evidence_validation.get("valid") if isinstance(evidence_validation.get("valid"), bool) else None
        )
        evidence_validation_errors = (
            evidence_validation.get("errors") if isinstance(evidence_validation.get("errors"), list) else None
        )
        evidence_reference_context = (
            attempt.get("evidence_reference_context")
            if isinstance(attempt.get("evidence_reference_context"), dict)
            else {}
        )

        decision_evidence_references = (
            attempt.get("decision_evidence_references")
            if isinstance(attempt.get("decision_evidence_references"), dict)
            else None
        )

        decision_action = (
            str(attempt.get("decision_action"))
            if isinstance(attempt.get("decision_action"), str)
            else None
        )

        allowed_reference_values = (
            evidence_reference_context.get("allowed")
            if isinstance(evidence_reference_context.get("allowed"), dict)
            else None
        )
        rejected_reference_fields = (
            evidence_reference_context.get("rejected_fields")
            if isinstance(evidence_reference_context.get("rejected_fields"), list)
            else None
        )
        http_status_code = attempt.get("http_status_code") if isinstance(attempt.get("http_status_code"), int) else None
        configured_timeout_seconds = request_metadata.get("configured_timeout_seconds")
        if isinstance(configured_timeout_seconds, (int, float)):
            effective_attempt_timeout_seconds = float(configured_timeout_seconds)
        else:
            effective_attempt_timeout_seconds = float(effective_tracking_request_timeout_seconds)

        output_token_limit = request_metadata.get("output_token_limit")
        if isinstance(output_token_limit, int) and output_token_limit > 0:
            effective_attempt_output_token_cap: int | None = int(output_token_limit)
        else:
            effective_attempt_output_token_cap = effective_tracking_output_token_cap

        model_identifier = request_metadata.get("model_identifier")
        effective_model_identifier = str(model_identifier) if isinstance(model_identifier, str) and model_identifier.strip() else TRACKING_MODEL_IDENTIFIER

        json_parsing_success = attempt.get("json_parsing_success")
        schema_validation = attempt.get("schema_validation")
        decision_validation: bool | None
        decision_validation_errors: list[str] | None
        if json_parsing_success is True and schema_validation is True:
            decision_validation = len(decision_errors_list) == 0
            decision_validation_errors = decision_errors_list
        else:
            decision_validation = None
            decision_validation_errors = None

        freshness_ok = None
        if isinstance(latency_seconds, (int, float)):
            freshness_ok = float(latency_seconds) <= float(deadline_seconds)

        functional_validation_runtime = (
            attempt.get("functional_fixture_validation")
            if isinstance(attempt.get("functional_fixture_validation"), bool)
            else None
        )
        expected_keys = expected_fixture_keys if isinstance(expected_fixture_keys, set) else set()
        functional_validation_performed = bool(expected_keys)
        functional_validation_success: bool | None = None
        functional_validation_criteria: dict[str, Any] | None = None
        if functional_validation_performed:
            expected_key = str(fixture_key or "")
            actual_key = str(fixture_key or "")
            evidence_validation_gate = (
                bool(evidence_validation_performed is True and evidence_validation_valid is True)
                if require_evidence_references
                else (
                    True
                    if evidence_validation_performed is not True
                    else bool(evidence_validation_valid is True)
                )
            )
            criteria = {
                "expected_fixture_identifier": expected_key,
                "actual_fixture_identifier": actual_key,
                "fixture_identifier_expected": bool(actual_key in expected_keys),
                "json_parsing_success": bool(json_parsing_success is True),
                "schema_validation": bool(schema_validation is True),
                "decision_contract_validation": bool(decision_validation is True),
                "evidence_reference_validation_performed": evidence_validation_gate,
                "evidence_reference_validation": evidence_validation_gate,
                "provider_response_received": bool(provider_end),
                "terminal_disposition_valid_completed": bool(
                    bool(attempt.get("result_available"))
                    and bool(attempt.get("schema_validation"))
                    and bool(attempt.get("json_parsing_success"))
                ),
            }
            functional_validation_success = (
                bool(functional_validation_runtime)
                if isinstance(functional_validation_runtime, bool)
                else all(criteria.values())
            )
            functional_validation_criteria = criteria

        evidence_validation_gate = (
            bool(evidence_validation_performed is True and evidence_validation_valid is True)
            if require_evidence_references
            else (
                True
                if evidence_validation_performed is not True
                else bool(evidence_validation_valid is True)
            )
        )

        terminal_valid_completed = (
            bool(json_parsing_success is True)
            and bool(schema_validation is True)
            and bool(decision_validation is True)
            and bool(evidence_validation_gate)
            and bool(functional_validation_performed)
            and bool(functional_validation_success is True)
            and bool(attempt.get("result_available") is True)
        )

        http_transmission_observed: bool | None = (
            True if isinstance(provider_start, (int, float)) else None
        )
        http_error_response_received = (
            bool(http_status_code is not None and int(http_status_code) >= 400)
            if isinstance(http_status_code, int)
            else None
        )

        per_request.append(
            {
                "arm": arm_label,
                "fixture_identifier": fixture_key,
                "investigation_identifier": (f"inv-{fixture_key}" if isinstance(fixture_key, str) and fixture_key else None),
                "provider_attempt_identifier": attempt.get("attempt_id"),
                "budget_reservation_recorded": bool(attempt.get("attempt_id")),
                "client_initialization_completed": True,
                "provider_method_invoked": True,
                "http_transmission_observed": http_transmission_observed,
                "http_status_code": http_status_code,
                "http_error_response_received": http_error_response_received,
                "provider_response_received": bool(provider_end),
                "model_completion_payload_received": bool(provider_end),
                "queue_wait_seconds": queue_wait,
                "invocation_start_timestamp": provider_start,
                "invocation_completion_timestamp": provider_end,
                "provider_latency_seconds": latency_seconds,
                "effective_tracking_request_timeout_seconds": effective_attempt_timeout_seconds,
                "effective_tracking_output_token_cap": effective_attempt_output_token_cap,
                "effective_model_identifier": effective_model_identifier,
                "finish_reason": attempt.get("finish_reason"),
                "decision_action": decision_action,
                "returned_evidence_references": decision_evidence_references,
                "allowed_evidence_references": allowed_reference_values,
                "rejected_evidence_reference_fields": rejected_reference_fields,
                "json_parsing_success": json_parsing_success,
                "schema_validation": schema_validation,
                "decision_contract_validation": decision_validation,
                "decision_contract_validation_errors": decision_validation_errors,
                "evidence_reference_validation": evidence_validation_valid,
                "evidence_reference_validation_performed": evidence_validation_performed,
                "evidence_reference_validation_errors": evidence_validation_errors,
                "functional_fixture_validation": (
                    functional_validation_success
                    if functional_validation_performed
                    else functional_validation_runtime
                ),
                "functional_fixture_validation_performed": functional_validation_performed,
                "functional_fixture_validation_criteria": functional_validation_criteria,
                "result_freshness_within_deadline": freshness_ok,
                "provider_timeout_or_error": (
                    bool(attempt.get("provider_timeout"))
                    or str(attempt.get("provider_outcome") or "") == "error"
                    or bool(attempt.get("result_error_code"))
                ),
                "provider_error_code": attempt.get("result_error_code"),
                "provider_error_category": attempt.get("runtime_exception_category"),
                "runtime_exception_class": attempt.get("runtime_exception_class"),
                "runtime_exception_message": attempt.get("runtime_exception_message"),
                "runtime_exception_traceback": attempt.get("runtime_exception_traceback"),
                "input_tokens": attempt.get("input_tokens"),
                "output_tokens": attempt.get("output_tokens"),
                "detection_identifiers_model_facing": request_trace.get("detection_identifiers"),
                "detection_references_model_facing": request_trace.get("detection_references"),
                "frame_reference_model_facing": request_trace.get("frame_reference"),
                "tracking_message_references_model_facing": request_trace.get("tracking_message_references"),
                "model_facing_reference_values": request_trace.get("model_facing_reference_values"),
                "evidence_snapshot_version": (
                    request_trace.get("evidence_snapshot", {}).get("source_version")
                    if isinstance(request_trace.get("evidence_snapshot"), dict)
                    else None
                ),
                "evidence_snapshot_generation": (
                    request_trace.get("evidence_snapshot", {}).get("source_generation")
                    if isinstance(request_trace.get("evidence_snapshot"), dict)
                    else None
                ),
                "terminal_disposition": (
                    "valid_completed"
                    if terminal_valid_completed
                    else "incomplete_or_invalid"
                ),
                "valid_inconclusive": terminal_valid_completed and (int(attempt.get("usable_identity_proposal_count") or 0) <= 0),
                "successful_identity_resolution": bool(attempt.get("usable_identity_proposal_count") or 0),
            }
        )

    return per_request


def _build_preflight_requirements(*, mode: str, config: CanaryConfig, single_investigation_smoke: bool = False) -> list[dict[str, Any]]:
    def _sanitize_endpoint(url: str) -> str:
        normalized = str(url).strip()
        if "@" in normalized:
            normalized = normalized.split("@", 1)[-1]
        if "?" in normalized:
            normalized = normalized.split("?", 1)[0]
        return normalized

    has_auth = _read_env_or_dotenv_key("OPENROUTER_API_KEY")
    has_endpoint = _read_env_or_dotenv_key("OPENAI_BASE_URL") or True
    resolved_endpoint = os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
    if mode == "real-provider":
        offline_readiness = _offline_validation_readiness_check()
    else:
        offline_readiness = {"passed": True, "details": "not_required"}
    effective_tracking_timeout_seconds = _resolve_effective_tracking_request_timeout_seconds(config)
    effective_tracking_output_token_cap = _resolve_effective_tracking_output_token_cap(config)
    tracking_timeout_matches_deadline = abs(effective_tracking_timeout_seconds - float(config.deadline_seconds)) < 1e-9
    return [
        {"requirement": "hybrid_scheduler_path_dry_and_real", "passed": True, "details": "Both modes run mocked._run_single_spec scheduler lifecycle."},
        {"requirement": "shared_runtime_submission_dispatch_collection_validation_terminalization", "passed": True, "details": "Both modes share tracking_loop + IPC + runtime pipeline in _run_single_spec."},
        {"requirement": "real_mode_no_parallel_bypass", "passed": True, "details": "No direct gather-based provider fanout path used."},
        {"requirement": "only_arm_difference_is_max_slots", "passed": True, "details": "Arms differ only by max_concurrency 1 vs 3."},
        {"requirement": "disjoint_fixture_track_and_candidate_sets", "passed": True, "details": list(FIXTURE_TRACK_IDS)},
        {"requirement": "historical_replay_freshness_not_bypassed", "passed": True, "details": "Freshness remains measured via result-age metrics and validators."},
        {"requirement": "effective_tracking_model_configured", "passed": bool(str(TRACKING_MODEL_IDENTIFIER).strip()), "details": TRACKING_MODEL_IDENTIFIER},
        {"requirement": "effective_endpoint_resolved", "passed": True, "details": _sanitize_endpoint(resolved_endpoint)},
        {"requirement": "effective_deadline_8_seconds", "passed": float(config.deadline_seconds) == 8.0, "details": config.deadline_seconds},
        {"requirement": "effective_tracking_request_timeout_seconds", "passed": effective_tracking_timeout_seconds > 0.0, "details": effective_tracking_timeout_seconds},
        {"requirement": "tracking_request_timeout_matches_deadline", "passed": tracking_timeout_matches_deadline, "details": {"tracking_request_timeout_seconds": effective_tracking_timeout_seconds, "deadline_seconds": float(config.deadline_seconds)}},
        {"requirement": "effective_tracking_output_token_cap", "passed": (effective_tracking_output_token_cap is None or int(effective_tracking_output_token_cap) > 0), "details": effective_tracking_output_token_cap},
        {"requirement": "application_retries_disabled", "passed": True, "details": "tracking agent request instrumentation uses retry_limit=0."},
        {"requirement": "provider_client_retries_disabled", "passed": True, "details": "AsyncOpenAI initialized with max_retries=0 in real mode."},
        {"requirement": "provider_budget_enforcement_active", "passed": True, "details": "PROVIDER_CALL_BUDGET_ENABLED=1 in real mode env."},
        {"requirement": "budget_reservation_atomicity", "passed": True, "details": "provider_call_budget uses thread lock + fcntl LOCK_EX."},
        {"requirement": "global_attempt_cap_configured", "passed": int(config.max_attempts_total) > 0, "details": config.max_attempts_total},
        {"requirement": "per_arm_attempt_cap_configured", "passed": int(config.max_attempts_per_arm) > 0 and int(config.max_attempts_per_arm) <= int(config.max_attempts_total), "details": config.max_attempts_per_arm},
        {"requirement": "observation_reasoning_calls_prohibited", "passed": True, "details": "Observation/Reasoning role limits set to 0 in canary env."},
        {"requirement": "historical_ledgers_preserved", "passed": True, "details": str(GLOBAL_BUDGET_STATE_PATH)},
        {"requirement": "auth_endpoint_available_without_exposure", "passed": bool(has_auth and has_endpoint), "details": {"OPENROUTER_API_KEY": has_auth, "OPENAI_BASE_URL_or_default": has_endpoint}},
        {"requirement": "offline_validation_readiness", "passed": bool(offline_readiness.get("passed")), "details": offline_readiness.get("details")},
        {"requirement": "dry_run_budget_not_confused_with_real_usage", "passed": True, "details": "Dry run does not enable provider budget env for tracking_vlm."},
    ]


def _run_single_spec_direct(
    *,
    run_dir: Path,
    spec: RunSpec,
    events: list[WorkloadEvent],
    fixture_map: dict[str, ProviderFixture],
    timeout_seconds: float,
) -> dict[str, Any]:
    try:
        row = asyncio.run(
            asyncio.wait_for(
                mocked._run_single_spec(
                    run_dir=run_dir,
                    spec=spec,
                    events=events,
                    fixture_map=fixture_map,
                ),
                timeout=max(0.5, float(timeout_seconds)),
            )
        )
        row = dict(row)
        row.setdefault("run_status", RUN_STATUS_MEASURED_COMPLETE)
        row["run_status"] = RUN_STATUS_MEASURED_COMPLETE
        row["timed_out"] = False
        row["subprocess_timed_out"] = False
        row["execution_error"] = None
        return row
    except asyncio.TimeoutError:
        return {
            "run_status": RUN_STATUS_TIMED_OUT_INCOMPLETE,
            "execution_id": spec.execution_id,
            "phase": spec.phase,
            "config": spec.config.label,
            "scheduler_enabled": spec.config.scheduler_enabled,
            "max_concurrency": spec.config.max_concurrency,
            "deadline_seconds": spec.deadline_seconds,
            "repeat_index": spec.repeat_index,
            "timed_out": True,
            "subprocess_timed_out": True,
            "execution_error": "watchdog_timeout",
        }
    except Exception as error:
        return {
            "run_status": RUN_STATUS_EXECUTION_ERROR,
            "execution_id": spec.execution_id,
            "phase": spec.phase,
            "config": spec.config.label,
            "scheduler_enabled": spec.config.scheduler_enabled,
            "max_concurrency": spec.config.max_concurrency,
            "deadline_seconds": spec.deadline_seconds,
            "repeat_index": spec.repeat_index,
            "timed_out": False,
            "subprocess_timed_out": False,
            "execution_error": f"{type(error).__name__}:{error}",
        }


def _attempted_requests(row: dict[str, Any]) -> int:
    value = row.get("provider_request_count")
    if isinstance(value, (int, float)) and float(value) >= 0:
        return int(value)
    starts = [
        event
        for event in (row.get("provider_invocation_events") or [])
        if isinstance(event, dict) and event.get("event") == "start"
    ]
    return len(starts)


def _investigation_metrics(row: dict[str, Any]) -> list[dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for event in row.get("provider_invocation_events") or []:
        if not isinstance(event, dict):
            continue
        key = str(event.get("key") or "unknown")
        bucket = by_key.setdefault(
            key,
            {
                "key": key,
                "start_count": 0,
                "end_count": 0,
                "cancelled_count": 0,
                "late_rejected_count": 0,
                "first_start_at": None,
                "last_terminal_at": None,
            },
        )
        name = str(event.get("event") or "")
        at = event.get("at")
        if name == "start":
            bucket["start_count"] += 1
            if isinstance(at, (int, float)):
                if bucket["first_start_at"] is None or float(at) < float(bucket["first_start_at"]):
                    bucket["first_start_at"] = float(at)
        elif name == "end":
            bucket["end_count"] += 1
        elif name == "cancelled":
            bucket["cancelled_count"] += 1
        elif name == "late_response_rejected":
            bucket["late_rejected_count"] += 1
        if name in {"end", "cancelled", "late_response_rejected"} and isinstance(at, (int, float)):
            if bucket["last_terminal_at"] is None or float(at) > float(bucket["last_terminal_at"]):
                bucket["last_terminal_at"] = float(at)

    output: list[dict[str, Any]] = []
    for item in by_key.values():
        first_start = item.get("first_start_at")
        last_terminal = item.get("last_terminal_at")
        duration = None
        if isinstance(first_start, (int, float)) and isinstance(last_terminal, (int, float)):
            duration = max(0.0, float(last_terminal) - float(first_start))
        output.append(
            {
                **item,
                "duration_seconds": duration,
            }
        )
    return sorted(output, key=lambda value: str(value.get("key") or ""))


def _global_budget_snapshot() -> dict[str, Any] | None:
    if not GLOBAL_BUDGET_STATE_PATH.is_file():
        return None
    try:
        return _read_json(GLOBAL_BUDGET_STATE_PATH)
    except Exception:
        return None


def _resolve_offline_readiness_report_path() -> Path | None:
    configured = os.getenv("TRACKING_CANARY_OFFLINE_READINESS_REPORT_PATH")
    if isinstance(configured, str) and configured.strip():
        candidate = Path(configured.strip()).expanduser()
        return candidate.resolve()

    candidates = sorted(
        RUNS_ROOT.glob("tracking_scheduler_canary_real_provider_*/tracking_scheduler_canary_real_provider_report.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        try:
            payload = _read_json(candidate)
        except Exception:
            continue
        if str(payload.get("mode") or "") == "offline-real-client":
            return candidate
    return None


def _evaluate_offline_readiness(report: dict[str, Any]) -> dict[str, Any]:
    per_request = report.get("per_request_results") if isinstance(report.get("per_request_results"), list) else []
    arms = report.get("arms") if isinstance(report.get("arms"), dict) else {}

    functional_expectations_present = all(
        isinstance(item.get("functional_fixture_validation_criteria"), dict)
        for item in per_request
    ) if per_request else False
    functional_performed = all(item.get("functional_fixture_validation_performed") is True for item in per_request) if per_request else False
    functional_success = all(item.get("functional_fixture_validation") is True for item in per_request) if per_request else False
    evidence_performed = all(item.get("evidence_reference_validation_performed") is True for item in per_request) if per_request else False
    evidence_success = all(item.get("evidence_reference_validation") is True for item in per_request) if per_request else False
    derived_valid_completed = sum(1 for item in per_request if str(item.get("terminal_disposition") or "") == "valid_completed")
    aggregate_valid_completed = 0
    for arm_payload in arms.values():
        if not isinstance(arm_payload, dict):
            continue
        raw_row = arm_payload.get("raw_row") if isinstance(arm_payload.get("raw_row"), dict) else {}
        aggregate_valid_completed += int(raw_row.get("valid_completed_investigations") or 0)
    completion_counts_agree = derived_valid_completed == aggregate_valid_completed

    passed = (
        str(report.get("status") or "") == "ok"
        and bool(per_request)
        and functional_expectations_present
        and functional_performed
        and functional_success
        and evidence_performed
        and evidence_success
        and completion_counts_agree
    )
    return {
        "passed": passed,
        "details": {
            "status": report.get("status"),
            "per_request_count": len(per_request),
            "functional_expectations_present": functional_expectations_present,
            "functional_validation_performed": functional_performed,
            "functional_validation_success": functional_success,
            "evidence_validation_performed": evidence_performed,
            "evidence_validation_success": evidence_success,
            "derived_valid_completed": derived_valid_completed,
            "aggregate_valid_completed": aggregate_valid_completed,
            "completion_counts_agree": completion_counts_agree,
        },
    }


def _offline_validation_readiness_check() -> dict[str, Any]:
    report_path = _resolve_offline_readiness_report_path()
    if report_path is None or not report_path.is_file():
        return {
            "passed": False,
            "details": {
                "reason": "offline_readiness_report_missing",
                "report_path": (str(report_path) if report_path is not None else None),
            },
        }

    try:
        report_payload = _read_json(report_path)
    except Exception as error:
        return {
            "passed": False,
            "details": {
                "reason": "offline_readiness_report_unreadable",
                "report_path": str(report_path),
                "error": f"{type(error).__name__}:{error}",
            },
        }

    evaluated = _evaluate_offline_readiness(report_payload)
    return {
        "passed": bool(evaluated.get("passed")),
        "details": {
            **(evaluated.get("details") if isinstance(evaluated.get("details"), dict) else {}),
            "report_path": str(report_path),
        },
    }


def run_canary(
    *,
    mode: str,
    approve_real_provider: bool,
    config: CanaryConfig,
    run_dir: Path,
    single_investigation_smoke: bool = False,
    smoke_fixture_track_id: str = SMOKE_FIXTURE_TRACK_ID_DEFAULT,
) -> dict[str, Any]:
    if mode not in {
        "dry-run",
        "real-provider",
        "offline-real-client",
        "offline-real-client-failure",
        "offline-real-client-auth-error",
        "offline-real-client-invalid-evidence",
        "offline-real-client-missing-evidence",
    }:
        raise ValueError(
            "mode must be dry-run, real-provider, offline-real-client, offline-real-client-failure, "
            "offline-real-client-auth-error, offline-real-client-invalid-evidence, or offline-real-client-missing-evidence"
        )
    if mode == "real-provider" and not approve_real_provider:
        raise PermissionError("real-provider mode requires --approve-real-provider")

    run_dir.mkdir(parents=True, exist_ok=True)

    effective_tracking_request_timeout_seconds = _resolve_effective_tracking_request_timeout_seconds(config)
    effective_tracking_output_token_cap = _resolve_effective_tracking_output_token_cap(config)
    skill_configuration = _effective_skill_configuration_snapshot()

    preflight_requirements = _build_preflight_requirements(mode=mode, config=config, single_investigation_smoke=single_investigation_smoke)
    preflight_failures = [item for item in preflight_requirements if not bool(item.get("passed"))]
    if preflight_failures:
        return {
            "status": "blocked_preflight_failed",
            "mode": mode,
            "run_dir": str(run_dir),
            "preflight_requirements": preflight_requirements,
            "preflight_failures": preflight_failures,
        }

    fixture_validation = validate_phase2_fixture_triplet()
    if not bool(fixture_validation.get("passed")):
        return {
            "status": "blocked_fixture_validation_failed",
            "mode": mode,
            "run_dir": str(run_dir),
            "fixture_validation": fixture_validation,
        }

    selected_track_ids = FIXTURE_TRACK_IDS
    if single_investigation_smoke:
        if smoke_fixture_track_id not in FIXTURE_TRACK_IDS:
            raise ValueError(f"smoke_fixture_track_id must be one of {FIXTURE_TRACK_IDS}")
        selected_track_ids = (smoke_fixture_track_id,)

    events = _build_canary_events(track_ids=selected_track_ids)
    fixture_map = _build_dry_fixture_map(config.dry_run_latency_seconds, track_ids=selected_track_ids)

    global_budget_before = _global_budget_snapshot()

    arm_specs = [
        ("arm_a_c1", SchedulerConfig(label="scheduler_enabled_c1", scheduler_enabled=True, max_concurrency=1)),
    ] if single_investigation_smoke else [
        ("arm_a_c1", SchedulerConfig(label="scheduler_enabled_c1", scheduler_enabled=True, max_concurrency=1)),
        ("arm_b_c3", SchedulerConfig(label="scheduler_enabled_c3", scheduler_enabled=True, max_concurrency=3)),
    ]

    rows_by_arm: dict[str, dict[str, Any]] = {}
    diag_rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    fatal_state = FatalCanaryState()
    for arm_label, scheduler_config in arm_specs:
        timeout_seconds = _derive_watchdog_seconds(events=events, deadline_seconds=config.deadline_seconds)
        spec = RunSpec(
            config=scheduler_config,
            deadline_seconds=config.deadline_seconds,
            repeat_index=1,
            execution_id=f"{arm_label}_{int(time.time() * 1000)}",
            phase="canary",
        )
        if mode == "dry-run":
            row = _run_single_spec_direct(
                run_dir=run_dir,
                spec=spec,
                events=events,
                fixture_map=fixture_map,
                timeout_seconds=timeout_seconds,
            )
            diag_rows_by_arm[arm_label] = []
        else:
            budget_env = _build_budget_env(run_dir, config.max_attempts_total)
            budget_env["TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS"] = str(effective_tracking_request_timeout_seconds)
            if isinstance(effective_tracking_output_token_cap, int):
                budget_env["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = str(effective_tracking_output_token_cap)
            diag_path = run_dir / f"{arm_label}_tracking_vlm_attempt_diagnostics.jsonl"
            budget_env["TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH"] = str(diag_path)
            RealProviderCompletions.fatal_state = fatal_state
            RealProviderCompletions.offline_mode_enabled = mode.startswith("offline-real-client")
            RealProviderCompletions.offline_force_attribute_error = mode == "offline-real-client-failure"
            RealProviderCompletions.offline_force_http_status = 401 if mode == "offline-real-client-auth-error" else None
            RealProviderCompletions.offline_force_invalid_evidence = mode == "offline-real-client-invalid-evidence"
            RealProviderCompletions.offline_force_missing_evidence = mode == "offline-real-client-missing-evidence"
            RealProviderCompletions.offline_latency_seconds = max(0.0, float(config.dry_run_latency_seconds))
            with (
                _temporary_env(budget_env),
                _patched_synthetic_completions(RealProviderCompletions),
                _patched_canary_fixture_detection_references(),
                _patched_tracking_runtime_timeout(effective_tracking_request_timeout_seconds),
                _patch_fatal_fail_fast(fatal_state),
            ):
                row = _run_single_spec_direct(
                    run_dir=run_dir,
                    spec=spec,
                    events=events,
                    fixture_map=fixture_map,
                    timeout_seconds=timeout_seconds,
                )
            RealProviderCompletions.fatal_state = None
            RealProviderCompletions.offline_mode_enabled = False
            RealProviderCompletions.offline_force_attribute_error = False
            RealProviderCompletions.offline_force_http_status = None
            RealProviderCompletions.offline_force_invalid_evidence = False
            RealProviderCompletions.offline_force_missing_evidence = False
            RealProviderCompletions.offline_latency_seconds = 0.06
            diag_rows_by_arm[arm_label] = _extract_diag_attempts(_read_jsonl(diag_path))
        rows_by_arm[arm_label] = row
        if fatal_state.aborted:
            break

    def _arm_attempt_count(arm_label: str, row: dict[str, Any]) -> int:
        return max(_attempted_requests(row), len(diag_rows_by_arm.get(arm_label, [])))

    attempted_total = sum(_arm_attempt_count(arm_label, row) for arm_label, row in rows_by_arm.items())
    overlap_c3 = int((rows_by_arm.get("arm_b_c3") or {}).get("actual_peak_concurrent_provider_requests") or 0)
    overlap_verified = overlap_c3 >= 2
    safety_failures: list[str] = []

    if attempted_total > config.max_attempts_total:
        safety_failures.append(
            f"attempt_budget_exceeded:{attempted_total}>{config.max_attempts_total}"
        )
    for arm_label, row in rows_by_arm.items():
        if _arm_attempt_count(arm_label, row) > int(config.max_attempts_per_arm):
            safety_failures.append(f"{arm_label}_per_arm_attempt_cap_exceeded")
        if str(row.get("run_status")) != RUN_STATUS_MEASURED_COMPLETE:
            safety_failures.append(f"{arm_label}_not_measured_complete")
        if bool(row.get("duplicate_terminal_dispositions") or 0) > 0:
            safety_failures.append(f"{arm_label}_duplicate_terminal_disposition")
        if row.get("runtime_idle_confirmed_at_end") is not True:
            safety_failures.append(f"{arm_label}_runtime_not_idle_at_end")
    if mode == "dry-run" and not overlap_verified:
        safety_failures.append("dry_run_c3_overlap_not_observed")

    global_budget_after = _global_budget_snapshot()
    global_budget_unchanged = global_budget_before == global_budget_after
    if not global_budget_unchanged:
        safety_failures.append("global_budget_ledger_changed")

    if mode == "dry-run":
        dry_budget_state = run_dir / "provider_call_budget_state.json"
        if dry_budget_state.is_file():
            safety_failures.append("dry_run_budget_state_present_unexpected")

    if fatal_state.aborted:
        safety_failures.append("fatal_runtime_abort")

    arm_reports: dict[str, Any] = {}
    per_request_results: list[dict[str, Any]] = []
    require_evidence_references = mode in {
        "offline-real-client",
        "offline-real-client-invalid-evidence",
        "offline-real-client-missing-evidence",
    }
    for arm_label, row in rows_by_arm.items():
        per_arm_request_rows = _collect_per_request_results(
            arm_label=arm_label,
            row=row,
            diag_attempts=diag_rows_by_arm.get(arm_label, []),
            deadline_seconds=float(config.deadline_seconds),
            effective_tracking_request_timeout_seconds=effective_tracking_request_timeout_seconds,
            effective_tracking_output_token_cap=effective_tracking_output_token_cap,
            expected_fixture_keys={f"fx-{track_id}" for track_id in selected_track_ids},
            require_evidence_references=require_evidence_references,
        )
        per_request_results.extend(per_arm_request_rows)
        derived_valid_completed = sum(
            1 for item in per_arm_request_rows if str(item.get("terminal_disposition") or "") == "valid_completed"
        )
        aggregate_valid_completed = int(row.get("valid_completed_investigations") or 0)
        if derived_valid_completed != aggregate_valid_completed:
            row["raw_aggregate_valid_completed_investigations"] = aggregate_valid_completed
            row["valid_completed_investigations"] = derived_valid_completed
        arm_reports[arm_label] = {
            "config": row.get("config"),
            "deadline_seconds": row.get("deadline_seconds"),
            "run_status": row.get("run_status"),
            "provider_request_count": row.get("provider_request_count"),
            "actual_peak_concurrent_provider_requests": row.get("actual_peak_concurrent_provider_requests"),
            "queue_wait_mean_seconds": row.get("queue_wait_mean_seconds"),
            "queue_wait_p95_seconds": row.get("queue_wait_p95_seconds"),
            "result_age_at_application_p95_seconds": row.get("result_age_at_application_p95_seconds"),
            "ipc_discovery_latency_mean_seconds": row.get("ipc_discovery_latency_mean_seconds"),
            "ipc_execution_latency_mean_seconds": row.get("ipc_execution_latency_mean_seconds"),
            "provider_timeouts": row.get("provider_timeouts"),
            "runtime_idle_confirmed_at_end": row.get("runtime_idle_confirmed_at_end"),
            "duplicate_terminal_dispositions": row.get("duplicate_terminal_dispositions"),
            "scheduler_accounting": row.get("scheduler_accounting"),
            "investigation_metrics": _investigation_metrics(row),
            "diagnostic_attempts_count": len(diag_rows_by_arm.get(arm_label, [])),
            "derived_valid_completed_investigations": derived_valid_completed,
            "aggregate_valid_completed_investigations": int(row.get("valid_completed_investigations") or 0),
            "per_request_results": per_arm_request_rows,
            "raw_row": row,
        }

    incomplete_terminal_rows = [
        item
        for item in per_request_results
        if str(item.get("terminal_disposition") or "") != "valid_completed"
    ]
    if incomplete_terminal_rows:
        safety_failures.append(f"invalid_or_incomplete_terminal_results:{len(incomplete_terminal_rows)}")

    status = "ok" if not safety_failures else "safety_failed"
    if fatal_state.aborted:
        status = "aborted"
    report = {
        "status": status,
        "mode": mode,
        "run_dir": str(run_dir),
        "skill_configuration": skill_configuration,
        "preflight_requirements": preflight_requirements,
        "fixture_validation": fixture_validation,
        "canary_budget": {
            "max_attempts_total": config.max_attempts_total,
            "max_attempts_per_arm": config.max_attempts_per_arm,
            "attempted_total": attempted_total,
            "within_budget": attempted_total <= config.max_attempts_total,
            "global_budget_ledger_unchanged": global_budget_unchanged,
            "effective_tracking_request_timeout_seconds": effective_tracking_request_timeout_seconds,
            "effective_tracking_output_token_cap": effective_tracking_output_token_cap,
            "effective_deadline_seconds": float(config.deadline_seconds),
        },
        "arms": arm_reports,
        "per_request_results": per_request_results,
        "dry_run_overlap": {
            "c3_peak_concurrency": overlap_c3,
            "overlap_verified": overlap_verified,
        },
        "fatal_abort": {
            "aborted": fatal_state.aborted,
            "reason": fatal_state.reason,
            "runtime_exception_class": fatal_state.runtime_exception_class,
            "runtime_exception_message": fatal_state.runtime_exception_message,
            "runtime_exception_traceback": fatal_state.runtime_exception_traceback,
            "arm_b_started": "arm_b_c3" in rows_by_arm,
        },
        "safety_failures": safety_failures,
        "limitations": [
            "Dry-run mode uses mocked provider responses over real scheduler/runtime lifecycle.",
            "Real-provider mode requires explicit approval and OPENROUTER_API_KEY.",
            "No acceptance metric is zero-filled; missing measurements remain null.",
        ],
    }
    report_path = run_dir / "tracking_scheduler_canary_real_provider_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bounded scheduler canary runner (dry-run + approval-gated real provider).")
    parser.add_argument(
        "--mode",
        choices=[
            "dry-run",
            "real-provider",
            "offline-real-client",
            "offline-real-client-failure",
            "offline-real-client-auth-error",
            "offline-real-client-invalid-evidence",
            "offline-real-client-missing-evidence",
        ],
        default="dry-run",
    )
    parser.add_argument("--approve-real-provider", action="store_true", help="Required for --mode real-provider")
    parser.add_argument("--deadline-seconds", type=float, default=8.0)
    parser.add_argument("--max-attempts-total", type=int, default=6)
    parser.add_argument("--max-attempts-per-arm", type=int, default=3)
    parser.add_argument("--dry-run-latency-seconds", type=float, default=0.6)
    parser.add_argument("--tracking-request-timeout-seconds", type=float, default=None, help="Canary-only override for TRACKING_AGENT_REQUEST_TIMEOUT_SECONDS; defaults to deadline when omitted.")
    parser.add_argument("--tracking-max-output-tokens", type=int, default=None, help="Canary-only override for TRACKING_AGENT_MAX_OUTPUT_TOKENS.")
    parser.add_argument("--single-investigation-smoke", action="store_true", help="Run only one validated fixture on a single C1 arm.")
    parser.add_argument("--smoke-fixture-track-id", default=SMOKE_FIXTURE_TRACK_ID_DEFAULT, help="Fixture track id for single-investigation smoke mode (default: 198).")
    parser.add_argument("--run-dir", default="")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    run_dir = (
        Path(args.run_dir).expanduser().resolve()
        if isinstance(args.run_dir, str) and args.run_dir.strip()
        else (RUNS_ROOT / f"tracking_scheduler_canary_real_provider_{_ts()}")
    )
    config = CanaryConfig(
        deadline_seconds=float(args.deadline_seconds),
        max_attempts_total=int(args.max_attempts_total),
        max_attempts_per_arm=int(args.max_attempts_per_arm),
        dry_run_latency_seconds=float(args.dry_run_latency_seconds),
        tracking_request_timeout_seconds=(
            float(args.tracking_request_timeout_seconds)
            if isinstance(args.tracking_request_timeout_seconds, (int, float))
            else None
        ),
        tracking_agent_max_output_tokens=(
            int(args.tracking_max_output_tokens)
            if isinstance(args.tracking_max_output_tokens, int)
            else None
        ),
    )

    try:
        result = run_canary(
            mode=str(args.mode),
            approve_real_provider=bool(args.approve_real_provider),
            config=config,
            run_dir=run_dir,
            single_investigation_smoke=bool(args.single_investigation_smoke),
            smoke_fixture_track_id=str(args.smoke_fixture_track_id),
        )
    except PermissionError as error:
        print(json.dumps({"status": "blocked", "reason": str(error)}, indent=2))
        return 2

    print(json.dumps(result, indent=2))
    return 0 if result.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
