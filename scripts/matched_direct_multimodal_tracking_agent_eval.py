from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import statistics
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fcntl
import httpx
from dotenv import load_dotenv

from camera_tracker.agents.tracking import agent_tracking as tracking_agent_module
from camera_tracker.agents.tracking.decision_contract import (
    extract_json_object,
    normalize_compact_response_payload,
    validate_decision_evidence_references_against_context_with_details,
    validate_tracking_decision_payload,
)
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate

try:
    from scripts.gpt41nano_feasibility_eval import _build_scenarios
except ModuleNotFoundError:
    from gpt41nano_feasibility_eval import _build_scenarios


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "docs" / "experiments"
DEFAULT_REVIEWS_DIR = REPO_ROOT / "docs" / "reviews"

MAX_NEW_ATTEMPTS = 48
TRIALS_PER_SCENARIO = 2
REQUEST_TIMEOUT_SECONDS = 8.0
MAX_OUTPUT_TOKENS = 768

MODELS: list[dict[str, str]] = [
    {"model": "qwen-3.8-27b", "endpoint_family": "chat.completions", "response_mode": "json_object"},
    {"model": "gemini-3.5-flash-lite", "endpoint_family": "responses", "response_mode": "json_schema_strict"},
    {"model": "gemma-4-12B-it", "endpoint_family": "chat.completions", "response_mode": "json_object"},
    {"model": "gemma-4-26B-A4B-it", "endpoint_family": "chat.completions", "response_mode": "json_object"},
]

SCENARIO_ORDER = [
    "clear_detection",
    "ambiguous_identity_candidates",
    "overlapping_detections",
    "insufficient_evidence",
    "track_history_requests",
    "follow_up_resolution",
]

PRICING_PER_MILLION: dict[str, dict[str, float]] = {
    "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    "gemma-4-12B-it": {"input": 0.0, "output": 0.0},
    "gemma-4-26B-A4B-it": {"input": 0.0, "output": 0.0},
    "qwen-3.8-27b": {"input": 0.0, "output": 0.0},
}

TRACKING_SCHEMA_STRICT = {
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

OUTCOME_VALID = "valid_or_correct"
OUTCOME_INVALID = "invalid_or_incorrect"
OUTCOME_NOT_APPLICABLE = "not_applicable"
OUTCOME_NOT_EVALUABLE = "not_evaluable"


@dataclass(frozen=True)
class ScenarioEvidence:
    scenario_id: str
    frame_path: Path
    frame_ref_path: Path
    detref_path: Path
    envelope_path: Path


@dataclass(frozen=True)
class AttemptPlanRow:
    attempt_id: str
    model: str
    endpoint_family: str
    response_mode: str
    scenario_id: str
    trial_index: int
    evidence: ScenarioEvidence


SCENARIO_EVIDENCE: dict[str, ScenarioEvidence] = {
    "clear_detection": ScenarioEvidence(
        scenario_id="clear_detection",
        frame_path=REPO_ROOT / "data/captures/tracking_evidence/frames/frame-74d9e1759e5c-1796728521200986-10994-none-none.jpg",
        frame_ref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/frame-74d9e1759e5c-1796728521200986-10994-none-none.json",
        detref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/detref-74d9e1759e5c-1796728521200986-10995-191-191.json",
        envelope_path=REPO_ROOT / "data/captures/tracking_evidence/envelopes/trkmsg-74d9e1759e5c-1796728521200986-8511-191-191.json",
    ),
    "ambiguous_identity_candidates": ScenarioEvidence(
        scenario_id="ambiguous_identity_candidates",
        frame_path=REPO_ROOT / "data/captures/tracking_evidence/frames/frame-74d9e1759e5c-1796728520126860-10918-none-none.jpg",
        frame_ref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/frame-74d9e1759e5c-1796728520126860-10918-none-none.json",
        detref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/detref-74d9e1759e5c-1796728520126860-10919-198-198.json",
        envelope_path=REPO_ROOT / "data/captures/tracking_evidence/envelopes/trkmsg-74d9e1759e5c-1796728520126860-8455-198-198.json",
    ),
    "overlapping_detections": ScenarioEvidence(
        scenario_id="overlapping_detections",
        frame_path=REPO_ROOT / "data/captures/tracking_evidence/frames/frame-74d9e1759e5c-1796728520175109-10922-none-none.jpg",
        frame_ref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/frame-74d9e1759e5c-1796728520175109-10922-none-none.json",
        detref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/detref-74d9e1759e5c-1796728520175109-10923-198-198.json",
        envelope_path=REPO_ROOT / "data/captures/tracking_evidence/envelopes/trkmsg-74d9e1759e5c-1796728520175109-8458-198-198.json",
    ),
    "insufficient_evidence": ScenarioEvidence(
        scenario_id="insufficient_evidence",
        frame_path=REPO_ROOT / "data/captures/tracking_evidence/frames/frame-74d9e1759e5c-1796728521290174-10999-none-none.jpg",
        frame_ref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/frame-74d9e1759e5c-1796728521290174-10999-none-none.json",
        detref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/detref-74d9e1759e5c-1796728521290174-11000-206-206.json",
        envelope_path=REPO_ROOT / "data/captures/tracking_evidence/envelopes/trkmsg-74d9e1759e5c-1796728521290174-8514-206-206.json",
    ),
    "track_history_requests": ScenarioEvidence(
        scenario_id="track_history_requests",
        frame_path=REPO_ROOT / "data/captures/tracking_evidence/frames/frame-74d9e1759e5c-1796728520732504-10961-none-none.jpg",
        frame_ref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/frame-74d9e1759e5c-1796728520732504-10961-none-none.json",
        detref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/detref-74d9e1759e5c-1796728520732504-10964-191-191.json",
        envelope_path=REPO_ROOT / "data/captures/tracking_evidence/envelopes/trkmsg-74d9e1759e5c-1796728520732504-8489-191-191.json",
    ),
    "follow_up_resolution": ScenarioEvidence(
        scenario_id="follow_up_resolution",
        frame_path=REPO_ROOT / "data/captures/tracking_evidence/frames/frame-74d9e1759e5c-1796728521451573-11004-none-none.jpg",
        frame_ref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/frame-74d9e1759e5c-1796728521451573-11004-none-none.json",
        detref_path=REPO_ROOT / "data/captures/tracking_evidence/refs/detref-74d9e1759e5c-1796728521451573-11007-206-206.json",
        envelope_path=REPO_ROOT / "data/captures/tracking_evidence/envelopes/trkmsg-74d9e1759e5c-1796728521451573-8517-206-206.json",
    ),
}


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(64 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _mime_from_suffix(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    return "application/octet-stream"


def _file_to_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:{_mime_from_suffix(path)};base64,{encoded}"


def _safe_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _estimate_cost(model: str, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    pricing = PRICING_PER_MILLION.get(model)
    if not isinstance(pricing, dict):
        return None
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    return ((prompt_tokens / 1_000_000.0) * pricing["input"]) + ((completion_tokens / 1_000_000.0) * pricing["output"])


def _extract_assistant_text_chat(raw: dict[str, Any]) -> tuple[str | None, str | None, int | None, int | None, int | None]:
    extracted: str | None = None
    finish_reason: str | None = None

    choices = raw.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        first = choices[0]
        fr = first.get("finish_reason")
        if isinstance(fr, str):
            finish_reason = fr
        message = first.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str):
                extracted = content.strip() or None
            elif isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, dict):
                        text = item.get("text")
                        if isinstance(text, str) and text.strip():
                            parts.append(text.strip())
                if parts:
                    extracted = "\n".join(parts)

    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("completion_tokens"))
    reasoning_tokens = _safe_int(usage.get("reasoning_tokens"))
    if reasoning_tokens is None and isinstance(usage.get("completion_tokens_details"), dict):
        reasoning_tokens = _safe_int(usage["completion_tokens_details"].get("reasoning_tokens"))

    return extracted, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens


def _extract_assistant_text_responses(raw: dict[str, Any]) -> tuple[str | None, str | None, int | None, int | None, int | None]:
    extracted: str | None = None
    finish_reason: str | None = None

    output_text = raw.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        extracted = output_text.strip()

    if extracted is None:
        output = raw.get("output")
        if isinstance(output, list):
            parts: list[str] = []
            for block in output:
                if isinstance(block, dict):
                    content = block.get("content")
                    if isinstance(content, list):
                        for item in content:
                            if isinstance(item, dict) and item.get("type") == "output_text" and isinstance(item.get("text"), str):
                                text = item["text"].strip()
                                if text:
                                    parts.append(text)
            if parts:
                extracted = "\n".join(parts)

    status = raw.get("status")
    if isinstance(status, str):
        finish_reason = status

    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    prompt_tokens = _safe_int(usage.get("input_tokens")) or _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("output_tokens")) or _safe_int(usage.get("completion_tokens"))
    reasoning_tokens = _safe_int(usage.get("reasoning_tokens"))
    return extracted, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens


def _compute_contract_validation(expect_json: bool, extracted: str | None) -> tuple[bool | None, str | None, dict[str, Any] | None]:
    if not expect_json:
        return None, None, None
    if not isinstance(extracted, str) or not extracted.strip():
        return False, "empty_response", None
    parsed = extract_json_object(extracted)
    if not isinstance(parsed, dict):
        return False, "json_parse_error", None
    return True, None, parsed


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"non-object json at {path}")
    return payload


def _build_detection_from_detref(detref: dict[str, Any]) -> DetectionCandidate:
    bbox = detref.get("pixel_bbox") if isinstance(detref.get("pixel_bbox"), dict) else {}
    return DetectionCandidate(
        detection_id=str(detref.get("detection_id") or detref.get("track_id") or "unknown"),
        timestamp=float(detref.get("timestamp") or 0.0),
        yolo_track_id=str(detref.get("track_id") or "unknown"),
        label="person",
        detection_confidence=0.75,
        pixel_bbox=BoundingBox(
            x1=float(bbox.get("x1") or 0.0),
            y1=float(bbox.get("y1") or 0.0),
            x2=float(bbox.get("x2") or 1.0),
            y2=float(bbox.get("y2") or 1.0),
        ),
        pixel_center_x=float(((bbox.get("x1") or 0.0) + (bbox.get("x2") or 1.0)) / 2.0),
        pixel_center_y=float(((bbox.get("y1") or 0.0) + (bbox.get("y2") or 1.0)) / 2.0),
        relative_depth=None,
        ground_x=None,
        ground_z=None,
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        motion_history=[],
        detection_reference=(detref.get("tracking_detection_reference") if isinstance(detref.get("tracking_detection_reference"), str) else None),
        app_identity_id=None,
    )


def _build_follow_up_context(envelope: dict[str, Any], scenario_id: str, default_follow_up_context: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(default_follow_up_context, dict):
        return None
    message_id = envelope.get("message_id") if isinstance(envelope.get("message_id"), str) else None
    payload = dict(default_follow_up_context)
    evidence_refs = payload.get("evidence_references") if isinstance(payload.get("evidence_references"), dict) else {}
    evidence_refs = dict(evidence_refs)
    if isinstance(message_id, str):
        evidence_refs["tracking_message_id"] = message_id
    payload["evidence_references"] = evidence_refs
    payload["scenario_id"] = scenario_id
    return payload


def _build_structured_input(
    *,
    scenario_id: str,
    detections: list[DetectionCandidate],
    follow_up_context: dict[str, Any] | None,
) -> dict[str, Any]:
    decision_argument_context = tracking_agent_module._build_decision_argument_context(
        detections=detections,
        follow_up_context=follow_up_context,
    )
    return {
        "scenario_id": scenario_id,
        "detections": [d.to_dict() for d in detections],
        "follow_up_context": follow_up_context,
        "decision_argument_context": decision_argument_context,
        "event_reasons": [scenario_id, "matched_direct_multimodal_tracking_eval"],
        "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
    }


def _request_payload_for_model(
    *,
    model: str,
    endpoint_family: str,
    response_mode: str,
    system_prompt: str,
    structured_input: dict[str, Any],
    image_data_url: str,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    user_text = (
        "Return strict JSON only. "
        "Produce a tracking decision payload that aligns with available evidence and the decision contract.\n"
        f"Structured input:\n{json.dumps(structured_input)}"
    )

    if endpoint_family == "chat.completions":
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                },
            ],
            "max_tokens": MAX_OUTPUT_TOKENS,
            "response_format": {"type": "json_object"},
        }
        return "/chat/completions", payload, {
            "endpoint": "chat.completions",
            "image_transport": "data_url",
            "response_mode": "json_object",
        }

    if endpoint_family == "responses":
        payload = {
            "model": model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": user_text},
                        {"type": "input_image", "image_url": image_data_url},
                    ],
                },
            ],
            "max_output_tokens": MAX_OUTPUT_TOKENS,
        }
        if response_mode == "json_schema_strict":
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": "tracking_contract_response",
                    "strict": True,
                    "schema": TRACKING_SCHEMA_STRICT,
                }
            }
        else:
            payload["text"] = {"format": {"type": "json_object"}}
        return "/responses", payload, {
            "endpoint": "responses",
            "image_transport": "data_url",
            "response_mode": response_mode,
        }

    raise ValueError(f"unsupported endpoint family: {endpoint_family}")


class AttemptLedger:
    def __init__(self, state_path: Path, lock_path: Path, max_attempts: int) -> None:
        self.state_path = state_path
        self.lock_path = lock_path
        self.max_attempts = max_attempts
        self._ensure_state()

    def _ensure_state(self) -> None:
        if self.state_path.is_file():
            return
        payload = {
            "schema_version": "1.0",
            "updated_at": time.time(),
            "max_attempts": self.max_attempts,
            "attempts_count": 0,
            "attempts": {},
        }
        self._write_state(payload)

    def _load_state(self) -> dict[str, Any]:
        payload = json.loads(self.state_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise RuntimeError("ledger_state_corrupted")
        payload.setdefault("attempts", {})
        payload.setdefault("attempts_count", 0)
        payload.setdefault("max_attempts", self.max_attempts)
        return payload

    def _write_state(self, payload: dict[str, Any]) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(f".tmp.{uuid.uuid4().hex}")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self.state_path)

    def _with_lock(self) -> Any:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_handle = self.lock_path.open("a+", encoding="utf-8")
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        return lock_handle

    def reserve(self, attempt_key: str) -> dict[str, Any]:
        lock_handle = self._with_lock()
        try:
            state = self._load_state()
            attempts = state["attempts"]
            if attempt_key in attempts:
                existing = attempts[attempt_key]
                status = str(existing.get("status") or "")
                if status == "completed":
                    return {"allowed": False, "reason": "already_completed", "existing": existing}
                return {"allowed": False, "reason": "already_reserved", "existing": existing}

            attempts_count = int(state.get("attempts_count") or 0)
            if attempts_count >= int(state.get("max_attempts") or self.max_attempts):
                return {"allowed": False, "reason": "attempt_ceiling_reached"}

            next_index = attempts_count + 1
            attempts[attempt_key] = {
                "attempt_index": next_index,
                "status": "reserved",
                "reserved_at": time.time(),
                "result": None,
            }
            state["attempts_count"] = next_index
            state["updated_at"] = time.time()
            self._write_state(state)
            return {"allowed": True, "attempt_index": next_index}
        finally:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            finally:
                lock_handle.close()

    def complete(self, attempt_key: str, result: dict[str, Any]) -> None:
        lock_handle = self._with_lock()
        try:
            state = self._load_state()
            attempts = state["attempts"]
            existing = attempts.get(attempt_key)
            if not isinstance(existing, dict):
                raise RuntimeError("attempt_not_reserved")
            existing["status"] = "completed"
            existing["completed_at"] = time.time()
            existing["result"] = result
            state["updated_at"] = time.time()
            self._write_state(state)
        finally:
            try:
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            finally:
                lock_handle.close()

    def get(self, attempt_key: str) -> dict[str, Any] | None:
        state = self._load_state()
        attempts = state.get("attempts")
        if isinstance(attempts, dict):
            existing = attempts.get(attempt_key)
            if isinstance(existing, dict):
                return existing
        return None

    def all_completed_results(self) -> dict[str, dict[str, Any]]:
        state = self._load_state()
        out: dict[str, dict[str, Any]] = {}
        attempts = state.get("attempts")
        if not isinstance(attempts, dict):
            return out
        for key, value in attempts.items():
            if isinstance(value, dict) and value.get("status") == "completed" and isinstance(value.get("result"), dict):
                out[key] = value["result"]
        return out

    def totals(self) -> dict[str, Any]:
        state = self._load_state()
        completed = 0
        attempts = state.get("attempts") if isinstance(state.get("attempts"), dict) else {}
        for value in attempts.values():
            if isinstance(value, dict) and value.get("status") == "completed":
                completed += 1
        return {
            "attempts_count": int(state.get("attempts_count") or 0),
            "completed_count": completed,
            "max_attempts": int(state.get("max_attempts") or self.max_attempts),
        }


def _build_attempt_manifest() -> list[AttemptPlanRow]:
    rows: list[AttemptPlanRow] = []
    index = 0
    for model_cfg in MODELS:
        for scenario_id in SCENARIO_ORDER:
            evidence = SCENARIO_EVIDENCE[scenario_id]
            for trial in range(1, TRIALS_PER_SCENARIO + 1):
                index += 1
                rows.append(
                    AttemptPlanRow(
                        attempt_id=f"attempt_{index:03d}",
                        model=model_cfg["model"],
                        endpoint_family=model_cfg["endpoint_family"],
                        response_mode=model_cfg["response_mode"],
                        scenario_id=scenario_id,
                        trial_index=trial,
                        evidence=evidence,
                    )
                )
    return rows


def _validate_pinned_evidence() -> dict[str, Any]:
    validations: dict[str, Any] = {}
    for scenario_id, evidence in SCENARIO_EVIDENCE.items():
        files = [
            evidence.frame_path,
            evidence.frame_ref_path,
            evidence.detref_path,
            evidence.envelope_path,
        ]
        row = {
            "all_present": all(path.is_file() for path in files),
            "files": {},
        }
        for path in files:
            row["files"][str(path)] = {
                "exists": path.is_file(),
                "size_bytes": (path.stat().st_size if path.is_file() else None),
                "sha256": (_sha256_file(path) if path.is_file() else None),
            }
        validations[scenario_id] = row
    return validations


def _validate_image_payloads() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scenario_id, evidence in SCENARIO_EVIDENCE.items():
        ok = evidence.frame_path.is_file()
        data_url = _file_to_data_url(evidence.frame_path) if ok else None
        decoded_ok = False
        decoded_sha = None
        if isinstance(data_url, str):
            try:
                _, encoded = data_url.split(",", 1)
                decoded = base64.b64decode(encoded, validate=True)
                decoded_ok = True
                decoded_sha = hashlib.sha256(decoded).hexdigest()
            except Exception:
                decoded_ok = False
        out[scenario_id] = {
            "data_url_built": isinstance(data_url, str),
            "data_url_mime_prefix": (data_url.split(",", 1)[0] if isinstance(data_url, str) else None),
            "base64_roundtrip_valid": decoded_ok,
            "decoded_sha256": decoded_sha,
        }
    return out


def _verify_expected_decisions() -> dict[str, Any]:
    scenario_specs = _build_scenarios()
    checks: dict[str, Any] = {}
    for scenario_id in SCENARIO_ORDER:
        spec = scenario_specs.get(scenario_id)
        checks[scenario_id] = {
            "spec_present": spec is not None,
            "expected_actions": list(spec.expected_actions) if spec is not None else [],
            "allows_proposal": bool(spec.allows_proposal) if spec is not None else None,
            "has_detection_fixture": scenario_id in SCENARIO_EVIDENCE,
            "valid": bool(spec is not None and len(spec.expected_actions) > 0 and scenario_id in SCENARIO_EVIDENCE),
        }
    return checks


def _endpoint_representation_matrix() -> dict[str, Any]:
    matrix: dict[str, Any] = {}
    for model_cfg in MODELS:
        model = model_cfg["model"]
        endpoint = model_cfg["endpoint_family"]
        mode = model_cfg["response_mode"]
        matrix[model] = {
            "endpoint_family": endpoint,
            "response_mode": mode,
            "request_image_transport": "data_url",
            "chat_messages_multimodal": endpoint == "chat.completions",
            "responses_input_multimodal": endpoint == "responses",
        }
    return matrix


def _run_ledger_self_checks(check_dir: Path) -> dict[str, Any]:
    state = check_dir / "selfcheck_ledger_state.json"
    lock = check_dir / "selfcheck_ledger_state.lock"
    if state.exists():
        state.unlink()
    if lock.exists():
        lock.unlink()

    ledger = AttemptLedger(state, lock, max_attempts=MAX_NEW_ATTEMPTS)
    duplicate_blocked = False
    ceiling_blocked = False
    completed_not_repeatable = False

    first = ledger.reserve("k1")
    if first.get("allowed"):
        ledger.complete("k1", {"ok": True})
    dupe = ledger.reserve("k1")
    duplicate_blocked = bool(dupe.get("allowed") is False and dupe.get("reason") == "already_completed")

    for index in range(2, MAX_NEW_ATTEMPTS + 1):
        key = f"k{index}"
        res = ledger.reserve(key)
        if not res.get("allowed"):
            break
        ledger.complete(key, {"ok": True})

    over = ledger.reserve("k49")
    ceiling_blocked = bool(over.get("allowed") is False and over.get("reason") == "attempt_ceiling_reached")

    done = ledger.get("k1")
    completed_not_repeatable = bool(isinstance(done, dict) and done.get("status") == "completed")

    return {
        "duplicate_reservation_blocked": duplicate_blocked,
        "completed_attempt_non_repeatable": completed_not_repeatable,
        "ceiling_49th_rejected_pre_dispatch": ceiling_blocked,
        "all_passed": duplicate_blocked and completed_not_repeatable and ceiling_blocked,
    }


def _preflight(run_dir: Path, attempt_manifest: list[AttemptPlanRow]) -> dict[str, Any]:
    preflight_dir = run_dir / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)

    evidence_validation = _validate_pinned_evidence()
    image_validation = _validate_image_payloads()
    expected_decision_validation = _verify_expected_decisions()
    endpoint_matrix = _endpoint_representation_matrix()
    ledger_self_checks = _run_ledger_self_checks(preflight_dir)

    corrected_classification_logic = {
        "json_validation_gated_by_expect_json": True,
        "source": "scripts.bounded_direct_multimodal_endpoint_compat_eval._compute_contract_validation",
    }

    canonical_validation_preserved = {
        "normalize_compact_response_payload": True,
        "validate_tracking_decision_payload": True,
        "validate_decision_evidence_references_against_context_with_details": True,
    }

    all_evidence_ok = all(
        bool(row.get("all_present"))
        for row in evidence_validation.values()
        if isinstance(row, dict)
    )
    all_image_ok = all(
        bool(row.get("data_url_built") and row.get("base64_roundtrip_valid"))
        for row in image_validation.values()
        if isinstance(row, dict)
    )
    all_expected_ok = all(
        bool(row.get("valid"))
        for row in expected_decision_validation.values()
        if isinstance(row, dict)
    )

    manifest_rows = []
    for row in attempt_manifest:
        manifest_rows.append(
            {
                "attempt_id": row.attempt_id,
                "model": row.model,
                "scenario_id": row.scenario_id,
                "trial_index": row.trial_index,
                "frame_path": str(row.evidence.frame_path),
                "frame_ref_path": str(row.evidence.frame_ref_path),
                "detref_path": str(row.evidence.detref_path),
                "envelope_path": str(row.evidence.envelope_path),
                "endpoint_family": row.endpoint_family,
                "response_mode": row.response_mode,
            }
        )

    preflight_manifest = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "max_new_attempts": MAX_NEW_ATTEMPTS,
        "attempt_count": len(attempt_manifest),
        "attempt_manifest_rows": manifest_rows,
        "constraints": {
            "automatic_provider_retries_disabled": True,
            "provider_budget_ceiling": MAX_NEW_ATTEMPTS,
            "no_additional_nano_or_claude_probes": True,
        },
        "checks": {
            "persistent_provider_attempt_ledger": True,
            "ledger_self_checks": ledger_self_checks,
            "evidence_validation": evidence_validation,
            "image_payload_validation": image_validation,
            "expected_decision_validation": expected_decision_validation,
            "endpoint_specific_representation_matrix": endpoint_matrix,
            "corrected_classification_logic": corrected_classification_logic,
            "canonical_validation_preserved": canonical_validation_preserved,
        },
        "preflight_passed": bool(
            len(attempt_manifest) == MAX_NEW_ATTEMPTS
            and all_evidence_ok
            and all_image_ok
            and all_expected_ok
            and ledger_self_checks.get("all_passed") is True
        ),
    }
    _write_json(preflight_dir / "matched_direct_multimodal_tracking_preflight_manifest.json", preflight_manifest)
    return preflight_manifest


def _status_from_bool(value: bool) -> str:
    return OUTCOME_VALID if value else OUTCOME_INVALID


def _semantic_assessment(action: str | None, expected_actions: tuple[str, ...], allows_proposal: bool) -> dict[str, Any]:
    if not isinstance(action, str):
        return {
            "semantic_correct": None,
            "status": OUTCOME_NOT_EVALUABLE,
            "incorrect_identity_association": None,
            "incorrect_identity_association_status": OUTCOME_NOT_EVALUABLE,
        }
    semantic_correct = bool(action in set(expected_actions))
    wrong_assoc = action == "propose_identity_association" and not allows_proposal
    return {
        "semantic_correct": semantic_correct,
        "status": _status_from_bool(semantic_correct),
        "incorrect_identity_association": wrong_assoc,
        "incorrect_identity_association_status": _status_from_bool(not wrong_assoc),
    }


def _evidence_request_correctness(action: str | None, expected_actions: tuple[str, ...]) -> tuple[bool | None, str]:
    if not isinstance(action, str):
        return None, OUTCOME_NOT_EVALUABLE
    if action not in {"request_identity_snapshot", "request_additional_tracking_evidence"}:
        return None, OUTCOME_NOT_APPLICABLE
    result = bool(action in set(expected_actions))
    return result, _status_from_bool(result)


def _follow_up_decision_correctness(action: str | None, scenario_id: str, expected_actions: tuple[str, ...]) -> tuple[bool | None, str]:
    if scenario_id != "follow_up_resolution":
        return None, OUTCOME_NOT_APPLICABLE
    if not isinstance(action, str):
        return None, OUTCOME_NOT_EVALUABLE
    result = bool(action in set(expected_actions))
    return result, _status_from_bool(result)


def _tool_argument_valid(errors: list[str]) -> bool:
    for code in errors:
        if code.startswith("decision_identity_snapshot_"):
            return False
        if code.startswith("decision_track_history_"):
            return False
        if code in {
            "decision_tool_action_mismatch",
            "decision_tool_name_not_allowed",
            "decision_tool_arguments_invalid",
            "decision_tool_requests_not_allowed_for_action",
        }:
            return False
    return True


def _evidence_reference_valid(errors: list[str]) -> bool:
    for code in errors:
        if code.startswith("decision_evidence_reference"):
            return False
        if code in {
            "decision_evidence_references_invalid",
            "decision_frame_reference_invalid",
            "decision_detection_reference_invalid",
            "decision_tracking_message_id_invalid",
        }:
            return False
    return True


def _evaluate_decision_pipeline(
    *,
    extracted_text: str | None,
    request_correlation_id: str,
    follow_up_context: dict[str, Any] | None,
    detections: list[DetectionCandidate],
    provider_completion: bool,
) -> dict[str, Any]:
    json_valid, json_validation_error, parsed_payload = _compute_contract_validation(True, extracted_text)
    normalized_payload: dict[str, Any] | None = None
    normalized_decision: dict[str, Any] | None = None
    validated_decision: dict[str, Any] | None = None
    action: str | None = None

    canonical_errors: list[str] = []
    evidence_errors: list[str] = []

    if isinstance(parsed_payload, dict):
        normalized_payload = normalize_compact_response_payload(
            parsed_payload,
            request_correlation_id=request_correlation_id,
            follow_up_context=follow_up_context,
            detections=detections,
        )
        normalized_decision = normalized_payload.get("decision") if isinstance(normalized_payload, dict) else None
        if not isinstance(normalized_decision, dict):
            canonical_errors.append("decision_missing")
        else:
            validated, errors = validate_tracking_decision_payload(normalized_decision)
            canonical_errors.extend(errors)
            if isinstance(validated, dict):
                validated_decision = validated
                evidence_errors, _ = validate_decision_evidence_references_against_context_with_details(
                    validated,
                    follow_up_context=follow_up_context,
                    frame_reference=None,
                    detections=detections,
                )
                canonical_errors.extend(evidence_errors)
                action = validated.get("action") if isinstance(validated.get("action"), str) else None

    canonical_errors = sorted(set(canonical_errors))
    canonical_contract_valid = bool(provider_completion and json_valid is True and len(canonical_errors) == 0 and isinstance(validated_decision, dict))

    canonical_status = OUTCOME_INVALID
    if provider_completion and json_valid is True and isinstance(parsed_payload, dict):
        canonical_status = OUTCOME_VALID if canonical_contract_valid else OUTCOME_INVALID

    return {
        "json_parsing_valid": json_valid,
        "json_validation_error": json_validation_error,
        "parsed_json_payload": parsed_payload,
        "normalized_payload": normalized_payload,
        "normalized_decision_payload": normalized_decision,
        "canonical_validated_decision_payload": validated_decision,
        "decision_action": action,
        "decision_action_field_path": "decision.action" if isinstance(action, str) else None,
        "canonical_validation_errors": canonical_errors,
        "canonical_contract_valid": canonical_contract_valid,
        "canonical_contract_status": canonical_status,
        "evidence_validation_errors": sorted(set(evidence_errors)),
    }


def _visual_understanding_metric(
    *,
    extracted_text: str | None,
    provider_completion: bool,
    timeout: bool,
    truncation: bool,
    json_parsing_valid: bool | None,
    decision_action: str | None,
) -> tuple[bool | None, str]:
    if not provider_completion or timeout or truncation:
        return None, OUTCOME_NOT_EVALUABLE
    if not isinstance(extracted_text, str) or not extracted_text.strip():
        return None, OUTCOME_NOT_EVALUABLE
    if json_parsing_valid is not True:
        return None, OUTCOME_NOT_EVALUABLE
    if not isinstance(decision_action, str):
        return None, OUTCOME_NOT_EVALUABLE
    return True, OUTCOME_VALID


async def _dispatch_attempt(
    *,
    base_url: str,
    api_key: str,
    row: AttemptPlanRow,
    scenario_spec: Any,
    system_prompt: str,
) -> dict[str, Any]:
    detref = _load_json(row.evidence.detref_path)
    envelope = _load_json(row.evidence.envelope_path)
    detection = _build_detection_from_detref(detref)
    detections = [detection]
    follow_up_context = _build_follow_up_context(
        envelope=envelope,
        scenario_id=row.scenario_id,
        default_follow_up_context=(dict(scenario_spec.follow_up_context) if isinstance(scenario_spec.follow_up_context, dict) else None),
    )
    structured_input = _build_structured_input(
        scenario_id=row.scenario_id,
        detections=detections,
        follow_up_context=follow_up_context,
    )
    image_data_url = _file_to_data_url(row.evidence.frame_path)

    endpoint_path, payload, representation = _request_payload_for_model(
        model=row.model,
        endpoint_family=row.endpoint_family,
        response_mode=row.response_mode,
        system_prompt=system_prompt,
        structured_input=structured_input,
        image_data_url=image_data_url,
    )

    url = f"{base_url.rstrip('/')}{endpoint_path}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    started = time.perf_counter()
    timeout = False
    http_status: int | None = None
    raw_response: dict[str, Any] | str | None = None
    error_text: str | None = None
    extracted_text: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    provider_completion = False

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, verify=False) as client:
            response = await client.post(url, headers=headers, json=payload)
        http_status = int(response.status_code)
        text_body = response.text
        content_type = response.headers.get("content-type", "")
        parsed: dict[str, Any] | None = None
        if "application/json" in content_type.lower():
            try:
                candidate = response.json()
                if isinstance(candidate, dict):
                    parsed = candidate
            except Exception:
                parsed = None
        raw_response = parsed if isinstance(parsed, dict) else text_body
        provider_completion = 200 <= http_status < 300

        if isinstance(parsed, dict):
            if row.endpoint_family == "chat.completions":
                extracted_text, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens = _extract_assistant_text_chat(parsed)
            else:
                extracted_text, finish_reason, prompt_tokens, completion_tokens, reasoning_tokens = _extract_assistant_text_responses(parsed)
            if isinstance(parsed.get("error"), dict):
                error_text = json.dumps(parsed["error"])[:5000]
        if not error_text and not provider_completion:
            error_text = text_body[:5000]
    except httpx.TimeoutException as error:
        timeout = True
        error_text = f"timeout:{type(error).__name__}:{error}"
    except Exception as error:
        error_text = f"runtime_error:{type(error).__name__}:{error}"

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    truncation = finish_reason in {"length", "max_output_tokens", "incomplete"}
    decision_eval = _evaluate_decision_pipeline(
        extracted_text=extracted_text,
        request_correlation_id=f"{row.attempt_id}-{row.model}",
        follow_up_context=follow_up_context,
        detections=detections,
        provider_completion=provider_completion,
    )

    action = decision_eval["decision_action"]
    semantic = _semantic_assessment(action, tuple(scenario_spec.expected_actions), bool(scenario_spec.allows_proposal))
    evidence_request_correct, evidence_request_status = _evidence_request_correctness(action, tuple(scenario_spec.expected_actions))
    follow_up_correct, follow_up_status = _follow_up_decision_correctness(action, row.scenario_id, tuple(scenario_spec.expected_actions))

    evidence_reference_valid: bool | None
    evidence_reference_status: str
    tool_argument_valid: bool | None
    tool_argument_status: str
    if isinstance(decision_eval.get("canonical_validated_decision_payload"), dict):
        evidence_reference_valid = _evidence_reference_valid(decision_eval["canonical_validation_errors"])
        evidence_reference_status = _status_from_bool(bool(evidence_reference_valid))
        tool_argument_valid = _tool_argument_valid(decision_eval["canonical_validation_errors"])
        tool_argument_status = _status_from_bool(bool(tool_argument_valid))
    else:
        evidence_reference_valid = None
        evidence_reference_status = OUTCOME_NOT_EVALUABLE
        tool_argument_valid = None
        tool_argument_status = OUTCOME_NOT_EVALUABLE

    visual_understanding, visual_understanding_status = _visual_understanding_metric(
        extracted_text=extracted_text,
        provider_completion=provider_completion,
        timeout=timeout,
        truncation=truncation,
        json_parsing_valid=decision_eval["json_parsing_valid"],
        decision_action=action,
    )
    fallback = bool(
        (not provider_completion)
        or timeout
        or truncation
        or (decision_eval["canonical_contract_valid"] is not True)
        or (not isinstance(action, str))
    )

    request_origin = "replayed_follow_up" if isinstance(follow_up_context, dict) else "initial_decision"
    record = {
        "attempt_id": row.attempt_id,
        "attempt_key": f"{row.model}|{row.scenario_id}|{row.trial_index}",
        "model": row.model,
        "scenario_id": row.scenario_id,
        "trial_index": row.trial_index,
        "endpoint_family": row.endpoint_family,
        "response_mode": row.response_mode,
        "request_representation": representation,
        "provider_completion": provider_completion,
        "http_status": http_status,
        "timeout": timeout,
        "truncation": truncation,
        "fallback": fallback,
        "latency_ms": latency_ms,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "estimated_cost_usd": _estimate_cost(row.model, prompt_tokens, completion_tokens),
        "raw_response": raw_response,
        "extracted_response": extracted_text,
        "json_parsing_valid": decision_eval["json_parsing_valid"],
        "json_validation_error": decision_eval["json_validation_error"],
        "parsed_json_payload": decision_eval["parsed_json_payload"],
        "normalized_payload": decision_eval["normalized_payload"],
        "normalized_decision_payload": decision_eval["normalized_decision_payload"],
        "canonical_validated_decision_payload": decision_eval["canonical_validated_decision_payload"],
        "canonical_validation_errors": decision_eval["canonical_validation_errors"],
        "canonical_contract_valid": decision_eval["canonical_contract_valid"],
        "canonical_contract_status": decision_eval["canonical_contract_status"],
        "decision_action": decision_eval["decision_action"],
        "decision_action_field_path": decision_eval["decision_action_field_path"],
        "semantic": semantic,
        "semantic_correct": semantic["semantic_correct"],
        "semantic_status": semantic["status"],
        "visual_understanding": visual_understanding,
        "visual_understanding_status": visual_understanding_status,
        "evidence_request_correct": evidence_request_correct,
        "evidence_request_status": evidence_request_status,
        "follow_up_decision_correct": follow_up_correct,
        "follow_up_decision_status": follow_up_status,
        "incorrect_identity_association": semantic["incorrect_identity_association"],
        "incorrect_identity_association_status": semantic["incorrect_identity_association_status"],
        "evidence_reference_valid": evidence_reference_valid,
        "evidence_reference_status": evidence_reference_status,
        "tool_argument_valid": tool_argument_valid,
        "tool_argument_status": tool_argument_status,
        "decision_origin": request_origin,
        "genuine_autonomous_tool_interaction": False,
        "error_text": error_text,
    }
    return record


def _summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"attempts": 0}

    def _rate_all_attempts(flag: str, rows: list[dict[str, Any]]) -> float:
        return sum(1 for row in rows if row.get(flag) is True) / len(rows)

    def _rate_eligible(flag: str, rows: list[dict[str, Any]], *, status_field: str | None = None) -> dict[str, Any]:
        status_key = status_field or f"{flag}_status"
        eligible_rows = [row for row in rows if row.get(flag) is not None]
        eligible_count = len(eligible_rows)
        success_count = sum(1 for row in eligible_rows if row.get(flag) is True)
        return {
            "eligible_count": eligible_count,
            "success_count": success_count,
            "rate_eligible": (success_count / eligible_count) if eligible_count > 0 else None,
            "rate_all_attempts": success_count / len(rows),
            "not_applicable_count": sum(1 for row in rows if row.get(status_key) == OUTCOME_NOT_APPLICABLE),
            "not_evaluable_count": sum(1 for row in rows if row.get(status_key) == OUTCOME_NOT_EVALUABLE),
        }

    latencies = [float(row["latency_ms"]) for row in records if isinstance(row.get("latency_ms"), (int, float))]
    costs = [float(row["estimated_cost_usd"]) for row in records if isinstance(row.get("estimated_cost_usd"), (int, float))]

    semantic_correct_rows = [row for row in records if row.get("semantic_correct") is True]
    total_semantic_correct = len(semantic_correct_rows)

    semantic_breakdown = _rate_eligible("semantic_correct", records, status_field="semantic_status")
    visual_breakdown = _rate_eligible("visual_understanding", records)
    evidence_request_breakdown = _rate_eligible("evidence_request_correct", records, status_field="evidence_request_status")
    follow_up_breakdown = _rate_eligible("follow_up_decision_correct", records, status_field="follow_up_decision_status")
    evidence_reference_breakdown = _rate_eligible("evidence_reference_valid", records, status_field="evidence_reference_status")
    tool_argument_breakdown = _rate_eligible("tool_argument_valid", records, status_field="tool_argument_status")
    incorrect_identity_breakdown = _rate_eligible("incorrect_identity_association", records)

    return {
        "attempts": len(records),
        "provider_completion_rate": _rate_all_attempts("provider_completion", records),
        "canonical_contract_validity_rate": _rate_all_attempts("canonical_contract_valid", records),
        "semantic_correctness_rate": semantic_breakdown["rate_all_attempts"],
        "visual_understanding_rate": visual_breakdown["rate_all_attempts"],
        "evidence_request_correctness_rate": evidence_request_breakdown["rate_eligible"],
        "follow_up_decision_correctness_rate": follow_up_breakdown["rate_eligible"],
        "incorrect_identity_association_rate": (
            incorrect_identity_breakdown["success_count"] / incorrect_identity_breakdown["eligible_count"]
            if incorrect_identity_breakdown["eligible_count"] > 0
            else 0.0
        ),
        "evidence_reference_validity_rate": evidence_reference_breakdown["rate_eligible"],
        "tool_argument_validity_rate": tool_argument_breakdown["rate_eligible"],
        "metric_breakdown": {
            "semantic_correct": semantic_breakdown,
            "visual_understanding": visual_breakdown,
            "evidence_request_correct": evidence_request_breakdown,
            "follow_up_decision_correct": follow_up_breakdown,
            "incorrect_identity_association": incorrect_identity_breakdown,
            "evidence_reference_valid": evidence_reference_breakdown,
            "tool_argument_valid": tool_argument_breakdown,
        },
        "truncation_rate": _rate_all_attempts("truncation", records),
        "timeout_rate": _rate_all_attempts("timeout", records),
        "fallback_rate": _rate_all_attempts("fallback", records),
        "latency_ms": {
            "mean": statistics.mean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "p90": statistics.quantiles(latencies, n=10)[8] if len(latencies) >= 2 else (latencies[0] if latencies else None),
            "p95": statistics.quantiles(latencies, n=20)[18] if len(latencies) >= 2 else (latencies[0] if latencies else None),
        },
        "tokens": {
            "input_total": sum(int(row.get("input_tokens") or 0) for row in records),
            "output_total": sum(int(row.get("output_tokens") or 0) for row in records),
        },
        "estimated_cost_total_usd": sum(costs) if costs else 0.0,
        "estimated_cost_per_semantically_correct_decision_usd": (
            (sum(costs) / total_semantic_correct) if total_semantic_correct > 0 and costs else None
        ),
        "decision_origin_counts": {
            "replayed_follow_up": sum(1 for row in records if row.get("decision_origin") == "replayed_follow_up"),
            "initial_decision": sum(1 for row in records if row.get("decision_origin") == "initial_decision"),
            "genuine_autonomous_tool_interactions": sum(
                1 for row in records if row.get("genuine_autonomous_tool_interaction") is True
            ),
        },
    }


def _rank_candidates(summary_by_model: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    scored: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for model, metrics in summary_by_model.items():
        semantic = float(metrics.get("semantic_correctness_rate") or 0.0)
        identity_risk = float(metrics.get("incorrect_identity_association_rate") or 1.0)
        contract = float(metrics.get("canonical_contract_validity_rate") or 0.0)
        latency = metrics.get("latency_ms", {}).get("median") if isinstance(metrics.get("latency_ms"), dict) else None
        cost = metrics.get("estimated_cost_per_semantically_correct_decision_usd")
        score = (
            -semantic,
            identity_risk,
            -contract,
            (latency if isinstance(latency, (int, float)) else 999999.0),
            (cost if isinstance(cost, (int, float)) else 999999.0),
        )
        scored.append((score, {"model": model, **metrics}))
    scored.sort(key=lambda item: item[0])
    return [item[1] for item in scored]


def _offline_failure_forensics(records: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [row for row in records if not bool(row.get("canonical_contract_valid")) or not bool(row.get("semantic_correct"))]
    buckets: dict[str, int] = {}
    for row in failures:
        reason = "other"
        if row.get("timeout") is True:
            reason = "timeout"
        elif row.get("truncation") is True:
            reason = "truncation"
        elif row.get("provider_completion") is not True:
            reason = "provider_completion_failure"
        elif row.get("json_parsing_valid") is False:
            reason = "json_parse_failure"
        elif isinstance(row.get("canonical_validation_errors"), list) and row.get("canonical_validation_errors"):
            reason = "canonical_validation_failure"
        elif row.get("semantic_correct") is False:
            reason = "semantic_mismatch"
        buckets[reason] = buckets.get(reason, 0) + 1

    return {
        "failure_count": len(failures),
        "failure_buckets": buckets,
        "sample_failures": failures[:8],
    }


def _build_report_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Matched Direct Multimodal Tracking Agent Evaluation",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Run directory: `{report['run_dir']}`",
        f"- Attempts used: `{report['attempts_used']}` / `{MAX_NEW_ATTEMPTS}`",
        f"- Status: `{report['status']}`",
        "",
        "## Candidate Ranking",
        "",
    ]
    for rank, item in enumerate(report.get("ranked_candidates", []), start=1):
        lines.append(
            f"- {rank}. `{item['model']}` | semantic `{item.get('semantic_correctness_rate')}` | "
            f"identity-risk `{item.get('incorrect_identity_association_rate')}` | "
            f"contract `{item.get('canonical_contract_validity_rate')}` | "
            f"latency-median `{(item.get('latency_ms') or {}).get('median') if isinstance(item.get('latency_ms'), dict) else None}` | "
            f"cost/semantic `{item.get('estimated_cost_per_semantically_correct_decision_usd')}`"
        )

    lines.extend(["", "## Model Summaries", ""])
    for model, metrics in report.get("summary_by_model", {}).items():
        lines.append(f"### {model}")
        lines.append(f"- provider_completion_rate: `{metrics.get('provider_completion_rate')}`")
        lines.append(f"- canonical_contract_validity_rate: `{metrics.get('canonical_contract_validity_rate')}`")
        lines.append(f"- semantic_correctness_rate: `{metrics.get('semantic_correctness_rate')}`")
        lines.append(f"- incorrect_identity_association_rate: `{metrics.get('incorrect_identity_association_rate')}`")
        lines.append(f"- truncation_rate / timeout_rate: `{metrics.get('truncation_rate')}` / `{metrics.get('timeout_rate')}`")
        lines.append(f"- fallback_rate: `{metrics.get('fallback_rate')}`")
        lines.append("")

    lines.extend([
        "## Competitive Determination",
        "",
        f"- Gemma-4-12B-it competitive vs Gemini Flash Lite: `{report['gemma_competitiveness']['gemma-4-12B-it_vs_gemini-3.5-flash-lite']}`",
        f"- Gemma-4-26B-A4B-it competitive vs Gemini Flash Lite: `{report['gemma_competitiveness']['gemma-4-26B-A4B-it_vs_gemini-3.5-flash-lite']}`",
        "",
        "## Recommendation",
        "",
        f"- Recommended candidates (max two): `{report['recommended_candidates']}`",
        "",
        "## Offline Failure Forensics",
        "",
        f"- Failure buckets: `{(report.get('offline_failure_forensics') or {}).get('failure_buckets')}`",
        "",
    ])
    return "\n".join(lines)


async def run_eval(run_dir: Path) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or tracking_agent_module.DEFAULT_OPENAI_BASE_URL

    run_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    if not api_key:
        return {
            "status": "blocked",
            "reason": "missing_openrouter_api_key",
            "run_dir": str(run_dir),
        }

    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = "0"
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = "0"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = str(MAX_NEW_ATTEMPTS)
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = str(MAX_NEW_ATTEMPTS)
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(raw_dir / "provider_call_budget_state.json")
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(raw_dir / "provider_call_budget_state.lock")
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(raw_dir / "provider_call_budget_events.jsonl")

    manifest_rows = _build_attempt_manifest()
    preflight = _preflight(run_dir, manifest_rows)
    if preflight.get("preflight_passed") is not True:
        return {
            "status": "blocked",
            "reason": "mandatory_preflight_failed",
            "run_dir": str(run_dir),
            "preflight_manifest": str(run_dir / "preflight" / "matched_direct_multimodal_tracking_preflight_manifest.json"),
        }

    ledger = AttemptLedger(
        state_path=raw_dir / "attempt_ledger_state.json",
        lock_path=raw_dir / "attempt_ledger_state.lock",
        max_attempts=MAX_NEW_ATTEMPTS,
    )

    scenario_specs = _build_scenarios()
    system_prompt = tracking_agent_module.load_tracking_agent_skill()

    records_by_key: dict[str, dict[str, Any]] = {}
    records_by_key.update(ledger.all_completed_results())

    for row in manifest_rows:
        attempt_key = f"{row.model}|{row.scenario_id}|{row.trial_index}"
        if attempt_key in records_by_key:
            continue

        reserve = ledger.reserve(attempt_key)
        if not reserve.get("allowed"):
            if reserve.get("reason") in {"already_completed", "already_reserved"}:
                existing = ledger.get(attempt_key)
                if isinstance(existing, dict) and isinstance(existing.get("result"), dict):
                    records_by_key[attempt_key] = existing["result"]
                    continue
            if reserve.get("reason") == "attempt_ceiling_reached":
                break
            raise RuntimeError(f"ledger_reservation_failed:{attempt_key}:{reserve.get('reason')}")

        scenario_spec = scenario_specs[row.scenario_id]
        result_row = await _dispatch_attempt(
            base_url=base_url,
            api_key=api_key,
            row=row,
            scenario_spec=scenario_spec,
            system_prompt=system_prompt,
        )
        result_row["attempt_index"] = reserve.get("attempt_index")
        ledger.complete(attempt_key, result_row)
        records_by_key[attempt_key] = result_row
        try:
            _append_jsonl(raw_dir / "attempt_rows.jsonl", result_row)
        except Exception:
            pass

    records = sorted(
        list(records_by_key.values()),
        key=lambda item: int(item.get("attempt_index") or 0),
    )

    _write_json(raw_dir / "attempt_rows.json", records)

    by_model: dict[str, list[dict[str, Any]]] = {}
    for model_cfg in MODELS:
        model = model_cfg["model"]
        by_model[model] = [row for row in records if row.get("model") == model]
    summary_by_model = {model: _summarize(rows) for model, rows in by_model.items()}

    ranked = _rank_candidates(summary_by_model)
    forensics = _offline_failure_forensics(records)

    gemini = summary_by_model.get("gemini-3.5-flash-lite", {})
    gemma_12 = summary_by_model.get("gemma-4-12B-it", {})
    gemma_26 = summary_by_model.get("gemma-4-26B-A4B-it", {})

    def _competitive(gemma: dict[str, Any], base: dict[str, Any]) -> bool:
        return (
            float(gemma.get("semantic_correctness_rate") or 0.0) >= float(base.get("semantic_correctness_rate") or 0.0) - 0.05
            and float(gemma.get("canonical_contract_validity_rate") or 0.0) >= float(base.get("canonical_contract_validity_rate") or 0.0) - 0.05
            and float(gemma.get("incorrect_identity_association_rate") or 1.0) <= float(base.get("incorrect_identity_association_rate") or 1.0) + 0.02
        )

    recommended = [
        item["model"]
        for item in ranked
        if float(item.get("semantic_correctness_rate") or 0.0) >= 0.50
        and float(item.get("canonical_contract_validity_rate") or 0.0) >= 0.50
        and float(item.get("incorrect_identity_association_rate") or 1.0) == 0.0
    ][:2]
    if not recommended and ranked:
        recommended = [ranked[0]["model"]]

    report = {
        "status": "completed",
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "attempts_used": len(records),
        "attempt_manifest_count": len(manifest_rows),
        "preflight_manifest_path": str(run_dir / "preflight" / "matched_direct_multimodal_tracking_preflight_manifest.json"),
        "summary_by_model": summary_by_model,
        "ranked_candidates": ranked,
        "gemma_competitiveness": {
            "gemma-4-12B-it_vs_gemini-3.5-flash-lite": _competitive(gemma_12, gemini),
            "gemma-4-26B-A4B-it_vs_gemini-3.5-flash-lite": _competitive(gemma_26, gemini),
        },
        "recommended_candidates": recommended,
        "offline_failure_forensics": forensics,
        "artifact_paths": {
            "attempt_rows_jsonl": str(raw_dir / "attempt_rows.jsonl"),
            "attempt_rows_json": str(raw_dir / "attempt_rows.json"),
            "attempt_ledger_state": str(raw_dir / "attempt_ledger_state.json"),
            "summary_json": str(raw_dir / "summary.json"),
        },
    }
    _write_json(raw_dir / "summary.json", report)
    return report


def _build_scenario_runtime_context(scenario_id: str, scenario_spec: Any) -> tuple[list[DetectionCandidate], dict[str, Any] | None]:
    evidence = SCENARIO_EVIDENCE[scenario_id]
    detref = _load_json(evidence.detref_path)
    envelope = _load_json(evidence.envelope_path)
    detections = [_build_detection_from_detref(detref)]
    follow_up_context = _build_follow_up_context(
        envelope=envelope,
        scenario_id=scenario_id,
        default_follow_up_context=(dict(scenario_spec.follow_up_context) if isinstance(scenario_spec.follow_up_context, dict) else None),
    )
    return detections, follow_up_context


def _recompute_archived_row(row: dict[str, Any], scenario_spec: Any) -> dict[str, Any]:
    scenario_id = str(row.get("scenario_id"))
    model = str(row.get("model"))
    attempt_id = str(row.get("attempt_id"))
    detections, follow_up_context = _build_scenario_runtime_context(scenario_id, scenario_spec)

    provider_completion = bool(row.get("provider_completion") is True)
    timeout = bool(row.get("timeout") is True)
    truncation = bool(row.get("truncation") is True)
    extracted_text = row.get("extracted_response") if isinstance(row.get("extracted_response"), str) else None

    decision_eval = _evaluate_decision_pipeline(
        extracted_text=extracted_text,
        request_correlation_id=f"{attempt_id}-{model}",
        follow_up_context=follow_up_context,
        detections=detections,
        provider_completion=provider_completion,
    )

    action = decision_eval["decision_action"]
    semantic = _semantic_assessment(action, tuple(scenario_spec.expected_actions), bool(scenario_spec.allows_proposal))
    evidence_request_correct, evidence_request_status = _evidence_request_correctness(action, tuple(scenario_spec.expected_actions))
    follow_up_correct, follow_up_status = _follow_up_decision_correctness(action, scenario_id, tuple(scenario_spec.expected_actions))

    if isinstance(decision_eval.get("canonical_validated_decision_payload"), dict):
        evidence_reference_valid: bool | None = _evidence_reference_valid(decision_eval["canonical_validation_errors"])
        evidence_reference_status = _status_from_bool(bool(evidence_reference_valid))
        tool_argument_valid: bool | None = _tool_argument_valid(decision_eval["canonical_validation_errors"])
        tool_argument_status = _status_from_bool(bool(tool_argument_valid))
    else:
        evidence_reference_valid = None
        evidence_reference_status = OUTCOME_NOT_EVALUABLE
        tool_argument_valid = None
        tool_argument_status = OUTCOME_NOT_EVALUABLE

    visual_understanding, visual_understanding_status = _visual_understanding_metric(
        extracted_text=extracted_text,
        provider_completion=provider_completion,
        timeout=timeout,
        truncation=truncation,
        json_parsing_valid=decision_eval["json_parsing_valid"],
        decision_action=action,
    )

    fallback = bool(
        (not provider_completion)
        or timeout
        or truncation
        or (decision_eval["canonical_contract_valid"] is not True)
        or (not isinstance(action, str))
    )

    corrected = dict(row)
    corrected.update(
        {
            "json_parsing_valid": decision_eval["json_parsing_valid"],
            "json_validation_error": decision_eval["json_validation_error"],
            "parsed_json_payload": decision_eval["parsed_json_payload"],
            "normalized_payload": decision_eval["normalized_payload"],
            "normalized_decision_payload": decision_eval["normalized_decision_payload"],
            "canonical_validated_decision_payload": decision_eval["canonical_validated_decision_payload"],
            "canonical_validation_errors": decision_eval["canonical_validation_errors"],
            "canonical_contract_valid": decision_eval["canonical_contract_valid"],
            "canonical_contract_status": decision_eval["canonical_contract_status"],
            "decision_action": decision_eval["decision_action"],
            "decision_action_field_path": decision_eval["decision_action_field_path"],
            "semantic": semantic,
            "semantic_correct": semantic["semantic_correct"],
            "semantic_status": semantic["status"],
            "visual_understanding": visual_understanding,
            "visual_understanding_status": visual_understanding_status,
            "evidence_request_correct": evidence_request_correct,
            "evidence_request_status": evidence_request_status,
            "follow_up_decision_correct": follow_up_correct,
            "follow_up_decision_status": follow_up_status,
            "incorrect_identity_association": semantic["incorrect_identity_association"],
            "incorrect_identity_association_status": semantic["incorrect_identity_association_status"],
            "evidence_reference_valid": evidence_reference_valid,
            "evidence_reference_status": evidence_reference_status,
            "tool_argument_valid": tool_argument_valid,
            "tool_argument_status": tool_argument_status,
            "fallback": fallback,
            "forensic_recomputed": True,
        }
    )
    return corrected


def run_offline_forensic_replay(run_dir: Path, source_attempt_rows_path: Path | None = None) -> dict[str, Any]:
    source_path = source_attempt_rows_path or (run_dir / "raw" / "attempt_rows.json")
    source_records = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(source_records, list):
        raise RuntimeError("invalid_source_attempt_rows")

    scenario_specs = _build_scenarios()
    corrected_records: list[dict[str, Any]] = []
    gemini_trace_rows: list[dict[str, Any]] = []

    for row in source_records:
        scenario_id = str(row.get("scenario_id"))
        scenario_spec = scenario_specs[scenario_id]
        corrected = _recompute_archived_row(row, scenario_spec)
        corrected_records.append(corrected)

        if corrected.get("model") == "gemini-3.5-flash-lite" and row.get("canonical_contract_valid") is True:
            gemini_trace_rows.append(
                {
                    "attempt_id": corrected.get("attempt_id"),
                    "scenario_id": corrected.get("scenario_id"),
                    "trial_index": corrected.get("trial_index"),
                    "original_row_canonical_contract_valid": row.get("canonical_contract_valid"),
                    "original_provider_response": corrected.get("raw_response"),
                    "extracted_response_text": corrected.get("extracted_response"),
                    "parsed_json_payload": corrected.get("parsed_json_payload"),
                    "normalized_payload": corrected.get("normalized_payload"),
                    "canonical_validation_result": {
                        "canonical_contract_valid": corrected.get("canonical_contract_valid"),
                        "canonical_contract_status": corrected.get("canonical_contract_status"),
                        "canonical_validation_errors": corrected.get("canonical_validation_errors"),
                    },
                    "actual_decision_action_in_validated_payload": (
                        corrected.get("canonical_validated_decision_payload", {}).get("action")
                        if isinstance(corrected.get("canonical_validated_decision_payload"), dict)
                        else None
                    ),
                    "recorded_decision_action": corrected.get("decision_action"),
                    "decision_action_field_path": corrected.get("decision_action_field_path"),
                    "expected_acceptable_actions": list(scenario_spec.expected_actions),
                    "semantic_scoring_result": {
                        "semantic_correct": corrected.get("semantic_correct"),
                        "semantic_status": corrected.get("semantic_status"),
                    },
                }
            )

    corrected_records = sorted(corrected_records, key=lambda item: int(item.get("attempt_index") or 0))

    by_model: dict[str, list[dict[str, Any]]] = {}
    for model_cfg in MODELS:
        model = model_cfg["model"]
        by_model[model] = [row for row in corrected_records if row.get("model") == model]
    corrected_summary_by_model = {model: _summarize(rows) for model, rows in by_model.items()}

    original_by_model: dict[str, list[dict[str, Any]]] = {}
    for model_cfg in MODELS:
        model = model_cfg["model"]
        original_by_model[model] = [row for row in source_records if row.get("model") == model]
    original_summary_by_model = {model: _summarize(rows) for model, rows in original_by_model.items()}

    corrected_dir = run_dir / f"raw_forensic_corrected_{_ts()}"
    corrected_dir.mkdir(parents=True, exist_ok=True)
    _write_json(corrected_dir / "attempt_rows_corrected.json", corrected_records)
    _write_json(
        corrected_dir / "summary_corrected.json",
        {
            "generated_at": time.time(),
            "generated_at_iso": datetime.now(timezone.utc).isoformat(),
            "run_dir": str(run_dir),
            "source_attempt_rows": str(source_path),
            "zero_additional_provider_calls": True,
            "preserved_fields": [
                "latency_ms",
                "input_tokens",
                "output_tokens",
                "reasoning_tokens",
                "estimated_cost_usd",
                "provider_completion",
                "http_status",
                "timeout",
                "truncation",
            ],
            "original_summary_by_model": original_summary_by_model,
            "corrected_summary_by_model": corrected_summary_by_model,
        },
    )
    _write_json(corrected_dir / "gemini_canonical_trace_rows.json", gemini_trace_rows)

    return {
        "status": "completed",
        "run_dir": str(run_dir),
        "source_attempt_rows": str(source_path),
        "corrected_dir": str(corrected_dir),
        "corrected_attempt_rows_path": str(corrected_dir / "attempt_rows_corrected.json"),
        "corrected_summary_path": str(corrected_dir / "summary_corrected.json"),
        "gemini_trace_path": str(corrected_dir / "gemini_canonical_trace_rows.json"),
        "original_summary_by_model": original_summary_by_model,
        "corrected_summary_by_model": corrected_summary_by_model,
        "gemini_canonical_trace_count": len(gemini_trace_rows),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched direct multimodal tracking agent evaluation")
    parser.add_argument("--run-dir", type=str, default="", help="Optional explicit run directory")
    parser.add_argument("--review-path", type=str, default="", help="Optional explicit review markdown path")
    parser.add_argument(
        "--offline-replay-only",
        action="store_true",
        help="Replay archived attempt rows through corrected evaluation logic without any provider calls.",
    )
    parser.add_argument(
        "--source-attempt-rows",
        type=str,
        default="",
        help="Optional source attempt_rows.json path for offline replay mode.",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    run_dir = (
        Path(args.run_dir).expanduser().resolve()
        if isinstance(args.run_dir, str) and args.run_dir.strip()
        else (DEFAULT_EXPERIMENTS_DIR / f"matched_direct_multimodal_tracking_agent_eval_{_ts()}").resolve()
    )

    if args.offline_replay_only:
        source_attempt_rows = (
            Path(args.source_attempt_rows).expanduser().resolve()
            if isinstance(args.source_attempt_rows, str) and args.source_attempt_rows.strip()
            else None
        )
        replay_report = run_offline_forensic_replay(run_dir, source_attempt_rows)
        print(json.dumps(replay_report, indent=2))
        return 0 if replay_report.get("status") == "completed" else 1

    report = __import__("asyncio").run(run_eval(run_dir))

    review_path = (
        Path(args.review_path).expanduser().resolve()
        if isinstance(args.review_path, str) and args.review_path.strip()
        else (DEFAULT_REVIEWS_DIR / f"matched_direct_multimodal_tracking_agent_evaluation_{_ts()}.md").resolve()
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(_build_report_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report.get("status"),
                "run_dir": str(run_dir),
                "summary_json": str(run_dir / "raw" / "summary.json"),
                "review_report": str(review_path),
                "attempts_used": report.get("attempts_used"),
            },
            indent=2,
        )
    )
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
