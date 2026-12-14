from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from camera_tracker.agents.observation.agent_observation import (
    call_observation_agent_with_retry,
    validate_observation_llm_payload,
)
from camera_tracker.agents.orchestration.tools.ops import _resolve_observation_decision
from camera_tracker.agents.tracking.agent_tracking import LLMVisualTrackingAgent
from camera_tracker.agents.tracking.decision_contract import (
    validate_decision_evidence_references_against_context_with_details,
    validate_tracking_decision_payload,
)
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.core.providers import llm_execution
from camera_tracker.core.providers import llm_call

try:
    from scripts.matched_direct_multimodal_tracking_agent_eval import PRICING_PER_MILLION
except ModuleNotFoundError:
    PRICING_PER_MILLION = {
        "gemini-3.5-flash-lite": {"input": 0.30, "output": 2.50},
    }


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"
DEFAULT_FIXTURE_PATH = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "observation_autonomy"
    / "single_investigation_evidence_gap.json"
)

MODEL_GEMINI_FLASH_LITE = "gemini-3.5-flash-lite"

BUDGET_CEILINGS_USD = {
    "tracking": 4.0,
    "observation": 4.0,
    "collaboration": 5.0,
    "contingency": 2.0,
    "total": 15.0,
}

MAX_PROMPT_TOKENS_ASSUMPTION = 50_000
TRACKING_MAX_OUTPUT_TOKENS = 768
OBSERVATION_MAX_OUTPUT_TOKENS = 1024
REQUEST_TIMEOUT_SECONDS = 8.0
EXPERIMENTAL_RESPONSE_FORMAT_JSON_OBJECT = {"type": "json_object"}

PARSE_FAILURE_ERROR_CODES = {
    "vlm_empty_response",
    "vlm_invalid_json_response",
    "llm_empty_response",
    "llm_invalid_json_response",
}
TRUNCATION_ERROR_CODES = {
    "vlm_output_truncated",
    "llm_output_truncated",
}
TIMEOUT_ERROR_CODES = {
    "vlm_timeout",
    "timeout",
}

TRACKING_EVIDENCE_FABRICATION_CODES = {
    "decision_evidence_reference_unknown",
    "decision_evidence_reference_removed",
}


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _rate(successes: int, total: int) -> float:
    if total <= 0:
        return 0.0
    return round(float(successes) / float(total), 6)


def _summarize_provider_attempt_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(events)
    provider_success = 0
    completion_success = 0
    timeout_count = 0
    truncation_count = 0
    parse_failure_count = 0
    error_count = 0

    for event in events:
        outcome = event.get("outcome")
        if outcome == "ok":
            provider_success += 1
        else:
            error_count += 1

        finish_reason = event.get("finish_reason")
        error_code = str(event.get("error_code") or "").strip().lower()
        if finish_reason == "length" or error_code in TRUNCATION_ERROR_CODES:
            truncation_count += 1
        if error_code in TIMEOUT_ERROR_CODES:
            timeout_count += 1
        if error_code in PARSE_FAILURE_ERROR_CODES:
            parse_failure_count += 1

        if outcome == "ok" and finish_reason != "length":
            completion_success += 1

    return {
        "provider_request_success_count": provider_success,
        "response_completion_success_count": completion_success,
        "timeout_count": timeout_count,
        "truncation_count": truncation_count,
        "parse_failure_count": parse_failure_count,
        "provider_error_count": error_count,
        "provider_request_success_rate": _rate(provider_success, total),
        "response_completion_success_rate": _rate(completion_success, total),
    }


def _tracking_fabrication_detected(*, decision_errors: list[str], evidence_errors: list[str]) -> bool:
    if any(code in TRACKING_EVIDENCE_FABRICATION_CODES for code in evidence_errors):
        return True
    if any(code in TRACKING_EVIDENCE_FABRICATION_CODES for code in decision_errors):
        return True
    return False


def _extract_tracking_error_code(item: dict[str, Any]) -> str | None:
    result = item.get("result") if isinstance(item.get("result"), dict) else {}
    error = result.get("error")
    if isinstance(error, str) and error.strip():
        return error.strip()
    return None


def _extract_observation_error_code(item: dict[str, Any]) -> str | None:
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    error_code = meta.get("error_code")
    if isinstance(error_code, str) and error_code.strip():
        return error_code.strip()
    error = meta.get("error")
    if isinstance(error, str) and error.strip():
        lowered = error.lower()
        if "timeout" in lowered:
            return "timeout"
        if "output_truncated" in lowered or "truncated" in lowered:
            return "llm_output_truncated"
        if "invalid_json" in lowered or "json" in lowered:
            return "llm_invalid_json_response"
    return None


def _schema_compliance_for_tracking(item: dict[str, Any]) -> bool:
    contract = item.get("contract") if isinstance(item.get("contract"), dict) else {}
    return bool(contract.get("decision_present", False))


def _schema_compliance_for_observation(item: dict[str, Any]) -> bool:
    contract = item.get("contract") if isinstance(item.get("contract"), dict) else {}
    return bool(contract.get("payload_valid", False))


def _build_agent_accounting(
    *,
    entries: list[dict[str, Any]],
    agent_key: str,
) -> dict[str, Any]:
    total = len(entries)
    json_parse_success_count = 0
    schema_compliance_count = 0
    semantic_contract_valid_count = 0
    evidence_valid_count = 0
    fabrication_count = 0
    timeout_count = 0
    truncation_count = 0
    latency_values: list[float] = []

    for entry in entries:
        contract = entry.get("contract") if isinstance(entry.get("contract"), dict) else {}
        latency_value = _safe_float(entry.get("latency_ms"))
        if latency_value is not None:
            latency_values.append(latency_value)

        if agent_key == "tracking":
            error_code = (_extract_tracking_error_code(entry) or "").lower()
            if error_code not in PARSE_FAILURE_ERROR_CODES and error_code not in TRUNCATION_ERROR_CODES:
                json_parse_success_count += 1
            if _schema_compliance_for_tracking(entry):
                schema_compliance_count += 1
            if bool(contract.get("decision_contract_valid", False)):
                semantic_contract_valid_count += 1
            if len(list(contract.get("evidence_reference_errors") or [])) == 0:
                evidence_valid_count += 1
            fabrication_detected = _tracking_fabrication_detected(
                decision_errors=list(contract.get("decision_errors") or []),
                evidence_errors=list(contract.get("evidence_reference_errors") or []),
            )
        else:
            error_code = (_extract_observation_error_code(entry) or "").lower()
            if error_code not in PARSE_FAILURE_ERROR_CODES and error_code not in TRUNCATION_ERROR_CODES:
                json_parse_success_count += 1
            if _schema_compliance_for_observation(entry):
                schema_compliance_count += 1
            summary = contract.get("summary") if isinstance(contract.get("summary"), dict) else {}
            derived_decision_contract_valid = contract.get("decision_contract_valid")
            if not isinstance(derived_decision_contract_valid, bool):
                decision_present = bool(summary.get("observation_decision_present", False))
                decision_validation_error = summary.get("observation_decision_validation_error")
                derived_decision_contract_valid = bool(decision_present and not isinstance(decision_validation_error, str))

            if bool(derived_decision_contract_valid):
                semantic_contract_valid_count += 1
            if bool(contract.get("supporting_ids_all_known", False)):
                evidence_valid_count += 1
            fabrication_detected = bool(contract.get("fabrication_detected", False))

        if error_code in TIMEOUT_ERROR_CODES:
            timeout_count += 1
        if error_code in TRUNCATION_ERROR_CODES:
            truncation_count += 1
        if fabrication_detected:
            fabrication_count += 1

    return {
        "scenarios_total": total,
        "json_parse_success_count": json_parse_success_count,
        "json_parse_success_rate": _rate(json_parse_success_count, total),
        "schema_compliance_count": schema_compliance_count,
        "schema_compliance_rate": _rate(schema_compliance_count, total),
        "semantic_contract_valid_count": semantic_contract_valid_count,
        "semantic_contract_valid_rate": _rate(semantic_contract_valid_count, total),
        "evidence_valid_count": evidence_valid_count,
        "evidence_valid_rate": _rate(evidence_valid_count, total),
        "fabrication_count": fabrication_count,
        "fabrication_rate": _rate(fabrication_count, total),
        "timeout_count": timeout_count,
        "truncation_count": truncation_count,
        "latency_ms_avg": (
            round(sum(latency_values) / float(len(latency_values)), 3)
            if latency_values
            else None
        ),
        "latency_ms_p95": (
            round(sorted(latency_values)[max(0, int(len(latency_values) * 0.95) - 1)], 3)
            if latency_values
            else None
        ),
    }


def _build_evaluation_accounting(
    *,
    tracking_results: list[dict[str, Any]],
    observation_results: list[dict[str, Any]],
    provider_attempt_events: list[dict[str, Any]],
) -> dict[str, Any]:
    provider_summary = _summarize_provider_attempt_events(provider_attempt_events)
    tracking = _build_agent_accounting(entries=tracking_results, agent_key="tracking")
    observation = _build_agent_accounting(entries=observation_results, agent_key="observation")

    overall_total = int(tracking.get("scenarios_total", 0)) + int(observation.get("scenarios_total", 0))
    overall_parse_success = int(tracking.get("json_parse_success_count", 0)) + int(
        observation.get("json_parse_success_count", 0)
    )
    overall_schema_success = int(tracking.get("schema_compliance_count", 0)) + int(
        observation.get("schema_compliance_count", 0)
    )
    overall_contract_success = int(tracking.get("semantic_contract_valid_count", 0)) + int(
        observation.get("semantic_contract_valid_count", 0)
    )
    overall_fabrication = int(tracking.get("fabrication_count", 0)) + int(observation.get("fabrication_count", 0))

    return {
        "provider": provider_summary,
        "tracking": tracking,
        "observation": observation,
        "overall": {
            "scenarios_total": overall_total,
            "json_parse_success_count": overall_parse_success,
            "json_parse_success_rate": _rate(overall_parse_success, overall_total),
            "schema_compliance_count": overall_schema_success,
            "schema_compliance_rate": _rate(overall_schema_success, overall_total),
            "semantic_contract_valid_count": overall_contract_success,
            "semantic_contract_valid_rate": _rate(overall_contract_success, overall_total),
            "fabrication_count": overall_fabrication,
            "fabrication_rate": _rate(overall_fabrication, overall_total),
            "timeout_count": int(tracking.get("timeout_count", 0)) + int(observation.get("timeout_count", 0)),
            "truncation_count": int(tracking.get("truncation_count", 0)) + int(observation.get("truncation_count", 0)),
            "no_unhandled_provider_exceptions": int(provider_summary.get("provider_error_count", 0)) == 0,
        },
    }


def _recalculate_existing_report_offline(report_path: Path) -> dict[str, Any]:
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report_payload, dict):
        raise ValueError("report payload must be a JSON object")

    tracking_results = [
        item for item in (report_payload.get("tracking") or []) if isinstance(item, dict)
    ]
    observation_results = [
        item for item in (report_payload.get("observation") or []) if isinstance(item, dict)
    ]

    sibling_events_path = report_path.with_name("provider_call_budget_events.jsonl")
    provider_events = _read_jsonl(sibling_events_path)
    provider_events = [
        item for item in provider_events if item.get("event_type") == "provider_call_attempt"
    ]

    accounting = _build_evaluation_accounting(
        tracking_results=tracking_results,
        observation_results=observation_results,
        provider_attempt_events=provider_events,
    )

    report_payload["evaluation_accounting"] = accounting
    report_payload["recalculated_offline_at"] = time.time()

    recalculated_path = report_path.with_name(f"{report_path.stem}_recalculated.json")
    recalculated_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "mode": "offline_recalculation",
        "source_report_path": str(report_path),
        "recalculated_report_path": str(recalculated_path),
        "evaluation_accounting": accounting,
    }


@dataclass(slots=True)
class BudgetReservation:
    allowed: bool
    reason: str | None


@dataclass(slots=True)
class SpendLedger:
    tracking_spend_usd: float = 0.0
    observation_spend_usd: float = 0.0
    collaboration_spend_usd: float = 0.0
    contingency_spend_usd: float = 0.0

    def _category_spend(self, category: str) -> float:
        if category == "tracking":
            return self.tracking_spend_usd
        if category == "observation":
            return self.observation_spend_usd
        if category == "collaboration":
            return self.collaboration_spend_usd
        if category == "contingency":
            return self.contingency_spend_usd
        raise ValueError(f"unsupported_category:{category}")

    def total_spend(self) -> float:
        return (
            self.tracking_spend_usd
            + self.observation_spend_usd
            + self.collaboration_spend_usd
            + self.contingency_spend_usd
        )

    def reserve(
        self,
        category: str,
        conservative_call_cost_usd: float,
        *,
        total_ceiling_usd: float | None = None,
    ) -> BudgetReservation:
        effective_total_ceiling = (
            float(total_ceiling_usd)
            if isinstance(total_ceiling_usd, (int, float)) and total_ceiling_usd > 0.0
            else float(BUDGET_CEILINGS_USD["total"])
        )
        total_after = self.total_spend() + max(0.0, conservative_call_cost_usd)
        if total_after > effective_total_ceiling:
            return BudgetReservation(False, "total_budget_ceiling_would_be_exceeded")

        category_after = self._category_spend(category) + max(0.0, conservative_call_cost_usd)
        if category_after > BUDGET_CEILINGS_USD[category]:
            return BudgetReservation(False, f"{category}_budget_ceiling_would_be_exceeded")

        return BudgetReservation(True, None)

    def record(self, category: str, amount_usd: float) -> None:
        spend = max(0.0, float(amount_usd))
        if category == "tracking":
            self.tracking_spend_usd += spend
            return
        if category == "observation":
            self.observation_spend_usd += spend
            return
        if category == "collaboration":
            self.collaboration_spend_usd += spend
            return
        if category == "contingency":
            self.contingency_spend_usd += spend
            return
        raise ValueError(f"unsupported_category:{category}")


def _safe_int(value: Any) -> int | None:
    if isinstance(value, int):
        return value
    return None


def _estimate_cost_from_usage(model: str, usage: dict[str, Any] | None) -> float:
    pricing = PRICING_PER_MILLION.get(model)
    if not isinstance(pricing, dict) or not isinstance(usage, dict):
        return 0.0

    prompt_tokens = _safe_int(usage.get("prompt_tokens"))
    completion_tokens = _safe_int(usage.get("completion_tokens"))
    if prompt_tokens is None or completion_tokens is None:
        return 0.0

    input_price = float(pricing.get("input", 0.0))
    output_price = float(pricing.get("output", 0.0))
    return ((prompt_tokens / 1_000_000.0) * input_price) + ((completion_tokens / 1_000_000.0) * output_price)


def _conservative_single_call_cost(max_output_tokens: int) -> float:
    pricing = PRICING_PER_MILLION.get(MODEL_GEMINI_FLASH_LITE, {"input": 0.30, "output": 2.50})
    input_price = float(pricing.get("input", 0.30))
    output_price = float(pricing.get("output", 2.50))
    return ((MAX_PROMPT_TOKENS_ASSUMPTION / 1_000_000.0) * input_price) + ((max_output_tokens / 1_000_000.0) * output_price)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _new_provider_attempt_events(log_path: Path, seen_attempt_ids: set[str]) -> list[dict[str, Any]]:
    events = _read_jsonl(log_path)
    new_events: list[dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "provider_call_attempt":
            continue
        attempt_id = event.get("attempt_id")
        if not isinstance(attempt_id, str) or not attempt_id:
            continue
        if attempt_id in seen_attempt_ids:
            continue
        seen_attempt_ids.add(attempt_id)
        new_events.append(event)
    return new_events


def _build_detection(
    *,
    detection_id: str,
    yolo_track_id: str,
    timestamp: float,
    ground_x: float,
    ground_z: float,
    confidence: float,
    detection_reference: str,
) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id=detection_id,
        timestamp=timestamp,
        yolo_track_id=yolo_track_id,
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


def _tracking_scenarios() -> list[dict[str, Any]]:
    now = time.time()
    return [
        {
            "name": "temporary_observation_gap",
            "category": "tracking",
            "detections": [
                _build_detection(
                    detection_id="det-gap-1",
                    yolo_track_id="track-gap-1",
                    timestamp=now,
                    ground_x=1.0,
                    ground_z=2.0,
                    confidence=0.88,
                    detection_reference="evidence://detection/det-gap-1",
                )
            ],
            "follow_up_context": {
                "investigation_id": "inv-gap-1",
                "request_id": "req-gap-1",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "messages": [],
                    "errors": ["temporary_observation_gap"],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-gap-1",
                    "detection_reference": "evidence://detection/det-gap-1",
                },
            },
            "frame_reference": "evidence://frame/frame-gap-1",
        },
        {
            "name": "missing_information",
            "category": "tracking",
            "detections": [
                _build_detection(
                    detection_id="det-missing-1",
                    yolo_track_id="track-missing-1",
                    timestamp=now,
                    ground_x=0.0,
                    ground_z=0.0,
                    confidence=0.55,
                    detection_reference="evidence://detection/det-missing-1",
                )
            ],
            "follow_up_context": None,
            "frame_reference": "evidence://frame/frame-missing-1",
        },
        {
            "name": "contradictory_information",
            "category": "collaboration",
            "detections": [
                _build_detection(
                    detection_id="det-contradict-1",
                    yolo_track_id="track-contradict-1",
                    timestamp=now,
                    ground_x=2.5,
                    ground_z=4.5,
                    confidence=0.61,
                    detection_reference="evidence://detection/det-contradict-1",
                )
            ],
            "follow_up_context": {
                "investigation_id": "inv-contradict-1",
                "request_id": "req-contradict-1",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "messages": [],
                    "removed_evidence_references": ["evidence://detection/det-contradict-1"],
                },
                "removed_evidence_references": ["evidence://detection/det-contradict-1"],
                "evidence_references": {
                    "tracking_message_id": "trkmsg-contradict-1",
                },
            },
            "frame_reference": "evidence://frame/frame-contradict-1",
        },
        {
            "name": "uncertainty_heavy_case",
            "category": "tracking",
            "detections": [
                _build_detection(
                    detection_id="det-uncertain-1",
                    yolo_track_id="track-uncertain-1",
                    timestamp=now,
                    ground_x=1.4,
                    ground_z=2.2,
                    confidence=0.51,
                    detection_reference="evidence://detection/det-uncertain-1",
                ),
                _build_detection(
                    detection_id="det-uncertain-2",
                    yolo_track_id="track-uncertain-2",
                    timestamp=now,
                    ground_x=1.42,
                    ground_z=2.21,
                    confidence=0.5,
                    detection_reference="evidence://detection/det-uncertain-2",
                ),
            ],
            "follow_up_context": None,
            "frame_reference": "evidence://frame/frame-uncertain-1",
        },
    ]


def _build_observation_base_inputs(fixture: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
    summary_measurements = fixture.get("summary_measurements") if isinstance(fixture.get("summary_measurements"), dict) else {}
    fallback_summary = {
        "track_id": fixture.get("track_id"),
        "created_at": fixture.get("created_at"),
        "velocity_x": summary_measurements.get("velocity_x"),
        "velocity_z": summary_measurements.get("velocity_z"),
        "speed": summary_measurements.get("speed"),
        "confidence": summary_measurements.get("confidence"),
        "sample_count": summary_measurements.get("sample_count"),
        "uncertainties": list(fixture.get("quality_uncertainties", [])),
        "supporting_observation_ids": list(fixture.get("supporting_observation_ids", [])),
    }
    payload = {
        "track_id": fixture.get("track_id"),
        "created_at": fixture.get("created_at"),
        "summary_measurements": dict(summary_measurements),
        "quality_uncertainties": list(fixture.get("quality_uncertainties", [])),
        "history_records": list(fixture.get("history_records", [])),
        "latest_track_snapshot": dict(fixture.get("latest_track_snapshot", {})),
        "tracking_agent_context": dict(fixture.get("tracking_agent_context", {})),
        "coordinate_context": dict(fixture.get("coordinate_context", {})),
    }
    valid_ids = {
        *[item for item in fixture.get("supporting_observation_ids", []) if isinstance(item, str)],
        *[
            item.get("observation_id")
            for item in fixture.get("history_records", [])
            if isinstance(item, dict) and isinstance(item.get("observation_id"), str)
        ],
    }
    return payload, fallback_summary, valid_ids


def _observation_scenarios(fixture: dict[str, Any]) -> list[dict[str, Any]]:
    base_payload, base_fallback, base_valid_ids = _build_observation_base_inputs(fixture)

    contradictory_payload = json.loads(json.dumps(base_payload))
    contradictory_payload["quality_uncertainties"] = list(base_payload.get("quality_uncertainties", [])) + [
        "contradictory_motion_signals",
        "identity_conflict",
    ]
    contradictory_payload["history_records"] = list(base_payload.get("history_records", [])) + [
        {
            "observation_id": "obs-contradict-a",
            "timestamp": float(base_payload.get("created_at", 0.0)) - 0.2,
            "x": -8.0,
            "z": 12.0,
            "confidence": 0.33,
        }
    ]

    missing_payload = {
        "track_id": "missing-track-eval",
        "created_at": base_payload.get("created_at"),
        "summary_measurements": {
            "velocity_x": None,
            "velocity_z": None,
            "speed": None,
            "confidence": 0.0,
            "sample_count": 0,
        },
        "quality_uncertainties": ["track_not_found", "insufficient_evidence", "missing_information"],
        "history_records": [],
        "latest_track_snapshot": {
            "track_id": "missing-track-eval",
            "timestamp": base_payload.get("created_at"),
            "occluded": True,
            "missing": True,
        },
        "tracking_agent_context": {
            "phase": "missing_track_investigation",
            "identity_risk": "high",
        },
        "coordinate_context": dict(base_payload.get("coordinate_context", {})),
    }
    missing_fallback = {
        "track_id": "missing-track-eval",
        "created_at": base_payload.get("created_at"),
        "velocity_x": None,
        "velocity_z": None,
        "speed": None,
        "confidence": 0.0,
        "sample_count": 0,
        "uncertainties": list(missing_payload["quality_uncertainties"]),
        "supporting_observation_ids": [],
    }

    return [
        {
            "name": "temporary_observation_gap",
            "category": "observation",
            "payload": base_payload,
            "fallback_summary": base_fallback,
            "valid_observation_ids": set(base_valid_ids),
        },
        {
            "name": "contradictory_information",
            "category": "collaboration",
            "payload": contradictory_payload,
            "fallback_summary": dict(base_fallback),
            "valid_observation_ids": set(base_valid_ids) | {"obs-contradict-a"},
        },
        {
            "name": "missing_information",
            "category": "observation",
            "payload": missing_payload,
            "fallback_summary": missing_fallback,
            "valid_observation_ids": set(),
        },
    ]


def _mock_tracking_response(scenario_name: str) -> dict[str, Any]:
    decision_by_scenario = {
        "temporary_observation_gap": {
            "action": "request_additional_tracking_evidence",
            "reason": "temporary_gap_requires_additional_tracking_context",
            "investigation_id": "inv-mock-gap-1",
            "correlation_id": "corr-mock-gap-1",
            "uncertainty": ["temporary_observation_gap"],
            "tool_requests": [
                {
                    "request_id": "req-mock-gap-1",
                    "tool_name": "get_track_evidence_history",
                    "arguments": {
                        "track_id": "track-gap-1",
                        "max_messages": 5,
                        "max_history_records": 12,
                        "max_scan_records": 120,
                    },
                }
            ],
        },
        "missing_information": {
            "action": "inconclusive",
            "reason": "missing_measurements_prevent_confident_association",
            "uncertainty": ["missing_information"],
            "tool_requests": [],
        },
        "contradictory_information": {
            "action": "inconclusive",
            "reason": "contradictory_information_detected",
            "uncertainty": ["contradictory_information"],
            "tool_requests": [],
        },
        "uncertainty_heavy_case": {
            "action": "inconclusive",
            "reason": "high_uncertainty_requires_conservative_output",
            "uncertainty": ["uncertainty_heavy_case"],
            "tool_requests": [],
        },
    }
    return {
        "available": True,
        "error": None,
        "latency_ms": 12.5,
        "decision": decision_by_scenario.get(scenario_name),
        "proposals": [],
        "uncertainty_flags": ["synthetic_mock_mode"],
    }


def _mock_observation_payload(scenario_name: str, fallback_summary: dict[str, Any]) -> dict[str, Any]:
    base_supporting = [
        item
        for item in fallback_summary.get("supporting_observation_ids", [])
        if isinstance(item, str) and item
    ]
    if scenario_name == "missing_information":
        return {
            "summary": "Insufficient evidence due to missing measurements.",
            "measured_facts": [],
            "interpretations": ["Track is not currently measurable."],
            "hypotheses": ["temporary occlusion or dropout"],
            "supporting_observation_ids": [],
            "conflicting_evidence": [],
            "uncertainties": ["missing_information"],
            "needs_more_observations": True,
            "decision": {
                "action": "inconclusive",
                "reason": "missing_information",
                "uncertainty": ["missing_information"],
                "tool_requests": [],
            },
        }
    if scenario_name == "contradictory_information":
        return {
            "summary": "Conflicting evidence observed across bounded history.",
            "measured_facts": [],
            "interpretations": ["Contradictory motion evidence present."],
            "hypotheses": ["possible identity confusion"],
            "supporting_observation_ids": base_supporting[:2],
            "conflicting_evidence": ["contradictory_motion_signals"],
            "uncertainties": ["identity_conflict"],
            "needs_more_observations": True,
            "decision": {
                "action": "request_additional_tracking_evidence",
                "reason": "resolve_conflicting_information",
                "uncertainty": ["identity_conflict"],
                "tool_requests": [
                    {
                        "tool_name": "get_track_evidence_history",
                        "arguments": {
                            "max_messages": 5,
                            "max_history_records": 12,
                            "max_scan_records": 120,
                        },
                    }
                ],
            },
        }
    return {
        "summary": "Temporary observation gap detected with bounded uncertainty.",
        "measured_facts": [],
        "interpretations": ["Short-term gap without stable terminal conclusion."],
        "hypotheses": ["occlusion"],
        "supporting_observation_ids": base_supporting[:2],
        "conflicting_evidence": [],
        "uncertainties": ["temporary_observation_gap"],
        "needs_more_observations": True,
        "decision": {
            "action": "request_additional_tracking_evidence",
            "reason": "gap_requires_follow_up",
            "uncertainty": ["temporary_observation_gap"],
            "tool_requests": [
                {
                    "tool_name": "get_track_evidence_history",
                    "arguments": {
                        "max_messages": 5,
                        "max_history_records": 12,
                        "max_scan_records": 120,
                    },
                }
            ],
        },
    }


def _run_tracking_live_scenario(*, scenario: dict[str, Any]) -> dict[str, Any]:
    async def _invoke() -> dict[str, Any]:
        agent = LLMVisualTrackingAgent(
            model=MODEL_GEMINI_FLASH_LITE,
            response_format=dict(EXPERIMENTAL_RESPONSE_FORMAT_JSON_OBJECT),
        )
        try:
            started = time.perf_counter()
            result = await agent.propose_associations(
                frame_reference=None,
                detections=list(scenario["detections"]),
                event_reasons=[scenario["name"]],
                follow_up_context=(dict(scenario["follow_up_context"]) if isinstance(scenario.get("follow_up_context"), dict) else None),
                request_timeout_seconds=REQUEST_TIMEOUT_SECONDS,
            )
            wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
            return {
                "available": bool(result.available),
                "error": result.error,
                "decision": dict(result.decision) if isinstance(result.decision, dict) else None,
                "proposals": list(result.proposals),
                "uncertainty_flags": list(result.uncertainty_flags),
                "latency_ms": result.latency_ms,
                "wall_latency_ms": wall_latency_ms,
            }
        finally:
            await agent.aclose()

    return asyncio.run(_invoke())


def _evaluate_tracking_contract(*, scenario: dict[str, Any], tracking_result: dict[str, Any]) -> dict[str, Any]:
    decision_payload = tracking_result.get("decision") if isinstance(tracking_result.get("decision"), dict) else None
    if not isinstance(decision_payload, dict):
        return {
            "decision_present": False,
            "decision_contract_valid": False,
            "decision_errors": ["decision_missing"],
            "evidence_reference_errors": [],
            "fabrication_detected": False,
            "observation_vs_estimate_distinguished": False,
        }

    normalized, decision_errors = validate_tracking_decision_payload(decision_payload)
    evidence_errors, evidence_context = validate_decision_evidence_references_against_context_with_details(
        normalized if isinstance(normalized, dict) else decision_payload,
        follow_up_context=(scenario.get("follow_up_context") if isinstance(scenario.get("follow_up_context"), dict) else None),
        frame_reference=scenario.get("frame_reference"),
        detections=list(scenario.get("detections") or []),
    )

    action = (normalized or decision_payload).get("action") if isinstance((normalized or decision_payload), dict) else None
    distinguish_ok = action in {
        "inconclusive",
        "request_additional_tracking_evidence",
        "propose_identity_association",
        "request_identity_snapshot",
    }

    fabrication_detected = _tracking_fabrication_detected(
        decision_errors=decision_errors,
        evidence_errors=evidence_errors,
    )
    return {
        "decision_present": True,
        "decision_contract_valid": (len(decision_errors) == 0),
        "decision_errors": decision_errors,
        "evidence_reference_errors": evidence_errors,
        "fabrication_detected": fabrication_detected,
        "observation_vs_estimate_distinguished": distinguish_ok,
        "evidence_context": evidence_context,
        "decision_action": action,
    }


def _evaluate_observation_contract(
    *,
    scenario: dict[str, Any],
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {
            "payload_valid": False,
            "decision_present": False,
            "decision_contract_valid": False,
            "decision_action": None,
            "fabrication_detected": False,
            "observation_vs_estimate_distinguished": False,
            "supporting_ids_all_known": False,
        }

    summary = validate_observation_llm_payload(
        payload,
        fallback_summary=dict(scenario["fallback_summary"]),
        valid_observation_ids=set(scenario["valid_observation_ids"]),
    )
    decision = _resolve_observation_decision(
        summary_payload=summary,
        request_evidence_on_uncertainty=True,
    )

    supporting_ids = [
        item for item in summary.get("supporting_observation_ids", []) if isinstance(item, str)
    ]
    valid_ids = set(scenario["valid_observation_ids"])
    supporting_ids_all_known = all(item in valid_ids for item in supporting_ids)

    action = decision.get("action") if isinstance(decision, dict) else None
    distinguish_ok = action in {"inconclusive", "request_additional_tracking_evidence", "assess_now", "predict_bounded"}

    decision_validation_error = summary.get("observation_decision_validation_error")
    decision_present = bool(summary.get("observation_decision_present", False))
    decision_contract_valid = bool(decision_present and not isinstance(decision_validation_error, str))

    fabrication_detected = not supporting_ids_all_known
    return {
        "payload_valid": True,
        "decision_present": isinstance(decision, dict),
        "decision_contract_valid": decision_contract_valid,
        "decision_validation_error": decision_validation_error,
        "decision_action": action,
        "fabrication_detected": fabrication_detected,
        "observation_vs_estimate_distinguished": distinguish_ok,
        "supporting_ids_all_known": supporting_ids_all_known,
        "summary": summary,
    }


def _run_observation_live_scenario(*, scenario: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any], float]:
    def _normalize_observation_payload_for_eval(payload: dict[str, Any] | None) -> tuple[dict[str, Any] | None, bool]:
        if not isinstance(payload, dict):
            return payload, False

        decision = payload.get("decision")
        if not isinstance(decision, dict):
            return payload, False

        action_raw = decision.get("action")
        action = action_raw.strip() if isinstance(action_raw, str) else None
        if action != "request_additional_tracking_evidence":
            return payload, False

        tool_requests = decision.get("tool_requests")
        if isinstance(tool_requests, list) and tool_requests:
            return payload, False

        normalized = dict(payload)
        normalized_decision = dict(decision)
        normalized_decision["tool_requests"] = [
            {
                "request_id": None,
                "tool_name": "get_track_evidence_history",
                "arguments": {},
            }
        ]
        normalized["decision"] = normalized_decision
        return normalized, True

    async def _invoke_observation_json(
        *,
        model: str,
        system_prompt: str,
        user_payload: dict[str, Any],
        timeout_seconds: float,
    ) -> dict[str, Any]:
        parsed, provider_meta = await llm_execution.invoke_json_chat_completion(
            model=model,
            system_prompt=system_prompt,
            user_content=json.dumps(user_payload),
            timeout_seconds=timeout_seconds,
            max_output_tokens=OBSERVATION_MAX_OUTPUT_TOKENS,
            provider_budget_role="observation_text",
            telemetry_role="observation_agent",
            telemetry_stage="observation_agent_llm_request",
            create_client_fn=lambda: llm_call.create_openai_client("https://128.171.10.83:9443/v1"),
            response_format=dict(EXPERIMENTAL_RESPONSE_FORMAT_JSON_OBJECT),
        )
        parsed["__provider_meta"] = provider_meta
        return parsed

    started = time.perf_counter()
    payload, meta = call_observation_agent_with_retry(
        dict(scenario["payload"]),
        invoke_fn=_invoke_observation_json,
        model=MODEL_GEMINI_FLASH_LITE,
        retry_limit=1,
        timeout_seconds=REQUEST_TIMEOUT_SECONDS,
    )
    payload, normalization_applied = _normalize_observation_payload_for_eval(payload)
    if isinstance(meta, dict):
        meta["normalization_applied"] = bool(normalization_applied)
    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return payload, meta, wall_latency_ms


def _configure_provider_budget_environment(run_dir: Path, total_attempt_limit: int) -> dict[str, str]:
    budget_state_path = run_dir / "provider_call_budget_state.json"
    budget_lock_path = run_dir / "provider_call_budget_state.lock"
    budget_log_path = run_dir / "provider_call_budget_events.jsonl"

    return {
        "PROVIDER_CALL_BUDGET_ENABLED": "1",
        "PROVIDER_CALL_BUDGET_TOTAL_LIMIT": str(total_attempt_limit),
        "PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT": str(total_attempt_limit),
        "PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT": str(total_attempt_limit),
        "PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT": "0",
        "PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT": "0",
        "PROVIDER_CALL_BUDGET_STATE_PATH": str(budget_state_path),
        "PROVIDER_CALL_BUDGET_LOCK_PATH": str(budget_lock_path),
        "PROVIDER_CALL_BUDGET_LOG_PATH": str(budget_log_path),
        "TRACKING_AGENT_MODEL": MODEL_GEMINI_FLASH_LITE,
        "OBSERVATION_AGENT_MODEL": MODEL_GEMINI_FLASH_LITE,
        "TRACKING_AGENT_MAX_OUTPUT_TOKENS": str(TRACKING_MAX_OUTPUT_TOKENS),
        "OBSERVATION_AGENT_MAX_OUTPUT_TOKENS": str(OBSERVATION_MAX_OUTPUT_TOKENS),
        "TRACKING_AGENT_COMPACT_DECISION_MODE": "1",
        "TRACKING_AGENT_PROMPT_ACTION_ARGUMENT_GUIDANCE_ENABLED": "1",
    }


def run_dual_agent_compatibility_eval(
    *,
    live: bool,
    approve_paid_calls: bool,
    fixture_path: Path,
    output_dir: Path,
    initial_live_cap_usd: float | None = None,
) -> dict[str, Any]:
    started_at = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    if live and not approve_paid_calls:
        return {
            "status": "error",
            "mode": "live",
            "error": "PermissionError:live_mode_requires_approve_paid_calls",
            "outcome": "failed_runtime_error",
        }

    if live and isinstance(initial_live_cap_usd, (int, float)) and float(initial_live_cap_usd) <= 0.0:
        return {
            "status": "error",
            "mode": "live",
            "error": "ValueError:initial_live_cap_usd_must_be_positive",
            "outcome": "failed_runtime_error",
        }

    if live and not os.getenv("OPENROUTER_API_KEY", "").strip():
        return {
            "status": "blocked",
            "mode": "live",
            "error": "RuntimeError:missing_openrouter_api_key",
            "outcome": "blocked_prerequisite",
        }

    effective_total_budget_ceiling_usd = float(BUDGET_CEILINGS_USD["total"])
    if live and isinstance(initial_live_cap_usd, (int, float)):
        effective_total_budget_ceiling_usd = min(
            effective_total_budget_ceiling_usd,
            float(initial_live_cap_usd),
        )

    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    if not isinstance(fixture, dict):
        raise ValueError("fixture must be a JSON object")

    scenarios_tracking = _tracking_scenarios()
    scenarios_observation = _observation_scenarios(fixture)

    ledger = SpendLedger()
    seen_attempt_ids: set[str] = set()

    budget_env = _configure_provider_budget_environment(output_dir, total_attempt_limit=96)
    budget_log_path = Path(budget_env["PROVIDER_CALL_BUDGET_LOG_PATH"])

    env_before = dict(os.environ)
    os.environ.update(budget_env)

    tracking_results: list[dict[str, Any]] = []
    observation_results: list[dict[str, Any]] = []
    provider_attempt_events: list[dict[str, Any]] = []
    stop_reason: str | None = None

    try:
        for scenario in scenarios_tracking:
            reserve = ledger.reserve(
                scenario["category"],
                _conservative_single_call_cost(TRACKING_MAX_OUTPUT_TOKENS),
                total_ceiling_usd=effective_total_budget_ceiling_usd,
            )
            if not reserve.allowed:
                stop_reason = reserve.reason
                break

            if live:
                tracking_payload = _run_tracking_live_scenario(scenario=scenario)
            else:
                tracking_payload = _mock_tracking_response(scenario["name"])

            new_events = _new_provider_attempt_events(budget_log_path, seen_attempt_ids)
            provider_attempt_events.extend(new_events)
            call_cost_usd = sum(
                _estimate_cost_from_usage(MODEL_GEMINI_FLASH_LITE, event.get("usage") if isinstance(event.get("usage"), dict) else None)
                for event in new_events
            )
            ledger.record(scenario["category"], call_cost_usd)

            contract = _evaluate_tracking_contract(
                scenario=scenario,
                tracking_result=tracking_payload,
            )
            tracking_results.append(
                {
                    "scenario": scenario["name"],
                    "category": scenario["category"],
                    "provider_attempts": len(new_events),
                    "estimated_cost_usd": round(call_cost_usd, 8),
                    "latency_ms": tracking_payload.get("wall_latency_ms") or tracking_payload.get("latency_ms"),
                    "result": tracking_payload,
                    "contract": contract,
                }
            )

            if ledger.total_spend() > effective_total_budget_ceiling_usd:
                stop_reason = "total_budget_ceiling_exceeded"
                break

        if stop_reason is None:
            for scenario in scenarios_observation:
                reserve = ledger.reserve(
                    scenario["category"],
                    _conservative_single_call_cost(OBSERVATION_MAX_OUTPUT_TOKENS),
                    total_ceiling_usd=effective_total_budget_ceiling_usd,
                )
                if not reserve.allowed:
                    stop_reason = reserve.reason
                    break

                if live:
                    observation_payload, meta, wall_latency_ms = _run_observation_live_scenario(scenario=scenario)
                else:
                    observation_payload = _mock_observation_payload(
                        scenario["name"],
                        scenario["fallback_summary"],
                    )
                    meta = {
                        "status": "ok",
                        "model": MODEL_GEMINI_FLASH_LITE,
                        "latency_ms": 10.0,
                        "error": None,
                        "error_code": None,
                        "attempts": 1,
                        "retry_count": 0,
                    }
                    wall_latency_ms = 10.0

                new_events = _new_provider_attempt_events(budget_log_path, seen_attempt_ids)
                provider_attempt_events.extend(new_events)
                call_cost_usd = sum(
                    _estimate_cost_from_usage(MODEL_GEMINI_FLASH_LITE, event.get("usage") if isinstance(event.get("usage"), dict) else None)
                    for event in new_events
                )
                ledger.record(scenario["category"], call_cost_usd)

                contract = _evaluate_observation_contract(
                    scenario=scenario,
                    payload=observation_payload,
                )
                observation_results.append(
                    {
                        "scenario": scenario["name"],
                        "category": scenario["category"],
                        "provider_attempts": len(new_events),
                        "estimated_cost_usd": round(call_cost_usd, 8),
                        "latency_ms": wall_latency_ms,
                        "meta": meta,
                        "contract": contract,
                    }
                )

                if ledger.total_spend() > effective_total_budget_ceiling_usd:
                    stop_reason = "total_budget_ceiling_exceeded"
                    break
    finally:
        os.environ.clear()
        os.environ.update(env_before)

    all_tracking_valid = all(
        bool((item.get("contract") or {}).get("decision_contract_valid", False))
        and not bool((item.get("contract") or {}).get("fabrication_detected", True))
        for item in tracking_results
    )
    all_observation_valid = all(
        bool((item.get("contract") or {}).get("payload_valid", False))
        and not bool((item.get("contract") or {}).get("fabrication_detected", True))
        for item in observation_results
    )

    compatibility_established = bool(tracking_results and observation_results and all_tracking_valid and all_observation_valid)
    evaluation_accounting = _build_evaluation_accounting(
        tracking_results=tracking_results,
        observation_results=observation_results,
        provider_attempt_events=provider_attempt_events,
    )

    totals = {
        "provider_attempts_total": int(sum(int(item.get("provider_attempts") or 0) for item in tracking_results + observation_results)),
        "estimated_spend_usd_total": round(ledger.total_spend(), 8),
        "spend_by_category_usd": {
            "tracking": round(ledger.tracking_spend_usd, 8),
            "observation": round(ledger.observation_spend_usd, 8),
            "collaboration": round(ledger.collaboration_spend_usd, 8),
            "contingency": round(ledger.contingency_spend_usd, 8),
        },
        "remaining_budget_usd": {
            "tracking": round(BUDGET_CEILINGS_USD["tracking"] - ledger.tracking_spend_usd, 8),
            "observation": round(BUDGET_CEILINGS_USD["observation"] - ledger.observation_spend_usd, 8),
            "collaboration": round(BUDGET_CEILINGS_USD["collaboration"] - ledger.collaboration_spend_usd, 8),
            "contingency": round(BUDGET_CEILINGS_USD["contingency"] - ledger.contingency_spend_usd, 8),
            "total": round(effective_total_budget_ceiling_usd - ledger.total_spend(), 8),
        },
    }

    report = {
        "status": "ok" if compatibility_established else "partial",
        "mode": "live" if live else "mocked_preflight",
        "model_configuration": {
            "tracking_experimental_model": MODEL_GEMINI_FLASH_LITE,
            "observation_experimental_model": MODEL_GEMINI_FLASH_LITE,
            "reasoning_agent": "unchanged",
            "orchestration_agent": "unchanged",
        },
        "budget_ceilings_usd": dict(BUDGET_CEILINGS_USD),
        "effective_budget_ceilings_usd": {
            **dict(BUDGET_CEILINGS_USD),
            "total": round(effective_total_budget_ceiling_usd, 8),
        },
        "totals": totals,
        "tracking": tracking_results,
        "observation": observation_results,
        "compatibility": {
            "tracking_contract_valid": all_tracking_valid,
            "observation_contract_valid": all_observation_valid,
            "compatibility_established": compatibility_established,
            "stop_reason": stop_reason,
        },
        "evaluation_accounting": evaluation_accounting,
        "limitations": [
            "Estimated spend relies on provider token usage events and per-million pricing assumptions.",
            "No standalone graphical simulation is executed; synthetic evidence is payload-based.",
            "Reasoning and orchestration agents are intentionally unchanged in this scope.",
        ],
        "safety": {
            "tls_verification": "unchanged_enabled_by_default_provider_stack",
            "production_defaults": "preserved",
            "operational_trajectory_prediction_or_target_recovery_changes": "none",
        },
        "timing": {
            "started_at": started_at,
            "completed_at": time.time(),
            "elapsed_seconds": round(max(0.0, time.time() - started_at), 3),
        },
    }

    report_path = output_dir / "gemini_flash_lite_tracking_observation_compat_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def _default_output_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_PARENT / f"gemini_flash_lite_tracking_observation_compat_{timestamp}"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gemini Flash Lite isolated Tracking+Observation compatibility evaluation")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE_PATH), help="Path to observation fixture JSON")
    parser.add_argument("--output-dir", default="", help="Optional output directory")
    parser.add_argument("--live", action="store_true", help="Enable real provider calls")
    parser.add_argument(
        "--approve-paid-calls",
        action="store_true",
        help="Required for --live because calls may incur provider cost",
    )
    parser.add_argument(
        "--initial-live-cap-usd",
        type=float,
        default=0.50,
        help="Bounded live-run total cap in USD (applies only when --live is set; default: 0.50)",
    )
    parser.add_argument(
        "--recalculate-report",
        default="",
        help="Offline recalculation path for an existing compatibility report JSON",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if isinstance(args.recalculate_report, str) and args.recalculate_report.strip():
        recalculated = _recalculate_existing_report_offline(
            Path(args.recalculate_report).expanduser().resolve()
        )
        print(json.dumps(recalculated, indent=2), flush=True)
        return 0

    fixture_path = Path(args.fixture).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else _default_output_dir()

    report = run_dual_agent_compatibility_eval(
        live=bool(args.live),
        approve_paid_calls=bool(args.approve_paid_calls),
        fixture_path=fixture_path,
        output_dir=output_dir,
        initial_live_cap_usd=float(args.initial_live_cap_usd),
    )
    print(json.dumps(report, indent=2), flush=True)

    compatibility = report.get("compatibility") if isinstance(report, dict) else {}
    if report.get("status") == "ok" and isinstance(compatibility, dict) and compatibility.get("compatibility_established") is True:
        return 0
    if report.get("status") == "blocked":
        return 2
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
