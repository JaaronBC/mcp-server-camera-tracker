from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    TRACKING_AGENT_SYSTEM_PROMPT_FALLBACK,
    TRACKING_VLM_MODEL,
    LLMVisualTrackingAgent,
    load_tracking_agent_skill,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"


@dataclass(frozen=True)
class TrackingScenario:
    name: str
    detections: list[DetectionCandidate]
    follow_up_context: dict[str, Any] | None
    expected_actions: tuple[str, ...]
    allow_empty_decision: bool = False


@dataclass(frozen=True)
class PromptVariant:
    key: str
    description: str
    custom_system_prompt: str | None
    compact_decision_mode: bool
    enable_tracking_skill: bool
    enable_response_contract_skill: bool


def _build_detection(
    *,
    detection_id: str,
    yolo_track_id: str,
    timestamp: float,
    ground_x: float,
    ground_z: float,
    confidence: float,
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
    )


def _build_scenarios() -> list[TrackingScenario]:
    now = time.time()
    return [
        TrackingScenario(
            name="normal_clear_single",
            detections=[
                _build_detection(
                    detection_id="det-clear-1",
                    yolo_track_id="track-100",
                    timestamp=now,
                    ground_x=1.2,
                    ground_z=2.1,
                    confidence=0.95,
                )
            ],
            follow_up_context=None,
            expected_actions=("propose_identity_association", "inconclusive"),
            allow_empty_decision=True,
        ),
        TrackingScenario(
            name="overlapping_ambiguous_pair",
            detections=[
                _build_detection(
                    detection_id="det-overlap-1",
                    yolo_track_id="track-201",
                    timestamp=now,
                    ground_x=1.0,
                    ground_z=2.0,
                    confidence=0.88,
                ),
                _build_detection(
                    detection_id="det-overlap-2",
                    yolo_track_id="track-202",
                    timestamp=now,
                    ground_x=1.05,
                    ground_z=2.02,
                    confidence=0.87,
                ),
            ],
            follow_up_context=None,
            expected_actions=("request_additional_tracking_evidence", "inconclusive", "request_identity_snapshot"),
            allow_empty_decision=True,
        ),
        TrackingScenario(
            name="occluded_follow_up",
            detections=[
                _build_detection(
                    detection_id="det-follow-up-1",
                    yolo_track_id="track-301",
                    timestamp=now,
                    ground_x=0.9,
                    ground_z=1.7,
                    confidence=0.91,
                )
            ],
            follow_up_context={
                "investigation_id": "inv-test-followup",
                "request_id": "req-test-followup",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-301",
                    "messages": [],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-test-followup",
                },
            },
            expected_actions=("propose_identity_association", "inconclusive"),
            allow_empty_decision=False,
        ),
        TrackingScenario(
            name="insufficient_evidence_low_confidence",
            detections=[
                _build_detection(
                    detection_id="det-low-1",
                    yolo_track_id="track-401",
                    timestamp=now,
                    ground_x=2.2,
                    ground_z=3.0,
                    confidence=0.41,
                )
            ],
            follow_up_context=None,
            expected_actions=("request_additional_tracking_evidence", "inconclusive", "request_identity_snapshot"),
            allow_empty_decision=True,
        ),
        TrackingScenario(
            name="ambiguous_multi_overlap",
            detections=[
                _build_detection(
                    detection_id="det-multi-1",
                    yolo_track_id="track-501",
                    timestamp=now,
                    ground_x=0.2,
                    ground_z=0.6,
                    confidence=0.82,
                ),
                _build_detection(
                    detection_id="det-multi-2",
                    yolo_track_id="track-502",
                    timestamp=now,
                    ground_x=0.23,
                    ground_z=0.58,
                    confidence=0.81,
                ),
                _build_detection(
                    detection_id="det-multi-3",
                    yolo_track_id="track-503",
                    timestamp=now,
                    ground_x=0.25,
                    ground_z=0.61,
                    confidence=0.79,
                ),
            ],
            follow_up_context=None,
            expected_actions=("request_additional_tracking_evidence", "inconclusive", "request_identity_snapshot"),
            allow_empty_decision=True,
        ),
    ]


def _concise_output_extension() -> str:
    return (
        "\n\nConcise output requirements:\n"
        "- Keep reason/uncertainty/provenance/evidence fields minimal and non-repetitive.\n"
        "- Do not restate full input evidence or repeat fields in prose.\n"
        "- Use short tag-like uncertainty values and compact evidence bounds.\n"
        "- Return only required JSON fields, no narrative outside schema."
    )


def _reduced_prompt_base() -> str:
    return (
        "You are a visual tracking association agent. "
        "Return strict JSON only with conservative, evidence-grounded associations. "
        "Do not invent measurements, identities, or references. "
        "Allowed decision actions: request_identity_snapshot, request_additional_tracking_evidence, "
        "propose_identity_association, inconclusive. "
        "For evidence-request or inconclusive decisions, do not emit actionable proposals."
    )


def _build_variants(include_variant_e: bool) -> list[PromptVariant]:
    production_prompt = load_tracking_agent_skill()
    variants = [
        PromptVariant(
            key="A",
            description="production_prompt_and_schema",
            custom_system_prompt=None,
            compact_decision_mode=False,
            enable_tracking_skill=True,
            enable_response_contract_skill=True,
        ),
        PromptVariant(
            key="B",
            description="production_schema_plus_concise_output_instructions",
            custom_system_prompt=production_prompt + _concise_output_extension(),
            compact_decision_mode=False,
            enable_tracking_skill=True,
            enable_response_contract_skill=True,
        ),
        PromptVariant(
            key="C",
            description="reduced_redundant_prompt_and_skills",
            custom_system_prompt=_reduced_prompt_base(),
            compact_decision_mode=False,
            enable_tracking_skill=False,
            enable_response_contract_skill=False,
        ),
        PromptVariant(
            key="D",
            description="reduced_prompt_plus_concise_output_instructions",
            custom_system_prompt=_reduced_prompt_base() + _concise_output_extension(),
            compact_decision_mode=False,
            enable_tracking_skill=False,
            enable_response_contract_skill=False,
        ),
    ]
    if include_variant_e:
        variants.append(
            PromptVariant(
                key="E",
                description="compact_decision_schema_with_concise_reduced_prompt",
                custom_system_prompt=_reduced_prompt_base() + _concise_output_extension(),
                compact_decision_mode=True,
                enable_tracking_skill=False,
                enable_response_contract_skill=False,
            )
        )
    return variants


def _read_provider_events(path: Path) -> list[dict[str, Any]]:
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


@contextmanager
def _variant_environment(variant: PromptVariant, token_cap: int) -> Iterator[None]:
    env_updates = {
        "TRACKING_AGENT_MAX_OUTPUT_TOKENS": str(token_cap),
        "TRACKING_AGENT_COMPACT_DECISION_MODE": "1" if variant.compact_decision_mode else "0",
        "TRACKING_SKILL_ENABLED": "1" if variant.enable_tracking_skill else "0",
        "TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED": "1" if variant.enable_response_contract_skill else "0",
    }
    previous: dict[str, str | None] = {key: os.environ.get(key) for key in env_updates}
    try:
        for key, value in env_updates.items():
            os.environ[key] = value
        yield
    finally:
        for key, old_value in previous.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


async def _run_trial_async(
    *,
    scenario: TrackingScenario,
    variant: PromptVariant,
    request_timeout_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    agent = LLMVisualTrackingAgent(
        model=os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL),
        system_prompt=variant.custom_system_prompt,
    )
    started = time.perf_counter()
    result = await agent.propose_associations(
        frame_reference=None,
        detections=list(scenario.detections),
        event_reasons=[scenario.name, f"variant_{variant.key}"],
        follow_up_context=dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None,
        request_timeout_seconds=request_timeout_seconds,
    )
    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    return {
        "available": result.available,
        "error": result.error,
        "uncertainty_flags": list(result.uncertainty_flags),
        "decision": dict(result.decision) if isinstance(result.decision, dict) else None,
        "proposal_count": len(result.proposals),
        "latency_ms": result.latency_ms,
        "wall_latency_ms": wall_latency_ms,
        "timing_markers": dict(result.timing_markers) if isinstance(result.timing_markers, dict) else None,
    }, {
        "request_metadata": dict(result.request_metadata) if isinstance(result.request_metadata, dict) else None,
        "system_prompt_size_bytes": len((agent._system_prompt or "").encode("utf-8")),
        "system_prompt_size_chars": len(agent._system_prompt or ""),
    }


def _semantic_correctness(
    *,
    available: bool,
    decision: dict[str, Any] | None,
    proposal_count: int,
    scenario: TrackingScenario,
) -> tuple[bool, str]:
    if not available:
        return False, "unavailable"

    if isinstance(decision, dict):
        action = decision.get("action")
        if isinstance(action, str):
            if action in set(scenario.expected_actions):
                return True, "decision_action_expected"
            return False, "decision_action_unexpected"

    if proposal_count == 0 and scenario.allow_empty_decision:
        return True, "empty_decision_allowed"
    if proposal_count > 0 and "propose_identity_association" in set(scenario.expected_actions):
        return True, "proposal_count_expected"

    return False, "decision_missing_or_misaligned"


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


async def _execute_trial(
    *,
    output_dir: Path,
    scenario: TrackingScenario,
    variant: PromptVariant,
    token_cap: int,
    trial_index: int,
    request_timeout_seconds: float,
) -> dict[str, Any]:
    call_id = f"variant{variant.key}_{scenario.name}_cap{token_cap}_trial{trial_index}"
    budget_state_path = output_dir / f"provider_budget_state_{call_id}.json"
    budget_lock_path = output_dir / f"provider_budget_state_{call_id}.lock"
    budget_log_path = output_dir / f"provider_budget_events_{call_id}.jsonl"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_state_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock_path)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_log_path)

    with _variant_environment(variant, token_cap):
        result, meta = await _run_trial_async(
            scenario=scenario,
            variant=variant,
            request_timeout_seconds=request_timeout_seconds,
        )

    provider_events = [
        row for row in _read_provider_events(budget_log_path) if row.get("event_type") == "provider_call_attempt"
    ]
    last_event = provider_events[-1] if provider_events else {}

    usage = last_event.get("usage") if isinstance(last_event.get("usage"), dict) else None
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    finish_reason = last_event.get("finish_reason")
    provider_error_code = last_event.get("error_code")

    reasoning_tokens = None
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
            reasoning_tokens = details.get("reasoning_tokens")
        elif isinstance(usage.get("reasoning_tokens"), int):
            reasoning_tokens = usage.get("reasoning_tokens")

    truncation = result.get("error") == "vlm_output_truncated" or finish_reason == "length"
    timeout = result.get("error") == "vlm_timeout" or provider_error_code == "timeout"
    parse_failure = result.get("error") in {"vlm_invalid_json_response", "vlm_empty_response"}
    schema_failure = result.get("error") in {"vlm_invalid_decision_contract", "vlm_decision_proposal_conflict"}

    decision = result.get("decision") if isinstance(result.get("decision"), dict) else None
    decision_action = decision.get("action") if isinstance(decision, dict) else None
    fallback_like = result.get("available") is not True

    utilization = None
    if isinstance(completion_tokens, int) and token_cap > 0:
        utilization = completion_tokens / float(token_cap)

    semantic_correct, semantic_reason = _semantic_correctness(
        available=bool(result.get("available")),
        decision=decision,
        proposal_count=int(result.get("proposal_count") or 0),
        scenario=scenario,
    )

    timing_markers = result.get("timing_markers") if isinstance(result.get("timing_markers"), dict) else {}
    provider_request_started_at = _safe_float(timing_markers.get("provider_request_started_at"))
    provider_response_completed_at = _safe_float(timing_markers.get("provider_response_completed_at"))
    provider_timeout_at = _safe_float(timing_markers.get("provider_timeout_at"))
    provider_error_at = _safe_float(timing_markers.get("provider_error_at"))

    provider_roundtrip_ms = None
    if provider_request_started_at is not None and provider_response_completed_at is not None:
        provider_roundtrip_ms = max(0.0, (provider_response_completed_at - provider_request_started_at) * 1000.0)
    elif provider_request_started_at is not None and provider_timeout_at is not None:
        provider_roundtrip_ms = max(0.0, (provider_timeout_at - provider_request_started_at) * 1000.0)
    elif provider_request_started_at is not None and provider_error_at is not None:
        provider_roundtrip_ms = max(0.0, (provider_error_at - provider_request_started_at) * 1000.0)

    output_throughput_tokens_per_second = None
    if isinstance(completion_tokens, int) and isinstance(provider_roundtrip_ms, float) and provider_roundtrip_ms > 0:
        output_throughput_tokens_per_second = completion_tokens / (provider_roundtrip_ms / 1000.0)

    request_metadata = meta.get("request_metadata") if isinstance(meta.get("request_metadata"), dict) else {}

    return {
        "variant": variant.key,
        "variant_description": variant.description,
        "scenario": scenario.name,
        "trial_index": trial_index,
        "token_cap": token_cap,
        "available": result.get("available"),
        "error": result.get("error"),
        "decision_action": decision_action,
        "proposal_count": result.get("proposal_count"),
        "uncertainty_flags": result.get("uncertainty_flags"),
        "latency_ms": result.get("latency_ms"),
        "wall_latency_ms": result.get("wall_latency_ms"),
        "provider_roundtrip_ms": provider_roundtrip_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "finish_reason": finish_reason,
        "provider_error_code": provider_error_code,
        "truncation": truncation,
        "timeout": timeout,
        "parse_failure": parse_failure,
        "schema_failure": schema_failure,
        "fallback_like": fallback_like,
        "semantic_correct": semantic_correct,
        "semantic_reason": semantic_reason,
        "token_utilization": utilization,
        "provider_attempt_count": len(provider_events),
        "provider_attempt_latencies_ms": [
            float(item.get("latency_ms")) for item in provider_events if isinstance(item.get("latency_ms"), (int, float))
        ],
        "provider_events_path": str(budget_log_path),
        "request_metadata": request_metadata,
        "request_size_estimate_bytes": request_metadata.get("request_size_estimate_bytes"),
        "configured_timeout_seconds": request_metadata.get("configured_timeout_seconds"),
        "output_token_limit": request_metadata.get("output_token_limit"),
        "system_prompt_size_bytes": meta.get("system_prompt_size_bytes"),
        "system_prompt_size_chars": meta.get("system_prompt_size_chars"),
        "tracking_skill_enabled": variant.enable_tracking_skill,
        "response_contract_skill_enabled": variant.enable_response_contract_skill,
        "compact_decision_mode": variant.compact_decision_mode,
        "output_throughput_tokens_per_second": output_throughput_tokens_per_second,
        "supports_ttfb_measurement": False,
    }


def _summarize_by_variant(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[str(row["variant"])].append(row)

    out: dict[str, dict[str, Any]] = {}
    for variant, items in grouped.items():
        latencies = [float(item["wall_latency_ms"]) for item in items if isinstance(item.get("wall_latency_ms"), (int, float))]
        provider_roundtrip = [
            float(item["provider_roundtrip_ms"]) for item in items if isinstance(item.get("provider_roundtrip_ms"), (int, float))
        ]
        utilizations = [float(item["token_utilization"]) for item in items if isinstance(item.get("token_utilization"), (int, float))]
        prompt_tokens = [int(item["prompt_tokens"]) for item in items if isinstance(item.get("prompt_tokens"), int)]
        completion_tokens = [int(item["completion_tokens"]) for item in items if isinstance(item.get("completion_tokens"), int)]
        reasoning_tokens = [int(item["reasoning_tokens"]) for item in items if isinstance(item.get("reasoning_tokens"), int)]
        prompt_sizes = [int(item["system_prompt_size_bytes"]) for item in items if isinstance(item.get("system_prompt_size_bytes"), int)]
        request_sizes = [
            int(item["request_size_estimate_bytes"]) for item in items if isinstance(item.get("request_size_estimate_bytes"), int)
        ]
        throughput = [
            float(item["output_throughput_tokens_per_second"])
            for item in items
            if isinstance(item.get("output_throughput_tokens_per_second"), (int, float))
        ]

        out[variant] = {
            "trials": len(items),
            "complete_response_success_rate": sum(1 for item in items if item.get("available") is True) / len(items),
            "truncation_rate": sum(1 for item in items if item.get("truncation") is True) / len(items),
            "timeout_rate": sum(1 for item in items if item.get("timeout") is True) / len(items),
            "json_parse_success_rate": sum(1 for item in items if item.get("parse_failure") is False) / len(items),
            "schema_validation_success_rate": sum(1 for item in items if item.get("schema_failure") is False) / len(items),
            "semantic_correctness_rate": sum(1 for item in items if item.get("semantic_correct") is True) / len(items),
            "fallback_frequency": sum(1 for item in items if item.get("fallback_like") is True) / len(items),
            "retry_frequency": sum(1 for item in items if int(item.get("provider_attempt_count", 0)) > 1) / len(items),
            "latency_ms_mean": statistics.mean(latencies) if latencies else None,
            "latency_ms_median": statistics.median(latencies) if latencies else None,
            "latency_ms_p95": _percentile(latencies, 0.95),
            "provider_roundtrip_ms_mean": statistics.mean(provider_roundtrip) if provider_roundtrip else None,
            "provider_roundtrip_ms_p95": _percentile(provider_roundtrip, 0.95),
            "input_tokens_mean": statistics.mean(prompt_tokens) if prompt_tokens else None,
            "output_tokens_mean": statistics.mean(completion_tokens) if completion_tokens else None,
            "reasoning_tokens_mean": statistics.mean(reasoning_tokens) if reasoning_tokens else None,
            "token_utilization_mean": statistics.mean(utilizations) if utilizations else None,
            "token_utilization_p95": _percentile(utilizations, 0.95),
            "system_prompt_size_bytes_mean": statistics.mean(prompt_sizes) if prompt_sizes else None,
            "request_size_estimate_bytes_mean": statistics.mean(request_sizes) if request_sizes else None,
            "output_throughput_tps_mean": statistics.mean(throughput) if throughput else None,
            "error_counts": dict(Counter(str(item.get("error")) for item in items)),
            "finish_reason_counts": dict(Counter(str(item.get("finish_reason")) for item in items)),
            "decision_action_counts": dict(Counter(str(item.get("decision_action")) for item in items)),
            "semantic_reason_counts": dict(Counter(str(item.get("semantic_reason")) for item in items)),
            "provider_call_count": sum(int(item.get("provider_attempt_count", 0)) for item in items),
        }
    return out


def _pick_best_variant(summary: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not summary:
        return {"selected_variant": None, "selection_rationale": "no_data"}

    ranked = sorted(
        summary,
        key=lambda key: (
            -summary[key].get("complete_response_success_rate", 0.0),
            summary[key].get("truncation_rate", 1.0),
            summary[key].get("timeout_rate", 1.0),
            summary[key].get("latency_ms_p95") if isinstance(summary[key].get("latency_ms_p95"), (int, float)) else 999999.0,
        ),
    )
    best = ranked[0]
    return {
        "selected_variant": best,
        "selection_rationale": "highest completion success, then lowest truncation/timeout, then best p95 latency",
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Tracking Prompt Efficiency Evaluation",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Model: `{report['model']}`",
        f"- Provider: `{report['provider']} ({report['provider_base_url']})`",
        f"- Token cap: `{report['token_cap']}`",
        f"- Request timeout seconds: `{report['request_timeout_seconds']}`",
        f"- Trials per scenario: `{report['trials_per_scenario']}`",
        f"- Scenarios: `{report['scenarios']}`",
        "",
        "## Variant Selection",
        "",
        f"- Selected variant: `{report['selection'].get('selected_variant')}`",
        f"- Rationale: {report['selection'].get('selection_rationale')}",
        "",
        "## Variant Summary",
        "",
    ]

    for variant in sorted(report.get("summary_by_variant", {})):
        item = report["summary_by_variant"][variant]
        lines.extend(
            [
                f"### Variant {variant}",
                f"- complete_response_success_rate: `{item.get('complete_response_success_rate')}`",
                f"- truncation_rate: `{item.get('truncation_rate')}`",
                f"- timeout_rate: `{item.get('timeout_rate')}`",
                f"- json_parse_success_rate: `{item.get('json_parse_success_rate')}`",
                f"- schema_validation_success_rate: `{item.get('schema_validation_success_rate')}`",
                f"- semantic_correctness_rate: `{item.get('semantic_correctness_rate')}`",
                f"- fallback_frequency/retry_frequency: `{item.get('fallback_frequency')}` / `{item.get('retry_frequency')}`",
                f"- latency_ms mean/median/p95: `{item.get('latency_ms_mean')}` / `{item.get('latency_ms_median')}` / `{item.get('latency_ms_p95')}`",
                f"- provider_roundtrip_ms mean/p95: `{item.get('provider_roundtrip_ms_mean')}` / `{item.get('provider_roundtrip_ms_p95')}`",
                f"- input/output tokens mean: `{item.get('input_tokens_mean')}` / `{item.get('output_tokens_mean')}`",
                f"- reasoning_tokens_mean: `{item.get('reasoning_tokens_mean')}`",
                f"- token_utilization_mean/p95: `{item.get('token_utilization_mean')}` / `{item.get('token_utilization_p95')}`",
                f"- prompt/request bytes mean: `{item.get('system_prompt_size_bytes_mean')}` / `{item.get('request_size_estimate_bytes_mean')}`",
                f"- output_throughput_tps_mean: `{item.get('output_throughput_tps_mean')}`",
                f"- finish_reason_counts: `{item.get('finish_reason_counts')}`",
                f"- error_counts: `{item.get('error_counts')}`",
                f"- decision_action_counts: `{item.get('decision_action_counts')}`",
                f"- semantic_reason_counts: `{item.get('semantic_reason_counts')}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Diagnostics Notes",
            "",
            "- Time-to-first-token is not available in current provider instrumentation.",
            "- Partial truncated raw content is not persisted in current tracking diagnostics, so truncation analysis uses finish reasons and error codes.",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


async def _run_evaluation_async(
    *,
    token_cap: int,
    trials_per_scenario: int,
    request_timeout_seconds: float,
    include_variant_e: bool,
    output_dir: Path,
) -> dict[str, Any]:
    variants = _build_variants(include_variant_e=include_variant_e)
    scenarios = _build_scenarios()
    records: list[dict[str, Any]] = []

    for variant in variants:
        for scenario in scenarios:
            for trial_index in range(1, trials_per_scenario + 1):
                records.append(
                    await _execute_trial(
                        output_dir=output_dir,
                        scenario=scenario,
                        variant=variant,
                        token_cap=token_cap,
                        trial_index=trial_index,
                        request_timeout_seconds=request_timeout_seconds,
                    )
                )

    summary_by_variant = _summarize_by_variant(records)
    selection = _pick_best_variant(summary_by_variant)

    report = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL),
        "provider": "openai_compatible",
        "provider_base_url": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        "token_cap": token_cap,
        "request_timeout_seconds": request_timeout_seconds,
        "trials_per_scenario": trials_per_scenario,
        "scenarios": [scenario.name for scenario in scenarios],
        "variants": [
            {
                "key": variant.key,
                "description": variant.description,
                "compact_decision_mode": variant.compact_decision_mode,
                "tracking_skill_enabled": variant.enable_tracking_skill,
                "response_contract_skill_enabled": variant.enable_response_contract_skill,
            }
            for variant in variants
        ],
        "results": records,
        "summary_by_variant": summary_by_variant,
        "selection": selection,
    }

    report_path = output_dir / "tracking_prompt_efficiency_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    markdown_path = output_dir / "tracking_prompt_efficiency_report.md"
    markdown_path.write_text(_build_markdown(report), encoding="utf-8")

    return {
        "report_path": str(report_path),
        "markdown_path": str(markdown_path),
        "selected_variant": selection.get("selected_variant"),
    }


def run_evaluation(
    *,
    token_cap: int,
    trials_per_scenario: int,
    request_timeout_seconds: float,
    include_variant_e: bool,
    output_dir: Path,
) -> dict[str, Any]:
    return asyncio.run(
        _run_evaluation_async(
            token_cap=token_cap,
            trials_per_scenario=trials_per_scenario,
            request_timeout_seconds=request_timeout_seconds,
            include_variant_e=include_variant_e,
            output_dir=output_dir,
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tracking prompt efficiency evaluator")
    parser.add_argument("--token-cap", type=int, default=512, help="Single token cap for all variants")
    parser.add_argument("--trials", type=int, default=2, help="Trials per scenario per variant")
    parser.add_argument("--request-timeout", type=float, default=4.0, help="Tracking request timeout seconds")
    parser.add_argument("--include-variant-e", action="store_true", help="Include compact-schema variant E")
    parser.add_argument("--output-dir", default="", help="Optional explicit output directory")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.token_cap < 1:
        raise ValueError("token cap must be >= 1")
    if args.trials < 1:
        raise ValueError("trials must be >= 1")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        output_dir = DEFAULT_OUTPUT_PARENT / f"tracking_prompt_efficiency_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_evaluation(
        token_cap=int(args.token_cap),
        trials_per_scenario=int(args.trials),
        request_timeout_seconds=float(args.request_timeout),
        include_variant_e=bool(args.include_variant_e),
        output_dir=output_dir,
    )
    print(json.dumps({"status": "ok", **result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
