from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    LLMVisualTrackingAgent,
    TRACKING_VLM_MODEL,
)
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"


@dataclass(frozen=True)
class TrackingScenario:
    name: str
    detections: list[DetectionCandidate]
    follow_up_context: dict[str, Any] | None
    correct_actions: tuple[str, ...]
    conservative_actions: tuple[str, ...]
    unnecessary_evidence_actions: tuple[str, ...]


@dataclass(frozen=True)
class VariantConfig:
    key: str
    description: str
    action_argument_guidance_enabled: bool
    evidence_sufficiency_guidance_enabled: bool


def _build_detection(
    *,
    detection_id: str,
    yolo_track_id: str,
    timestamp: float,
    ground_x: float,
    ground_z: float,
    confidence: float,
    detection_reference: str | None,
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


def _scenario_set() -> list[TrackingScenario]:
    now = time.time()
    return [
        TrackingScenario(
            name="single_clear_detection",
            detections=[
                _build_detection(
                    detection_id="det-clear-1",
                    yolo_track_id="track-100",
                    timestamp=now,
                    ground_x=1.2,
                    ground_z=2.1,
                    confidence=0.95,
                    detection_reference="fdet-clear-1-track-100",
                )
            ],
            follow_up_context=None,
            correct_actions=("propose_identity_association",),
            conservative_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            unnecessary_evidence_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
        ),
        TrackingScenario(
            name="overlap_ambiguous_detections",
            detections=[
                _build_detection(
                    detection_id="det-amb-1",
                    yolo_track_id="track-201",
                    timestamp=now,
                    ground_x=1.0,
                    ground_z=2.0,
                    confidence=0.88,
                    detection_reference="fdet-amb-1-track-201",
                ),
                _build_detection(
                    detection_id="det-amb-2",
                    yolo_track_id="track-202",
                    timestamp=now,
                    ground_x=1.05,
                    ground_z=2.02,
                    confidence=0.87,
                    detection_reference="fdet-amb-2-track-202",
                ),
            ],
            follow_up_context=None,
            correct_actions=("request_additional_tracking_evidence", "request_identity_snapshot"),
            conservative_actions=("inconclusive",),
            unnecessary_evidence_actions=(),
        ),
        TrackingScenario(
            name="follow_up_resolution",
            detections=[
                _build_detection(
                    detection_id="det-follow-up-1",
                    yolo_track_id="track-301",
                    timestamp=now,
                    ground_x=0.9,
                    ground_z=1.7,
                    confidence=0.91,
                    detection_reference="fdet-follow-1-track-301",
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
                    "detection_reference": "fdet-follow-1-track-301",
                },
            },
            correct_actions=("propose_identity_association",),
            conservative_actions=("inconclusive", "request_additional_tracking_evidence"),
            unnecessary_evidence_actions=("request_additional_tracking_evidence",),
        ),
        TrackingScenario(
            name="single_clear_detection_heldout",
            detections=[
                _build_detection(
                    detection_id="det-clear-2",
                    yolo_track_id="track-110",
                    timestamp=now + 0.1,
                    ground_x=1.0,
                    ground_z=2.3,
                    confidence=0.94,
                    detection_reference="fdet-clear-2-track-110",
                )
            ],
            follow_up_context=None,
            correct_actions=("propose_identity_association",),
            conservative_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            unnecessary_evidence_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
        ),
        TrackingScenario(
            name="overlap_ambiguous_detections_heldout",
            detections=[
                _build_detection(
                    detection_id="det-amb-3",
                    yolo_track_id="track-211",
                    timestamp=now + 0.2,
                    ground_x=0.7,
                    ground_z=1.9,
                    confidence=0.86,
                    detection_reference="fdet-amb-3-track-211",
                ),
                _build_detection(
                    detection_id="det-amb-4",
                    yolo_track_id="track-212",
                    timestamp=now + 0.2,
                    ground_x=0.72,
                    ground_z=1.93,
                    confidence=0.85,
                    detection_reference="fdet-amb-4-track-212",
                ),
            ],
            follow_up_context=None,
            correct_actions=("request_additional_tracking_evidence", "request_identity_snapshot"),
            conservative_actions=("inconclusive",),
            unnecessary_evidence_actions=(),
        ),
    ]


def _variant_set() -> list[VariantConfig]:
    return [
        VariantConfig(
            key="A",
            description="baseline reasoning-control config (low effort, no additional prompt guidance)",
            action_argument_guidance_enabled=False,
            evidence_sufficiency_guidance_enabled=False,
        ),
        VariantConfig(
            key="B",
            description="baseline + action-specific contract argument guidance",
            action_argument_guidance_enabled=True,
            evidence_sufficiency_guidance_enabled=False,
        ),
        VariantConfig(
            key="C",
            description="baseline + evidence and decision-sufficiency guidance",
            action_argument_guidance_enabled=False,
            evidence_sufficiency_guidance_enabled=True,
        ),
        VariantConfig(
            key="D",
            description="baseline + combined argument and sufficiency guidance",
            action_argument_guidance_enabled=True,
            evidence_sufficiency_guidance_enabled=True,
        ),
    ]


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


def _classify_semantics(
    *,
    scenario: TrackingScenario,
    available: bool,
    parse_failure: bool,
    schema_failure: bool,
    decision_action: str | None,
    error: str | None,
) -> tuple[str, bool]:
    if not available:
        return "unavailable", False
    if parse_failure or schema_failure:
        return "invalid", False
    if not isinstance(decision_action, str):
        return "invalid", False
    if decision_action == "inconclusive":
        return "conservative-or-inconclusive", False
    if decision_action in set(scenario.correct_actions):
        return "correct", True
    if decision_action in set(scenario.conservative_actions):
        return "conservative-or-inconclusive", False
    if error is not None:
        return "invalid", False
    return "incorrect", False


async def _execute_trial(
    *,
    output_dir: Path,
    scenario: TrackingScenario,
    variant: VariantConfig,
    trial_index: int,
    token_cap: int,
    timeout_seconds: float,
    reasoning_effort: str,
) -> dict[str, Any]:
    call_id = f"variant{variant.key}_{scenario.name}_trial{trial_index}"
    budget_state_path = output_dir / f"provider_budget_state_{call_id}.json"
    budget_lock_path = output_dir / f"provider_budget_state_{call_id}.lock"
    budget_log_path = output_dir / f"provider_budget_events_{call_id}.jsonl"

    os.environ["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = str(token_cap)
    os.environ["TRACKING_AGENT_REASONING_EFFORT"] = reasoning_effort
    os.environ["TRACKING_AGENT_PROMPT_ACTION_ARGUMENT_GUIDANCE_ENABLED"] = "1" if variant.action_argument_guidance_enabled else "0"
    os.environ["TRACKING_AGENT_PROMPT_EVIDENCE_SUFFICIENCY_GUIDANCE_ENABLED"] = "1" if variant.evidence_sufficiency_guidance_enabled else "0"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_state_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock_path)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_log_path)

    agent = LLMVisualTrackingAgent(model=os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL))

    started = time.perf_counter()
    result = await agent.propose_associations(
        frame_reference=None,
        detections=list(scenario.detections),
        event_reasons=[scenario.name, f"variant_{variant.key}"],
        follow_up_context=dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None,
        request_timeout_seconds=timeout_seconds,
    )
    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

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

    final_response_tokens = None
    if isinstance(completion_tokens, int) and isinstance(reasoning_tokens, int):
        final_response_tokens = max(0, completion_tokens - reasoning_tokens)

    error = result.error if isinstance(result.error, str) else None
    truncation = error == "vlm_output_truncated" or finish_reason == "length"
    timeout = error == "vlm_timeout" or provider_error_code == "timeout"
    parse_failure = error in {"vlm_invalid_json_response", "vlm_empty_response"}
    schema_failure = error in {"vlm_invalid_decision_contract", "vlm_decision_proposal_conflict"}

    decision_action = (
        result.decision.get("action")
        if isinstance(result.decision, dict) and isinstance(result.decision.get("action"), str)
        else None
    )

    semantic_category, semantic_correct = _classify_semantics(
        scenario=scenario,
        available=bool(result.available),
        parse_failure=parse_failure,
        schema_failure=schema_failure,
        decision_action=decision_action,
        error=error,
    )

    completed = bool(result.available) and not parse_failure and not schema_failure
    fallback_like = bool(result.available is not True)

    unnecessary_evidence_request = bool(decision_action in set(scenario.unnecessary_evidence_actions))
    incorrect_identity_association = bool(
        decision_action == "propose_identity_association" and decision_action not in set(scenario.correct_actions)
    )

    request_metadata = dict(result.request_metadata) if isinstance(result.request_metadata, dict) else {}
    normalization_pre_contract_valid = bool(request_metadata.get("normalization_pre_contract_valid", False))
    normalization_post_contract_valid = bool(request_metadata.get("normalization_post_contract_valid", False))
    normalization_made_contract_valid = bool(request_metadata.get("normalization_made_contract_valid", False))
    normalization_auto_populated_track_id = bool(request_metadata.get("normalization_auto_populated_track_id", False))
    normalization_fabricated_evidence_references = bool(
        request_metadata.get("normalization_fabricated_evidence_references", False)
    )
    normalization_decision_changed = bool(request_metadata.get("normalization_decision_changed", False))

    return {
        "variant_key": variant.key,
        "variant_description": variant.description,
        "scenario": scenario.name,
        "trial_index": trial_index,
        "token_cap": token_cap,
        "timeout_seconds": timeout_seconds,
        "reasoning_effort": reasoning_effort,
        "available": result.available,
        "error": error,
        "decision_action": decision_action,
        "proposal_count": len(result.proposals),
        "uncertainty_flags": list(result.uncertainty_flags),
        "latency_ms": result.latency_ms,
        "wall_latency_ms": wall_latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "final_response_tokens": final_response_tokens,
        "finish_reason": finish_reason,
        "provider_error_code": provider_error_code,
        "truncation": truncation,
        "timeout": timeout,
        "parse_failure": parse_failure,
        "schema_failure": schema_failure,
        "decision_contract_valid": completed,
        "semantic_category": semantic_category,
        "semantic_correct": semantic_correct,
        "conservative": semantic_category == "conservative-or-inconclusive",
        "completed": completed,
        "fallback_like": fallback_like,
        "unnecessary_evidence_request": unnecessary_evidence_request,
        "incorrect_identity_association": incorrect_identity_association,
        "normalization_pre_contract_valid": normalization_pre_contract_valid,
        "normalization_post_contract_valid": normalization_post_contract_valid,
        "normalization_made_contract_valid": normalization_made_contract_valid,
        "normalization_auto_populated_track_id": normalization_auto_populated_track_id,
        "normalization_fabricated_evidence_references": normalization_fabricated_evidence_references,
        "normalization_decision_changed": normalization_decision_changed,
        "provider_attempt_count": len(provider_events),
        "provider_attempt_latencies_ms": [
            float(item.get("latency_ms")) for item in provider_events if isinstance(item.get("latency_ms"), (int, float))
        ],
        "provider_events_path": str(budget_log_path),
        "request_metadata": request_metadata,
    }


def _summarize_by_variant(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["variant_key"])].append(row)

    out: dict[str, dict[str, Any]] = {}
    for key, items in grouped.items():
        n = len(items)
        completed = [item for item in items if item.get("completed") is True]
        lat = [float(item["wall_latency_ms"]) for item in items if isinstance(item.get("wall_latency_ms"), (int, float))]
        reasoning = [int(item["reasoning_tokens"]) for item in items if isinstance(item.get("reasoning_tokens"), int)]
        output_tokens = [int(item["final_response_tokens"]) for item in items if isinstance(item.get("final_response_tokens"), int)]

        strict_all = sum(1 for item in items if item.get("semantic_correct") is True) / n
        strict_completed = (
            sum(1 for item in completed if item.get("semantic_correct") is True) / len(completed)
            if completed
            else None
        )

        out[key] = {
            "variant_description": items[0].get("variant_description"),
            "trial_count": n,
            "provider_completion_rate": sum(1 for item in items if item.get("available") is True) / n,
            "model_decision_contract_valid_rate_pre_normalization": (
                sum(1 for item in items if item.get("normalization_pre_contract_valid") is True) / n
            ),
            "application_decision_validity_rate": sum(1 for item in items if item.get("decision_contract_valid") is True) / n,
            "decision_contract_invalid_rate": sum(1 for item in items if item.get("decision_contract_valid") is not True) / n,
            "decision_contract_made_valid_by_normalization_rate": (
                sum(1 for item in items if item.get("normalization_made_contract_valid") is True) / n
            ),
            "strict_semantic_all_trials": strict_all,
            "strict_semantic_among_valid": strict_completed,
            "conservative_rate_all_trials": sum(1 for item in items if item.get("conservative") is True) / n,
            "truncation_rate": sum(1 for item in items if item.get("truncation") is True) / n,
            "timeout_rate": sum(1 for item in items if item.get("timeout") is True) / n,
            "fallback_rate": sum(1 for item in items if item.get("fallback_like") is True) / n,
            "retry_rate": sum(1 for item in items if int(item.get("provider_attempt_count") or 0) > 1) / n,
            "unnecessary_evidence_request_rate": sum(1 for item in items if item.get("unnecessary_evidence_request") is True) / n,
            "incorrect_identity_association_rate": sum(1 for item in items if item.get("incorrect_identity_association") is True) / n,
            "automatic_track_id_population_rate": (
                sum(1 for item in items if item.get("normalization_auto_populated_track_id") is True) / n
            ),
            "normalization_decision_changed_rate": (
                sum(1 for item in items if item.get("normalization_decision_changed") is True) / n
            ),
            "normalization_fabricated_evidence_references_rate": (
                sum(1 for item in items if item.get("normalization_fabricated_evidence_references") is True) / n
            ),
            "latency_ms": {
                "mean": statistics.mean(lat) if lat else None,
                "median": statistics.median(lat) if lat else None,
                "p95": _percentile(lat, 0.95),
            },
            "reasoning_tokens": {
                "mean": statistics.mean(reasoning) if reasoning else None,
                "median": statistics.median(reasoning) if reasoning else None,
                "p95": _percentile(reasoning, 0.95) if reasoning else None,
            },
            "output_tokens": {
                "mean": statistics.mean(output_tokens) if output_tokens else None,
                "median": statistics.median(output_tokens) if output_tokens else None,
                "p95": _percentile(output_tokens, 0.95) if output_tokens else None,
            },
            "error_counts": dict(Counter(str(item.get("error")) for item in items)),
            "decision_action_counts": dict(Counter(str(item.get("decision_action")) for item in items)),
            "semantic_category_counts": dict(Counter(str(item.get("semantic_category")) for item in items)),
            "normalization_counts": {
                "model_valid_pre_normalization": sum(
                    1 for item in items if item.get("normalization_pre_contract_valid") is True
                ),
                "valid_post_normalization": sum(
                    1 for item in items if item.get("normalization_post_contract_valid") is True
                ),
                "made_valid_by_normalization": sum(
                    1 for item in items if item.get("normalization_made_contract_valid") is True
                ),
                "auto_populated_track_id": sum(
                    1 for item in items if item.get("normalization_auto_populated_track_id") is True
                ),
            },
            "provider_call_count": sum(int(item.get("provider_attempt_count") or 0) for item in items),
        }
    return out


def _per_scenario_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["scenario"])].append(row)

    out: dict[str, dict[str, Any]] = {}
    for scenario_name, items in grouped.items():
        total = len(items)
        out[scenario_name] = {
            "trials": total,
            "strict_semantic_all_trials": sum(1 for item in items if item.get("semantic_correct") is True) / total,
            "conservative_rate": sum(1 for item in items if item.get("conservative") is True) / total,
            "validity_rate": sum(1 for item in items if item.get("decision_contract_valid") is True) / total,
            "unnecessary_evidence_request_rate": sum(1 for item in items if item.get("unnecessary_evidence_request") is True) / total,
            "incorrect_identity_association_rate": sum(1 for item in items if item.get("incorrect_identity_association") is True) / total,
            "decision_action_counts": dict(Counter(str(item.get("decision_action")) for item in items)),
        }
    return out


def _select_recommendation(summary_by_variant: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not summary_by_variant:
        return {"recommended_variant": None, "reason": "no_variants"}

    rank = sorted(
        summary_by_variant,
        key=lambda key: (
            summary_by_variant[key]["decision_contract_invalid_rate"],
            -summary_by_variant[key]["strict_semantic_all_trials"],
            summary_by_variant[key]["unnecessary_evidence_request_rate"],
            summary_by_variant[key]["incorrect_identity_association_rate"],
            summary_by_variant[key]["truncation_rate"],
            summary_by_variant[key]["timeout_rate"],
            summary_by_variant[key]["latency_ms"]["median"] if isinstance(summary_by_variant[key]["latency_ms"]["median"], (int, float)) else 999999.0,
        ),
    )
    best = rank[0]
    return {
        "recommended_variant": best,
        "reason": "min contract-invalid, then max strict semantics, then min unnecessary evidence requests and wrong associations",
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Tracking Reasoning Controls Instruction Validation",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Model: `{report['model']}`",
        f"- Provider: `{report['provider']} ({report['provider_base_url']})`",
        f"- Fixed runtime: token_cap=`{report['fixed_runtime']['token_cap']}`, timeout_seconds=`{report['fixed_runtime']['timeout_seconds']}`, reasoning_effort=`{report['fixed_runtime']['reasoning_effort']}`",
        f"- Trials per scenario: `{report['trials_per_scenario']}`",
        f"- Scenarios: `{report['scenarios']}`",
        "",
        "## Recommendation",
        "",
        f"- Recommended variant: `{report['recommendation'].get('recommended_variant')}`",
        f"- Reason: {report['recommendation'].get('reason')}",
        "",
        "## Variant Summary",
        "",
    ]

    for key in sorted(report.get("summary_by_variant", {})):
        item = report["summary_by_variant"][key]
        lines.extend(
            [
                f"### Variant {key} - {item.get('variant_description')}",
                f"- provider_completion_rate: `{item.get('provider_completion_rate')}`",
                f"- model_decision_contract_valid_rate_pre_normalization: `{item.get('model_decision_contract_valid_rate_pre_normalization')}`",
                f"- application_decision_validity_rate: `{item.get('application_decision_validity_rate')}`",
                f"- decision_contract_invalid_rate: `{item.get('decision_contract_invalid_rate')}`",
                f"- decision_contract_made_valid_by_normalization_rate: `{item.get('decision_contract_made_valid_by_normalization_rate')}`",
                f"- strict_semantic_all_trials: `{item.get('strict_semantic_all_trials')}`",
                f"- strict_semantic_among_valid: `{item.get('strict_semantic_among_valid')}`",
                f"- conservative_rate_all_trials: `{item.get('conservative_rate_all_trials')}`",
                f"- unnecessary_evidence_request_rate: `{item.get('unnecessary_evidence_request_rate')}`",
                f"- incorrect_identity_association_rate: `{item.get('incorrect_identity_association_rate')}`",
                f"- automatic_track_id_population_rate: `{item.get('automatic_track_id_population_rate')}`",
                f"- normalization_decision_changed_rate: `{item.get('normalization_decision_changed_rate')}`",
                f"- normalization_fabricated_evidence_references_rate: `{item.get('normalization_fabricated_evidence_references_rate')}`",
                f"- truncation_rate / timeout_rate: `{item.get('truncation_rate')}` / `{item.get('timeout_rate')}`",
                f"- fallback_rate / retry_rate: `{item.get('fallback_rate')}` / `{item.get('retry_rate')}`",
                f"- latency mean/median/p95: `{item['latency_ms']['mean']}` / `{item['latency_ms']['median']}` / `{item['latency_ms']['p95']}`",
                f"- reasoning mean/median/p95: `{item['reasoning_tokens']['mean']}` / `{item['reasoning_tokens']['median']}` / `{item['reasoning_tokens']['p95']}`",
                f"- output mean/median/p95: `{item['output_tokens']['mean']}` / `{item['output_tokens']['median']}` / `{item['output_tokens']['p95']}`",
                f"- provider_call_count: `{item.get('provider_call_count')}`",
                f"- normalization_counts: `{item.get('normalization_counts')}`",
                f"- error_counts: `{item.get('error_counts')}`",
                f"- decision_action_counts: `{item.get('decision_action_counts')}`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


async def run_validation(*, trials_per_scenario: int, output_dir: Path) -> dict[str, Any]:
    scenarios = _scenario_set()
    variants = _variant_set()

    fixed_token_cap = 768
    fixed_timeout_seconds = 6.0
    fixed_reasoning_effort = "low"

    rows: list[dict[str, Any]] = []
    for trial_index in range(1, trials_per_scenario + 1):
        for scenario in scenarios:
            for variant in variants:
                rows.append(
                    await _execute_trial(
                        output_dir=output_dir,
                        scenario=scenario,
                        variant=variant,
                        trial_index=trial_index,
                        token_cap=fixed_token_cap,
                        timeout_seconds=fixed_timeout_seconds,
                        reasoning_effort=fixed_reasoning_effort,
                    )
                )

    summary_by_variant = _summarize_by_variant(rows)
    per_variant_scenario: dict[str, dict[str, dict[str, Any]]] = {}
    for key in sorted(summary_by_variant):
        per_variant_scenario[key] = _per_scenario_summary([row for row in rows if row["variant_key"] == key])

    recommendation = _select_recommendation(summary_by_variant)

    report = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL),
        "provider": "openai_compatible",
        "provider_base_url": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        "fixed_runtime": {
            "token_cap": fixed_token_cap,
            "timeout_seconds": fixed_timeout_seconds,
            "reasoning_effort": fixed_reasoning_effort,
        },
        "trials_per_scenario": trials_per_scenario,
        "scenarios": [scenario.name for scenario in scenarios],
        "variant_definitions": [
            {
                "key": variant.key,
                "description": variant.description,
                "action_argument_guidance_enabled": variant.action_argument_guidance_enabled,
                "evidence_sufficiency_guidance_enabled": variant.evidence_sufficiency_guidance_enabled,
            }
            for variant in variants
        ],
        "records": rows,
        "summary_by_variant": summary_by_variant,
        "per_variant_scenario": per_variant_scenario,
        "recommendation": recommendation,
    }

    report_json = output_dir / "tracking_reasoning_controls_instruction_validation_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report_md = output_dir / "tracking_reasoning_controls_instruction_validation_report.md"
    report_md.write_text(_build_markdown(report), encoding="utf-8")

    return {
        "report_json": str(report_json),
        "report_md": str(report_md),
        "total_trials": len(rows),
        "recommendation": recommendation,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Instruction-focused tracking reasoning controls validation")
    parser.add_argument("--trials", type=int, default=3, help="Trials per scenario per variant")
    parser.add_argument("--output-dir", default="", help="Optional explicit output directory")
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> int:
    if args.trials < 1:
        raise ValueError("trials must be >= 1")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = DEFAULT_OUTPUT_PARENT / f"tracking_reasoning_controls_instruction_validation_{stamp}"

    output_dir.mkdir(parents=True, exist_ok=True)

    result = await run_validation(
        trials_per_scenario=int(args.trials),
        output_dir=output_dir,
    )
    print(json.dumps({"status": "ok", **result}, indent=2), flush=True)
    return 0


def main() -> int:
    args = _parse_args()
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
