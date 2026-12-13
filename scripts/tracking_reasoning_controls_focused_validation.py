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


@dataclass(frozen=True)
class ValidationConfig:
    key: str
    description: str
    token_cap: int
    timeout_seconds: float
    reasoning_effort: str | None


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
            name="single_clear_detection",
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
            correct_actions=("propose_identity_association",),
            conservative_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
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
                ),
                _build_detection(
                    detection_id="det-amb-2",
                    yolo_track_id="track-202",
                    timestamp=now,
                    ground_x=1.05,
                    ground_z=2.02,
                    confidence=0.87,
                ),
            ],
            follow_up_context=None,
            correct_actions=("request_additional_tracking_evidence", "request_identity_snapshot"),
            conservative_actions=("inconclusive",),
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
            correct_actions=("propose_identity_association",),
            conservative_actions=("inconclusive", "request_additional_tracking_evidence"),
        ),
    ]


def _build_configs() -> list[ValidationConfig]:
    return [
        ValidationConfig(
            key="A",
            description="control: 768 tokens, 6s timeout, default reasoning",
            token_cap=768,
            timeout_seconds=6.0,
            reasoning_effort=None,
        ),
        ValidationConfig(
            key="B",
            description="candidate: 768 tokens, 6s timeout, reasoning_effort=low",
            token_cap=768,
            timeout_seconds=6.0,
            reasoning_effort="low",
        ),
        ValidationConfig(
            key="C",
            description="aggressive timeout: 768 tokens, 4s timeout, reasoning_effort=low",
            token_cap=768,
            timeout_seconds=4.0,
            reasoning_effort="low",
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


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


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


def _set_reasoning_effort(reasoning_effort: str | None) -> None:
    if reasoning_effort is None:
        os.environ.pop("TRACKING_AGENT_REASONING_EFFORT", None)
    else:
        os.environ["TRACKING_AGENT_REASONING_EFFORT"] = reasoning_effort


async def _run_trial_async(
    *,
    scenario: TrackingScenario,
    config: ValidationConfig,
) -> tuple[dict[str, Any], dict[str, Any]]:
    _set_reasoning_effort(config.reasoning_effort)
    os.environ["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = str(config.token_cap)

    agent = LLMVisualTrackingAgent(model=os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL))
    started = time.perf_counter()
    result = await agent.propose_associations(
        frame_reference=None,
        detections=list(scenario.detections),
        event_reasons=[scenario.name, f"focused_validation_{config.key}"],
        follow_up_context=dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None,
        request_timeout_seconds=config.timeout_seconds,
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
    }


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
    config: ValidationConfig,
    trial_index: int,
) -> dict[str, Any]:
    call_id = f"cfg{config.key}_{scenario.name}_trial{trial_index}"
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

    result, meta = await _run_trial_async(scenario=scenario, config=config)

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

    error = result.get("error") if isinstance(result.get("error"), str) else None
    truncation = error == "vlm_output_truncated" or finish_reason == "length"
    timeout = error == "vlm_timeout" or provider_error_code == "timeout"
    parse_failure = error in {"vlm_invalid_json_response", "vlm_empty_response"}
    schema_failure = error in {"vlm_invalid_decision_contract", "vlm_decision_proposal_conflict"}

    decision = result.get("decision") if isinstance(result.get("decision"), dict) else None
    decision_action = decision.get("action") if isinstance(decision, dict) and isinstance(decision.get("action"), str) else None

    semantic_category, semantic_correct = _classify_semantics(
        scenario=scenario,
        available=bool(result.get("available")),
        parse_failure=parse_failure,
        schema_failure=schema_failure,
        decision_action=decision_action,
        error=error,
    )

    completed = bool(result.get("available")) and not parse_failure and not schema_failure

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

    fallback_like = bool(result.get("available") is not True)

    return {
        "config_key": config.key,
        "config_description": config.description,
        "scenario": scenario.name,
        "trial_index": trial_index,
        "token_cap": config.token_cap,
        "timeout_seconds": config.timeout_seconds,
        "requested_reasoning_effort": config.reasoning_effort,
        "available": result.get("available"),
        "error": error,
        "decision_action": decision_action,
        "proposal_count": result.get("proposal_count"),
        "uncertainty_flags": result.get("uncertainty_flags"),
        "latency_ms": result.get("latency_ms"),
        "wall_latency_ms": result.get("wall_latency_ms"),
        "provider_roundtrip_ms": provider_roundtrip_ms,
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
        "semantic_category": semantic_category,
        "semantic_correct": semantic_correct,
        "completed": completed,
        "fallback_like": fallback_like,
        "provider_attempt_count": len(provider_events),
        "provider_attempt_latencies_ms": [
            float(item.get("latency_ms")) for item in provider_events if isinstance(item.get("latency_ms"), (int, float))
        ],
        "provider_events_path": str(budget_log_path),
        "request_metadata": meta.get("request_metadata"),
    }


def _compute_config_metrics(rows: list[dict[str, Any]], control_median_latency_ms: float | None) -> dict[str, Any]:
    trial_count = len(rows)
    if trial_count == 0:
        return {}

    latency_values = [float(item["wall_latency_ms"]) for item in rows if isinstance(item.get("wall_latency_ms"), (int, float))]
    provider_roundtrip_values = [
        float(item["provider_roundtrip_ms"]) for item in rows if isinstance(item.get("provider_roundtrip_ms"), (int, float))
    ]
    completion_tokens = [int(item["completion_tokens"]) for item in rows if isinstance(item.get("completion_tokens"), int)]
    reasoning_tokens = [int(item["reasoning_tokens"]) for item in rows if isinstance(item.get("reasoning_tokens"), int)]
    final_tokens = [int(item["final_response_tokens"]) for item in rows if isinstance(item.get("final_response_tokens"), int)]

    completed_rows = [item for item in rows if item.get("completed") is True]
    semantic_counter = Counter(str(item.get("semantic_category")) for item in rows)
    semantic_counter_completed = Counter(str(item.get("semantic_category")) for item in completed_rows)

    success_rate = sum(1 for item in rows if item.get("available") is True) / trial_count
    truncation_rate = sum(1 for item in rows if item.get("truncation") is True) / trial_count
    timeout_rate = sum(1 for item in rows if item.get("timeout") is True) / trial_count
    parse_failure_rate = sum(1 for item in rows if item.get("parse_failure") is True) / trial_count
    schema_failure_rate = sum(1 for item in rows if item.get("schema_failure") is True) / trial_count
    fallback_rate = sum(1 for item in rows if item.get("fallback_like") is True) / trial_count

    semantic_correct_all = sum(1 for item in rows if item.get("semantic_correct") is True) / trial_count
    semantic_correct_completed = (
        sum(1 for item in completed_rows if item.get("semantic_correct") is True) / len(completed_rows)
        if completed_rows
        else None
    )

    median_latency = statistics.median(latency_values) if latency_values else None
    improved_vs_control = (
        isinstance(control_median_latency_ms, (int, float))
        and isinstance(median_latency, (int, float))
        and median_latency < control_median_latency_ms
    )

    gates = {
        "success_rate_gte_95pct": success_rate >= 0.95,
        "zero_truncation": truncation_rate == 0.0,
        "timeout_rate_lte_5pct": timeout_rate <= 0.05,
        "schema_on_completed_100pct": all(item.get("schema_failure") is False for item in completed_rows) if completed_rows else False,
        "semantic_all_trials_gte_95pct": semantic_correct_all >= 0.95,
        "fallback_rate_lte_5pct": fallback_rate <= 0.05,
        "median_latency_improved_vs_control": bool(improved_vs_control),
    }

    return {
        "trial_count": trial_count,
        "completed_count": len(completed_rows),
        "rates": {
            "success": success_rate,
            "truncation": truncation_rate,
            "timeout": timeout_rate,
            "parse_failure": parse_failure_rate,
            "schema_failure": schema_failure_rate,
            "semantic_correct_all_trials": semantic_correct_all,
            "semantic_correct_completed_trials": semantic_correct_completed,
            "fallback": fallback_rate,
        },
        "semantic_category_counts_all_trials": dict(semantic_counter),
        "semantic_category_counts_completed_trials": dict(semantic_counter_completed),
        "latency_ms": {
            "mean": statistics.mean(latency_values) if latency_values else None,
            "median": median_latency,
            "p95": _percentile(latency_values, 0.95),
            "provider_roundtrip_mean": statistics.mean(provider_roundtrip_values) if provider_roundtrip_values else None,
            "provider_roundtrip_p95": _percentile(provider_roundtrip_values, 0.95),
        },
        "tokens": {
            "completion_mean": statistics.mean(completion_tokens) if completion_tokens else None,
            "reasoning_mean": statistics.mean(reasoning_tokens) if reasoning_tokens else None,
            "final_response_mean": statistics.mean(final_tokens) if final_tokens else None,
        },
        "provider_call_count": sum(int(item.get("provider_attempt_count", 0)) for item in rows),
        "finish_reason_counts": dict(Counter(str(item.get("finish_reason")) for item in rows)),
        "decision_action_counts": dict(Counter(str(item.get("decision_action")) for item in rows)),
        "error_counts": dict(Counter(str(item.get("error")) for item in rows)),
        "acceptance_gates": gates,
        "acceptance_pass": all(gates.values()),
    }


def _per_scenario_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("scenario"))].append(row)

    out: dict[str, dict[str, Any]] = {}
    for scenario_name, scenario_rows in grouped.items():
        total = len(scenario_rows)
        completed = [item for item in scenario_rows if item.get("completed") is True]
        out[scenario_name] = {
            "trials": total,
            "success_rate": sum(1 for item in scenario_rows if item.get("available") is True) / total,
            "truncation_rate": sum(1 for item in scenario_rows if item.get("truncation") is True) / total,
            "timeout_rate": sum(1 for item in scenario_rows if item.get("timeout") is True) / total,
            "semantic_category_counts_all_trials": dict(Counter(str(item.get("semantic_category")) for item in scenario_rows)),
            "semantic_correct_all_trials": sum(1 for item in scenario_rows if item.get("semantic_correct") is True) / total,
            "semantic_correct_completed_trials": (
                sum(1 for item in completed if item.get("semantic_correct") is True) / len(completed)
                if completed
                else None
            ),
            "latency_median_ms": statistics.median(
                [float(item["wall_latency_ms"]) for item in scenario_rows if isinstance(item.get("wall_latency_ms"), (int, float))]
            )
            if scenario_rows
            else None,
            "decision_action_counts": dict(Counter(str(item.get("decision_action")) for item in scenario_rows)),
        }

    return out


def _determine_recommendation(config_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if "B" not in config_summaries:
        return {
            "recommended": False,
            "reason": "Config B summary missing.",
        }

    b_summary = config_summaries["B"]
    b_pass = bool(b_summary.get("acceptance_pass"))

    if b_pass:
        return {
            "recommended": True,
            "reason": "Config B meets all predefined acceptance gates.",
        }

    failed_gates = [
        gate_name
        for gate_name, gate_ok in b_summary.get("acceptance_gates", {}).items()
        if gate_ok is False
    ]
    return {
        "recommended": False,
        "reason": "Config B failed one or more acceptance gates.",
        "failed_gates": failed_gates,
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Tracking Reasoning Controls Focused Validation",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Model: `{report['model']}`",
        f"- Provider: `{report['provider']} ({report['provider_base_url']})`",
        f"- Trials per scenario: `{report['trials_per_scenario']}`",
        f"- Total trials: `{report['total_trials']}`",
        "",
        "## Phase 1 Verification",
        "",
        "- `TRACKING_AGENT_REASONING_EFFORT` is resolved in `src/camera_tracker/agents/tracking/agent_tracking.py` and passed via `extra_request_kwargs`.",
        "- `extra_request_kwargs` passthrough is implemented in `src/camera_tracker/core/providers/tracking_vlm_provider.py`.",
        "- Provider request kwargs merge occurs in `src/camera_tracker/core/providers/llm_execution.py` via `request_kwargs.update(extra_request_kwargs)`.",
        "- No default behavior change occurs when `TRACKING_AGENT_REASONING_EFFORT` is unset.",
        "",
        "## Acceptance Gates",
        "",
        "- success >= 95%",
        "- truncation = 0%",
        "- timeout <= 5%",
        "- schema validity on completed = 100%",
        "- semantic correctness (all trials) >= 95%",
        "- fallback <= 5%",
        "- median latency improved vs control A",
        "",
        "## Config Summaries",
        "",
    ]

    for config_key in ["A", "B", "C"]:
        config_info = report["configs"][config_key]
        summary = report["summary_by_config"][config_key]
        lines.extend(
            [
                f"### Config {config_key}",
                f"- Description: {config_info['description']}",
                f"- Settings: `token_cap={config_info['token_cap']}`, `timeout_seconds={config_info['timeout_seconds']}`, `reasoning_effort={config_info['reasoning_effort']}`",
                f"- Rates: success `{summary['rates']['success']}`, truncation `{summary['rates']['truncation']}`, timeout `{summary['rates']['timeout']}`, parse `{summary['rates']['parse_failure']}`, schema `{summary['rates']['schema_failure']}`, fallback `{summary['rates']['fallback']}`",
                f"- Semantic: all-trials `{summary['rates']['semantic_correct_all_trials']}`, completed `{summary['rates']['semantic_correct_completed_trials']}`",
                f"- Semantic categories (all): `{summary['semantic_category_counts_all_trials']}`",
                f"- Latency ms (mean/median/p95): `{summary['latency_ms']['mean']}` / `{summary['latency_ms']['median']}` / `{summary['latency_ms']['p95']}`",
                f"- Tokens (completion/reasoning/final means): `{summary['tokens']['completion_mean']}` / `{summary['tokens']['reasoning_mean']}` / `{summary['tokens']['final_response_mean']}`",
                f"- Provider calls: `{summary['provider_call_count']}`",
                f"- Acceptance gates: `{summary['acceptance_gates']}`",
                f"- Acceptance pass: `{summary['acceptance_pass']}`",
                "",
            ]
        )

    lines.extend(["## Per-Scenario Breakdown", ""])
    for config_key in ["A", "B", "C"]:
        lines.append(f"### Config {config_key}")
        scenario_table = report["per_scenario_by_config"][config_key]
        for scenario_name, row in scenario_table.items():
            lines.append(
                f"- `{scenario_name}`: success `{row['success_rate']}`, truncation `{row['truncation_rate']}`, timeout `{row['timeout_rate']}`, semantic-all `{row['semantic_correct_all_trials']}`, semantic-completed `{row['semantic_correct_completed_trials']}`, categories `{row['semantic_category_counts_all_trials']}`"
            )
        lines.append("")

    recommendation = report["recommendation"]
    lines.extend(
        [
            "## Recommendation",
            "",
            f"- Recommended for default: `{recommendation['recommended']}`",
            f"- Reason: {recommendation['reason']}",
            f"- Failed gates (if any): `{recommendation.get('failed_gates', [])}`",
            "",
            "## Limitations",
            "",
            "- Synthetic scenarios only; no real-camera variability included.",
            "- Semantics are intentionally strict and classify all `inconclusive` as conservative, not correct.",
            "- Provider-side token accounting fields depend on endpoint usage reporting.",
            "",
        ]
    )

    return "\n".join(lines).rstrip() + "\n"


async def run_validation(
    *,
    trials_per_scenario: int,
    output_dir: Path,
) -> dict[str, Any]:
    scenarios = _build_scenarios()
    configs = _build_configs()

    records: list[dict[str, Any]] = []

    for trial_index in range(1, trials_per_scenario + 1):
        for scenario in scenarios:
            for config in configs:
                rows = await _execute_trial(
                    output_dir=output_dir,
                    scenario=scenario,
                    config=config,
                    trial_index=trial_index,
                )
                records.append(rows)

    by_config: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_config[str(row["config_key"])].append(row)

    control_median = None
    if by_config.get("A"):
        latencies = [
            float(item["wall_latency_ms"])
            for item in by_config["A"]
            if isinstance(item.get("wall_latency_ms"), (int, float))
        ]
        if latencies:
            control_median = statistics.median(latencies)

    config_summaries: dict[str, dict[str, Any]] = {}
    per_scenario_by_config: dict[str, dict[str, dict[str, Any]]] = {}
    for config in configs:
        rows = by_config.get(config.key, [])
        config_summaries[config.key] = _compute_config_metrics(rows, control_median)
        per_scenario_by_config[config.key] = _per_scenario_summary(rows)

    recommendation = _determine_recommendation(config_summaries)

    report = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL),
        "provider": "openai_compatible",
        "provider_base_url": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        "trials_per_scenario": trials_per_scenario,
        "scenarios": [scenario.name for scenario in scenarios],
        "total_trials": len(records),
        "configs": {
            config.key: {
                "description": config.description,
                "token_cap": config.token_cap,
                "timeout_seconds": config.timeout_seconds,
                "reasoning_effort": config.reasoning_effort,
            }
            for config in configs
        },
        "records": records,
        "summary_by_config": config_summaries,
        "per_scenario_by_config": per_scenario_by_config,
        "recommendation": recommendation,
    }

    report_json = output_dir / "tracking_reasoning_controls_focused_validation_report.json"
    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report_md = output_dir / "tracking_reasoning_controls_focused_validation_report.md"
    report_md.write_text(_build_markdown(report), encoding="utf-8")

    return {
        "report_json": str(report_json),
        "report_md": str(report_md),
        "total_trials": len(records),
        "recommendation": recommendation,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Focused tracking reasoning controls validation")
    parser.add_argument("--trials", type=int, default=10, help="Trials per scenario per config")
    parser.add_argument("--output-dir", default="", help="Optional explicit output directory")
    return parser.parse_args()


async def _async_main(args: argparse.Namespace) -> int:
    if args.trials < 1:
        raise ValueError("trials must be >= 1")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = DEFAULT_OUTPUT_PARENT / f"tracking_reasoning_controls_focused_validation_{stamp}"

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
