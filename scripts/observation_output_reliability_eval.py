from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from camera_tracker.agents.observation.agent_observation import (
    DEFAULT_OBSERVATION_AGENT_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    call_observation_agent_with_retry,
    validate_observation_llm_payload,
)
from camera_tracker.agents.orchestration.tools.ops import _resolve_observation_decision


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "observation_autonomy" / "single_investigation_evidence_gap.json"
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"


@dataclass(frozen=True)
class Scenario:
    name: str
    payload: dict[str, Any]
    fallback_summary: dict[str, Any]
    valid_observation_ids: set[str]
    expected_actions: set[str]


def _build_base_inputs(fixture: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], set[str]]:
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


def _build_scenarios(fixture: dict[str, Any]) -> list[Scenario]:
    base_payload, base_fallback, base_valid_ids = _build_base_inputs(fixture)

    sufficient_payload = json.loads(json.dumps(base_payload))
    sufficient_payload["summary_measurements"]["confidence"] = 0.94
    sufficient_payload["summary_measurements"]["sample_count"] = 28
    sufficient_payload["quality_uncertainties"] = ["minor_sensor_noise"]
    sufficient_payload["history_records"] = sufficient_payload["history_records"] + [
        {
            "observation_id": "obs-104",
            "timestamp": float(sufficient_payload.get("created_at", 0.0)) - 0.1,
            "x": 0.31,
            "z": -0.05,
            "confidence": 0.82,
        },
        {
            "observation_id": "obs-105",
            "timestamp": float(sufficient_payload.get("created_at", 0.0)),
            "x": 0.34,
            "z": -0.06,
            "confidence": 0.86,
        },
    ]
    sufficient_fallback = dict(base_fallback)
    sufficient_fallback["confidence"] = 0.94
    sufficient_fallback["sample_count"] = 28
    sufficient_fallback["uncertainties"] = ["minor_sensor_noise"]
    sufficient_valid_ids = set(base_valid_ids) | {"obs-104", "obs-105"}

    missing_track_payload = {
        "track_id": "missing-track-001",
        "created_at": base_payload.get("created_at"),
        "summary_measurements": {
            "velocity_x": None,
            "velocity_z": None,
            "speed": None,
            "confidence": 0.0,
            "sample_count": 0,
        },
        "quality_uncertainties": [
            "track_not_found",
            "history_records_missing",
            "insufficient_evidence",
        ],
        "history_records": [],
        "latest_track_snapshot": {
            "track_id": "missing-track-001",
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
    missing_track_fallback = {
        "track_id": "missing-track-001",
        "created_at": base_payload.get("created_at"),
        "velocity_x": None,
        "velocity_z": None,
        "speed": None,
        "confidence": 0.0,
        "sample_count": 0,
        "uncertainties": list(missing_track_payload["quality_uncertainties"]),
        "supporting_observation_ids": [],
    }

    mcp_result = fixture.get("mcp_evidence_result") if isinstance(fixture.get("mcp_evidence_result"), dict) else {}
    follow_up_payload = {
        "track_id": base_payload.get("track_id"),
        "created_at": base_payload.get("created_at"),
        "summary_measurements": dict(base_payload.get("summary_measurements", {})),
        "quality_uncertainties": [
            "moderate_confidence_motion",
            "identity_risk_medium",
        ],
        "supporting_observation_ids": list(base_fallback.get("supporting_observation_ids", [])),
        "evidence_phase": "complete",
        "terminal_assessment_required": True,
        "tool_request_policy": "no_additional_tool_requests_permitted",
        "evidence_tool_result": {
            "status": "ok",
            "error_code": None,
            "error": None,
            "payload": {
                "available": bool(mcp_result.get("available", True)),
                "track_id": base_payload.get("track_id"),
                "messages": list(mcp_result.get("messages", [])),
                "supporting_observation_ids": [
                    record.get("observation_id")
                    for record in mcp_result.get("history_records", [])
                    if isinstance(record, dict) and isinstance(record.get("observation_id"), str)
                ],
                "quality_flags": None,
                "state": None,
                "errors": None,
            },
        },
    }
    follow_up_fallback = dict(base_fallback)
    follow_up_fallback["uncertainties"] = ["moderate_confidence_motion", "identity_risk_medium"]

    return [
        Scenario(
            name="insufficient_evidence",
            payload=base_payload,
            fallback_summary=base_fallback,
            valid_observation_ids=set(base_valid_ids),
            expected_actions={"request_additional_tracking_evidence", "inconclusive"},
        ),
        Scenario(
            name="sufficient_evidence",
            payload=sufficient_payload,
            fallback_summary=sufficient_fallback,
            valid_observation_ids=sufficient_valid_ids,
            expected_actions={"assess_now", "predict_bounded", "request_additional_tracking_evidence"},
        ),
        Scenario(
            name="missing_track_investigation",
            payload=missing_track_payload,
            fallback_summary=missing_track_fallback,
            valid_observation_ids=set(),
            expected_actions={"inconclusive", "request_additional_tracking_evidence"},
        ),
        Scenario(
            name="follow_up_terminal",
            payload=follow_up_payload,
            fallback_summary=follow_up_fallback,
            valid_observation_ids=set(base_valid_ids)
            | {
                item.get("observation_id")
                for item in mcp_result.get("history_records", [])
                if isinstance(item, dict) and isinstance(item.get("observation_id"), str)
            },
            expected_actions={"assess_now", "predict_bounded", "inconclusive"},
        ),
    ]


def _safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _read_provider_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            events.append(payload)
    return events


def _execute_trial(
    *,
    run_dir: Path,
    scenario: Scenario,
    token_cap: int,
    trial_index: int,
) -> dict[str, Any]:
    call_id = f"{scenario.name}_cap{token_cap}_trial{trial_index}"
    budget_state_path = run_dir / f"provider_budget_state_{call_id}.json"
    budget_lock_path = run_dir / f"provider_budget_state_{call_id}.lock"
    budget_log_path = run_dir / f"provider_budget_events_{call_id}.jsonl"

    os.environ["OBSERVATION_AGENT_MAX_OUTPUT_TOKENS"] = str(token_cap)
    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "6"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "6"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_state_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock_path)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_log_path)

    started = time.perf_counter()
    payload, meta = call_observation_agent_with_retry(scenario.payload, retry_limit=1)
    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    provider_events = [
        item
        for item in _read_provider_events(budget_log_path)
        if item.get("event_type") == "provider_call_attempt"
    ]
    last_provider_event = provider_events[-1] if provider_events else {}

    usage = meta.get("usage") if isinstance(meta, dict) and isinstance(meta.get("usage"), dict) else None
    if usage is None and isinstance(last_provider_event.get("usage"), dict):
        usage = dict(last_provider_event["usage"])

    finish_reason = meta.get("finish_reason") if isinstance(meta, dict) else None
    if not isinstance(finish_reason, str):
        finish_reason = last_provider_event.get("finish_reason")

    json_parse_success = isinstance(payload, dict)
    structured_validation_success = False
    selected_action = None
    decision_source = None
    fallback_activated = True
    semantic_correctness = False

    validated_payload = None
    if isinstance(payload, dict):
        validated_payload = validate_observation_llm_payload(
            payload,
            scenario.fallback_summary,
            scenario.valid_observation_ids,
        )
        structured_validation_success = isinstance(validated_payload, dict) and not isinstance(
            validated_payload.get("observation_decision_validation_error"),
            str,
        )
        decision = _resolve_observation_decision(
            summary_payload=validated_payload,
            request_evidence_on_uncertainty=True,
        )
        if isinstance(decision, dict):
            selected_action = decision.get("action")
            decision_source = decision.get("decision_source")
            fallback_activated = decision_source != "llm_explicit"
            if isinstance(selected_action, str):
                semantic_correctness = selected_action in scenario.expected_actions

    if not isinstance(payload, dict):
        decision = _resolve_observation_decision(summary_payload=None, request_evidence_on_uncertainty=True)
        if isinstance(decision, dict):
            selected_action = decision.get("action")
            decision_source = decision.get("decision_source")
            fallback_activated = decision_source != "llm_explicit"
            if isinstance(selected_action, str):
                semantic_correctness = selected_action in scenario.expected_actions

    completion_tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    reasoning_tokens = None
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
            reasoning_tokens = details.get("reasoning_tokens")
        elif isinstance(usage.get("reasoning_tokens"), int):
            reasoning_tokens = usage.get("reasoning_tokens")

    utilization = None
    if isinstance(completion_tokens, int) and token_cap > 0:
        utilization = completion_tokens / float(token_cap)

    return {
        "scenario": scenario.name,
        "trial_index": trial_index,
        "token_cap": token_cap,
        "wall_latency_ms": wall_latency_ms,
        "meta": meta,
        "usage": usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "finish_reason": finish_reason,
        "json_parse_success": json_parse_success,
        "structured_response_validation_success": structured_validation_success,
        "retry_count": meta.get("retry_count") if isinstance(meta, dict) else None,
        "attempts": meta.get("attempts") if isinstance(meta, dict) else None,
        "fallback_activated": fallback_activated,
        "decision_source": decision_source,
        "selected_action": selected_action,
        "semantic_correctness": semantic_correctness,
        "token_utilization": utilization,
        "provider_event_count": len(provider_events),
        "provider_attempt_latencies_ms": [
            _safe_float(item.get("latency_ms")) for item in provider_events
        ],
        "provider_events_path": str(budget_log_path),
        "validation_payload": validated_payload,
    }


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = max(0.0, min(1.0, percentile)) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction


def _summarize_by_cap(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in records:
        grouped[int(item["token_cap"])].append(item)

    summary: dict[int, dict[str, Any]] = {}
    for cap, items in grouped.items():
        parse_ok = sum(1 for item in items if item.get("json_parse_success") is True)
        validation_ok = sum(1 for item in items if item.get("structured_response_validation_success") is True)
        fallback_count = sum(1 for item in items if item.get("fallback_activated") is True)
        explicit_count = sum(1 for item in items if item.get("decision_source") == "llm_explicit")
        semantic_correct_count = sum(1 for item in items if item.get("semantic_correctness") is True)
        finish_counter = Counter(
            str(item.get("finish_reason")) if item.get("finish_reason") is not None else "None"
            for item in items
        )
        action_counter = Counter(
            str(item.get("selected_action")) if item.get("selected_action") is not None else "None"
            for item in items
        )
        retries = [int(item["retry_count"]) for item in items if isinstance(item.get("retry_count"), int)]
        latencies = [float(item["wall_latency_ms"]) for item in items if isinstance(item.get("wall_latency_ms"), (int, float))]
        utilizations = [float(item["token_utilization"]) for item in items if isinstance(item.get("token_utilization"), (int, float))]

        summary[cap] = {
            "trials": len(items),
            "json_parse_success_rate": parse_ok / len(items) if items else 0.0,
            "structured_validation_success_rate": validation_ok / len(items) if items else 0.0,
            "fallback_frequency": fallback_count / len(items) if items else 0.0,
            "explicit_llm_decision_frequency": explicit_count / len(items) if items else 0.0,
            "semantic_correctness_rate": semantic_correct_count / len(items) if items else 0.0,
            "finish_reason_counts": dict(finish_counter),
            "selected_action_counts": dict(action_counter),
            "retry_count_avg": statistics.mean(retries) if retries else None,
            "latency_ms_avg": statistics.mean(latencies) if latencies else None,
            "latency_ms_p95": _percentile(latencies, 0.95),
            "output_utilization_avg": statistics.mean(utilizations) if utilizations else None,
            "output_utilization_p95": _percentile(utilizations, 0.95),
            "output_utilization_max": max(utilizations) if utilizations else None,
        }
    return summary


def _select_recommended_cap(summary: dict[int, dict[str, Any]]) -> dict[str, Any]:
    candidates: list[int] = sorted(summary)
    chosen = None
    rationale = ""

    for cap in candidates:
        item = summary[cap]
        parse_ok = item.get("json_parse_success_rate") == 1.0
        validate_ok = item.get("structured_validation_success_rate") == 1.0
        finish_ok = item.get("finish_reason_counts", {}).get("length", 0) == 0
        p95_util = item.get("output_utilization_p95")
        headroom_ok = isinstance(p95_util, (int, float)) and p95_util <= 0.90
        if parse_ok and validate_ok and finish_ok and headroom_ok:
            chosen = cap
            rationale = "smallest cap with full parse/validation success, no length finishes, and <=90% p95 utilization"
            break

    if chosen is None and candidates:
        best = sorted(
            candidates,
            key=lambda cap: (
                -(summary[cap].get("json_parse_success_rate") or 0.0),
                -(summary[cap].get("structured_validation_success_rate") or 0.0),
                summary[cap].get("finish_reason_counts", {}).get("length", 0),
                summary[cap].get("output_utilization_p95") or 999.0,
                cap,
            ),
        )[0]
        chosen = best
        rationale = "fallback selection: best reliability and lowest truncation/headroom risk"

    return {
        "recommended_max_output_tokens": chosen,
        "selection_rationale": rationale,
    }


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Observation Output Reliability Evaluation")
    lines.append("")
    lines.append(f"- Generated at: `{report['generated_at_iso']}`")
    lines.append(f"- Model: `{report['model']}`")
    lines.append(f"- Provider: `{report['provider']} ({report['provider_base_url']})`")
    lines.append(f"- Token caps: `{report['token_caps']}`")
    lines.append(f"- Trials per scenario: `{report['trials_per_scenario']}`")
    lines.append(f"- Scenario count: `{len(report['scenarios'])}`")
    lines.append(f"- Provider call budget (documented max): `{report['provider_call_budget_documented_max']}`")
    lines.append("")
    rec = report.get("recommendation", {})
    lines.append("## Recommendation")
    lines.append("")
    lines.append(f"- Selected cap: `{rec.get('recommended_max_output_tokens')}`")
    lines.append(f"- Rationale: {rec.get('selection_rationale')}")
    lines.append("")
    lines.append("## Per-cap Summary")
    lines.append("")
    for cap in sorted(report.get("summary_by_cap", {}), key=int):
        item = report["summary_by_cap"][str(cap)] if isinstance(report["summary_by_cap"], dict) and str(cap) in report["summary_by_cap"] else report["summary_by_cap"][cap]
        lines.append(f"### cap={cap}")
        lines.append(f"- parse_success_rate: `{item.get('json_parse_success_rate')}`")
        lines.append(f"- validation_success_rate: `{item.get('structured_validation_success_rate')}`")
        lines.append(f"- fallback_frequency: `{item.get('fallback_frequency')}`")
        lines.append(f"- explicit_llm_decision_frequency: `{item.get('explicit_llm_decision_frequency')}`")
        lines.append(f"- semantic_correctness_rate: `{item.get('semantic_correctness_rate')}`")
        lines.append(f"- finish_reason_counts: `{item.get('finish_reason_counts')}`")
        lines.append(f"- selected_action_counts: `{item.get('selected_action_counts')}`")
        lines.append(f"- latency_ms_avg/p95: `{item.get('latency_ms_avg')}` / `{item.get('latency_ms_p95')}`")
        lines.append(f"- output_utilization_avg/p95/max: `{item.get('output_utilization_avg')}` / `{item.get('output_utilization_p95')}` / `{item.get('output_utilization_max')}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    *,
    fixture_path: Path,
    token_caps: list[int],
    trials_per_scenario: int,
    output_dir: Path,
) -> dict[str, Any]:
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    scenarios = _build_scenarios(fixture)

    records: list[dict[str, Any]] = []
    for token_cap in token_caps:
        for scenario in scenarios:
            for trial_index in range(1, trials_per_scenario + 1):
                record = _execute_trial(
                    run_dir=output_dir,
                    scenario=scenario,
                    token_cap=token_cap,
                    trial_index=trial_index,
                )
                records.append(record)

    summary_by_cap = _summarize_by_cap(records)
    recommendation = _select_recommended_cap(summary_by_cap)

    documented_max_calls = len(token_caps) * len(scenarios) * trials_per_scenario * 2

    report = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "fixture_path": str(fixture_path),
        "model": os.getenv("OBSERVATION_AGENT_MODEL", DEFAULT_OBSERVATION_AGENT_MODEL),
        "provider": "openai_compatible",
        "provider_base_url": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        "token_caps": token_caps,
        "trials_per_scenario": trials_per_scenario,
        "scenarios": [scenario.name for scenario in scenarios],
        "provider_call_budget_documented_max": documented_max_calls,
        "results": records,
        "summary_by_cap": {str(cap): item for cap, item in summary_by_cap.items()},
        "recommendation": recommendation,
    }

    report_path = output_dir / "observation_output_reliability_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    markdown_path = output_dir / "observation_output_reliability_report.md"
    markdown_path.write_text(_build_markdown_report(report), encoding="utf-8")

    return {
        "report_path": str(report_path),
        "markdown_path": str(markdown_path),
        "recommended_max_output_tokens": recommendation.get("recommended_max_output_tokens"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Observation agent output reliability evaluator")
    parser.add_argument("--fixture", default=str(DEFAULT_FIXTURE_PATH), help="Primary fixture path")
    parser.add_argument("--token-caps", default="1024,1536,2048", help="Comma-separated token caps")
    parser.add_argument("--trials", type=int, default=2, help="Trials per scenario per cap")
    parser.add_argument("--output-dir", default="", help="Optional explicit output directory")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    token_caps = [int(item.strip()) for item in str(args.token_caps).split(",") if item.strip()]
    if not token_caps:
        raise ValueError("token caps cannot be empty")
    if args.trials < 1:
        raise ValueError("trials must be >= 1")

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser().resolve()
    else:
        label = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = DEFAULT_OUTPUT_PARENT / f"observation_output_reliability_eval_{label}"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_evaluation(
        fixture_path=Path(args.fixture).expanduser().resolve(),
        token_caps=token_caps,
        trials_per_scenario=int(args.trials),
        output_dir=output_dir,
    )
    print(json.dumps({"status": "ok", **result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
