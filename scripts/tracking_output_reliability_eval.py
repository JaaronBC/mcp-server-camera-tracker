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

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    TRACKING_VLM_MODEL,
    LLMVisualTrackingAgent,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"


@dataclass(frozen=True)
class TrackingScenario:
    name: str
    detections: list[DetectionCandidate]
    follow_up_context: dict[str, Any] | None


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


async def _run_trial_async(
    *,
    scenario: TrackingScenario,
    token_cap: int,
    request_timeout_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    agent = LLMVisualTrackingAgent(model=os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL))
    started = time.perf_counter()
    result = await agent.propose_associations(
        frame_reference=None,
        detections=list(scenario.detections),
        event_reasons=[scenario.name],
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
    }, {
        "request_metadata": dict(result.request_metadata) if isinstance(result.request_metadata, dict) else None,
    }


def _execute_trial(
    *,
    output_dir: Path,
    scenario: TrackingScenario,
    token_cap: int,
    trial_index: int,
    request_timeout_seconds: float,
) -> dict[str, Any]:
    call_id = f"{scenario.name}_cap{token_cap}_trial{trial_index}"
    budget_state_path = output_dir / f"provider_budget_state_{call_id}.json"
    budget_lock_path = output_dir / f"provider_budget_state_{call_id}.lock"
    budget_log_path = output_dir / f"provider_budget_events_{call_id}.jsonl"

    os.environ["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = str(token_cap)
    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_state_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock_path)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_log_path)

    result, meta = asyncio.run(
        _run_trial_async(
            scenario=scenario,
            token_cap=token_cap,
            request_timeout_seconds=request_timeout_seconds,
        )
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

    return {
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
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "provider_error_code": provider_error_code,
        "truncation": truncation,
        "timeout": timeout,
        "parse_failure": parse_failure,
        "schema_failure": schema_failure,
        "fallback_like": fallback_like,
        "token_utilization": utilization,
        "provider_attempt_count": len(provider_events),
        "provider_attempt_latencies_ms": [
            float(item.get("latency_ms")) for item in provider_events if isinstance(item.get("latency_ms"), (int, float))
        ],
        "provider_events_path": str(budget_log_path),
        "request_metadata": meta.get("request_metadata"),
    }


def _summarize_by_cap(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[int(row["token_cap"])].append(row)

    out: dict[int, dict[str, Any]] = {}
    for cap, items in grouped.items():
        latencies = [float(item["wall_latency_ms"]) for item in items if isinstance(item.get("wall_latency_ms"), (int, float))]
        utilizations = [float(item["token_utilization"]) for item in items if isinstance(item.get("token_utilization"), (int, float))]
        prompt_tokens = [int(item["prompt_tokens"]) for item in items if isinstance(item.get("prompt_tokens"), int)]
        completion_tokens = [int(item["completion_tokens"]) for item in items if isinstance(item.get("completion_tokens"), int)]

        out[cap] = {
            "trials": len(items),
            "success_rate": sum(1 for item in items if item.get("available") is True) / len(items),
            "truncation_rate": sum(1 for item in items if item.get("truncation") is True) / len(items),
            "timeout_rate": sum(1 for item in items if item.get("timeout") is True) / len(items),
            "json_parse_failure_rate": sum(1 for item in items if item.get("parse_failure") is True) / len(items),
            "schema_validation_failure_rate": sum(1 for item in items if item.get("schema_failure") is True) / len(items),
            "fallback_frequency": sum(1 for item in items if item.get("fallback_like") is True) / len(items),
            "latency_ms_mean": statistics.mean(latencies) if latencies else None,
            "latency_ms_median": statistics.median(latencies) if latencies else None,
            "latency_ms_p95": _percentile(latencies, 0.95),
            "prompt_tokens_mean": statistics.mean(prompt_tokens) if prompt_tokens else None,
            "completion_tokens_mean": statistics.mean(completion_tokens) if completion_tokens else None,
            "token_utilization_mean": statistics.mean(utilizations) if utilizations else None,
            "token_utilization_p95": _percentile(utilizations, 0.95),
            "token_utilization_max": max(utilizations) if utilizations else None,
            "error_counts": dict(Counter(str(item.get("error")) for item in items)),
            "decision_action_counts": dict(Counter(str(item.get("decision_action")) for item in items)),
            "provider_call_count": sum(int(item.get("provider_attempt_count", 0)) for item in items),
        }
    return out


def _pick_recommended_cap(summary: dict[int, dict[str, Any]]) -> dict[str, Any]:
    if not summary:
        return {"recommended_max_output_tokens": None, "selection_rationale": "no_data"}

    candidates = sorted(summary)
    for cap in candidates:
        item = summary[cap]
        if (
            item.get("truncation_rate") == 0.0
            and item.get("timeout_rate", 1.0) <= 0.10
            and item.get("json_parse_failure_rate") == 0.0
            and item.get("schema_validation_failure_rate") == 0.0
            and isinstance(item.get("token_utilization_p95"), (int, float))
            and item["token_utilization_p95"] <= 0.90
        ):
            return {
                "recommended_max_output_tokens": cap,
                "selection_rationale": "smallest cap meeting no truncation/parse/schema failures with <=10% timeout and <=90% p95 utilization",
            }

    best = sorted(
        candidates,
        key=lambda cap: (
            summary[cap].get("truncation_rate", 1.0),
            summary[cap].get("json_parse_failure_rate", 1.0),
            summary[cap].get("schema_validation_failure_rate", 1.0),
            summary[cap].get("timeout_rate", 1.0),
            summary[cap].get("token_utilization_p95") if isinstance(summary[cap].get("token_utilization_p95"), (int, float)) else 999.0,
            cap,
        ),
    )[0]
    return {
        "recommended_max_output_tokens": best,
        "selection_rationale": "fallback best-effort selection minimizing truncation/parse/schema/timeout risk",
    }


def _build_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Tracking Output Reliability Evaluation",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Model: `{report['model']}`",
        f"- Provider: `{report['provider']} ({report['provider_base_url']})`",
        f"- Token caps: `{report['token_caps']}`",
        f"- Trials per scenario: `{report['trials_per_scenario']}`",
        f"- Scenarios: `{report['scenarios']}`",
        "",
        "## Recommendation",
        "",
        f"- Selected cap: `{report['recommendation'].get('recommended_max_output_tokens')}`",
        f"- Rationale: {report['recommendation'].get('selection_rationale')}",
        "",
        "## Per-cap Summary",
        "",
    ]

    for cap in sorted(report.get("summary_by_cap", {}), key=int):
        item = report["summary_by_cap"][str(cap)]
        lines.extend(
            [
                f"### cap={cap}",
                f"- success_rate: `{item.get('success_rate')}`",
                f"- truncation_rate: `{item.get('truncation_rate')}`",
                f"- timeout_rate: `{item.get('timeout_rate')}`",
                f"- json_parse_failure_rate: `{item.get('json_parse_failure_rate')}`",
                f"- schema_validation_failure_rate: `{item.get('schema_validation_failure_rate')}`",
                f"- fallback_frequency: `{item.get('fallback_frequency')}`",
                f"- latency_ms mean/median/p95: `{item.get('latency_ms_mean')}` / `{item.get('latency_ms_median')}` / `{item.get('latency_ms_p95')}`",
                f"- completion_tokens_mean: `{item.get('completion_tokens_mean')}`",
                f"- token_utilization mean/p95/max: `{item.get('token_utilization_mean')}` / `{item.get('token_utilization_p95')}` / `{item.get('token_utilization_max')}`",
                f"- provider_call_count: `{item.get('provider_call_count')}`",
                f"- error_counts: `{item.get('error_counts')}`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    *,
    token_caps: list[int],
    trials_per_scenario: int,
    request_timeout_seconds: float,
    output_dir: Path,
) -> dict[str, Any]:
    scenarios = _build_scenarios()
    records: list[dict[str, Any]] = []

    for token_cap in token_caps:
        for scenario in scenarios:
            for trial_index in range(1, trials_per_scenario + 1):
                records.append(
                    _execute_trial(
                        output_dir=output_dir,
                        scenario=scenario,
                        token_cap=token_cap,
                        trial_index=trial_index,
                        request_timeout_seconds=request_timeout_seconds,
                    )
                )

    summary_by_cap = _summarize_by_cap(records)
    recommendation = _pick_recommended_cap(summary_by_cap)

    report = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("TRACKING_AGENT_MODEL", TRACKING_VLM_MODEL),
        "provider": "openai_compatible",
        "provider_base_url": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        "token_caps": token_caps,
        "trials_per_scenario": trials_per_scenario,
        "request_timeout_seconds": request_timeout_seconds,
        "scenarios": [scenario.name for scenario in scenarios],
        "results": records,
        "summary_by_cap": {str(cap): item for cap, item in summary_by_cap.items()},
        "recommendation": recommendation,
    }

    report_path = output_dir / "tracking_output_reliability_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    markdown_path = output_dir / "tracking_output_reliability_report.md"
    markdown_path.write_text(_build_markdown(report), encoding="utf-8")

    return {
        "report_path": str(report_path),
        "markdown_path": str(markdown_path),
        "recommended_max_output_tokens": recommendation.get("recommended_max_output_tokens"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tracking agent output reliability evaluator")
    parser.add_argument("--token-caps", default="256,384,512", help="Comma-separated token caps")
    parser.add_argument("--trials", type=int, default=2, help="Trials per scenario per cap")
    parser.add_argument("--request-timeout", type=float, default=2.0, help="Tracking request timeout seconds")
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
        output_dir = DEFAULT_OUTPUT_PARENT / f"tracking_output_reliability_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_evaluation(
        token_caps=token_caps,
        trials_per_scenario=int(args.trials),
        request_timeout_seconds=float(args.request_timeout),
        output_dir=output_dir,
    )
    print(json.dumps({"status": "ok", **result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
