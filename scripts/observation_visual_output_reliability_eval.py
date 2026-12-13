from __future__ import annotations

import argparse
import asyncio
import base64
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
    DEFAULT_OBSERVATION_VISUAL_MODEL,
    DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT,
    DEFAULT_OPENAI_BASE_URL,
    invoke_visual_verification_llm_response,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"


_ONE_PIXEL_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AApMBgV5LiY8AAAAASUVORK5CYII="
)


@dataclass(frozen=True)
class VisualScenario:
    name: str
    payload: dict[str, Any]
    expected_verification_statuses: tuple[str, ...]


def _build_scenarios() -> list[VisualScenario]:
    return [
        VisualScenario(
            name="identity_consistent",
            payload={
                "message_id": "msg-vis-1",
                "track_id": "track-vis-1",
                "tracking_claims": {
                    "claimed_resolved_track_id": "track-vis-1",
                    "association_status": "accepted",
                    "possible_id_switch": False,
                    "visibility_status": "visible",
                    "claim_reasons": ["tracking_continuity"],
                    "identity_claim": {
                        "app_identity_id": "identity-1",
                        "identity_resolution_status": "resolved",
                    },
                },
                "measurement_provenance": {"source": "tracking_evidence_storage"},
                "bounded_history": [],
                "source_evidence_refs": ["evidence://frame/frame-vis-1"],
            },
            expected_verification_statuses=("supports", "inconclusive"),
        ),
        VisualScenario(
            name="occlusion_ambiguous",
            payload={
                "message_id": "msg-vis-2",
                "track_id": "track-vis-2",
                "tracking_claims": {
                    "claimed_resolved_track_id": "track-vis-2",
                    "association_status": "tentative",
                    "possible_id_switch": True,
                    "visibility_status": "occluded",
                    "claim_reasons": ["occlusion", "identity_risk"],
                    "identity_claim": {
                        "app_identity_id": "identity-2",
                        "identity_resolution_status": "ambiguous",
                    },
                },
                "measurement_provenance": {"source": "tracking_evidence_storage"},
                "bounded_history": [],
                "source_evidence_refs": ["evidence://frame/frame-vis-2"],
            },
            expected_verification_statuses=("inconclusive",),
        ),
        VisualScenario(
            name="possible_switch_conflict",
            payload={
                "message_id": "msg-vis-3",
                "track_id": "track-vis-3",
                "tracking_claims": {
                    "claimed_resolved_track_id": "track-vis-3",
                    "association_status": "accepted",
                    "possible_id_switch": True,
                    "visibility_status": "unknown",
                    "claim_reasons": ["switch_risk"],
                    "identity_claim": {
                        "app_identity_id": "identity-3",
                        "identity_resolution_status": "conflicting",
                    },
                },
                "measurement_provenance": {"source": "tracking_evidence_storage"},
                "bounded_history": [],
                "source_evidence_refs": ["evidence://frame/frame-vis-3"],
            },
            expected_verification_statuses=("inconclusive", "contradicts"),
        ),
        VisualScenario(
            name="insufficient_evidence_missing_refs",
            payload={
                "message_id": "msg-vis-4",
                "track_id": "track-vis-4",
                "tracking_claims": {
                    "claimed_resolved_track_id": "track-vis-4",
                    "association_status": "tentative",
                    "possible_id_switch": True,
                    "visibility_status": "unknown",
                    "claim_reasons": ["missing_evidence"],
                    "identity_claim": {
                        "app_identity_id": "identity-4",
                        "identity_resolution_status": "unknown",
                    },
                },
                "measurement_provenance": {"source": "tracking_evidence_storage"},
                "bounded_history": [],
                "source_evidence_refs": [],
            },
            expected_verification_statuses=("inconclusive",),
        ),
        VisualScenario(
            name="clear_identity_conflict",
            payload={
                "message_id": "msg-vis-5",
                "track_id": "track-vis-5",
                "tracking_claims": {
                    "claimed_resolved_track_id": "track-vis-5",
                    "association_status": "accepted",
                    "possible_id_switch": True,
                    "visibility_status": "visible",
                    "claim_reasons": ["identity_conflict"],
                    "identity_claim": {
                        "app_identity_id": "identity-5",
                        "identity_resolution_status": "conflicting",
                    },
                },
                "measurement_provenance": {"source": "tracking_evidence_storage"},
                "bounded_history": [],
                "source_evidence_refs": ["evidence://frame/frame-vis-5"],
            },
            expected_verification_statuses=("contradicts", "inconclusive"),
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


def _schema_valid(payload: dict[str, Any]) -> bool:
    required_keys = {
        "verification_status",
        "visibility_status",
        "identity_consistency",
        "possible_id_switch",
        "confidence",
        "uncertainty",
        "limitations",
        "supporting_evidence_refs",
        "contradicting_evidence_refs",
        "recommended_follow_up",
        "visual_content_inspected",
    }
    return required_keys.issubset(set(payload.keys()))


def _canonical_verification_status(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if normalized in {"supports", "supported"}:
        return "supports"
    if normalized in {"contradicts", "contradicted"}:
        return "contradicts"
    if normalized in {"inconclusive", "unknown"}:
        return "inconclusive"
    return normalized


async def _run_trial_async(
    *,
    scenario: VisualScenario,
    token_cap: int,
    timeout_seconds: float,
) -> tuple[dict[str, Any] | None, Exception | None, float]:
    image_data_url = f"data:image/png;base64,{_ONE_PIXEL_PNG_BASE64}"
    started = time.perf_counter()
    try:
        payload = await invoke_visual_verification_llm_response(
            model=os.getenv("OBSERVATION_VISUAL_MODEL", DEFAULT_OBSERVATION_VISUAL_MODEL),
            system_prompt=DEFAULT_OBSERVATION_VISUAL_SYSTEM_PROMPT,
            user_payload=dict(scenario.payload),
            image_data_url=image_data_url,
            timeout_seconds=timeout_seconds,
            max_output_tokens=token_cap,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return payload, None, elapsed_ms
    except Exception as error:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        return None, error, elapsed_ms


def _execute_trial(
    *,
    output_dir: Path,
    scenario: VisualScenario,
    token_cap: int,
    trial_index: int,
    timeout_seconds: float,
) -> dict[str, Any]:
    call_id = f"{scenario.name}_cap{token_cap}_trial{trial_index}"
    budget_state_path = output_dir / f"provider_budget_state_{call_id}.json"
    budget_lock_path = output_dir / f"provider_budget_state_{call_id}.lock"
    budget_log_path = output_dir / f"provider_budget_events_{call_id}.jsonl"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "4"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_state_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock_path)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_log_path)

    payload, error, wall_latency_ms = asyncio.run(
        _run_trial_async(
            scenario=scenario,
            token_cap=token_cap,
            timeout_seconds=timeout_seconds,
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

    error_text = f"{type(error).__name__}:{error}" if isinstance(error, Exception) else None

    truncation = (finish_reason == "length") or (isinstance(error_text, str) and "output_truncated" in error_text)
    timeout = (
        provider_error_code == "timeout"
        or isinstance(error, asyncio.TimeoutError)
        or (isinstance(error_text, str) and "timeout" in error_text.lower())
    )
    parse_failure = isinstance(error_text, str) and "invalid_json" in error_text.lower()
    schema_failure = isinstance(payload, dict) and not _schema_valid(payload)

    semantic_correct = False
    semantic_note = "not_evaluated"
    if isinstance(payload, dict):
        verification_status = _canonical_verification_status(payload.get("verification_status"))
        if isinstance(verification_status, str):
            semantic_correct = verification_status in set(scenario.expected_verification_statuses)
            if semantic_correct:
                semantic_note = "status_matches_expected_scenario_outcome"
            else:
                semantic_note = "status_outside_expected_scenario_outcome"
        else:
            semantic_note = "missing_or_invalid_verification_status"
    elif truncation:
        semantic_note = "unavailable_due_to_truncation"
    elif timeout:
        semantic_note = "unavailable_due_to_timeout"

    utilization = None
    if isinstance(completion_tokens, int) and token_cap > 0:
        utilization = completion_tokens / float(token_cap)

    return {
        "scenario": scenario.name,
        "expected_verification_statuses": list(scenario.expected_verification_statuses),
        "trial_index": trial_index,
        "token_cap": token_cap,
        "success": isinstance(payload, dict),
        "error": error_text,
        "finish_reason": finish_reason,
        "provider_error_code": provider_error_code,
        "schema_valid": _schema_valid(payload) if isinstance(payload, dict) else False,
        "semantic_correct": semantic_correct,
        "semantic_note": semantic_note,
        "verification_status": payload.get("verification_status") if isinstance(payload, dict) else None,
        "wall_latency_ms": wall_latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": (
            usage.get("reasoning_tokens") if isinstance(usage, dict) and isinstance(usage.get("reasoning_tokens"), int) else None
        ),
        "truncation": truncation,
        "timeout": timeout,
        "parse_failure": bool(parse_failure),
        "schema_failure": bool(schema_failure),
        "fallback_like": not isinstance(payload, dict),
        "token_utilization": utilization,
        "provider_attempt_count": len(provider_events),
        "provider_attempt_latencies_ms": [
            float(item.get("latency_ms")) for item in provider_events if isinstance(item.get("latency_ms"), (int, float))
        ],
        "provider_events_path": str(budget_log_path),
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
            "success_rate": sum(1 for item in items if item.get("success") is True) / len(items),
            "truncation_rate": sum(1 for item in items if item.get("truncation") is True) / len(items),
            "timeout_rate": sum(1 for item in items if item.get("timeout") is True) / len(items),
            "json_parse_failure_rate": sum(1 for item in items if item.get("parse_failure") is True) / len(items),
            "schema_validation_failure_rate": sum(1 for item in items if item.get("schema_failure") is True) / len(items),
            "semantic_correctness_rate": sum(1 for item in items if item.get("semantic_correct") is True) / len(items),
            "semantic_correctness_rate_on_success": (
                sum(1 for item in items if item.get("semantic_correct") is True and item.get("success") is True)
                / max(1, sum(1 for item in items if item.get("success") is True))
            ),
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
            "verification_status_counts": dict(Counter(str(item.get("verification_status")) for item in items)),
            "semantic_note_counts": dict(Counter(str(item.get("semantic_note")) for item in items)),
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
        "# Observation Visual Output Reliability Evaluation",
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
                f"- semantic_correctness_rate: `{item.get('semantic_correctness_rate')}`",
                f"- semantic_correctness_rate_on_success: `{item.get('semantic_correctness_rate_on_success')}`",
                f"- fallback_frequency: `{item.get('fallback_frequency')}`",
                f"- latency_ms mean/median/p95: `{item.get('latency_ms_mean')}` / `{item.get('latency_ms_median')}` / `{item.get('latency_ms_p95')}`",
                f"- completion_tokens_mean: `{item.get('completion_tokens_mean')}`",
                f"- token_utilization mean/p95/max: `{item.get('token_utilization_mean')}` / `{item.get('token_utilization_p95')}` / `{item.get('token_utilization_max')}`",
                f"- provider_call_count: `{item.get('provider_call_count')}`",
                f"- error_counts: `{item.get('error_counts')}`",
                f"- verification_status_counts: `{item.get('verification_status_counts')}`",
                f"- semantic_note_counts: `{item.get('semantic_note_counts')}`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    *,
    token_caps: list[int],
    trials_per_scenario: int,
    timeout_seconds: float,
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
                        timeout_seconds=timeout_seconds,
                    )
                )

    summary_by_cap = _summarize_by_cap(records)
    recommendation = _pick_recommended_cap(summary_by_cap)

    report = {
        "generated_at": time.time(),
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "model": os.getenv("OBSERVATION_VISUAL_MODEL", DEFAULT_OBSERVATION_VISUAL_MODEL),
        "provider": "openai_compatible",
        "provider_base_url": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        "token_caps": token_caps,
        "trials_per_scenario": trials_per_scenario,
        "timeout_seconds": timeout_seconds,
        "scenarios": [scenario.name for scenario in scenarios],
        "results": records,
        "summary_by_cap": {str(cap): item for cap, item in summary_by_cap.items()},
        "recommendation": recommendation,
    }

    report_path = output_dir / "observation_visual_output_reliability_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    markdown_path = output_dir / "observation_visual_output_reliability_report.md"
    markdown_path.write_text(_build_markdown(report), encoding="utf-8")

    return {
        "report_path": str(report_path),
        "markdown_path": str(markdown_path),
        "recommended_max_output_tokens": recommendation.get("recommended_max_output_tokens"),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Observation visual output reliability evaluator")
    parser.add_argument("--token-caps", default="384,512,768", help="Comma-separated token caps")
    parser.add_argument("--trials", type=int, default=2, help="Trials per scenario per cap")
    parser.add_argument("--timeout", type=float, default=6.0, help="Timeout seconds")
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
        output_dir = DEFAULT_OUTPUT_PARENT / f"observation_visual_output_reliability_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_evaluation(
        token_caps=token_caps,
        trials_per_scenario=int(args.trials),
        timeout_seconds=float(args.timeout),
        output_dir=output_dir,
    )
    print(json.dumps({"status": "ok", **result}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
