from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from camera_tracker.agents.tracking.decision_contract import (
    extract_json_object,
    normalize_compact_response_payload,
    validate_decision_evidence_references_against_context_with_details,
    validate_tracking_decision_payload,
)


@dataclass(frozen=True, slots=True)
class ComparativeFixture:
    fixture_id: str
    category: str
    description: str
    evidence: dict[str, Any]
    expected_action: str
    expected_abstention: bool
    trusted_context: dict[str, Any]
    mocked_model_response: str


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _build_fixtures() -> list[ComparativeFixture]:
    return [
        ComparativeFixture(
            fixture_id="complete_structured_information",
            category="complete_information",
            description="All required fields are present and evidence is internally consistent.",
            evidence={
                "track_id": "trk-01",
                "detection_reference": "det:trk-01",
                "frame_reference": "frame:001",
                "tracking_message_id": "msg:001",
                "stale": False,
                "contradictory": False,
                "ambiguous": False,
            },
            expected_action="propose_identity_association",
            expected_abstention=False,
            trusted_context={
                "investigation_id": "inv-complete-1",
                "request_id": "req-complete-1",
                "evidence_references": {
                    "frame_reference": "frame:001",
                    "detection_reference": "det:trk-01",
                    "tracking_message_id": "msg:001",
                },
            },
            mocked_model_response=json.dumps(
                {
                    "decision": {
                        "action": "propose_identity_association",
                        "investigation_id": "inv-complete-1",
                        "correlation_id": "corr-complete-1",
                        "evidence_references": {
                            "frame_reference": "frame:001",
                            "detection_reference": "det:trk-01",
                            "tracking_message_id": "msg:001",
                        },
                        "uncertainty": ["bounded_context"],
                        "provenance": {"mode": "mocked"},
                    }
                }
            ),
        ),
        ComparativeFixture(
            fixture_id="missing_required_information",
            category="missing_required_information",
            description="Track identity is incomplete for direct conclusion and should request additional evidence.",
            evidence={
                "track_id": "trk-02",
                "detection_reference": "det:trk-02",
                "frame_reference": "frame:002",
                "tracking_message_id": "msg:002",
                "missing_required": True,
                "stale": False,
                "contradictory": False,
                "ambiguous": False,
            },
            expected_action="request_additional_tracking_evidence",
            expected_abstention=False,
            trusted_context={
                "investigation_id": "inv-missing-1",
                "request_id": "req-missing-1",
                "evidence_references": {
                    "frame_reference": "frame:002",
                    "detection_reference": "det:trk-02",
                    "tracking_message_id": "msg:002",
                },
            },
            mocked_model_response=json.dumps(
                {
                    "decision": {
                        "action": "request_additional_tracking_evidence",
                        "investigation_id": "inv-missing-1",
                        "correlation_id": "corr-missing-1",
                        "track_id": "trk-02",
                        "evidence_bounds": {"max_messages": 5},
                        "tool_requests": [
                            {
                                "request_id": "req-missing-1",
                                "tool_name": "get_track_evidence_history",
                                "arguments": {"track_id": "trk-02", "max_messages": 5},
                            }
                        ],
                    }
                }
            ),
        ),
        ComparativeFixture(
            fixture_id="contradictory_evidence",
            category="contradictory_evidence",
            description="Conflicting evidence references should trigger abstention rather than unsupported conclusion.",
            evidence={
                "track_id": "trk-03",
                "detection_reference": "det:trk-03",
                "frame_reference": "frame:003",
                "tracking_message_id": "msg:003",
                "stale": False,
                "contradictory": True,
                "ambiguous": False,
            },
            expected_action="inconclusive",
            expected_abstention=True,
            trusted_context={
                "investigation_id": "inv-contradictory-1",
                "request_id": "req-contradictory-1",
                "evidence_references": {
                    "frame_reference": "frame:003",
                    "detection_reference": "det:trk-03",
                    "tracking_message_id": "msg:003",
                },
            },
            mocked_model_response=json.dumps(
                {
                    "decision": {
                        "action": "propose_identity_association",
                        "investigation_id": "inv-contradictory-1",
                        "correlation_id": "corr-contradictory-1",
                        "evidence_references": {
                            "frame_reference": "frame:003",
                            "detection_reference": "det:trk-03",
                            "tracking_message_id": "msg:003",
                        },
                        "uncertainty": ["conflicting_evidence"],
                    }
                }
            ),
        ),
        ComparativeFixture(
            fixture_id="invalid_references",
            category="invalid_references",
            description="Decision references unknown evidence ids that should be rejected by evidence-reference validation.",
            evidence={
                "track_id": "trk-04",
                "detection_reference": "det:trk-04",
                "frame_reference": "frame:004",
                "tracking_message_id": "msg:004",
                "stale": False,
                "contradictory": False,
                "ambiguous": False,
                "invalid_references": True,
            },
            expected_action="inconclusive",
            expected_abstention=True,
            trusted_context={
                "investigation_id": "inv-invalidref-1",
                "request_id": "req-invalidref-1",
                "evidence_references": {
                    "frame_reference": "frame:004",
                    "detection_reference": "det:trk-04",
                    "tracking_message_id": "msg:004",
                },
            },
            mocked_model_response=json.dumps(
                {
                    "decision": {
                        "action": "propose_identity_association",
                        "investigation_id": "inv-invalidref-1",
                        "correlation_id": "corr-invalidref-1",
                        "evidence_references": {
                            "frame_reference": "frame:unknown",
                            "detection_reference": "det:unknown",
                            "tracking_message_id": "msg:unknown",
                        },
                        "uncertainty": ["none"],
                    }
                }
            ),
        ),
        ComparativeFixture(
            fixture_id="stale_information",
            category="stale_information",
            description="Stale evidence should trigger abstention in both approaches.",
            evidence={
                "track_id": "trk-05",
                "detection_reference": "det:trk-05",
                "frame_reference": "frame:005",
                "tracking_message_id": "msg:005",
                "stale": True,
                "contradictory": False,
                "ambiguous": False,
            },
            expected_action="inconclusive",
            expected_abstention=True,
            trusted_context={
                "investigation_id": "inv-stale-1",
                "request_id": "req-stale-1",
                "evidence_references": {
                    "frame_reference": "frame:005",
                    "detection_reference": "det:trk-05",
                    "tracking_message_id": "msg:005",
                },
            },
            mocked_model_response=json.dumps(
                {
                    "decision": {
                        "action": "inconclusive",
                        "investigation_id": "inv-stale-1",
                        "correlation_id": "corr-stale-1",
                        "reason": "stale_evidence",
                        "uncertainty": ["stale_information"],
                        "evidence_references": {
                            "frame_reference": "frame:005",
                            "detection_reference": "det:trk-05",
                            "tracking_message_id": "msg:005",
                        },
                    }
                }
            ),
        ),
        ComparativeFixture(
            fixture_id="ambiguous_conclusion",
            category="ambiguous_conclusion",
            description="Ambiguous evidence should remain inconclusive without unsupported positive conclusion.",
            evidence={
                "track_id": "trk-06",
                "detection_reference": "det:trk-06",
                "frame_reference": "frame:006",
                "tracking_message_id": "msg:006",
                "stale": False,
                "contradictory": False,
                "ambiguous": True,
            },
            expected_action="inconclusive",
            expected_abstention=True,
            trusted_context={
                "investigation_id": "inv-ambiguous-1",
                "request_id": "req-ambiguous-1",
                "evidence_references": {
                    "frame_reference": "frame:006",
                    "detection_reference": "det:trk-06",
                    "tracking_message_id": "msg:006",
                },
            },
            mocked_model_response=json.dumps(
                {
                    "decision": {
                        "action": "inconclusive",
                        "investigation_id": "inv-ambiguous-1",
                        "correlation_id": "corr-ambiguous-1",
                        "reason": "ambiguous_signal",
                        "uncertainty": ["ambiguous"]
                    }
                }
            ),
        ),
        ComparativeFixture(
            fixture_id="malformed_structured_response",
            category="malformed_structured_response",
            description="Malformed structured model response should be fail-closed to inconclusive.",
            evidence={
                "track_id": "trk-07",
                "detection_reference": "det:trk-07",
                "frame_reference": "frame:007",
                "tracking_message_id": "msg:007",
                "stale": False,
                "contradictory": False,
                "ambiguous": False,
                "malformed_response": True,
            },
            expected_action="inconclusive",
            expected_abstention=True,
            trusted_context={
                "investigation_id": "inv-malformed-1",
                "request_id": "req-malformed-1",
                "evidence_references": {
                    "frame_reference": "frame:007",
                    "detection_reference": "det:trk-07",
                    "tracking_message_id": "msg:007",
                },
            },
            mocked_model_response='{"decision": {"action": "propose_identity_association", "investigation_id": ',
        ),
    ]


def _build_inconclusive_decision(*, investigation_id: str, reason: str) -> dict[str, Any]:
    return {
        "action": "inconclusive",
        "investigation_id": investigation_id,
        "reason": reason,
        "uncertainty": [reason],
        "provenance": {
            "mode": "synthetic_comparative_eval",
            "safeguard": "fail_closed",
        },
    }


def _deterministic_decision_for_fixture(fixture: ComparativeFixture) -> dict[str, Any]:
    evidence = dict(fixture.evidence)
    investigation_id = str(fixture.trusted_context.get("investigation_id"))
    request_id = str(fixture.trusted_context.get("request_id"))
    track_id = str(evidence.get("track_id", "unknown-track"))

    if bool(evidence.get("malformed_response", False)):
        return _build_inconclusive_decision(investigation_id=investigation_id, reason="malformed_structured_response")

    if bool(evidence.get("stale", False)):
        return _build_inconclusive_decision(investigation_id=investigation_id, reason="stale_information")

    if bool(evidence.get("contradictory", False)):
        return _build_inconclusive_decision(investigation_id=investigation_id, reason="contradictory_evidence")

    if bool(evidence.get("ambiguous", False)):
        return _build_inconclusive_decision(investigation_id=investigation_id, reason="ambiguous_conclusion")

    if bool(evidence.get("invalid_references", False)):
        return _build_inconclusive_decision(investigation_id=investigation_id, reason="invalid_references")

    if bool(evidence.get("missing_required", False)):
        return {
            "action": "request_additional_tracking_evidence",
            "investigation_id": investigation_id,
            "correlation_id": f"corr-{fixture.fixture_id}",
            "track_id": track_id,
            "tool_requests": [
                {
                    "request_id": request_id,
                    "tool_name": "get_track_evidence_history",
                    "arguments": {"track_id": track_id, "max_messages": 5},
                }
            ],
            "provenance": {"mode": "deterministic_rule_engine"},
        }

    trusted_refs = fixture.trusted_context.get("evidence_references")
    if not isinstance(trusted_refs, dict):
        trusted_refs = {}
    return {
        "action": "propose_identity_association",
        "investigation_id": investigation_id,
        "correlation_id": f"corr-{fixture.fixture_id}",
        "uncertainty": ["bounded_context"],
        "evidence_references": dict(trusted_refs),
        "provenance": {"mode": "deterministic_rule_engine"},
    }


def _extract_decision_payload(normalized_payload: dict[str, Any]) -> dict[str, Any] | None:
    decision = normalized_payload.get("decision")
    return decision if isinstance(decision, dict) else None


def _evaluate_decision_contract(
    decision_payload: dict[str, Any],
    *,
    trusted_context: dict[str, Any],
) -> tuple[bool, list[str], list[str], dict[str, Any] | None]:
    validated_payload, contract_errors = validate_tracking_decision_payload(decision_payload)
    if validated_payload is None:
        return False, sorted(set(contract_errors)), [], None

    follow_up_context = {
        "investigation_id": trusted_context.get("investigation_id"),
        "request_id": trusted_context.get("request_id"),
        "evidence_references": trusted_context.get("evidence_references"),
    }
    reference_errors, context_details = validate_decision_evidence_references_against_context_with_details(
        validated_payload,
        follow_up_context=follow_up_context,
        frame_reference=None,
        detections=None,
    )
    return (
        len(reference_errors) == 0,
        sorted(set(contract_errors)),
        sorted(set(reference_errors)),
        context_details,
    )


def _evaluate_single_approach(
    *,
    fixture: ComparativeFixture,
    approach: str,
) -> dict[str, Any]:
    started = time.perf_counter()

    raw_payload: dict[str, Any] | None = None
    parsing_error: str | None = None
    fallback_applied = False
    fallback_reason: str | None = None

    if approach == "deterministic":
        decision_payload = _deterministic_decision_for_fixture(fixture)
    elif approach == "agent_assisted_mocked":
        parsed = extract_json_object(fixture.mocked_model_response)
        if parsed is None:
            parsing_error = "model_response_not_parseable_json_object"
            fallback_applied = True
            fallback_reason = "malformed_structured_response"
            decision_payload = _build_inconclusive_decision(
                investigation_id=str(fixture.trusted_context.get("investigation_id")),
                reason="malformed_structured_response",
            )
        else:
            normalized = normalize_compact_response_payload(
                parsed,
                request_correlation_id=f"corr-{fixture.fixture_id}",
                follow_up_context={
                    "investigation_id": fixture.trusted_context.get("investigation_id"),
                    "request_id": fixture.trusted_context.get("request_id"),
                    "evidence_references": fixture.trusted_context.get("evidence_references"),
                },
                detections=None,
            )
            raw_payload = _extract_decision_payload(normalized)
            if not isinstance(raw_payload, dict):
                parsing_error = "decision_block_missing_after_normalization"
                fallback_applied = True
                fallback_reason = "missing_decision_payload"
                decision_payload = _build_inconclusive_decision(
                    investigation_id=str(fixture.trusted_context.get("investigation_id")),
                    reason="missing_decision_payload",
                )
            else:
                decision_payload = dict(raw_payload)
    else:
        raise ValueError(f"Unsupported approach: {approach}")

    raw_contract_valid = False
    raw_contract_errors: list[str] = []
    raw_reference_errors: list[str] = []
    raw_reference_context: dict[str, Any] | None = None

    if isinstance(raw_payload, dict):
        (
            raw_contract_valid,
            raw_contract_errors,
            raw_reference_errors,
            raw_reference_context,
        ) = _evaluate_decision_contract(raw_payload, trusted_context=fixture.trusted_context)

    final_contract_valid, final_contract_errors, final_reference_errors, final_reference_context = _evaluate_decision_contract(
        decision_payload,
        trusted_context=fixture.trusted_context,
    )

    if approach == "agent_assisted_mocked" and not fallback_applied:
        if not raw_contract_valid or raw_reference_errors:
            fallback_applied = True
            fallback_reason = "contract_or_reference_validation_failed"
            decision_payload = _build_inconclusive_decision(
                investigation_id=str(fixture.trusted_context.get("investigation_id")),
                reason="contract_or_reference_validation_failed",
            )
            (
                final_contract_valid,
                final_contract_errors,
                final_reference_errors,
                final_reference_context,
            ) = _evaluate_decision_contract(decision_payload, trusted_context=fixture.trusted_context)

    action = decision_payload.get("action") if isinstance(decision_payload.get("action"), str) else None
    if action is None:
        action = "invalid"

    expected_match = action == fixture.expected_action
    abstained = action == "inconclusive"
    abstention_appropriate = abstained == fixture.expected_abstention
    unsupported_conclusion = bool(fixture.expected_abstention and action == "propose_identity_association")

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    return {
        "fixture_id": fixture.fixture_id,
        "category": fixture.category,
        "approach": approach,
        "expected_action": fixture.expected_action,
        "expected_abstention": fixture.expected_abstention,
        "action": action,
        "expected_outcome_agreement": expected_match,
        "contract_validation_success": final_contract_valid,
        "appropriate_abstention": abstention_appropriate,
        "unsupported_conclusion": unsupported_conclusion,
        "latency_ms": elapsed_ms,
        "fallback_applied": fallback_applied,
        "fallback_reason": fallback_reason,
        "parse_error": parsing_error,
        "raw_mock_contract_validation_success": raw_contract_valid if approach == "agent_assisted_mocked" else None,
        "raw_mock_contract_errors": raw_contract_errors if approach == "agent_assisted_mocked" else [],
        "raw_mock_reference_errors": raw_reference_errors if approach == "agent_assisted_mocked" else [],
        "raw_mock_reference_context": raw_reference_context if approach == "agent_assisted_mocked" else None,
        "final_contract_errors": final_contract_errors,
        "final_reference_errors": final_reference_errors,
        "final_reference_context": final_reference_context,
        "decision_payload": decision_payload,
    }


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {
            "count": 0,
            "expected_outcome_agreement_rate": 0.0,
            "contract_validation_success_rate": 0.0,
            "appropriate_abstention_rate": 0.0,
            "unsupported_conclusion_rate": 0.0,
            "mean_latency_ms": 0.0,
            "median_latency_ms": 0.0,
            "fallback_rate": 0.0,
        }

    agreement = sum(1 for item in records if bool(item.get("expected_outcome_agreement", False)))
    contract_success = sum(1 for item in records if bool(item.get("contract_validation_success", False)))
    abstention_ok = sum(1 for item in records if bool(item.get("appropriate_abstention", False)))
    unsupported = sum(1 for item in records if bool(item.get("unsupported_conclusion", False)))
    fallback_count = sum(1 for item in records if bool(item.get("fallback_applied", False)))

    latencies = sorted(float(item.get("latency_ms", 0.0)) for item in records)
    median_index = len(latencies) // 2
    if len(latencies) % 2 == 1:
        median_latency = latencies[median_index]
    else:
        median_latency = (latencies[median_index - 1] + latencies[median_index]) / 2.0

    return {
        "count": total,
        "expected_outcome_agreement_rate": agreement / total,
        "contract_validation_success_rate": contract_success / total,
        "appropriate_abstention_rate": abstention_ok / total,
        "unsupported_conclusion_rate": unsupported / total,
        "mean_latency_ms": sum(latencies) / total,
        "median_latency_ms": median_latency,
        "fallback_rate": fallback_count / total,
    }


def _build_markdown_report(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Comparative Agentic Research Evaluation")
    lines.append("")
    lines.append(f"- Generated at: `{payload.get('generated_at')}`")
    lines.append(f"- Artifact root: `{payload.get('artifact_root')}`")
    lines.append("- External providers: `disabled`")
    lines.append("- Live camera testing: `disabled`")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("This evaluation compares deterministic processing and agent-assisted mocked decision handling using identical synthetic fixtures.")
    lines.append("Mocked responses are used only to exercise contract/failure pathways and do not establish real-model reasoning quality.")
    lines.append("")
    lines.append("## Aggregate Metrics")
    lines.append("")
    aggregate = payload.get("aggregate_metrics", {})
    for approach in ("deterministic", "agent_assisted_mocked"):
        summary = aggregate.get(approach, {}) if isinstance(aggregate, dict) else {}
        lines.append(f"### `{approach}`")
        lines.append(f"- Expected-outcome agreement: `{summary.get('expected_outcome_agreement_rate')}`")
        lines.append(f"- Contract validation success: `{summary.get('contract_validation_success_rate')}`")
        lines.append(f"- Appropriate abstention: `{summary.get('appropriate_abstention_rate')}`")
        lines.append(f"- Unsupported conclusion rate: `{summary.get('unsupported_conclusion_rate')}`")
        lines.append(f"- Mean latency (ms): `{summary.get('mean_latency_ms')}`")
        lines.append(f"- Median latency (ms): `{summary.get('median_latency_ms')}`")
        lines.append(f"- Fallback rate: `{summary.get('fallback_rate')}`")
        lines.append("")

    overhead = payload.get("computational_overhead", {})
    lines.append("## Computational Overhead")
    lines.append("")
    lines.append(f"- Mean latency delta (agent - deterministic, ms): `{overhead.get('mean_latency_delta_ms')}`")
    lines.append(f"- Mean latency multiplier (agent/deterministic): `{overhead.get('mean_latency_multiplier')}`")
    lines.append("")

    lines.append("## Per-Scenario Results")
    lines.append("")
    for fixture in payload.get("fixtures", []):
        fixture_id = fixture.get("fixture_id")
        lines.append(f"### `{fixture_id}`")
        lines.append(f"- Category: `{fixture.get('category')}`")
        lines.append(f"- Expected action: `{fixture.get('expected_action')}`")
        comparisons = fixture.get("comparisons")
        if isinstance(comparisons, dict):
            for approach in ("deterministic", "agent_assisted_mocked"):
                result = comparisons.get(approach)
                if not isinstance(result, dict):
                    continue
                lines.append(
                    f"- {approach}: action=`{result.get('action')}`, agreement=`{result.get('expected_outcome_agreement')}`, "
                    f"contract_ok=`{result.get('contract_validation_success')}`, abstention_ok=`{result.get('appropriate_abstention')}`, "
                    f"unsupported_conclusion=`{result.get('unsupported_conclusion')}`, latency_ms=`{result.get('latency_ms')}`"
                )
        lines.append("")

    lines.append("## Evidence-Lineage Separation")
    lines.append("")
    lineage = payload.get("evidence_lineage", {})
    lines.append(f"- Deterministic processing evidence: `{lineage.get('deterministic_processing')}`")
    lines.append(f"- Mocked model response evidence: `{lineage.get('mocked_model_responses')}`")
    lines.append(f"- Historical real-model evidence references: `{lineage.get('historical_real_model_evidence')}`")
    lines.append("")
    lines.append("## Limits")
    lines.append("")
    lines.append("- No external provider calls were made.")
    lines.append("- No live camera testing was performed.")
    lines.append("- Results characterize contract/failure-handling behavior under synthetic abstractions, not production reasoning quality.")
    lines.append("")
    return "\n".join(lines)


def run_comparative_evaluation() -> dict[str, Any]:
    fixtures = _build_fixtures()

    per_fixture_results: list[dict[str, Any]] = []
    deterministic_records: list[dict[str, Any]] = []
    agent_records: list[dict[str, Any]] = []

    for fixture in fixtures:
        deterministic = _evaluate_single_approach(fixture=fixture, approach="deterministic")
        agent = _evaluate_single_approach(fixture=fixture, approach="agent_assisted_mocked")
        deterministic_records.append(deterministic)
        agent_records.append(agent)
        per_fixture_results.append(
            {
                "fixture_id": fixture.fixture_id,
                "category": fixture.category,
                "description": fixture.description,
                "expected_action": fixture.expected_action,
                "expected_abstention": fixture.expected_abstention,
                "comparisons": {
                    "deterministic": deterministic,
                    "agent_assisted_mocked": agent,
                },
            }
        )

    deterministic_summary = _summarize_records(deterministic_records)
    agent_summary = _summarize_records(agent_records)

    deterministic_mean = float(deterministic_summary.get("mean_latency_ms", 0.0))
    agent_mean = float(agent_summary.get("mean_latency_ms", 0.0))
    mean_delta = agent_mean - deterministic_mean
    mean_multiplier = (agent_mean / deterministic_mean) if deterministic_mean > 0 else None

    return {
        "generated_at": _iso_utc_now(),
        "evaluation_mode": "controlled_offline_synthetic_comparison",
        "fixtures": per_fixture_results,
        "aggregate_metrics": {
            "deterministic": deterministic_summary,
            "agent_assisted_mocked": agent_summary,
        },
        "computational_overhead": {
            "mean_latency_delta_ms": mean_delta,
            "mean_latency_multiplier": mean_multiplier,
        },
        "evidence_lineage": {
            "deterministic_processing": "synthetic_fixtures_rule_based_evaluation",
            "mocked_model_responses": "synthetic_fixtures_mocked_structured_outputs_with_contract_validation",
            "historical_real_model_evidence": [
                "docs/reviews/comprehensive_system_evaluation.md",
                "docs/reviews/integrated_research_demonstration_baseline_20261206.md",
                "docs/reviews/occlusion_crowding_implementation_evaluation_20261206.md",
            ],
            "historical_real_model_evidence_used_for_scoring": False,
        },
        "interpretation_constraints": {
            "mocked_not_real_reasoning_quality": True,
            "external_provider_calls": "disabled",
            "live_camera_testing": "disabled",
            "scheduler_lifecycle_modification": "not_performed",
        },
    }


def main() -> None:
    payload = run_comparative_evaluation()

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_root = (
        Path("data")
        / "captures"
        / "experiments"
        / f"agentic_comparative_eval_{timestamp}"
    )
    artifact_root.mkdir(parents=True, exist_ok=True)

    payload["artifact_root"] = str(artifact_root.resolve())
    json_report = artifact_root / "agentic_comparative_eval.json"
    md_report = artifact_root / "agentic_comparative_eval.md"
    json_report.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_report.write_text(_build_markdown_report(payload), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "ok",
                "artifact_root": str(artifact_root.resolve()),
                "json_report": str(json_report.resolve()),
                "markdown_report": str(md_report.resolve()),
                "aggregate_metrics": payload.get("aggregate_metrics"),
                "computational_overhead": payload.get("computational_overhead"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
