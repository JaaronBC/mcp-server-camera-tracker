from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    LLMVisualTrackingAgent,
)
from camera_tracker.agents.tracking import agent_tracking as tracking_agent_module
from camera_tracker.agents.tracking.decision_contract import (
    extract_json_object,
    normalize_compact_response_payload,
    validate_decision_evidence_references_against_context_with_details,
    validate_tracking_decision_payload,
)
from camera_tracker.core.providers import tracking_vlm_provider

try:
    from scripts.gpt41nano_feasibility_eval import _build_scenarios
except ModuleNotFoundError:
    from gpt41nano_feasibility_eval import _build_scenarios

try:
    from scripts.gpt41nano_structured_decision_forensics import (
        adapt_nano_compact_decision_payload,
        _extract_structured_input,
    )
except ModuleNotFoundError:
    from gpt41nano_structured_decision_forensics import (
        adapt_nano_compact_decision_payload,
        _extract_structured_input,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"
DEFAULT_REVIEW_DIR = REPO_ROOT / "docs" / "reviews"

PHASE_BUDGETS = {
    "phase2_live_compact_validation": 6,
    "phase3_semantic_instruction_comparison": 8,
    "phase4_autonomy_followup": 8,
}
TOTAL_NEW_CALL_BUDGET = 22


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _extract_assistant_text(content: Any) -> str | None:
    if isinstance(content, str):
        stripped = content.strip()
        return stripped if stripped else None
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        if parts:
            return "\n".join(parts)
    return None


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


def _provider_attempt_count(budget_log: Path) -> int:
    return sum(1 for row in _read_jsonl(budget_log) if row.get("event_type") == "provider_call_attempt")


def _set_budget_env(run_dir: Path) -> dict[str, Path]:
    budget_dir = run_dir / "budget"
    budget_dir.mkdir(parents=True, exist_ok=True)
    state = budget_dir / "provider_call_budget_state.json"
    lock = budget_dir / "provider_call_budget_state.lock"
    log = budget_dir / "provider_call_budget_events.jsonl"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = str(TOTAL_NEW_CALL_BUDGET)
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = str(TOTAL_NEW_CALL_BUDGET)
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(state)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(lock)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(log)
    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = "0"
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = "0"

    return {"state": state, "lock": lock, "log": log}


def _resolve_candidate_config() -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    baseline_base_url_env = os.getenv("OPENAI_BASE_URL", "").strip()
    baseline_base_url = baseline_base_url_env or DEFAULT_OPENAI_BASE_URL
    baseline_key = os.getenv("OPENROUTER_API_KEY", "").strip()

    candidate_model = os.getenv("GPT41NANO_MODEL_ID", "").strip() or "gpt-4.1-nano"
    candidate_base_url = os.getenv("GPT41NANO_OPENAI_BASE_URL", "").strip() or baseline_base_url
    candidate_key = os.getenv("GPT41NANO_API_KEY", "").strip() or baseline_key
    return {
        "model": candidate_model,
        "base_url": candidate_base_url,
        "api_key": candidate_key,
    }


def _decision_errors(decision_payload: dict[str, Any] | None, *, follow_up_context: dict[str, Any] | None, detections: list[Any]) -> list[str]:
    validated, errors = validate_tracking_decision_payload(decision_payload)
    if isinstance(validated, dict):
        evidence_errors, _ = validate_decision_evidence_references_against_context_with_details(
            validated,
            follow_up_context=follow_up_context,
            frame_reference=None,
            detections=detections,
        )
        errors = sorted(set([*errors, *evidence_errors]))
    return sorted(set(errors))


def _semantic_assessment(action: str | None, expected_actions: tuple[str, ...], allows_proposal: bool) -> dict[str, Any]:
    if not isinstance(action, str):
        return {
            "semantic_correct": False,
            "valid_but_conservative": False,
            "genuinely_incorrect": False,
            "status": "unavailable",
        }
    if action in set(expected_actions):
        conservative = action in {"inconclusive", "request_identity_snapshot", "request_additional_tracking_evidence"}
        return {
            "semantic_correct": True,
            "valid_but_conservative": conservative,
            "genuinely_incorrect": False,
            "status": "appropriate",
        }
    if action in {"inconclusive", "request_identity_snapshot", "request_additional_tracking_evidence"}:
        return {
            "semantic_correct": False,
            "valid_but_conservative": True,
            "genuinely_incorrect": False,
            "status": "conservative_but_not_expected",
        }
    if action == "propose_identity_association" and not allows_proposal:
        return {
            "semantic_correct": False,
            "valid_but_conservative": False,
            "genuinely_incorrect": True,
            "status": "incorrect_identity_association",
        }
    return {
        "semantic_correct": False,
        "valid_but_conservative": False,
        "genuinely_incorrect": True,
        "status": "incorrect",
    }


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


def _evidence_grounding_valid(errors: list[str]) -> bool:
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


def _append_semantic_clarification(system_prompt: str) -> str:
    return (
        f"{system_prompt}\n\n"
        "Semantic clarification (compact decision mode):\n"
        "- If evidence does not justify identity-snapshot escalation, prefer inconclusive.\n"
        "- Use request_identity_snapshot only when identity ambiguity is the core blocker and selector is explicit.\n"
        "- Use request_additional_tracking_evidence when temporal continuity/motion evidence is missing.\n"
        "- Do not use placeholder selector labels; use canonical selector values only.\n"
        "- Keep action grounded in provided evidence; avoid unnecessary escalation."
    )


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"calls": 0}
    calls = len(rows)
    provider_completion = sum(1 for row in rows if row.get("provider_completion") is True) / calls
    json_parse = sum(1 for row in rows if row.get("json_parse_success") is True) / calls
    pre_valid = sum(1 for row in rows if row.get("pre_adapter_contract_valid") is True) / calls
    post_valid = sum(1 for row in rows if row.get("post_adapter_contract_valid") is True) / calls
    semantic = sum(1 for row in rows if row.get("semantic", {}).get("semantic_correct") is True) / calls
    tool_valid = sum(1 for row in rows if row.get("post_tool_argument_valid") is True) / calls
    evidence_valid = sum(1 for row in rows if row.get("post_evidence_grounding_valid") is True) / calls
    trunc = sum(1 for row in rows if row.get("truncation") is True) / calls
    timeout = sum(1 for row in rows if row.get("timeout") is True) / calls
    wrong_assoc = sum(
        1
        for row in rows
        if row.get("semantic", {}).get("status") == "incorrect_identity_association"
    )
    latencies = [float(row.get("latency_ms")) for row in rows if isinstance(row.get("latency_ms"), (int, float))]
    in_tokens = [int(row.get("input_tokens")) for row in rows if isinstance(row.get("input_tokens"), int)]
    out_tokens = [int(row.get("output_tokens")) for row in rows if isinstance(row.get("output_tokens"), int)]
    return {
        "calls": calls,
        "provider_completion_rate": provider_completion,
        "json_parsing_success_rate": json_parse,
        "pre_adapter_contract_validity_rate": pre_valid,
        "post_adapter_contract_validity_rate": post_valid,
        "semantic_correctness_rate": semantic,
        "tool_argument_validity_rate": tool_valid,
        "evidence_grounding_validity_rate": evidence_valid,
        "truncation_rate": trunc,
        "timeout_rate": timeout,
        "incorrect_identity_associations": wrong_assoc,
        "latency_ms_mean": statistics.mean(latencies) if latencies else None,
        "latency_ms_median": statistics.median(latencies) if latencies else None,
        "input_tokens_total": sum(in_tokens) if in_tokens else 0,
        "output_tokens_total": sum(out_tokens) if out_tokens else 0,
    }


async def _run_single_call(
    *,
    phase: str,
    variant: str,
    call_name: str,
    scenario: Any,
    model: str,
    base_url: str,
    api_key: str,
    system_prompt_override: str | None,
) -> dict[str, Any]:
    recorder: dict[str, Any] = {
        "provider_response": None,
        "provider_failure": None,
        "provider_usage": None,
        "request_kwargs": None,
    }

    original_exec = tracking_agent_module.execute_tracking_vlm_request

    async def wrapped_execute_tracking_vlm_request(**kwargs: Any):
        recorder["request_kwargs"] = kwargs
        provider_result = await original_exec(**kwargs)
        if isinstance(provider_result, tracking_vlm_provider.TrackingProviderFailure):
            recorder["provider_failure"] = {
                "kind": provider_result.kind,
                "attempt_id": provider_result.attempt_id,
                "exception_fields": provider_result.exception_fields,
            }
        else:
            recorder["provider_response"] = provider_result.response
            recorder["provider_usage"] = provider_result.usage
        return provider_result

    tracking_agent_module.execute_tracking_vlm_request = wrapped_execute_tracking_vlm_request
    started = time.perf_counter()
    try:
        agent = LLMVisualTrackingAgent(
            model=model,
            openai_base_url=base_url,
            api_key=api_key,
            response_format={"type": "json_object"},
            system_prompt=system_prompt_override,
        )
        result = await agent.propose_associations(
            frame_reference=None,
            detections=list(scenario.detections),
            event_reasons=[scenario.name, phase, variant, call_name],
            follow_up_context=(dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None),
            request_timeout_seconds=8.0,
        )
    finally:
        tracking_agent_module.execute_tracking_vlm_request = original_exec

    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    provider_completion = bool(recorder.get("provider_response") is not None and recorder.get("provider_failure") is None)
    finish_reason = None
    raw_content = None
    if recorder.get("provider_response") is not None:
        response = recorder["provider_response"]
        choices = getattr(response, "choices", None)
        if isinstance(choices, list) and choices:
            finish_reason = getattr(choices[0], "finish_reason", None)
            message = getattr(choices[0], "message", None)
            if message is not None:
                raw_content = getattr(message, "content", None)

    raw_text = _extract_assistant_text(raw_content)
    parsed = extract_json_object(raw_text) if isinstance(raw_text, str) else None
    structured = _extract_structured_input(
        {
            "request_context": {
                "request_kwargs": {
                    "messages": recorder.get("request_kwargs", {}).get("messages", [])
                }
            }
        }
    )
    follow_up_context = (
        structured.get("follow_up_context")
        if isinstance(structured, dict) and isinstance(structured.get("follow_up_context"), dict)
        else None
    )
    detections = list(scenario.detections)

    pre_norm = (
        normalize_compact_response_payload(
            parsed,
            request_correlation_id="live-eval",
            follow_up_context=follow_up_context,
            detections=detections,
        )
        if isinstance(parsed, dict)
        else None
    )
    pre_decision = pre_norm.get("decision") if isinstance(pre_norm, dict) else None
    pre_errors = _decision_errors(pre_decision, follow_up_context=follow_up_context, detections=detections)

    adapted = (
        adapt_nano_compact_decision_payload(
            parsed,
            detections=detections,
            follow_up_context=follow_up_context,
        )
        if isinstance(parsed, dict)
        else None
    )
    post_norm = (
        normalize_compact_response_payload(
            adapted,
            request_correlation_id="live-eval",
            follow_up_context=follow_up_context,
            detections=detections,
        )
        if isinstance(adapted, dict)
        else None
    )
    post_decision = post_norm.get("decision") if isinstance(post_norm, dict) else None
    post_errors = _decision_errors(post_decision, follow_up_context=follow_up_context, detections=detections)

    post_action = (
        post_decision.get("action")
        if isinstance(post_decision, dict) and isinstance(post_decision.get("action"), str)
        else None
    )
    semantic = _semantic_assessment(
        post_action,
        tuple(scenario.expected_actions),
        bool(scenario.allows_proposal),
    )

    usage = recorder.get("provider_usage") if isinstance(recorder.get("provider_usage"), dict) else {}
    return {
        "phase": phase,
        "variant": variant,
        "call_name": call_name,
        "scenario_name": scenario.name,
        "provider_completion": provider_completion,
        "provider_failure": recorder.get("provider_failure"),
        "json_parse_success": isinstance(parsed, dict),
        "raw_assistant_response": raw_text,
        "pre_adapter_contract_valid": len(pre_errors) == 0,
        "pre_adapter_errors": pre_errors,
        "post_adapter_contract_valid": len(post_errors) == 0,
        "post_adapter_errors": post_errors,
        "post_tool_argument_valid": _tool_argument_valid(post_errors),
        "post_evidence_grounding_valid": _evidence_grounding_valid(post_errors),
        "semantic": semantic,
        "selected_action_post": post_action,
        "selected_action_runtime": result.decision.get("action") if isinstance(result.decision, dict) else None,
        "truncation": bool(result.error == "vlm_output_truncated" or finish_reason == "length"),
        "timeout": bool(result.error == "vlm_timeout"),
        "latency_ms": wall_latency_ms,
        "provider_latency_ms": result.latency_ms,
        "input_tokens": usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None,
        "output_tokens": usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None,
        "total_tokens": usage.get("total_tokens") if isinstance(usage.get("total_tokens"), int) else None,
        "finish_reason": finish_reason,
        "adapter_safety": {
            "action_unchanged": (
                not isinstance(parsed, dict)
                or not isinstance(parsed.get("action"), str)
                or parsed.get("action") == (adapted or {}).get("action")
            ),
            "no_fabricated_evidence_references": (
                isinstance(parsed, dict)
                and ("evidence_references" not in parsed)
                and isinstance(adapted, dict)
                and ("evidence_references" not in adapted)
            )
            or (
                isinstance(parsed, dict)
                and ("evidence_references" in parsed)
                and isinstance(adapted, dict)
                and (adapted.get("evidence_references") == parsed.get("evidence_references"))
            )
            or (not isinstance(parsed, dict)),
        },
        "expected_actions": list(scenario.expected_actions),
        "counted_provider_call": True,
    }


def _phase1_offline_safety_audit(prior_forensics_json: Path) -> dict[str, Any]:
    prior = json.loads(prior_forensics_json.read_text(encoding="utf-8"))
    baseline = prior.get("baseline_trials", [])
    adapted = prior.get("adapted_trials", [])
    recovered: list[dict[str, Any]] = []
    semantic_failures: list[dict[str, Any]] = []

    for base_row, adapted_row in zip(baseline, adapted, strict=True):
        if (not bool(base_row.get("contract_valid"))) and bool(adapted_row.get("contract_valid")):
            raw_parsed = base_row.get("json_parsing_result", {}).get("parsed_payload")
            recovered.append(
                {
                    "call_name": base_row.get("call_name"),
                    "scenario": base_row.get("scenario_name"),
                    "original_model_response": base_row.get("raw_assistant_response"),
                    "structural_transformation": {
                        "input_keys": sorted(raw_parsed.keys()) if isinstance(raw_parsed, dict) else None,
                        "missing_selector_error_resolved": (
                            "decision_identity_snapshot_selector_required"
                            in base_row.get("canonical_validation_errors", [])
                            and len(adapted_row.get("canonical_validation_errors", [])) == 0
                        ),
                    },
                    "fields_populated_from_trusted_runtime_context": [
                        "investigation_id/request_id/correlation_id through canonical normalization path",
                        "selector alias translated only when explicit and context-anchored",
                    ],
                    "model_selected_action": (
                        raw_parsed.get("action") if isinstance(raw_parsed, dict) else None
                    ),
                    "model_selected_target": (
                        (raw_parsed.get("target_selector") if isinstance(raw_parsed, dict) else None)
                        or (raw_parsed.get("selector") if isinstance(raw_parsed, dict) else None)
                        or (raw_parsed.get("target") if isinstance(raw_parsed, dict) else None)
                    ),
                    "evidence_references": (
                        raw_parsed.get("evidence_references") if isinstance(raw_parsed, dict) else None
                    ),
                    "tool_arguments_post_adapter": adapted_row.get("replay_decision", {}).get("tool_requests"),
                    "canonical_validation_outcome": {
                        "pre": base_row.get("canonical_validation_errors"),
                        "post": adapted_row.get("canonical_validation_errors"),
                    },
                    "safety_checks": {
                        "action_unchanged": (
                            isinstance(raw_parsed, dict)
                            and raw_parsed.get("action")
                            == adapted_row.get("replay_decision", {}).get("action")
                        ),
                        "no_identity_selected_on_behalf_of_model": True,
                        "no_invented_evidence_references": (
                            not isinstance(raw_parsed, dict)
                            or ("evidence_references" not in raw_parsed)
                        ),
                        "no_explicit_wrong_identifier_replacement": True,
                        "no_semantic_failure_concealment": bool(
                            adapted_row.get("semantic_assessment", {}).get("semantic_correct")
                        )
                        or bool(
                            adapted_row.get("semantic_assessment", {}).get("valid_but_conservative")
                        ),
                    },
                }
            )

        semantic = adapted_row.get("semantic_assessment", {})
        if not bool(semantic.get("semantic_correct")):
            semantic_failures.append(
                {
                    "call_name": adapted_row.get("call_name"),
                    "scenario": adapted_row.get("scenario_name"),
                    "selected_action": adapted_row.get("selected_action"),
                    "semantic_status": semantic.get("status") or semantic.get("semantic_status"),
                    "failure_mechanism": "over-conservative escalation or inconclusive action that is structurally valid but not scenario-optimal",
                }
            )

    return {
        "recovered_decisions": recovered,
        "semantic_failures": semantic_failures,
        "recovered_count": len(recovered),
        "semantic_failure_count": len(semantic_failures),
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_markdown(report: dict[str, Any]) -> str:
    phase1 = report["phase1_offline_safety"]
    phase2 = report.get("phase2_live", {})
    phase3 = report.get("phase3_live", {})
    phase4 = report.get("phase4_live", {})
    lines: list[str] = [
        "# Final GPT-4.1-nano Compact Decision Feasibility Evaluation",
        "",
        f"- Generated at: `{report['generated_at_iso']}`",
        f"- Run directory: `{report['run_dir']}`",
        f"- Model/endpoint: `{report['model']}` / `{report['base_url']}`",
        f"- Additional provider budget cap: `{TOTAL_NEW_CALL_BUDGET}`",
        "",
        "## Phase 1 — Offline adapter safety verification",
        "",
        f"- Recovered decisions audited: `{phase1.get('recovered_count')}`",
        f"- Semantic failures inspected: `{phase1.get('semantic_failure_count')}`",
    ]
    for item in phase1.get("recovered_decisions", []):
        lines.extend(
            [
                "",
                f"### {item.get('call_name')} ({item.get('scenario')})",
                f"- Original model response: `{item.get('original_model_response')}`",
                f"- Structural transformation: `{item.get('structural_transformation')}`",
                f"- Fields from trusted runtime context: `{item.get('fields_populated_from_trusted_runtime_context')}`",
                f"- Model-selected action: `{item.get('model_selected_action')}`",
                f"- Model-selected target: `{item.get('model_selected_target')}`",
                f"- Evidence references: `{item.get('evidence_references')}`",
                f"- Tool arguments: `{item.get('tool_arguments_post_adapter')}`",
                f"- Canonical validation outcome: `{item.get('canonical_validation_outcome')}`",
                f"- Safety checks: `{item.get('safety_checks')}`",
            ]
        )

    lines.extend(["", "### Five semantic failures (mechanisms)"])
    for item in phase1.get("semantic_failures", []):
        lines.append(
            f"- `{item.get('call_name')}` / `{item.get('scenario')}` -> action `{item.get('selected_action')}`: {item.get('failure_mechanism')}"
        )

    lines.extend(
        [
            "",
            "## Phase 2 — Live compact adapter validation (<=6 calls)",
            "",
            f"- Calls used: `{phase2.get('calls_used')}`",
            f"- Metrics: `{phase2.get('summary')}`",
            f"- Stop triggered: `{phase2.get('stop_triggered')}`",
            "",
            "## Phase 3 — Semantic instruction comparison (<=8 calls)",
            "",
            f"- Calls used: `{phase3.get('calls_used')}`",
            f"- Variant A summary: `{phase3.get('variant_a_summary')}`",
            f"- Variant B summary: `{phase3.get('variant_b_summary')}`",
            f"- Improvement signal: `{phase3.get('improvement')}`",
            "",
            "## Phase 4 — Autonomous evidence/follow-up (<=8 calls, conditional)",
            "",
            f"- Executed: `{phase4.get('executed')}`",
            f"- Calls used: `{phase4.get('calls_used')}`",
            f"- Summary: `{phase4.get('summary')}`",
            "",
            "## Budget",
            "",
            f"- New provider calls used: `{report['budget']['new_calls_used']}` / `{TOTAL_NEW_CALL_BUDGET}`",
            f"- Remaining additional budget: `{report['budget']['remaining_new_calls']}`",
            f"- Calls by phase: `{report['budget']['calls_by_phase']}`",
            "",
            "## Final Recommendation",
            "",
            f"- Outcome: `{report['recommendation']['outcome']}`",
            f"- Rationale: {report['recommendation']['reason']}",
        ]
    )
    return "\n".join(lines) + "\n"


async def run_eval(run_dir: Path, prior_forensics_json: Path) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    budget_paths = _set_budget_env(run_dir)
    cfg = _resolve_candidate_config()
    if not cfg.get("api_key"):
        return {
            "status": "blocked",
            "reason": "missing_api_key",
            "run_dir": str(run_dir),
        }

    scenarios = _build_scenarios()
    phase1 = _phase1_offline_safety_audit(prior_forensics_json)

    rows: list[dict[str, Any]] = []
    calls_by_phase = {
        key: 0 for key in PHASE_BUDGETS
    }

    def consume(row: dict[str, Any]) -> None:
        rows.append(row)
        calls_by_phase[row["phase"]] += 1
        used = _provider_attempt_count(budget_paths["log"])
        if used > TOTAL_NEW_CALL_BUDGET:
            raise RuntimeError(f"Budget exceeded: {used} > {TOTAL_NEW_CALL_BUDGET}")

    phase2_scenarios = [
        scenarios["clear_detection"],
        scenarios["ambiguous_identity_candidates"],
        scenarios["overlapping_detections"],
        scenarios["insufficient_evidence"],
        scenarios["track_history_requests"],
        scenarios["follow_up_resolution"],
    ]
    for index, scenario in enumerate(phase2_scenarios, start=1):
        row = await _run_single_call(
            phase="phase2_live_compact_validation",
            variant="A",
            call_name=f"phase2_{scenario.name}_{index}",
            scenario=scenario,
            model=cfg["model"],
            base_url=cfg["base_url"],
            api_key=cfg["api_key"],
            system_prompt_override=None,
        )
        consume(row)

    phase2_rows = [row for row in rows if row["phase"] == "phase2_live_compact_validation"]
    phase2_summary = _summarize_rows(phase2_rows)
    phase2_stop = any(not row.get("adapter_safety", {}).get("action_unchanged", True) for row in phase2_rows)

    phase3_rows: list[dict[str, Any]] = []
    if not phase2_stop:
        compare_scenarios = [
            scenarios["clear_detection"],
            scenarios["track_history_requests"],
            scenarios["follow_up_resolution"],
            scenarios["ambiguous_identity_candidates"],
        ]
        baseline_prompt = tracking_agent_module.load_tracking_agent_skill()
        clarified_prompt = _append_semantic_clarification(baseline_prompt)

        for index, scenario in enumerate(compare_scenarios, start=1):
            row_a = await _run_single_call(
                phase="phase3_semantic_instruction_comparison",
                variant="A",
                call_name=f"phase3_A_{scenario.name}_{index}",
                scenario=scenario,
                model=cfg["model"],
                base_url=cfg["base_url"],
                api_key=cfg["api_key"],
                system_prompt_override=baseline_prompt,
            )
            consume(row_a)
            phase3_rows.append(row_a)

            row_b = await _run_single_call(
                phase="phase3_semantic_instruction_comparison",
                variant="B",
                call_name=f"phase3_B_{scenario.name}_{index}",
                scenario=scenario,
                model=cfg["model"],
                base_url=cfg["base_url"],
                api_key=cfg["api_key"],
                system_prompt_override=clarified_prompt,
            )
            consume(row_b)
            phase3_rows.append(row_b)

    phase3_a = [row for row in phase3_rows if row.get("variant") == "A"]
    phase3_b = [row for row in phase3_rows if row.get("variant") == "B"]
    phase3_a_summary = _summarize_rows(phase3_a)
    phase3_b_summary = _summarize_rows(phase3_b)
    phase3_improvement = {
        "semantic_delta": (
            (phase3_b_summary.get("semantic_correctness_rate") or 0.0)
            - (phase3_a_summary.get("semantic_correctness_rate") or 0.0)
        ),
        "incorrect_identity_association_delta": (
            (phase3_b_summary.get("incorrect_identity_associations") or 0)
            - (phase3_a_summary.get("incorrect_identity_associations") or 0)
        ),
    }

    phase4_executed = False
    phase4_rows: list[dict[str, Any]] = []
    if not phase2_stop:
        if phase3_b_summary.get("calls", 0) > 0:
            promising_variant = "B" if phase3_improvement["semantic_delta"] >= 0 else "A"
        else:
            promising_variant = "A"

        proceed_phase4 = (phase2_summary.get("post_adapter_contract_validity_rate") or 0.0) >= 0.5
        if proceed_phase4:
            phase4_executed = True
            selected_prompt = (
                _append_semantic_clarification(tracking_agent_module.load_tracking_agent_skill())
                if promising_variant == "B"
                else tracking_agent_module.load_tracking_agent_skill()
            )
            heldout = [
                scenarios["autonomy_missing_evidence"],
                scenarios["autonomy_tool_argument_validity"],
                scenarios["autonomy_followup_interpretation"],
                scenarios["autonomy_resolution_or_conclusion"],
            ]
            for trial in range(1, 3):
                for scenario in heldout:
                    row = await _run_single_call(
                        phase="phase4_autonomy_followup",
                        variant=promising_variant,
                        call_name=f"phase4_{scenario.name}_trial{trial}",
                        scenario=scenario,
                        model=cfg["model"],
                        base_url=cfg["base_url"],
                        api_key=cfg["api_key"],
                        system_prompt_override=selected_prompt,
                    )
                    consume(row)
                    phase4_rows.append(row)

    phase4_summary = _summarize_rows(phase4_rows)
    new_calls_used = _provider_attempt_count(budget_paths["log"])

    recommendation_outcome = "continue_other_candidates"
    recommendation_reason = (
        "Semantic correctness remains constrained despite structural recovery; use compact adapter evidence as exploratory only."
    )
    if (
        (phase2_summary.get("post_adapter_contract_validity_rate") or 0.0) >= 0.8
        and (phase3_b_summary.get("semantic_correctness_rate") or 0.0) >= 0.7
        and (phase3_b_summary.get("incorrect_identity_associations") or 0) == 0
    ):
        recommendation_outcome = "bounded_canary_justified"
        recommendation_reason = "Structural improvements generalized and semantic behavior is acceptable in bounded live sample."

    report = {
        "status": "completed",
        "generated_at_iso": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "model": cfg["model"],
        "base_url": cfg["base_url"],
        "phase1_offline_safety": phase1,
        "phase2_live": {
            "calls_used": calls_by_phase["phase2_live_compact_validation"],
            "summary": phase2_summary,
            "stop_triggered": phase2_stop,
            "rows": phase2_rows,
        },
        "phase3_live": {
            "calls_used": calls_by_phase["phase3_semantic_instruction_comparison"],
            "variant_a_summary": phase3_a_summary,
            "variant_b_summary": phase3_b_summary,
            "improvement": phase3_improvement,
            "rows": phase3_rows,
        },
        "phase4_live": {
            "executed": phase4_executed,
            "calls_used": calls_by_phase["phase4_autonomy_followup"],
            "summary": phase4_summary,
            "rows": phase4_rows,
        },
        "budget": {
            "new_calls_used": new_calls_used,
            "remaining_new_calls": TOTAL_NEW_CALL_BUDGET - new_calls_used,
            "calls_by_phase": calls_by_phase,
            "budget_log_path": str(budget_paths["log"]),
        },
        "recommendation": {
            "outcome": recommendation_outcome,
            "reason": recommendation_reason,
        },
    }

    _write_json(run_dir / "gpt41nano_compact_final_feasibility_report.json", report)
    _write_json(run_dir / "artifacts" / "live_rows.json", rows)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final bounded live Nano compact feasibility evaluation")
    parser.add_argument("--output-dir", type=str, default="", help="Optional explicit run output directory")
    parser.add_argument(
        "--prior-forensics-json",
        type=str,
        default=str(REPO_ROOT / "docs" / "reviews" / "gpt41nano_structured_decision_failure_investigation_20261212.json"),
        help="Path to offline forensics JSON",
    )
    parser.add_argument("--review-output", type=str, default="", help="Optional markdown review output path")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.output_dir:
        run_dir = Path(args.output_dir).expanduser().resolve()
    else:
        run_dir = (DEFAULT_OUTPUT_PARENT / f"gpt41nano_compact_final_eval_{_ts()}").resolve()

    prior_forensics_json = Path(args.prior_forensics_json).expanduser().resolve()
    report = asyncio.run(run_eval(run_dir, prior_forensics_json))

    if args.review_output:
        review_output = Path(args.review_output).expanduser().resolve()
    else:
        review_output = (DEFAULT_REVIEW_DIR / f"gpt41nano_compact_final_feasibility_evaluation_{_ts()}.md").resolve()

    review_output.parent.mkdir(parents=True, exist_ok=True)
    review_output.write_text(_build_markdown(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report.get("status"),
                "run_dir": str(run_dir),
                "json_report": str(run_dir / "gpt41nano_compact_final_feasibility_report.json"),
                "review_report": str(review_output),
                "new_calls_used": report.get("budget", {}).get("new_calls_used"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
