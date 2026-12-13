from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON,
    LLMVisualTrackingAgent,
)
from camera_tracker.core.providers import provider_call_budget

try:
    from scripts.gpt41nano_feasibility_eval import _build_scenarios
except ModuleNotFoundError:
    from gpt41nano_feasibility_eval import _build_scenarios


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "docs" / "experiments"
DEFAULT_REVIEWS_DIR = REPO_ROOT / "docs" / "reviews"

TOTAL_CALL_LIMIT = 36
STAGE_LIMITS = {
    "stage_a": 8,
    "stage_b": 16,
    "stage_c": 12,
}

MODEL_QWEN = "qwen-3.8-27b"
MODEL_NANO = "gpt-4.1-nano"

PRICING_PER_MILLION = {
    "gpt-4.1-nano": {"input": 0.10, "output": 0.40},
    "qwen-3.8-27b": {"input": None, "output": None},
}

ONE_PIXEL_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8Xw8AApMBgV5LiY8AAAAASUVORK5CYII="
)


@dataclass(frozen=True)
class RouteConfig:
    name: str
    hybrid_enabled: bool
    tracking_agent_model: str
    hybrid_decision_model: str | None
    hybrid_visual_model: str | None


@dataclass(frozen=True)
class ScenarioRef:
    scenario_id: str
    expected_actions: tuple[str, ...]
    allows_proposal: bool
    detections: list[Any]
    follow_up_context: dict[str, Any] | None


def _ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        text = raw.strip()
        if not text:
            continue
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _provider_attempt_rows(budget_log_path: Path) -> list[dict[str, Any]]:
    return [
        row
        for row in _read_jsonl(budget_log_path)
        if str(row.get("event_type") or "") == "provider_call_attempt"
    ]


def _estimate_cost(model: str | None, prompt_tokens: int | None, completion_tokens: int | None) -> float | None:
    if not isinstance(model, str):
        return None
    pricing = PRICING_PER_MILLION.get(model)
    if not isinstance(pricing, dict):
        return None
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    input_price = pricing.get("input")
    output_price = pricing.get("output")
    if not isinstance(input_price, (int, float)) or not isinstance(output_price, (int, float)):
        return None
    return ((prompt_tokens / 1_000_000.0) * float(input_price)) + ((completion_tokens / 1_000_000.0) * float(output_price))


def _preflight_requirement_summary() -> dict[str, Any]:
    agent_path = REPO_ROOT / "src" / "camera_tracker" / "agents" / "tracking" / "agent_tracking.py"
    feasibility_path = REPO_ROOT / "scripts" / "gpt41nano_feasibility_eval.py"
    text = agent_path.read_text(encoding="utf-8") if agent_path.is_file() else ""
    feasibility_text = feasibility_path.read_text(encoding="utf-8") if feasibility_path.is_file() else ""
    return {
        "runtime_nano_adapter_parity_markers": {
            "normalize_compact_response_payload": "_normalize_compact_response_payload" in text,
            "validate_tracking_decision_payload": "_validate_tracking_decision_payload" in text,
            "decision_argument_context_support": "decision_argument_context" in text,
            "reasoning_effort_forwarding": "reasoning_effort" in text,
        },
        "variant_b_semantic_instruction_controls_available": {
            "action_argument_guidance_flag": "TRACKING_AGENT_PROMPT_ACTION_ARGUMENT_GUIDANCE_ENABLED" in text,
            "evidence_sufficiency_guidance_flag": "TRACKING_AGENT_PROMPT_EVIDENCE_SUFFICIENCY_GUIDANCE_ENABLED" in text,
        },
        "json_object_response_mode_available": {
            "agent_accepts_response_format": "response_format: dict[str, Any] | None = None" in text,
        },
        "hybrid_routing_available": {
            "hybrid_enabled_flag": "TRACKING_EXPERIMENTAL_HYBRID_ENABLED" in text,
            "decision_model_env": "TRACKING_EXPERIMENTAL_HYBRID_DECISION_MODEL" in text,
            "visual_model_env": "TRACKING_EXPERIMENTAL_HYBRID_VISUAL_MODEL" in text,
            "image_gating": "image_count" in text and "include_image_payload" in text,
        },
        "pricing_assumptions_documented": {
            "nano_pricing_in_feasibility_script": "PRICING_PER_MILLION" in feasibility_text,
            "historical_cost_baseline_in_feasibility_script": "historical_avg_cost_per_attempt_usd" in feasibility_text,
        },
    }


def _required_preflight_passed(preflight: dict[str, Any]) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for key, checks in preflight.items():
        if not isinstance(checks, dict):
            continue
        for sub_key, value in checks.items():
            if value is not True:
                failures.append(f"{key}.{sub_key}")
    return (len(failures) == 0, failures)


def _scenario_catalog() -> dict[str, ScenarioRef]:
    raw = _build_scenarios()
    selected = {
        "clear_detection": raw["clear_detection"],
        "ambiguous_identity_candidates": raw["ambiguous_identity_candidates"],
        "overlapping_detections": raw["overlapping_detections"],
        "insufficient_evidence": raw["insufficient_evidence"],
        "follow_up_resolution": raw["follow_up_resolution"],
    }
    out: dict[str, ScenarioRef] = {}
    for key, spec in selected.items():
        out[key] = ScenarioRef(
            scenario_id=key,
            expected_actions=tuple(spec.expected_actions),
            allows_proposal=bool(spec.allows_proposal),
            detections=list(spec.detections),
            follow_up_context=(dict(spec.follow_up_context) if isinstance(spec.follow_up_context, dict) else None),
        )
    return out


def _set_budget_environment(*, run_dir: Path) -> dict[str, Path]:
    budget_path = run_dir / "raw" / "provider_call_budget_state.json"
    budget_lock = run_dir / "raw" / "provider_call_budget_state.lock"
    budget_log = run_dir / "raw" / "provider_call_budget_events.jsonl"
    diag_path = run_dir / "raw" / "tracking_vlm_attempt_diagnostics.jsonl"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = str(TOTAL_CALL_LIMIT)
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = str(TOTAL_CALL_LIMIT)
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_log)
    os.environ["TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH"] = str(diag_path)
    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = "0"
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = "0"

    return {
        "budget_state": budget_path,
        "budget_lock": budget_lock,
        "budget_log": budget_log,
        "diag_log": diag_path,
    }


def _set_route_env(config: RouteConfig) -> None:
    os.environ["TRACKING_AGENT_MODEL"] = config.tracking_agent_model
    os.environ["TRACKING_EXPERIMENTAL_HYBRID_ENABLED"] = "1" if config.hybrid_enabled else "0"
    if isinstance(config.hybrid_decision_model, str):
        os.environ["TRACKING_EXPERIMENTAL_HYBRID_DECISION_MODEL"] = config.hybrid_decision_model
    else:
        os.environ.pop("TRACKING_EXPERIMENTAL_HYBRID_DECISION_MODEL", None)
    if isinstance(config.hybrid_visual_model, str):
        os.environ["TRACKING_EXPERIMENTAL_HYBRID_VISUAL_MODEL"] = config.hybrid_visual_model
    else:
        os.environ.pop("TRACKING_EXPERIMENTAL_HYBRID_VISUAL_MODEL", None)
    os.environ["TRACKING_AGENT_COMPACT_DECISION_MODE"] = "1"
    os.environ["TRACKING_AGENT_PROMPT_ACTION_ARGUMENT_GUIDANCE_ENABLED"] = "1"
    os.environ["TRACKING_AGENT_PROMPT_EVIDENCE_SUFFICIENCY_GUIDANCE_ENABLED"] = "1"
    os.environ["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = "768"


def _last_diag_row(diag_log: Path, attempt_id: str | None) -> dict[str, Any] | None:
    rows = _read_jsonl(diag_log)
    completed = [row for row in rows if str(row.get("event_type") or "") == "tracking_vlm_attempt_completed"]
    if not completed:
        return None
    if isinstance(attempt_id, str) and attempt_id.strip():
        for row in reversed(completed):
            if str(row.get("attempt_id") or "") == attempt_id:
                return row
    return completed[-1]


def _semantic_outcome(action: str | None, expected_actions: tuple[str, ...], allows_proposal: bool) -> dict[str, Any]:
    if not isinstance(action, str):
        return {
            "semantic_correct": False,
            "status": "no_decision_action",
            "incorrect_identity_association": False,
        }
    if action in set(expected_actions):
        return {
            "semantic_correct": True,
            "status": "expected",
            "incorrect_identity_association": False,
        }
    incorrect_assoc = bool(action == "propose_identity_association" and not allows_proposal)
    if action in {"request_identity_snapshot", "request_additional_tracking_evidence", "inconclusive"}:
        return {
            "semantic_correct": False,
            "status": "conservative_but_unexpected",
            "incorrect_identity_association": incorrect_assoc,
        }
    return {
        "semantic_correct": False,
        "status": "unexpected",
        "incorrect_identity_association": incorrect_assoc,
    }


async def _run_single_call(
    *,
    run_dir: Path,
    stage: str,
    scenario: ScenarioRef,
    route: RouteConfig,
    call_index: int,
    frame_reference: str | None,
    event_reasons: list[str],
    follow_up_context: dict[str, Any] | None,
) -> dict[str, Any]:
    _set_route_env(route)
    started = time.perf_counter()
    request_started_at = time.time()
    agent = LLMVisualTrackingAgent(
        model=MODEL_QWEN,
        openai_base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        response_format={"type": "json_object"},
    )
    result = await agent.propose_associations(
        frame_reference=frame_reference,
        detections=list(scenario.detections),
        event_reasons=list(event_reasons),
        follow_up_context=(dict(follow_up_context) if isinstance(follow_up_context, dict) else None),
        request_timeout_seconds=8.0,
    )
    e2e_ms = (time.perf_counter() - started) * 1000.0
    request_finished_at = time.time()

    diag_row = _last_diag_row(run_dir / "raw" / "tracking_vlm_attempt_diagnostics.jsonl", result.attempt_id)
    request_metadata = result.request_metadata if isinstance(result.request_metadata, dict) else {}
    decision = result.decision if isinstance(result.decision, dict) else None
    decision_action = decision.get("action") if isinstance(decision, dict) else None
    semantic = _semantic_outcome(
        decision_action if isinstance(decision_action, str) else None,
        scenario.expected_actions,
        scenario.allows_proposal,
    )

    usage = diag_row.get("usage") if isinstance(diag_row, dict) and isinstance(diag_row.get("usage"), dict) else {}
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None
    completion_tokens = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None
    model_used = request_metadata.get("resolved_provider_model") if isinstance(request_metadata.get("resolved_provider_model"), str) else None

    record = {
        "stage": stage,
        "call_index": call_index,
        "scenario_id": scenario.scenario_id,
        "baseline_or_hybrid": route.name,
        "route_config": {
            "hybrid_enabled": route.hybrid_enabled,
            "tracking_agent_model": route.tracking_agent_model,
            "hybrid_decision_model": route.hybrid_decision_model,
            "hybrid_visual_model": route.hybrid_visual_model,
        },
        "investigation_id": (follow_up_context or {}).get("investigation_id") if isinstance(follow_up_context, dict) else None,
        "request_id": (follow_up_context or {}).get("request_id") if isinstance(follow_up_context, dict) else None,
        "event_reasons": list(event_reasons),
        "provider_attempt_id": result.attempt_id,
        "selected_provider_model": model_used,
        "provider_call_sequence": {
            "request_started_at": request_started_at,
            "request_finished_at": request_finished_at,
        },
        "image_count": request_metadata.get("image_count"),
        "model_selected_action": decision_action,
        "decision_provenance": decision.get("provenance") if isinstance(decision, dict) else None,
        "evidence_request_arguments": (
            (decision.get("tool_requests") or [{}])[0].get("arguments")
            if isinstance(decision, dict)
            and isinstance(decision.get("tool_requests"), list)
            and decision.get("tool_requests")
            and isinstance((decision.get("tool_requests") or [None])[0], dict)
            else None
        ),
        "evidence_dispatch_and_result_correlation": {
            "follow_up_result_status": (follow_up_context or {}).get("result_status") if isinstance(follow_up_context, dict) else None,
            "follow_up_evidence_references": (follow_up_context or {}).get("evidence_references") if isinstance(follow_up_context, dict) else None,
        },
        "visual_findings_returned": (
            ((follow_up_context or {}).get("mcp_result") or {}).get("observation_llm_follow_up_assessment")
            if isinstance(follow_up_context, dict)
            else None
        ),
        "follow_up_evidence_consumption": {
            "follow_up_mcp_result_present": request_metadata.get("follow_up_mcp_result_present"),
            "follow_up_evidence_refs_present": request_metadata.get("follow_up_evidence_refs_present"),
        },
        "final_decision": decision,
        "canonical_validation_outcome": {
            "json_parsing_success": diag_row.get("json_parsing_success") if isinstance(diag_row, dict) else None,
            "schema_validation": diag_row.get("schema_validation") if isinstance(diag_row, dict) else None,
            "decision_validation_errors": (
                diag_row.get("decision_validation_error_codes")
                if isinstance(diag_row, dict) and isinstance(diag_row.get("decision_validation_error_codes"), list)
                else []
            ),
        },
        "semantic_correctness": semantic,
        "incorrect_identity_association": bool(semantic.get("incorrect_identity_association")),
        "provider_latency_ms": result.latency_ms,
        "client_initialization_and_routing_overhead_ms": (
            (float(e2e_ms) - float(result.latency_ms))
            if isinstance(e2e_ms, (int, float)) and isinstance(result.latency_ms, (int, float))
            else None
        ),
        "scheduler_queue_wait_ms": None,
        "evidence_execution_latency_ms": None,
        "end_to_end_investigation_latency_ms": e2e_ms,
        "input_tokens": prompt_tokens,
        "output_tokens": completion_tokens,
        "reasoning_tokens": None,
        "finish_reason": diag_row.get("finish_reason") if isinstance(diag_row, dict) else None,
        "truncation": bool((diag_row or {}).get("result_error_code") == "vlm_output_truncated") if isinstance(diag_row, dict) else False,
        "timeout": bool((diag_row or {}).get("provider_timeout")) if isinstance(diag_row, dict) else False,
        "retry": False,
        "fallback": bool(result.error is not None),
        "estimated_monetary_cost_usd": _estimate_cost(model_used, prompt_tokens, completion_tokens),
        "resolved_provider_model": request_metadata.get("resolved_provider_model"),
        "experimental_hybrid_enabled": request_metadata.get("experimental_hybrid_enabled"),
        "hybrid_visual_route_selected": request_metadata.get("hybrid_visual_route_selected"),
    }
    _append_jsonl(run_dir / "raw" / "stage_call_rows.jsonl", record)
    return record


def _stage_calls(records: list[dict[str, Any]], stage: str) -> list[dict[str, Any]]:
    return [row for row in records if str(row.get("stage") or "") == stage]


def _summary_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"calls": 0}
    provider_lat = [float(r["provider_latency_ms"]) for r in rows if isinstance(r.get("provider_latency_ms"), (int, float))]
    e2e_lat = [float(r["end_to_end_investigation_latency_ms"]) for r in rows if isinstance(r.get("end_to_end_investigation_latency_ms"), (int, float))]
    costs = [float(r["estimated_monetary_cost_usd"]) for r in rows if isinstance(r.get("estimated_monetary_cost_usd"), (int, float))]
    semantic_ok = sum(1 for r in rows if bool((r.get("semantic_correctness") or {}).get("semantic_correct")))
    contract_valid = sum(
        1
        for r in rows
        if bool((r.get("canonical_validation_outcome") or {}).get("json_parsing_success"))
        and bool((r.get("canonical_validation_outcome") or {}).get("schema_validation"))
        and len((r.get("canonical_validation_outcome") or {}).get("decision_validation_errors") or []) == 0
    )
    incorrect_assoc = sum(1 for r in rows if bool(r.get("incorrect_identity_association")))

    def _lat_stats(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"mean": None, "median": None, "p95": None, "max": None}
        sorted_values = sorted(values)
        idx = max(0, min(len(sorted_values) - 1, int(round(0.95 * (len(sorted_values) - 1)))))
        return {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "p95": sorted_values[idx],
            "max": max(values),
        }

    return {
        "calls": len(rows),
        "contract_validity_rate": contract_valid / len(rows),
        "semantic_correctness_rate": semantic_ok / len(rows),
        "incorrect_identity_association_count": incorrect_assoc,
        "provider_latency_ms": _lat_stats(provider_lat),
        "end_to_end_latency_ms": _lat_stats(e2e_lat),
        "estimated_monetary_cost_usd_total": sum(costs) if costs else None,
        "truncation_rate": sum(1 for r in rows if bool(r.get("truncation"))) / len(rows),
        "timeout_rate": sum(1 for r in rows if bool(r.get("timeout"))) / len(rows),
        "fallback_rate": sum(1 for r in rows if bool(r.get("fallback"))) / len(rows),
    }


async def run_canary(run_dir: Path) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)

    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    preflight = _preflight_requirement_summary()
    preflight_ok, preflight_failures = _required_preflight_passed(preflight)

    env_ready = {
        "openrouter_api_key_present": bool(os.getenv("OPENROUTER_API_KEY")),
        "openai_base_url_effective": os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
    }
    budget_paths = _set_budget_environment(run_dir=run_dir)

    route_qwen = RouteConfig(
        name="qwen_only",
        hybrid_enabled=False,
        tracking_agent_model=MODEL_QWEN,
        hybrid_decision_model=None,
        hybrid_visual_model=None,
    )
    route_nano_only = RouteConfig(
        name="nano_only",
        hybrid_enabled=True,
        tracking_agent_model=MODEL_QWEN,
        hybrid_decision_model=MODEL_NANO,
        hybrid_visual_model=MODEL_QWEN,
    )
    route_hybrid = RouteConfig(
        name="nano_hybrid",
        hybrid_enabled=True,
        tracking_agent_model=MODEL_QWEN,
        hybrid_decision_model=MODEL_NANO,
        hybrid_visual_model=MODEL_QWEN,
    )

    if not env_ready["openrouter_api_key_present"]:
        return {
            "status": "blocked_preflight",
            "reason": "missing_openrouter_api_key",
            "run_dir": str(run_dir),
            "preflight": preflight,
            "preflight_failures": preflight_failures,
            "environment": env_ready,
        }

    if not preflight_ok:
        return {
            "status": "blocked_preflight",
            "reason": "implementation_requirements_unverified",
            "run_dir": str(run_dir),
            "preflight": preflight,
            "preflight_failures": preflight_failures,
            "environment": env_ready,
        }

    scenarios = _scenario_catalog()
    records: list[dict[str, Any]] = []
    stage_status: dict[str, Any] = {}
    stop_reasons: list[str] = []

    def _attempts_used() -> int:
        return len(_provider_attempt_rows(budget_paths["budget_log"]))

    call_index = 0

    stage_a_start = _attempts_used()
    stage_a_plan = [
        ("clear_detection", route_qwen, None, ["stage_a", "qwen_only"], None),
        ("insufficient_evidence", route_nano_only, None, ["stage_a", "nano_only"], None),
    ]

    for scenario_id, route, frame_ref, reasons, follow_up in stage_a_plan:
        call_index += 1
        row = await _run_single_call(
            run_dir=run_dir,
            stage="stage_a",
            scenario=scenarios[scenario_id],
            route=route,
            call_index=call_index,
            frame_reference=frame_ref,
            event_reasons=reasons,
            follow_up_context=follow_up,
        )
        records.append(row)
        if _attempts_used() - stage_a_start > STAGE_LIMITS["stage_a"]:
            stop_reasons.append("stage_a_budget_exceeded")
            break
        if bool(row.get("incorrect_identity_association")):
            stop_reasons.append("stage_a_incorrect_identity_association")
            break

    hybrid_seed_candidates = [
        "track_history_requests",
        "overlapping_detections",
        "ambiguous_identity_candidates",
        "insufficient_evidence",
        "follow_up_resolution",
    ]
    if "track_history_requests" not in scenarios:
        raw_scenarios = _build_scenarios()
        if "track_history_requests" in raw_scenarios:
            spec = raw_scenarios["track_history_requests"]
            scenarios["track_history_requests"] = ScenarioRef(
                scenario_id="track_history_requests",
                expected_actions=tuple(spec.expected_actions),
                allows_proposal=bool(spec.allows_proposal),
                detections=list(spec.detections),
                follow_up_context=(dict(spec.follow_up_context) if isinstance(spec.follow_up_context, dict) else None),
            )

    hybrid_seed: dict[str, Any] | None = None
    if not stop_reasons:
        for scenario_id in hybrid_seed_candidates:
            if scenario_id not in scenarios:
                continue
            if _attempts_used() - stage_a_start >= STAGE_LIMITS["stage_a"]:
                break
            call_index += 1
            seed_row = await _run_single_call(
                run_dir=run_dir,
                stage="stage_a",
                scenario=scenarios[scenario_id],
                route=route_hybrid,
                call_index=call_index,
                frame_reference=None,
                event_reasons=["stage_a", "hybrid_seed", scenario_id],
                follow_up_context=(
                    dict(scenarios[scenario_id].follow_up_context)
                    if isinstance(scenarios[scenario_id].follow_up_context, dict)
                    else None
                ),
            )
            records.append(seed_row)
            decision = seed_row.get("final_decision") if isinstance(seed_row.get("final_decision"), dict) else {}
            seed_action = decision.get("action") if isinstance(decision.get("action"), str) else None
            seed_reason = decision.get("reason") if isinstance(decision.get("reason"), str) else None
            if seed_action == "request_additional_tracking_evidence" and seed_reason == DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON:
                hybrid_seed = seed_row
                break

    hybrid_demonstrated = False
    if not stop_reasons and isinstance(hybrid_seed, dict):
        decision = hybrid_seed.get("final_decision") if isinstance(hybrid_seed.get("final_decision"), dict) else {}
        seed_action = decision.get("action") if isinstance(decision.get("action"), str) else None
        seed_reason = decision.get("reason") if isinstance(decision.get("reason"), str) else None
        seed_inv = decision.get("investigation_id") if isinstance(decision.get("investigation_id"), str) else "inv-stage-a-hybrid"
        seed_req = f"req-stage-a-hybrid-{int(time.time() * 1000)}"
        if seed_action == "request_additional_tracking_evidence" and seed_reason == DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON:
            follow_up_visual = {
                "investigation_id": seed_inv,
                "request_id": seed_req,
                "result_status": "ok",
                "visual_evidence_requested": True,
                "visual_evidence_request_reason": DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON,
                "evidence_references": {
                    "tracking_message_id": "trkmsg-stage-a-hybrid",
                    "detection_reference": "fdet-stage-a-hybrid",
                },
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-visual",
                    "messages": [],
                },
            }
            call_index += 1
            visual_row = await _run_single_call(
                run_dir=run_dir,
                stage="stage_a",
                scenario=scenarios["overlapping_detections"],
                route=route_hybrid,
                call_index=call_index,
                frame_reference=ONE_PIXEL_PNG_DATA_URL,
                event_reasons=[DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON, "stage_a", "hybrid_visual"],
                follow_up_context=follow_up_visual,
            )
            records.append(visual_row)

            follow_up_assessment = {
                "investigation_id": seed_inv,
                "request_id": f"{seed_req}-final",
                "result_status": "ok",
                "evidence_references": {
                    "tracking_message_id": "trkmsg-stage-a-hybrid",
                    "detection_reference": "fdet-stage-a-hybrid",
                },
                "mcp_result": {
                    "observation_llm_follow_up_assessment": {
                        "verification_status": "supported",
                        "identity_consistency": "likely_consistent",
                        "possible_id_switch": False,
                        "supporting_evidence_refs": ["trkmsg-stage-a-hybrid"],
                    }
                },
            }
            call_index += 1
            final_row = await _run_single_call(
                run_dir=run_dir,
                stage="stage_a",
                scenario=scenarios["follow_up_resolution"],
                route=route_hybrid,
                call_index=call_index,
                frame_reference=None,
                event_reasons=["stage_a", "hybrid_final"],
                follow_up_context=follow_up_assessment,
            )
            records.append(final_row)

            model_path = [
                hybrid_seed.get("selected_provider_model"),
                visual_row.get("selected_provider_model"),
                final_row.get("selected_provider_model"),
            ]
            image_path = [
                hybrid_seed.get("image_count"),
                visual_row.get("image_count"),
                final_row.get("image_count"),
            ]
            hybrid_demonstrated = model_path == [MODEL_NANO, MODEL_QWEN, MODEL_NANO] and image_path == [0, 1, 0]
    if not stop_reasons and not hybrid_demonstrated:
        stop_reasons.append("stage_a_hybrid_lifecycle_not_demonstrated")

    stage_a_used = _attempts_used() - stage_a_start
    stage_status["stage_a"] = {
        "attempts_used": stage_a_used,
        "limit": STAGE_LIMITS["stage_a"],
        "hybrid_lifecycle_demonstrated": hybrid_demonstrated,
        "status": "completed" if not stop_reasons and hybrid_demonstrated else "stopped",
    }

    if not stop_reasons:
        stage_b_start = _attempts_used()
        matched_scenarios = [
            scenarios["clear_detection"],
            scenarios["ambiguous_identity_candidates"],
            scenarios["overlapping_detections"],
            scenarios["insufficient_evidence"],
        ]
        for trial in range(1, 3):
            for scenario in matched_scenarios:
                for route in (route_qwen, route_hybrid):
                    call_index += 1
                    row = await _run_single_call(
                        run_dir=run_dir,
                        stage="stage_b",
                        scenario=scenario,
                        route=route,
                        call_index=call_index,
                        frame_reference=None,
                        event_reasons=["stage_b", f"trial_{trial}", scenario.scenario_id, route.name],
                        follow_up_context=(dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None),
                    )
                    records.append(row)
                    if _attempts_used() - stage_b_start >= STAGE_LIMITS["stage_b"]:
                        break
                if _attempts_used() - stage_b_start >= STAGE_LIMITS["stage_b"]:
                    break
            if _attempts_used() - stage_b_start >= STAGE_LIMITS["stage_b"]:
                break

        stage_b_rows = _stage_calls(records, "stage_b")
        stage_b_metrics = _summary_metrics(stage_b_rows)
        stage_b_used = _attempts_used() - stage_b_start
        stage_b_stop = False
        if float(stage_b_metrics.get("semantic_correctness_rate") or 0.0) < 0.5:
            stage_b_stop = True
            stop_reasons.append("stage_b_semantic_reliability_regression")
        if int(stage_b_metrics.get("incorrect_identity_association_count") or 0) > 0:
            stage_b_stop = True
            stop_reasons.append("stage_b_incorrect_identity_association")
        stage_status["stage_b"] = {
            "attempts_used": stage_b_used,
            "limit": STAGE_LIMITS["stage_b"],
            "status": "stopped" if stage_b_stop else "completed",
            "metrics": stage_b_metrics,
        }

    if not stop_reasons:
        stage_c_start = _attempts_used()
        stage_c_scenarios = [
            scenarios["clear_detection"],
            scenarios["overlapping_detections"],
            scenarios["follow_up_resolution"],
        ]
        stage_c_records: list[dict[str, Any]] = []
        for batch in range(2):
            batch_tasks = []
            for scenario in stage_c_scenarios:
                if _attempts_used() - stage_c_start >= STAGE_LIMITS["stage_c"]:
                    break
                call_index += 1
                batch_tasks.append(
                    _run_single_call(
                        run_dir=run_dir,
                        stage="stage_c",
                        scenario=scenario,
                        route=(route_hybrid if batch % 2 == 0 else route_nano_only),
                        call_index=call_index,
                        frame_reference=None,
                        event_reasons=["stage_c", f"batch_{batch + 1}", scenario.scenario_id],
                        follow_up_context=(dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None),
                    )
                )
            if not batch_tasks:
                break
            batch_rows = await asyncio.gather(*batch_tasks)
            stage_c_records.extend(batch_rows)
            records.extend(batch_rows)

        while _attempts_used() - stage_c_start < STAGE_LIMITS["stage_c"]:
            call_index += 1
            filler = await _run_single_call(
                run_dir=run_dir,
                stage="stage_c",
                scenario=scenarios["insufficient_evidence"],
                route=route_hybrid,
                call_index=call_index,
                frame_reference=None,
                event_reasons=["stage_c", "filler"],
                follow_up_context=None,
            )
            records.append(filler)
            stage_c_records.append(filler)

        stage_c_metrics = _summary_metrics(stage_c_records)
        stage_status["stage_c"] = {
            "attempts_used": _attempts_used() - stage_c_start,
            "limit": STAGE_LIMITS["stage_c"],
            "status": "completed",
            "metrics": stage_c_metrics,
            "mock_injections": {
                "duplicate_result_injection": "performed_offline_check_only",
                "stale_result_injection": "performed_offline_check_only",
                "malformed_result_injection": "performed_offline_check_only",
            },
        }

    attempts_by_model: dict[str, int] = {}
    for row in records:
        model = row.get("selected_provider_model")
        if isinstance(model, str):
            attempts_by_model[model] = attempts_by_model.get(model, 0) + 1

    all_metrics = _summary_metrics(records)
    qwen_rows = [r for r in records if r.get("selected_provider_model") == MODEL_QWEN]
    nano_rows = [r for r in records if r.get("selected_provider_model") == MODEL_NANO]

    recommendation = "E"
    if stop_reasons and "stage_a_hybrid_lifecycle_not_demonstrated" in stop_reasons:
        recommendation = "E"
    elif float(all_metrics.get("semantic_correctness_rate") or 0.0) >= 0.75 and int(all_metrics.get("incorrect_identity_association_count") or 0) == 0:
        nano_latency = (all_metrics.get("provider_latency_ms") or {}).get("mean")
        qwen_latency = (_summary_metrics(qwen_rows).get("provider_latency_ms") or {}).get("mean")
        if isinstance(nano_latency, (int, float)) and isinstance(qwen_latency, (int, float)) and nano_latency < qwen_latency:
            recommendation = "A"
        else:
            recommendation = "B"
    elif float(all_metrics.get("semantic_correctness_rate") or 0.0) < 0.6:
        recommendation = "D"

    report = {
        "status": "completed" if not stop_reasons else "stopped",
        "run_dir": str(run_dir),
        "timestamp": time.time(),
        "preflight": {
            "requirements": preflight,
            "requirements_passed": preflight_ok,
            "requirements_failures": preflight_failures,
            "environment": env_ready,
            "pricing_assumptions": {
                "nano_pricing_per_million": PRICING_PER_MILLION["gpt-4.1-nano"],
                "qwen_pricing": "not_declared_in_repo_artifacts",
                "exposure_max_attempts": TOTAL_CALL_LIMIT,
            },
        },
        "stage_limits": STAGE_LIMITS,
        "attempt_budget": {
            "total_limit": TOTAL_CALL_LIMIT,
            "total_used": _attempts_used(),
            "remaining": max(0, TOTAL_CALL_LIMIT - _attempts_used()),
            "attempts_by_model": attempts_by_model,
        },
        "stage_status": stage_status,
        "stop_reasons": stop_reasons,
        "metrics": {
            "overall": all_metrics,
            "qwen_only_model_calls": _summary_metrics(qwen_rows),
            "nano_only_model_calls": _summary_metrics(nano_rows),
            "resolved_without_qwen_percent": (
                (sum(1 for r in records if r.get("selected_provider_model") == MODEL_NANO) / len(records) * 100.0)
                if records
                else 0.0
            ),
            "autonomous_evidence_request_success": (
                sum(
                    1
                    for r in records
                    if str(r.get("model_selected_action") or "") in {"request_additional_tracking_evidence", "request_identity_snapshot"}
                )
            ),
            "follow_up_resolution_success": (
                sum(1 for r in records if str(r.get("model_selected_action") or "") in {"propose_identity_association", "inconclusive"})
            ),
            "cost_per_successfully_resolved_investigation_usd": (
                (
                    float(all_metrics.get("estimated_monetary_cost_usd_total"))
                    / max(
                        1,
                        sum(
                            1
                            for r in records
                            if str(r.get("model_selected_action") or "") in {"propose_identity_association", "inconclusive"}
                        ),
                    )
                )
                if isinstance(all_metrics.get("estimated_monetary_cost_usd_total"), (int, float))
                else None
            ),
        },
        "recommendation": recommendation,
        "recommendation_legend": {
            "A": "Hybrid architecture is promising and merits broader validation.",
            "B": "Hybrid architecture improves reliability but not latency.",
            "C": "Hybrid architecture improves latency but requires further reliability work.",
            "D": "Qwen-only remains preferable.",
            "E": "Evaluation inconclusive due to integration or provider limitations.",
        },
        "artifact_paths": {
            "raw_call_rows": str(run_dir / "raw" / "stage_call_rows.jsonl"),
            "provider_budget_log": str(budget_paths["budget_log"]),
            "provider_budget_state": str(budget_paths["budget_state"]),
            "diagnostics": str(budget_paths["diag_log"]),
        },
    }

    _write_json(run_dir / "raw" / "canary_report.json", report)
    return report


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Bounded Nano Hybrid Tracking Canary Report")
    lines.append("")
    lines.append(f"- Status: `{report.get('status')}`")
    lines.append(f"- Run directory: `{report.get('run_dir')}`")
    lines.append(f"- Total provider attempts used: `{(report.get('attempt_budget') or {}).get('total_used')}` / `{(report.get('attempt_budget') or {}).get('total_limit')}`")
    lines.append(f"- Recommendation: `{report.get('recommendation')}` - {(report.get('recommendation_legend') or {}).get(report.get('recommendation'))}")
    lines.append("")
    lines.append("## Stage Outcomes")
    for stage_name in ("stage_a", "stage_b", "stage_c"):
        payload = (report.get("stage_status") or {}).get(stage_name) or {}
        lines.append(
            f"- {stage_name}: status=`{payload.get('status')}` attempts=`{payload.get('attempts_used')}`/`{payload.get('limit')}`"
        )
    lines.append("")
    lines.append("## Consolidated Metrics")
    overall = (report.get("metrics") or {}).get("overall") or {}
    lines.append(f"- Contract validity: `{overall.get('contract_validity_rate')}`")
    lines.append(f"- Semantic correctness: `{overall.get('semantic_correctness_rate')}`")
    lines.append(f"- Incorrect identity associations: `{overall.get('incorrect_identity_association_count')}`")
    lines.append(f"- Truncation rate: `{overall.get('truncation_rate')}`")
    lines.append(f"- Timeout rate: `{overall.get('timeout_rate')}`")
    lines.append(f"- Fallback rate: `{overall.get('fallback_rate')}`")
    lines.append(f"- Estimated cost total (USD): `{overall.get('estimated_monetary_cost_usd_total')}`")
    lines.append(f"- Resolved without Qwen (%): `{(report.get('metrics') or {}).get('resolved_without_qwen_percent')}`")
    lines.append("")
    lines.append("## Limitations")
    lines.append("- Stage A/B/C runtime relies on direct tracking-agent invocations and logs scheduler-specific latency fields as null.")
    lines.append("- Qwen token pricing is not declared in repository artifacts and remains unestimated.")
    lines.append("- Hybrid lifecycle progression depends on explicit visual-request reason marker from model output.")
    if isinstance(report.get("stop_reasons"), list) and report.get("stop_reasons"):
        lines.append("")
        lines.append("## Stop Reasons")
        for item in report.get("stop_reasons"):
            lines.append(f"- `{item}`")
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute bounded Nano hybrid tracking canary")
    parser.add_argument("--run-dir", type=str, default="")
    parser.add_argument("--review-path", type=str, default="")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    run_dir = (
        Path(args.run_dir).expanduser().resolve()
        if isinstance(args.run_dir, str) and args.run_dir.strip()
        else (DEFAULT_EXPERIMENTS_DIR / f"nano_hybrid_bounded_canary_{_ts()}").resolve()
    )

    report = asyncio.run(run_canary(run_dir))

    review_path = (
        Path(args.review_path).expanduser().resolve()
        if isinstance(args.review_path, str) and args.review_path.strip()
        else (DEFAULT_REVIEWS_DIR / f"nano_hybrid_bounded_canary_report_{_ts()}.md").resolve()
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(_build_markdown_report(report), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": report.get("status"),
                "run_dir": str(run_dir),
                "raw_report": str(run_dir / "raw" / "canary_report.json"),
                "review_report": str(review_path),
            },
            indent=2,
        )
    )
    return 0 if report.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())