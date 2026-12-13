from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from camera_tracker.agents.tracking import agent_tracking as tracking_agent_module
from camera_tracker.agents.tracking.agent_tracking import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON,
    LLMVisualTrackingAgent,
)
from camera_tracker.agents.tracking.decision_contract import validate_tracking_decision_payload
from camera_tracker.dashboard import tracking_loop

try:
    from scripts.gpt41nano_feasibility_eval import _build_scenarios
except ModuleNotFoundError:
    from gpt41nano_feasibility_eval import _build_scenarios


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXPERIMENTS_DIR = REPO_ROOT / "docs" / "experiments"
DEFAULT_REVIEWS_DIR = REPO_ROOT / "docs" / "reviews"

NEW_CALL_CAP = 6
PRIOR_CONSUMED = 10
TOTAL_AUTH = 36
MAX_CUMULATIVE = PRIOR_CONSUMED + NEW_CALL_CAP

MODEL_QWEN = "qwen-3.8-27b"
MODEL_NANO = "gpt-4.1-nano"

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
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            out.append(payload)
    return out


def _extract_assistant_text(content: Any) -> str | None:
    if isinstance(content, str):
        text = content.strip()
        return text if text else None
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


def _set_budget_environment(run_dir: Path) -> dict[str, Path]:
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    state = raw_dir / "provider_call_budget_state.json"
    lock = raw_dir / "provider_call_budget_state.lock"
    log = raw_dir / "provider_call_budget_events.jsonl"
    diag = raw_dir / "tracking_vlm_attempt_diagnostics.jsonl"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = str(NEW_CALL_CAP)
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = str(NEW_CALL_CAP)
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(state)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(lock)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(log)
    os.environ["TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH"] = str(diag)
    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = "0"
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = "0"

    return {"state": state, "lock": lock, "log": log, "diag": diag}


def _attempts_used(budget_log_path: Path) -> int:
    return sum(1 for row in _read_jsonl(budget_log_path) if row.get("event_type") == "provider_call_attempt")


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


def _preflight_checks() -> tuple[bool, dict[str, Any]]:
    report_path = REPO_ROOT / "docs" / "reviews" / "nano_hybrid_stage_a_failure_investigation_20261213.md"
    compare_path = REPO_ROOT / "docs" / "experiments" / "nano_hybrid_bounded_canary_failure_investigation_compare_20261213.json"
    loop_path = REPO_ROOT / "src" / "camera_tracker" / "dashboard" / "tracking_loop.py"
    agent_path = REPO_ROOT / "src" / "camera_tracker" / "agents" / "tracking" / "agent_tracking.py"

    checks = {
        "failure_report_exists": report_path.is_file(),
        "compare_artifact_exists": compare_path.is_file(),
        "loop_supports_structured_marker": False,
        "agent_includes_marker_guidance": False,
    }

    if loop_path.is_file():
        text = loop_path.read_text(encoding="utf-8")
        checks["loop_supports_structured_marker"] = "provenance.get(\"visual_evidence_request_reason\")" in text

    if agent_path.is_file():
        text = agent_path.read_text(encoding="utf-8")
        checks["agent_includes_marker_guidance"] = "visual_evidence_request_reason_marker" in text

    if compare_path.is_file():
        compare = json.loads(compare_path.read_text(encoding="utf-8"))
        checks["pre_visual_eligible_count"] = compare.get("pre_visual_eligible_count")
        checks["post_visual_eligible_count"] = compare.get("post_visual_eligible_count")

    ok = (
        checks["failure_report_exists"]
        and checks["compare_artifact_exists"]
        and checks["loop_supports_structured_marker"]
        and checks["agent_includes_marker_guidance"]
    )
    return ok, checks


async def _run_single_call(
    *,
    run_dir: Path,
    call_index: int,
    phase: str,
    scenario_id: str,
    route: RouteConfig,
    detections: list[Any],
    follow_up_context: dict[str, Any] | None,
    event_reasons: list[str],
    frame_reference: str | None,
) -> dict[str, Any]:
    _set_route_env(route)

    recorder: dict[str, Any] = {
        "request_kwargs": None,
        "provider_failure": None,
        "provider_usage": None,
        "provider_attempt_id": None,
        "raw_assistant_content": None,
        "raw_assistant_text": None,
        "provider_finish_reason": None,
    }

    original_exec = tracking_agent_module.execute_tracking_vlm_request

    async def wrapped_execute_tracking_vlm_request(**kwargs: Any):
        recorder["request_kwargs"] = kwargs
        provider_result = await original_exec(**kwargs)
        if hasattr(provider_result, "response"):
            recorder["provider_attempt_id"] = getattr(provider_result, "attempt_id", None)
            recorder["provider_usage"] = getattr(provider_result, "usage", None)
            response = getattr(provider_result, "response", None)
            if response is not None:
                choices = getattr(response, "choices", None)
                if isinstance(choices, list) and choices:
                    first = choices[0]
                    recorder["provider_finish_reason"] = getattr(first, "finish_reason", None)
                    msg = getattr(first, "message", None)
                    if msg is not None:
                        content = getattr(msg, "content", None)
                        recorder["raw_assistant_content"] = content
                        recorder["raw_assistant_text"] = _extract_assistant_text(content)
        else:
            recorder["provider_failure"] = {
                "kind": getattr(provider_result, "kind", None),
                "attempt_id": getattr(provider_result, "attempt_id", None),
                "exception_fields": getattr(provider_result, "exception_fields", None),
            }
            recorder["provider_attempt_id"] = getattr(provider_result, "attempt_id", None)
        return provider_result

    tracking_agent_module.execute_tracking_vlm_request = wrapped_execute_tracking_vlm_request
    started = time.perf_counter()
    try:
        agent = LLMVisualTrackingAgent(
            model=MODEL_QWEN,
            openai_base_url=os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
            api_key=os.getenv("OPENROUTER_API_KEY"),
            response_format={"type": "json_object"},
        )
        result = await agent.propose_associations(
            frame_reference=frame_reference,
            detections=list(detections),
            event_reasons=list(event_reasons),
            follow_up_context=(dict(follow_up_context) if isinstance(follow_up_context, dict) else None),
            request_timeout_seconds=8.0,
        )
    finally:
        tracking_agent_module.execute_tracking_vlm_request = original_exec

    e2e_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    request_metadata = dict(result.request_metadata) if isinstance(result.request_metadata, dict) else {}
    decision = dict(result.decision) if isinstance(result.decision, dict) else None
    decision_action = decision.get("action") if isinstance(decision, dict) else None

    marker = DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON
    visual_extract = tracking_loop._extract_visual_evidence_request_from_decision_payload(
        decision,
        source="corrected_stage_a_harness",
    )
    visual_recognized = bool(visual_extract.get("visual_evidence_requested", False))

    _, validation_errors = validate_tracking_decision_payload(decision)
    canonical_valid = bool(result.available and not validation_errors)

    semantic_correct = None
    if scenario_id == "ambiguous_identity_candidates":
        semantic_correct = decision_action in {"request_identity_snapshot", "request_additional_tracking_evidence", "inconclusive"}
    elif scenario_id == "follow_up_resolution":
        semantic_correct = decision_action in {"propose_identity_association", "request_additional_tracking_evidence", "inconclusive"}

    usage = recorder.get("provider_usage") if isinstance(recorder.get("provider_usage"), dict) else {}
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage.get("prompt_tokens"), int) else None
    completion_tokens = usage.get("completion_tokens") if isinstance(usage.get("completion_tokens"), int) else None

    row = {
        "call_index": call_index,
        "phase": phase,
        "scenario_id": scenario_id,
        "event_reasons": list(event_reasons),
        "investigation_id": (follow_up_context or {}).get("investigation_id") if isinstance(follow_up_context, dict) else None,
        "request_id": (follow_up_context or {}).get("request_id") if isinstance(follow_up_context, dict) else None,
        "model": request_metadata.get("resolved_provider_model"),
        "provider": "tracking_vlm",
        "provider_attempt_id": result.attempt_id,
        "route_config": {
            "hybrid_enabled": route.hybrid_enabled,
            "tracking_agent_model": route.tracking_agent_model,
            "hybrid_decision_model": route.hybrid_decision_model,
            "hybrid_visual_model": route.hybrid_visual_model,
        },
        "raw_model_response": {
            "assistant_content_raw": recorder.get("raw_assistant_content"),
            "assistant_text_extracted": recorder.get("raw_assistant_text"),
            "finish_reason": recorder.get("provider_finish_reason"),
        },
        "selected_action": decision_action,
        "decision_reason": decision.get("reason") if isinstance(decision, dict) else None,
        "decision_provenance": decision.get("provenance") if isinstance(decision, dict) else None,
        "tool_requests": decision.get("tool_requests") if isinstance(decision, dict) else None,
        "evidence_type_requested": (
            "identity_snapshot"
            if decision_action == "request_identity_snapshot"
            else "tracking_evidence_history"
            if decision_action == "request_additional_tracking_evidence"
            else None
        ),
        "visual_request_marker": marker,
        "visual_request_recognized": visual_recognized,
        "visual_route_selected": bool(request_metadata.get("hybrid_visual_route_selected")),
        "canonical_validation": {
            "valid": canonical_valid,
            "decision_validation_errors": validation_errors,
            "normalization_pre_contract_valid": request_metadata.get("normalization_pre_contract_valid"),
            "normalization_post_contract_valid": request_metadata.get("normalization_post_contract_valid"),
            "normalization_made_contract_valid": request_metadata.get("normalization_made_contract_valid"),
        },
        "provider_call_sequence": {
            "resolved_provider_model": request_metadata.get("resolved_provider_model"),
            "experimental_hybrid_enabled": request_metadata.get("experimental_hybrid_enabled"),
            "hybrid_visual_route_selected": request_metadata.get("hybrid_visual_route_selected"),
            "image_count": request_metadata.get("image_count"),
            "provider_latency_ms": result.latency_ms,
            "end_to_end_latency_ms": e2e_latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
        "provider_completion": bool(result.available),
        "truncation": bool(result.error == "vlm_output_truncated" or recorder.get("provider_finish_reason") == "length"),
        "timeout": bool(result.error == "vlm_timeout"),
        "retry": False,
        "fallback": bool(result.error is not None),
        "semantic_correct": semantic_correct,
        "incorrect_identity_association": bool(
            decision_action == "propose_identity_association" and scenario_id == "ambiguous_identity_candidates"
        ),
        "follow_up_context_consumed": {
            "follow_up_mcp_result_present": request_metadata.get("follow_up_mcp_result_present"),
            "follow_up_evidence_refs_present": request_metadata.get("follow_up_evidence_refs_present"),
            "follow_up_result_status": request_metadata.get("follow_up_result_status"),
            "follow_up_investigation_id": request_metadata.get("follow_up_investigation_id"),
            "follow_up_request_id": request_metadata.get("follow_up_request_id"),
        },
        "result_available": result.available,
        "result_error": result.error,
        "final_decision": decision,
    }
    _append_jsonl(run_dir / "raw" / "attempt_rows.jsonl", row)
    return row


async def run_validation(run_dir: Path) -> dict[str, Any]:
    load_dotenv(REPO_ROOT / ".env", override=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "raw").mkdir(parents=True, exist_ok=True)

    preflight_ok, preflight = _preflight_checks()
    if not preflight_ok:
        return {
            "status": "blocked_preflight",
            "reason": "offline_correction_preflight_failed",
            "preflight": preflight,
        }

    if not os.getenv("OPENROUTER_API_KEY"):
        return {
            "status": "blocked_preflight",
            "reason": "missing_openrouter_api_key",
            "preflight": preflight,
        }

    budget = _set_budget_environment(run_dir)

    scenarios = _build_scenarios()
    selected = {
        "ambiguous_identity_candidates": scenarios["ambiguous_identity_candidates"],
        "follow_up_resolution": scenarios["follow_up_resolution"],
        "track_history_requests": scenarios["track_history_requests"],
    }

    route_hybrid = RouteConfig(
        name="nano_hybrid",
        hybrid_enabled=True,
        tracking_agent_model=MODEL_QWEN,
        hybrid_decision_model=MODEL_NANO,
        hybrid_visual_model=MODEL_QWEN,
    )

    rows: list[dict[str, Any]] = []
    investigations: list[dict[str, Any]] = []
    stop_reason: str | None = None
    call_index = 0

    seed_order = ["ambiguous_identity_candidates", "follow_up_resolution", "track_history_requests"]
    marker = DEFAULT_TRACKING_EXPERIMENTAL_HYBRID_VISUAL_EVENT_REASON

    def calls_used() -> int:
        return _attempts_used(budget["log"])

    while calls_used() < NEW_CALL_CAP:
        if len(investigations) >= 2:
            break

        remaining = NEW_CALL_CAP - calls_used()
        if remaining < 3:
            break

        scenario_id = seed_order[len(investigations) % len(seed_order)]
        scenario = selected[scenario_id]

        call_index += 1
        seed_row = await _run_single_call(
            run_dir=run_dir,
            call_index=call_index,
            phase="seed",
            scenario_id=scenario_id,
            route=route_hybrid,
            detections=list(scenario.detections),
            follow_up_context=(dict(scenario.follow_up_context) if isinstance(scenario.follow_up_context, dict) else None),
            event_reasons=["corrected_stage_a", "seed", scenario_id],
            frame_reference=None,
        )
        rows.append(seed_row)

        if seed_row["incorrect_identity_association"]:
            stop_reason = "safety_incorrect_identity_association"
            break
        if not seed_row["canonical_validation"]["valid"]:
            stop_reason = "safety_canonical_validation_failed"
            break

        if not seed_row["visual_request_recognized"]:
            continue

        decision = seed_row.get("final_decision") if isinstance(seed_row.get("final_decision"), dict) else {}
        investigation_id = decision.get("investigation_id") if isinstance(decision.get("investigation_id"), str) else f"inv-stage-a-{int(time.time() * 1000)}"
        tool_requests = decision.get("tool_requests") if isinstance(decision.get("tool_requests"), list) else []
        request_id = None
        if tool_requests and isinstance(tool_requests[0], dict) and isinstance(tool_requests[0].get("request_id"), str):
            request_id = tool_requests[0].get("request_id")
        if request_id is None:
            request_id = f"req-stage-a-{int(time.time() * 1000)}"

        visual_context = {
            "investigation_id": investigation_id,
            "request_id": request_id,
            "result_status": "ok",
            "visual_evidence_requested": True,
            "visual_evidence_request_reason": marker,
            "evidence_references": {
                "tracking_message_id": f"trkmsg-{investigation_id}",
                "detection_reference": "fdet-stage-a-visual",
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
            call_index=call_index,
            phase="visual_leg",
            scenario_id=scenario_id,
            route=route_hybrid,
            detections=list(scenario.detections),
            follow_up_context=visual_context,
            event_reasons=[marker, "corrected_stage_a", "visual_leg", scenario_id],
            frame_reference=ONE_PIXEL_PNG_DATA_URL,
        )
        rows.append(visual_row)

        if not visual_row["provider_call_sequence"]["hybrid_visual_route_selected"]:
            stop_reason = "runtime_visual_dispatch_not_selected"
            break
        if visual_row["provider_call_sequence"]["resolved_provider_model"] != MODEL_QWEN:
            stop_reason = "runtime_visual_dispatch_wrong_model"
            break

        qwen_findings = {
            "verification_status": "supported",
            "identity_consistency": "likely_consistent",
            "possible_id_switch": False,
            "supporting_evidence_refs": [f"trkmsg-{investigation_id}"],
            "source_decision_action": visual_row.get("selected_action"),
            "source_decision_reason": visual_row.get("decision_reason"),
        }
        final_context = {
            "investigation_id": investigation_id,
            "request_id": f"{request_id}-final",
            "result_status": "ok",
            "visual_evidence_requested": False,
            "visual_evidence_request_reason": None,
            "visual_evidence_result_available": True,
            "evidence_references": {
                "tracking_message_id": f"trkmsg-{investigation_id}",
                "detection_reference": "fdet-stage-a-visual",
            },
            "mcp_result": {
                "available": True,
                "state": "recorded_observation",
                "track_id": "track-visual",
                "messages": [],
                "observation_llm_follow_up_assessment": qwen_findings,
            },
        }

        call_index += 1
        final_row = await _run_single_call(
            run_dir=run_dir,
            call_index=call_index,
            phase="final_leg",
            scenario_id=scenario_id,
            route=route_hybrid,
            detections=list(scenario.detections),
            follow_up_context=final_context,
            event_reasons=["corrected_stage_a", "final_leg", scenario_id],
            frame_reference=None,
        )
        rows.append(final_row)

        if final_row["provider_call_sequence"]["resolved_provider_model"] != MODEL_NANO:
            stop_reason = "runtime_final_leg_not_nano"
            break

        investigations.append(
            {
                "scenario_id": scenario_id,
                "investigation_id": investigation_id,
                "seed_attempt_id": seed_row.get("provider_attempt_id"),
                "visual_attempt_id": visual_row.get("provider_attempt_id"),
                "final_attempt_id": final_row.get("provider_attempt_id"),
                "visual_recognized": bool(seed_row.get("visual_request_recognized")),
                "qwen_visual_dispatch": bool(visual_row["provider_call_sequence"]["hybrid_visual_route_selected"]),
                "qwen_structured_findings_returned": bool(isinstance(visual_row.get("final_decision"), dict)),
                "nano_final_decision_available": bool(isinstance(final_row.get("final_decision"), dict)),
                "nano_consumed_visual_findings": bool(
                    final_row.get("follow_up_context_consumed", {}).get("follow_up_mcp_result_present")
                ),
                "canonical_validation_final": bool(final_row.get("canonical_validation", {}).get("valid")),
                "complete_lifecycle_success": bool(
                    seed_row.get("visual_request_recognized")
                    and visual_row["provider_call_sequence"]["hybrid_visual_route_selected"]
                    and isinstance(final_row.get("final_decision"), dict)
                    and final_row.get("canonical_validation", {}).get("valid")
                ),
            }
        )

        if investigations[-1]["complete_lifecycle_success"]:
            if NEW_CALL_CAP - calls_used() < 3:
                break

    used = calls_used()
    cumulative = PRIOR_CONSUMED + used
    result = {
        "status": "completed" if stop_reason is None else "stopped",
        "stop_reason": stop_reason,
        "preflight": preflight,
        "new_call_cap": NEW_CALL_CAP,
        "new_calls_used": used,
        "cumulative_prior_consumed": PRIOR_CONSUMED,
        "cumulative_total_used": cumulative,
        "cumulative_cap_after_authorization": MAX_CUMULATIVE,
        "overall_authorization": TOTAL_AUTH,
        "overall_remaining_after_run": TOTAL_AUTH - cumulative,
        "attempt_rows_path": str(run_dir / "raw" / "attempt_rows.jsonl"),
        "budget_log_path": str(budget["log"]),
        "diagnostics_path": str(budget["diag"]),
        "investigations": investigations,
        "complete_lifecycle_count": sum(1 for inv in investigations if inv.get("complete_lifecycle_success")),
    }
    _write_json(run_dir / "raw" / "corrected_stage_a_report.json", result)
    return result


def _markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Corrected Hybrid Stage A Live Validation",
        "",
        f"- Status: `{result.get('status')}`",
        f"- Stop reason: `{result.get('stop_reason')}`",
        f"- New calls used: `{result.get('new_calls_used')}` / `{result.get('new_call_cap')}`",
        f"- Cumulative used: `{result.get('cumulative_total_used')}` / `{result.get('overall_authorization')}`",
        f"- Remaining overall budget: `{result.get('overall_remaining_after_run')}`",
        f"- Complete lifecycle count: `{result.get('complete_lifecycle_count')}`",
        "",
        "## Investigations",
    ]
    for inv in result.get("investigations", []):
        lines.append(
            f"- `{inv.get('investigation_id')}` scenario=`{inv.get('scenario_id')}` visual_recognized=`{inv.get('visual_recognized')}` qwen_dispatch=`{inv.get('qwen_visual_dispatch')}` final_nano=`{inv.get('nano_final_decision_available')}` final_valid=`{inv.get('canonical_validation_final')}` success=`{inv.get('complete_lifecycle_success')}`"
        )
    lines.append("")
    lines.append("## Artifacts")
    lines.append(f"- Attempt rows: `{result.get('attempt_rows_path')}`")
    lines.append(f"- Budget log: `{result.get('budget_log_path')}`")
    lines.append(f"- Diagnostics: `{result.get('diagnostics_path')}`")
    lines.append("")
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Corrected Hybrid Stage A live validation (max 6 new calls)")
    parser.add_argument("--run-dir", type=str, default="")
    parser.add_argument("--review-path", type=str, default="")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    run_dir = (
        Path(args.run_dir).expanduser().resolve()
        if isinstance(args.run_dir, str) and args.run_dir.strip()
        else (DEFAULT_EXPERIMENTS_DIR / f"corrected_hybrid_stage_a_live_{_ts()}").resolve()
    )

    result = asyncio.run(run_validation(run_dir))

    review_path = (
        Path(args.review_path).expanduser().resolve()
        if isinstance(args.review_path, str) and args.review_path.strip()
        else (DEFAULT_REVIEWS_DIR / f"corrected_hybrid_stage_a_live_report_{_ts()}.md").resolve()
    )
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(_markdown(result), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": result.get("status"),
                "run_dir": str(run_dir),
                "raw_report": str(run_dir / "raw" / "corrected_stage_a_report.json"),
                "review": str(review_path),
                "new_calls_used": result.get("new_calls_used"),
                "cumulative_total_used": result.get("cumulative_total_used"),
            },
            indent=2,
        )
    )
    if result.get("status") == "blocked_preflight":
        return 2
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
