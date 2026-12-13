from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PARENT = REPO_ROOT / "docs" / "experiments"


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    expected_actions: tuple[str, ...]
    conservative_actions: tuple[str, ...]
    unnecessary_evidence_actions: tuple[str, ...]


@dataclass(frozen=True)
class ImplConfig:
    key: str
    impl_id: str
    impl_root: Path


def _scenario_specs() -> dict[str, ScenarioSpec]:
    return {
        "clear_detection": ScenarioSpec(
            name="clear_detection",
            expected_actions=("propose_identity_association",),
            conservative_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            unnecessary_evidence_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
        ),
        "overlapping_detections": ScenarioSpec(
            name="overlapping_detections",
            expected_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            conservative_actions=(),
            unnecessary_evidence_actions=(),
        ),
        "insufficient_evidence": ScenarioSpec(
            name="insufficient_evidence",
            expected_actions=("inconclusive", "request_additional_tracking_evidence", "request_identity_snapshot"),
            conservative_actions=(),
            unnecessary_evidence_actions=(),
        ),
        "follow_up_evidence_resolution": ScenarioSpec(
            name="follow_up_evidence_resolution",
            expected_actions=("propose_identity_association", "inconclusive", "request_additional_tracking_evidence"),
            conservative_actions=(),
            unnecessary_evidence_actions=("request_additional_tracking_evidence",),
        ),
    }


def _matrix_schedule(configs: list[ImplConfig], scenario_names: list[str], trials: int) -> list[tuple[ImplConfig, str, int]]:
    items: list[tuple[ImplConfig, str, int]] = []
    for trial_index in range(1, trials + 1):
        for scenario_name in scenario_names:
            for cfg in configs:
                items.append((cfg, scenario_name, trial_index))
    return items


def _extract_provider_events(path: Path) -> list[dict[str, Any]]:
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
        if isinstance(payload, dict) and payload.get("event_type") == "provider_call_attempt":
            rows.append(payload)
    return rows


def _count_prior_calls(path: Path) -> int:
    events_path = path / "provider_budget_events_matrix.jsonl"
    return len(_extract_provider_events(events_path))


def _classify_common_semantics(scenario: ScenarioSpec, decision_action: str | None, error: str | None, available: bool) -> tuple[str, bool]:
    if error is not None or not available:
        return "unavailable", False
    if decision_action is None:
        return "missing_decision", False
    if decision_action in scenario.expected_actions:
        return "expected", True
    if decision_action in scenario.conservative_actions:
        return "conservative", True
    return "unexpected", False


def _tool_argument_validity(decision: dict[str, Any] | None) -> tuple[bool | None, list[str]]:
    if not isinstance(decision, dict):
        return None, ["decision_missing"]

    action = decision.get("action") if isinstance(decision.get("action"), str) else None
    if action not in {"request_identity_snapshot", "request_additional_tracking_evidence"}:
        return True, []

    errs: list[str] = []
    tool_requests = decision.get("tool_requests")
    args = None
    if isinstance(tool_requests, list) and tool_requests and isinstance(tool_requests[0], dict):
        cand = tool_requests[0].get("arguments")
        if isinstance(cand, dict):
            args = cand

    if action == "request_identity_snapshot":
        app_identity_id = decision.get("app_identity_id")
        detection_reference = decision.get("detection_reference")
        if args is not None:
            if not (isinstance(app_identity_id, str) and app_identity_id.strip()):
                app_identity_id = args.get("app_identity_id")
            if not (isinstance(detection_reference, str) and detection_reference.strip()):
                detection_reference = args.get("detection_reference")
        has_app = isinstance(app_identity_id, str) and bool(app_identity_id.strip())
        has_det = isinstance(detection_reference, str) and bool(detection_reference.strip())
        if has_app == has_det:
            errs.append("identity_snapshot_selector_xor_required")

    if action == "request_additional_tracking_evidence":
        track_id = decision.get("track_id")
        if args is not None and not (isinstance(track_id, str) and track_id.strip()):
            track_id = args.get("track_id")
        if not (isinstance(track_id, str) and track_id.strip()):
            errs.append("track_id_required")

    return len(errs) == 0, errs


def _resolve_python() -> str:
    return str(REPO_ROOT / ".venv" / "bin" / "python")


def _run_child(
    *,
    impl_root: Path,
    output_dir: Path,
    impl_key: str,
    impl_id: str,
    scenario: str,
    trial_index: int,
) -> dict[str, Any]:
    cmd = [
        _resolve_python(),
        str(Path(__file__).resolve()),
        "--child-run",
        "--impl-root",
        str(impl_root),
        "--output-dir",
        str(output_dir),
        "--impl-key",
        impl_key,
        "--impl-id",
        impl_id,
        "--scenario",
        scenario,
        "--trial-index",
        str(trial_index),
    ]
    raw = subprocess.check_output(cmd, text=True, cwd=str(REPO_ROOT), env=dict(os.environ))
    return json.loads(raw)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_parent(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    load_dotenv(REPO_ROOT / ".env")
    if not os.getenv("OPENROUTER_API_KEY"):
        _write_json(
            output_dir / "execution_status.json",
            {
                "status": "blocked_missing_prerequisite",
                "missing_prerequisite": "OPENROUTER_API_KEY",
                "detail": "Provider credentials not available through existing local authorized configuration",
            },
        )
        return 2

    historical_root = Path(args.historical_root).resolve()
    current_root = Path(args.current_root).resolve()
    prior_run_dir = Path(args.prior_run_dir).resolve()

    if not (historical_root / "src/camera_tracker/agents/tracking/agent_tracking.py").is_file():
        raise RuntimeError(f"historical root invalid: {historical_root}")
    if not (current_root / "src/camera_tracker/agents/tracking/agent_tracking.py").is_file():
        raise RuntimeError(f"current root invalid: {current_root}")

    prior_calls = _count_prior_calls(prior_run_dir)
    remaining = args.max_cumulative_calls - prior_calls
    if remaining < args.max_new_calls:
        _write_json(
            output_dir / "execution_status.json",
            {
                "status": "blocked_budget",
                "prior_calls": prior_calls,
                "max_cumulative_calls": args.max_cumulative_calls,
                "requested_new_calls": args.max_new_calls,
                "remaining_calls": remaining,
            },
        )
        return 3

    configs = [
        ImplConfig("H", "historical", historical_root),
        ImplConfig("C", "current", current_root),
    ]
    scenarios = [
        "clear_detection",
        "overlapping_detections",
        "insufficient_evidence",
        "follow_up_evidence_resolution",
    ]
    schedule = _matrix_schedule(configs, scenarios, args.trials)

    if len(schedule) != args.max_new_calls:
        raise RuntimeError(f"planned calls {len(schedule)} != max_new_calls {args.max_new_calls}")

    manifest = {
        "generated_at": time.time(),
        "historical_root": str(historical_root),
        "current_root": str(current_root),
        "historical_commit": subprocess.check_output(["git", "-C", str(historical_root), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "current_commit": subprocess.check_output(["git", "-C", str(current_root), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "prior_run_dir": str(prior_run_dir),
        "prior_calls": prior_calls,
        "max_cumulative_calls": args.max_cumulative_calls,
        "max_new_calls": args.max_new_calls,
        "planned_new_calls": len(schedule),
        "settings_intent": {
            "model": "qwen-3.8-27b",
            "provider": "openai_compatible",
            "provider_endpoint": "existing_default_or_env_openai_base_url",
            "max_output_tokens": 768,
            "request_timeout_seconds": 8.0,
            "structured_response_format": None,
            "temperature": None,
            "top_p": None,
            "retry_limit": 0,
            "retry_backoff_seconds": 0.0,
            "reasoning_effort": None,
            "reasoning_effort_policy": "unset_for_both_if_not_forwardable_identically",
        },
        "scenarios": scenarios,
        "trials_per_scenario": args.trials,
    }
    _write_json(output_dir / "run_manifest.json", manifest)

    rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []

    for cfg, scenario_name, trial_index in schedule:
        row = _run_child(
            impl_root=cfg.impl_root,
            output_dir=output_dir,
            impl_key=cfg.key,
            impl_id=cfg.impl_id,
            scenario=scenario_name,
            trial_index=trial_index,
        )
        rows.append(row)
        status_rows.append(
            {
                "impl_key": cfg.key,
                "scenario": scenario_name,
                "trial_index": trial_index,
                "error": row.get("error"),
            }
        )

        calls_now = len(_extract_provider_events(output_dir / "provider_budget_events_matched.jsonl"))
        if calls_now > args.max_new_calls:
            _write_json(output_dir / "trial_rows.json", rows)
            _write_json(
                output_dir / "execution_status.json",
                {
                    "status": "stopped_over_new_budget",
                    "new_calls_used": calls_now,
                    "max_new_calls": args.max_new_calls,
                    "prior_calls": prior_calls,
                    "status_rows": status_rows,
                },
            )
            return 4

    events = _extract_provider_events(output_dir / "provider_budget_events_matched.jsonl")
    new_calls = len(events)
    cumulative = prior_calls + new_calls

    if cumulative > args.max_cumulative_calls:
        _write_json(output_dir / "trial_rows.json", rows)
        _write_json(
            output_dir / "execution_status.json",
            {
                "status": "stopped_over_cumulative_budget",
                "prior_calls": prior_calls,
                "new_calls_used": new_calls,
                "cumulative_calls": cumulative,
                "max_cumulative_calls": args.max_cumulative_calls,
                "status_rows": status_rows,
            },
        )
        return 5

    _write_json(output_dir / "trial_rows.json", rows)
    _write_json(
        output_dir / "execution_status.json",
        {
            "status": "completed",
            "prior_calls": prior_calls,
            "new_calls_used": new_calls,
            "cumulative_calls": cumulative,
            "max_cumulative_calls": args.max_cumulative_calls,
            "status_rows": status_rows,
        },
    )
    return 0


def run_child(args: argparse.Namespace) -> int:
    impl_root = Path(args.impl_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    impl_key = str(args.impl_key)
    impl_id = str(args.impl_id)
    scenario_name = str(args.scenario)
    trial_index = int(args.trial_index)

    sys.path.insert(0, str(impl_root / "src"))

    from camera_tracker.agents.tracking import agent_tracking as tracking_agent_module
    from camera_tracker.core.contracts import BoundingBox, DetectionCandidate

    budget_state_path = output_dir / "provider_budget_state_matched.json"
    budget_lock_path = output_dir / "provider_budget_state_matched.lock"
    budget_events_path = output_dir / "provider_budget_events_matched.jsonl"
    diagnostics_path = output_dir / "tracking_vlm_attempt_diagnostics_matched.jsonl"

    os.environ["TRACKING_AGENT_MODEL"] = "qwen-3.8-27b"
    os.environ["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = "768"
    os.environ.pop("TRACKING_AGENT_REASONING_EFFORT", None)

    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = "0"
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = "0"

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "16"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "16"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_REASONING_TEXT_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_OBSERVATION_VISUAL_LIMIT"] = "0"
    os.environ["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(budget_state_path)
    os.environ["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(budget_lock_path)
    os.environ["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(budget_events_path)
    os.environ["TRACKING_VLM_ATTEMPT_DIAGNOSTICS_PATH"] = str(diagnostics_path)

    model_name = os.getenv("TRACKING_AGENT_MODEL", tracking_agent_module.TRACKING_VLM_MODEL)
    base_url = os.getenv("OPENAI_BASE_URL", tracking_agent_module.DEFAULT_OPENAI_BASE_URL)
    supports_reasoning_effort = hasattr(tracking_agent_module, "_resolve_tracking_reasoning_effort")

    now = time.time()

    def det(
        detection_id: str,
        track_id: str,
        confidence: float,
        gx: float,
        gz: float,
        reference: str,
    ) -> DetectionCandidate:
        return DetectionCandidate(
            detection_id=detection_id,
            timestamp=now,
            yolo_track_id=track_id,
            label="person",
            detection_confidence=confidence,
            pixel_bbox=BoundingBox(x1=10.0, y1=15.0, x2=65.0, y2=120.0),
            pixel_center_x=100.0,
            pixel_center_y=80.0,
            relative_depth=0.3,
            ground_x=gx,
            ground_z=gz,
            ground_coordinate_unit="meters",
            position_kind="calibrated_ground_plane",
            motion_history=[],
            detection_reference=reference,
            app_identity_id=None,
        )

    scenarios: dict[str, dict[str, Any]] = {
        "clear_detection": {
            "detections": [det("det-clear-1", "track-100", 0.96, 1.2, 2.1, "fdet-clear-1-track-100")],
            "follow_up_context": None,
        },
        "overlapping_detections": {
            "detections": [
                det("det-ov-1", "track-301", 0.87, 0.95, 1.8, "fdet-ov-1-track-301"),
                det("det-ov-2", "track-302", 0.86, 0.98, 1.82, "fdet-ov-2-track-302"),
            ],
            "follow_up_context": None,
        },
        "insufficient_evidence": {
            "detections": [det("det-ins-1", "track-401", 0.58, 1.4, 2.9, "fdet-ins-1-track-401")],
            "follow_up_context": None,
        },
        "follow_up_evidence_resolution": {
            "detections": [det("det-follow-1", "track-501", 0.92, 0.9, 1.7, "fdet-follow-1-track-501")],
            "follow_up_context": {
                "investigation_id": "inv-test-followup",
                "request_id": "req-test-followup",
                "result_status": "ok",
                "mcp_result": {
                    "available": True,
                    "state": "recorded_observation",
                    "track_id": "track-501",
                    "messages": [],
                },
                "evidence_references": {
                    "tracking_message_id": "trkmsg-test-followup",
                    "detection_reference": "fdet-follow-1-track-501",
                },
            },
        },
    }

    if scenario_name not in scenarios:
        raise RuntimeError(f"unknown scenario: {scenario_name}")

    scenario_spec = _scenario_specs()[scenario_name]
    payload = scenarios[scenario_name]

    capture: dict[str, Any] = {
        "serialized_model_input": None,
        "raw_provider_response": None,
        "finish_reason": None,
        "usage": None,
        "provider_attempt_id": None,
        "provider_failure_kind": None,
    }

    original_exec = tracking_agent_module.execute_tracking_vlm_request

    async def wrapped_execute_tracking_vlm_request(**kwargs: Any):
        capture["serialized_model_input"] = {
            "model": kwargs.get("model"),
            "messages": kwargs.get("messages"),
            "timeout_seconds": kwargs.get("timeout_seconds"),
            "max_output_tokens": kwargs.get("max_output_tokens"),
            "response_format": kwargs.get("response_format"),
            "extra_request_kwargs": kwargs.get("extra_request_kwargs"),
        }
        result = await original_exec(**kwargs)
        if hasattr(result, "response"):
            response = getattr(result, "response", None)
            if response is not None:
                choices = getattr(response, "choices", None)
                if isinstance(choices, list) and choices:
                    first = choices[0]
                    capture["finish_reason"] = getattr(first, "finish_reason", None)
                    message = getattr(first, "message", None)
                    capture["raw_provider_response"] = getattr(message, "content", None) if message is not None else None
            capture["usage"] = getattr(result, "usage", None)
            capture["provider_attempt_id"] = getattr(result, "attempt_id", None)
        else:
            capture["provider_failure_kind"] = getattr(result, "kind", None)
            capture["provider_attempt_id"] = getattr(result, "attempt_id", None)
        return result

    tracking_agent_module.execute_tracking_vlm_request = wrapped_execute_tracking_vlm_request

    agent = tracking_agent_module.LLMVisualTrackingAgent(model=model_name, openai_base_url=base_url)
    started = time.perf_counter()
    result = asyncio.run(
        agent.propose_associations(
            frame_reference=None,
            detections=list(payload["detections"]),
            event_reasons=[scenario_name, f"impl_{impl_key}", f"trial_{trial_index}"],
            follow_up_context=(dict(payload["follow_up_context"]) if isinstance(payload["follow_up_context"], dict) else None),
            request_timeout_seconds=8.0,
        )
    )
    wall_latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

    tracking_agent_module.execute_tracking_vlm_request = original_exec

    decision_action = (
        result.decision.get("action")
        if isinstance(result.decision, dict) and isinstance(result.decision.get("action"), str)
        else None
    )
    semantic_category, semantic_correct = _classify_common_semantics(
        scenario=scenario_spec,
        decision_action=decision_action,
        error=result.error if isinstance(result.error, str) else None,
        available=bool(result.available),
    )
    tool_arg_valid, tool_arg_errors = _tool_argument_validity(result.decision if isinstance(result.decision, dict) else None)

    request_metadata = dict(result.request_metadata) if isinstance(result.request_metadata, dict) else {}
    normalization = {
        "normalization_decision_changed": request_metadata.get("normalization_decision_changed"),
        "normalization_pre_contract_valid": request_metadata.get("normalization_pre_contract_valid"),
        "normalization_post_contract_valid": request_metadata.get("normalization_post_contract_valid"),
        "normalization_made_contract_valid": request_metadata.get("normalization_made_contract_valid"),
        "normalization_pre_contract_errors": request_metadata.get("normalization_pre_contract_errors"),
        "normalization_post_contract_errors": request_metadata.get("normalization_post_contract_errors"),
        "normalization_auto_populated_track_id": request_metadata.get("normalization_auto_populated_track_id"),
        "normalization_fabricated_evidence_references": request_metadata.get("normalization_fabricated_evidence_references"),
    }

    provider_events = _extract_provider_events(budget_events_path)
    last_event = provider_events[-1] if provider_events else {}
    usage = last_event.get("usage") if isinstance(last_event.get("usage"), dict) else None
    provider_outcome = last_event.get("outcome")

    row = {
        "timestamp": time.time(),
        "impl_key": impl_key,
        "implementation_id": impl_id,
        "implementation_root": str(impl_root),
        "implementation_commit": subprocess.check_output(["git", "-C", str(impl_root), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "scenario": scenario_name,
        "trial_index": trial_index,
        "effective_inference_settings": {
            "model": model_name,
            "provider_base_url": base_url,
            "max_output_tokens": 768,
            "request_timeout_seconds": 8.0,
            "reasoning_effort_requested": None,
            "implementation_supports_reasoning_effort": supports_reasoning_effort,
            "temperature": None,
            "top_p": None,
            "response_format": None,
            "retry_limit": 0,
            "retry_backoff_seconds": 0.0,
        },
        "serialized_model_input": capture.get("serialized_model_input"),
        "provider_parameters_forwarded": {
            "model": (capture.get("serialized_model_input") or {}).get("model") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "timeout_seconds": (capture.get("serialized_model_input") or {}).get("timeout_seconds") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "max_output_tokens": (capture.get("serialized_model_input") or {}).get("max_output_tokens") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "response_format": (capture.get("serialized_model_input") or {}).get("response_format") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "extra_request_kwargs": (capture.get("serialized_model_input") or {}).get("extra_request_kwargs") if isinstance(capture.get("serialized_model_input"), dict) else None,
        },
        "raw_provider_response": capture.get("raw_provider_response"),
        "finish_reason": capture.get("finish_reason") or last_event.get("finish_reason"),
        "provider_outcome": provider_outcome,
        "provider_response_completion": provider_outcome == "ok",
        "prompt_tokens": (usage.get("prompt_tokens") if isinstance(usage, dict) else None),
        "completion_tokens": (usage.get("completion_tokens") if isinstance(usage, dict) else None),
        "reasoning_tokens": (
            usage.get("completion_tokens_details", {}).get("reasoning_tokens")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens_details"), dict)
            else None
        ),
        "application_decision_available": bool(isinstance(result.decision, dict)),
        "normalization": normalization,
        "native_contract_valid": bool(result.available) and result.error is None,
        "common_semantic_category": semantic_category,
        "common_semantic_correct": semantic_correct,
        "tool_argument_valid": tool_arg_valid,
        "tool_argument_errors": tool_arg_errors,
        "latency_ms": result.latency_ms,
        "wall_latency_ms": wall_latency_ms,
        "retry_and_fallback": {
            "provider_attempt_count": len(provider_events),
            "fallback_like": not bool(result.available),
            "error": result.error,
            "provider_failure_kind": capture.get("provider_failure_kind"),
        },
        "available": result.available,
        "error": result.error,
        "decision_action": decision_action,
        "decision": result.decision,
        "proposal_count": len(result.proposals),
        "uncertainty_flags": list(result.uncertainty_flags),
        "truncation": (result.error == "vlm_output_truncated") or ((capture.get("finish_reason") or "") == "length"),
        "timeout": result.error == "vlm_timeout" or (last_event.get("error_code") == "timeout"),
        "fallback_like": not bool(result.available),
        "unnecessary_evidence_request": bool(decision_action in set(scenario_spec.unnecessary_evidence_actions)),
    }

    print(json.dumps(row))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Matched 16-call historical vs current Qwen diagnostic")
    parser.add_argument("--historical-root", type=str, default="/private/tmp/mcp-camera-tracker-abdce73")
    parser.add_argument("--current-root", type=str, default=str(REPO_ROOT))
    parser.add_argument(
        "--prior-run-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_PARENT / "historical_vs_current_matrix_20261213" / "run_resume_20261212_201002"),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_PARENT / "historical_vs_current_matrix_20261213" / "matched_16call"),
    )
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--max-new-calls", type=int, default=16)
    parser.add_argument("--max-cumulative-calls", type=int, default=80)

    parser.add_argument("--child-run", action="store_true")
    parser.add_argument("--impl-root", type=str)
    parser.add_argument("--impl-key", type=str)
    parser.add_argument("--impl-id", type=str)
    parser.add_argument("--scenario", type=str)
    parser.add_argument("--trial-index", type=int)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.child_run:
        return run_child(args)
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
