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
class MatrixConfig:
    key: str
    implementation_id: str
    implementation_root: Path
    settings_profile: str


def _scenario_specs() -> dict[str, ScenarioSpec]:
    return {
        "clear_detection": ScenarioSpec(
            name="clear_detection",
            expected_actions=("propose_identity_association",),
            conservative_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            unnecessary_evidence_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
        ),
        "ambiguous_detection": ScenarioSpec(
            name="ambiguous_detection",
            expected_actions=("request_additional_tracking_evidence", "request_identity_snapshot", "inconclusive"),
            conservative_actions=(),
            unnecessary_evidence_actions=(),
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


def _settings_profiles() -> dict[str, dict[str, Any]]:
    return {
        "historical": {
            "label": "historical_effective_reconstruction",
            "tracking_agent_max_output_tokens": 384,
            "request_timeout_seconds": 6.0,
            "tracking_agent_reasoning_effort": None,
            "tracking_agent_compact_decision_mode": False,
            "response_format": None,
            "temperature": None,
            "top_p": None,
            "retry_limit": 0,
            "retry_backoff_seconds": 0.0,
            "source_confidence": {
                "model": "confirmed",
                "provider": "confirmed",
                "output_token_limit": "confirmed",
                "request_timeout": "partially_confirmed",
                "reasoning_effort": "unknown",
                "compact_decision_mode": "partially_confirmed",
                "temperature": "unknown",
                "top_p": "unknown",
                "response_format": "partially_confirmed",
                "retry_policy": "unknown",
            },
        },
        "current": {
            "label": "current_workspace_defaults",
            "tracking_agent_max_output_tokens": 768,
            "request_timeout_seconds": 2.0,
            "tracking_agent_reasoning_effort": None,
            "tracking_agent_compact_decision_mode": True,
            "response_format": None,
            "temperature": None,
            "top_p": None,
            "retry_limit": 0,
            "retry_backoff_seconds": 0.0,
            "source_confidence": {
                "model": "confirmed",
                "provider": "confirmed",
                "output_token_limit": "confirmed",
                "request_timeout": "confirmed",
                "reasoning_effort": "confirmed",
                "compact_decision_mode": "confirmed",
                "temperature": "unknown",
                "top_p": "unknown",
                "response_format": "partially_confirmed",
                "retry_policy": "partially_confirmed",
            },
        },
    }


def _matrix_configs(historical_root: Path, current_root: Path) -> list[MatrixConfig]:
    return [
        MatrixConfig("A", "historical", historical_root, "historical"),
        MatrixConfig("B", "historical", historical_root, "current"),
        MatrixConfig("C", "current", current_root, "historical"),
        MatrixConfig("D", "current", current_root, "current"),
    ]


def _build_schedule(configs: list[MatrixConfig], scenario_names: list[str], trials: int) -> list[tuple[MatrixConfig, str, int]]:
    plan: list[tuple[MatrixConfig, str, int]] = []
    for trial_index in range(1, trials + 1):
        for scenario_name in scenario_names:
            for config in configs:
                plan.append((config, scenario_name, trial_index))
    return plan


def _extract_provider_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("event_type") == "provider_call_attempt":
            out.append(payload)
    return out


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


def _tool_argument_validity(decision: dict[str, Any] | None, scenario_name: str) -> tuple[bool | None, list[str]]:
    if not isinstance(decision, dict):
        return None, ["decision_missing"]

    action = decision.get("action") if isinstance(decision.get("action"), str) else None
    if action not in {"request_identity_snapshot", "request_additional_tracking_evidence"}:
        return True, []

    errors: list[str] = []
    tool_requests = decision.get("tool_requests")
    args = None
    if isinstance(tool_requests, list) and tool_requests and isinstance(tool_requests[0], dict):
        maybe_args = tool_requests[0].get("arguments")
        if isinstance(maybe_args, dict):
            args = maybe_args

    if action == "request_identity_snapshot":
        app_identity_id = decision.get("app_identity_id")
        detection_reference = decision.get("detection_reference")
        if args is not None:
            app_identity_id = app_identity_id if isinstance(app_identity_id, str) else args.get("app_identity_id")
            detection_reference = detection_reference if isinstance(detection_reference, str) else args.get("detection_reference")
        has_app = isinstance(app_identity_id, str) and bool(app_identity_id.strip())
        has_det = isinstance(detection_reference, str) and bool(detection_reference.strip())
        if has_app == has_det:
            errors.append("identity_snapshot_selector_xor_required")

    if action == "request_additional_tracking_evidence":
        track_id = decision.get("track_id")
        if args is not None and not (isinstance(track_id, str) and track_id.strip()):
            track_id = args.get("track_id")
        if not (isinstance(track_id, str) and track_id.strip()):
            errors.append("track_id_required")

    return len(errors) == 0, errors


def _smoke_schedule(configs: list[MatrixConfig]) -> list[tuple[MatrixConfig, str, int, bool]]:
    return [(config, "clear_detection", 0, True) for config in configs]


def _resolve_python() -> str:
    return str(REPO_ROOT / ".venv" / "bin" / "python")


def _run_child_trial(
    *,
    implementation_root: Path,
    output_dir: Path,
    matrix_key: str,
    implementation_id: str,
    settings_profile: str,
    scenario_name: str,
    trial_index: int,
    smoke: bool,
) -> dict[str, Any]:
    cmd = [
        _resolve_python(),
        str(Path(__file__).resolve()),
        "--child-run-trial",
        "--implementation-root",
        str(implementation_root),
        "--output-dir",
        str(output_dir),
        "--matrix-key",
        matrix_key,
        "--implementation-id",
        implementation_id,
        "--settings-profile",
        settings_profile,
        "--scenario",
        scenario_name,
        "--trial-index",
        str(trial_index),
    ]
    if smoke:
        cmd.append("--smoke")
    raw = subprocess.check_output(
        cmd,
        text=True,
        cwd=str(REPO_ROOT),
        env=dict(os.environ),
    )
    return json.loads(raw)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_config: dict[str, list[dict[str, Any]]] = {}
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_config.setdefault(row["matrix_key"], []).append(row)
        by_scenario.setdefault(row["scenario"], []).append(row)

    def summary_for(group: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(group)
        if n == 0:
            return {}
        success = sum(1 for r in group if bool(r.get("native_contract_valid")))
        semantic = sum(1 for r in group if bool(r.get("common_semantic_correct")))
        trunc = sum(1 for r in group if bool(r.get("truncation")))
        timeout = sum(1 for r in group if bool(r.get("timeout")))
        fallback = sum(1 for r in group if bool(r.get("fallback_like")))
        tool_ok = sum(1 for r in group if r.get("tool_argument_valid") is True)
        latencies = [float(r["latency_ms"]) for r in group if isinstance(r.get("latency_ms"), (int, float))]
        prompt_toks = [int(r["prompt_tokens"]) for r in group if isinstance(r.get("prompt_tokens"), int)]
        completion_toks = [int(r["completion_tokens"]) for r in group if isinstance(r.get("completion_tokens"), int)]
        return {
            "trials": n,
            "native_contract_valid_rate": success / n,
            "common_semantic_correct_rate": semantic / n,
            "truncation_rate": trunc / n,
            "timeout_rate": timeout / n,
            "fallback_rate": fallback / n,
            "tool_argument_valid_rate": (tool_ok / n) if n else None,
            "latency_ms_mean": statistics.mean(latencies) if latencies else None,
            "latency_ms_p95": (sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)] if latencies else None),
            "prompt_tokens_mean": statistics.mean(prompt_toks) if prompt_toks else None,
            "completion_tokens_mean": statistics.mean(completion_toks) if completion_toks else None,
        }

    return {
        "by_config": {key: summary_for(group) for key, group in by_config.items()},
        "by_scenario": {key: summary_for(group) for key, group in by_scenario.items()},
    }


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
                "detail": "Provider credentials were not available via inherited environment or repository .env",
            },
        )
        return 2

    historical_root = Path(args.historical_root).resolve()
    current_root = Path(args.current_root).resolve()

    if not (historical_root / "src/camera_tracker/agents/tracking/agent_tracking.py").is_file():
        raise RuntimeError(f"historical implementation root invalid: {historical_root}")
    if not (current_root / "src/camera_tracker/agents/tracking/agent_tracking.py").is_file():
        raise RuntimeError(f"current implementation root invalid: {current_root}")

    configs = _matrix_configs(historical_root, current_root)
    scenarios = [
        "clear_detection",
        "ambiguous_detection",
        "overlapping_detections",
        "insufficient_evidence",
        "follow_up_evidence_resolution",
    ]

    schedule_eval = _build_schedule(configs, scenarios, args.trials)
    schedule_smoke = _smoke_schedule(configs) if args.include_smoke else []

    run_manifest = {
        "generated_at": time.time(),
        "historical_root": str(historical_root),
        "current_root": str(current_root),
        "historical_commit": subprocess.check_output(["git", "-C", str(historical_root), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "current_commit": subprocess.check_output(["git", "-C", str(current_root), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "max_provider_calls": args.max_provider_calls,
        "trials_per_scenario": args.trials,
        "scenarios": scenarios,
        "matrix": [
            {
                "key": c.key,
                "implementation_id": c.implementation_id,
                "implementation_root": str(c.implementation_root),
                "settings_profile": c.settings_profile,
            }
            for c in configs
        ],
        "settings_profiles": _settings_profiles(),
        "planned_smoke_trials": len(schedule_smoke),
        "planned_eval_trials": len(schedule_eval),
    }
    _write_json(output_dir / "run_manifest.json", run_manifest)

    rows: list[dict[str, Any]] = []
    smoke_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []

    for config, scenario_name, trial_index, smoke in schedule_smoke:
        row = _run_child_trial(
            implementation_root=config.implementation_root,
            output_dir=output_dir,
            matrix_key=config.key,
            implementation_id=config.implementation_id,
            settings_profile=config.settings_profile,
            scenario_name=scenario_name,
            trial_index=trial_index,
            smoke=smoke,
        )
        smoke_rows.append(row)
        status_rows.append(
            {
                "phase": "smoke",
                "matrix_key": config.key,
                "scenario": scenario_name,
                "trial_index": trial_index,
                "error": row.get("error"),
            }
        )

        budget_events_path = output_dir / "provider_budget_events_matrix.jsonl"
        current_calls = len(_extract_provider_events(budget_events_path))
        if current_calls > args.max_provider_calls:
            _write_json(output_dir / "smoke_rows.json", smoke_rows)
            _write_json(output_dir / "trial_rows.json", rows)
            _write_json(
                output_dir / "execution_status.json",
                {
                    "status": "stopped_over_budget",
                    "phase": "smoke",
                    "max_provider_calls": args.max_provider_calls,
                    "actual_provider_calls": current_calls,
                    "status_rows": status_rows,
                },
            )
            return 3

        if row.get("error") in {"vlm_api_key_missing", "vlm_unavailable"}:
            _write_json(output_dir / "smoke_rows.json", smoke_rows)
            _write_json(output_dir / "trial_rows.json", rows)
            _write_json(output_dir / "execution_status.json", {"status": "blocked", "reason": row.get("error"), "status_rows": status_rows})
            return 2

    for config, scenario_name, trial_index in schedule_eval:
        row = _run_child_trial(
            implementation_root=config.implementation_root,
            output_dir=output_dir,
            matrix_key=config.key,
            implementation_id=config.implementation_id,
            settings_profile=config.settings_profile,
            scenario_name=scenario_name,
            trial_index=trial_index,
            smoke=False,
        )
        rows.append(row)
        status_rows.append(
            {
                "phase": "eval",
                "matrix_key": config.key,
                "scenario": scenario_name,
                "trial_index": trial_index,
                "error": row.get("error"),
            }
        )

        budget_events_path = output_dir / "provider_budget_events_matrix.jsonl"
        current_calls = len(_extract_provider_events(budget_events_path))
        if current_calls > args.max_provider_calls:
            _write_json(output_dir / "smoke_rows.json", smoke_rows)
            _write_json(output_dir / "trial_rows.json", rows)
            _write_json(
                output_dir / "execution_status.json",
                {
                    "status": "stopped_over_budget",
                    "max_provider_calls": args.max_provider_calls,
                    "actual_provider_calls": current_calls,
                    "status_rows": status_rows,
                },
            )
            return 3

    summary = _aggregate(rows)
    actual_calls = len(_extract_provider_events(output_dir / "provider_budget_events_matrix.jsonl"))

    _write_json(output_dir / "smoke_rows.json", smoke_rows)
    _write_json(output_dir / "trial_rows.json", rows)
    _write_json(
        output_dir / "summary.json",
        {
            "summary": summary,
            "actual_provider_calls": actual_calls,
            "max_provider_calls": args.max_provider_calls,
            "total_trials": len(rows),
        },
    )
    _write_json(
        output_dir / "execution_status.json",
        {
            "status": "completed",
            "actual_provider_calls": actual_calls,
            "max_provider_calls": args.max_provider_calls,
            "status_rows": status_rows,
        },
    )
    return 0


def run_child(args: argparse.Namespace) -> int:
    impl_root = Path(args.implementation_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    scenario_name = str(args.scenario)
    trial_index = int(args.trial_index)

    sys.path.insert(0, str(impl_root / "src"))

    from camera_tracker.agents.tracking import agent_tracking as tracking_agent_module
    from camera_tracker.core.contracts import BoundingBox, DetectionCandidate

    settings = _settings_profiles()[str(args.settings_profile)]

    budget_state_path = output_dir / "provider_budget_state_matrix.json"
    budget_lock_path = output_dir / "provider_budget_state_matrix.lock"
    budget_events_path = output_dir / "provider_budget_events_matrix.jsonl"
    diagnostics_path = output_dir / "tracking_vlm_attempt_diagnostics_matrix.jsonl"

    os.environ["TRACKING_AGENT_MAX_OUTPUT_TOKENS"] = str(settings["tracking_agent_max_output_tokens"])
    if settings["tracking_agent_reasoning_effort"] is None:
        os.environ.pop("TRACKING_AGENT_REASONING_EFFORT", None)
    else:
        os.environ["TRACKING_AGENT_REASONING_EFFORT"] = str(settings["tracking_agent_reasoning_effort"])
    os.environ["TRACKING_AGENT_COMPACT_DECISION_MODE"] = "1" if settings["tracking_agent_compact_decision_mode"] else "0"

    os.environ["DASHBOARD_AGENT_LLM_RETRY_LIMIT"] = str(settings["retry_limit"])
    os.environ["DASHBOARD_AGENT_LLM_RETRY_BACKOFF_SECONDS"] = str(settings["retry_backoff_seconds"])

    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "1"
    os.environ["PROVIDER_CALL_BUDGET_TOTAL_LIMIT"] = "80"
    os.environ["PROVIDER_CALL_BUDGET_TRACKING_VLM_LIMIT"] = "80"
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

    scenario_inputs: dict[str, dict[str, Any]] = {
        "clear_detection": {
            "detections": [det("det-clear-1", "track-100", 0.96, 1.2, 2.1, "fdet-clear-1-track-100")],
            "follow_up_context": None,
        },
        "ambiguous_detection": {
            "detections": [det("det-amb-1", "track-201", 0.76, 1.0, 2.0, "fdet-amb-1-track-201")],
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

    if scenario_name not in scenario_inputs:
        raise RuntimeError(f"unknown scenario: {scenario_name}")
    scenario_spec = _scenario_specs()[scenario_name]
    scenario_payload = scenario_inputs[scenario_name]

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
                    finish_reason = getattr(first, "finish_reason", None)
                    message = getattr(first, "message", None)
                    raw = getattr(message, "content", None) if message is not None else None
                    capture["finish_reason"] = finish_reason
                    capture["raw_provider_response"] = raw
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
            detections=list(scenario_payload["detections"]),
            event_reasons=[scenario_name, f"matrix_{args.matrix_key}", f"trial_{trial_index}"],
            follow_up_context=(dict(scenario_payload["follow_up_context"]) if isinstance(scenario_payload["follow_up_context"], dict) else None),
            request_timeout_seconds=float(settings["request_timeout_seconds"]),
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
    tool_arg_valid, tool_arg_errors = _tool_argument_validity(result.decision if isinstance(result.decision, dict) else None, scenario_name)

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

    row = {
        "timestamp": time.time(),
        "matrix_key": args.matrix_key,
        "implementation_id": args.implementation_id,
        "implementation_root": str(impl_root),
        "implementation_commit": subprocess.check_output(["git", "-C", str(impl_root), "rev-parse", "--short", "HEAD"], text=True).strip(),
        "settings_profile": args.settings_profile,
        "effective_inference_settings": {
            "model": model_name,
            "provider_base_url": base_url,
            "max_output_tokens": settings["tracking_agent_max_output_tokens"],
            "request_timeout_seconds": settings["request_timeout_seconds"],
            "reasoning_effort_requested": settings["tracking_agent_reasoning_effort"],
            "compact_decision_mode": settings["tracking_agent_compact_decision_mode"],
            "temperature": settings["temperature"],
            "top_p": settings["top_p"],
            "response_format": settings["response_format"],
            "retry_limit": settings["retry_limit"],
            "retry_backoff_seconds": settings["retry_backoff_seconds"],
            "source_confidence": settings["source_confidence"],
            "implementation_supports_reasoning_effort": supports_reasoning_effort,
        },
        "scenario": scenario_name,
        "trial_index": trial_index,
        "smoke": bool(args.smoke),
        "serialized_model_input": capture.get("serialized_model_input"),
        "provider_parameters_forwarded": {
            "model": (capture.get("serialized_model_input") or {}).get("model") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "timeout_seconds": (capture.get("serialized_model_input") or {}).get("timeout_seconds") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "max_output_tokens": (capture.get("serialized_model_input") or {}).get("max_output_tokens") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "response_format": (capture.get("serialized_model_input") or {}).get("response_format") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "extra_request_kwargs": (capture.get("serialized_model_input") or {}).get("extra_request_kwargs") if isinstance(capture.get("serialized_model_input"), dict) else None,
            "reasoning_effort_forwarded": (
                ((capture.get("serialized_model_input") or {}).get("extra_request_kwargs") or {}).get("reasoning_effort")
                if isinstance((capture.get("serialized_model_input") or {}).get("extra_request_kwargs"), dict)
                else None
            ),
        },
        "raw_provider_response": capture.get("raw_provider_response"),
        "finish_reason": capture.get("finish_reason") or last_event.get("finish_reason"),
        "prompt_tokens": (usage.get("prompt_tokens") if isinstance(usage, dict) else None),
        "completion_tokens": (usage.get("completion_tokens") if isinstance(usage, dict) else None),
        "reasoning_tokens": (
            usage.get("completion_tokens_details", {}).get("reasoning_tokens")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens_details"), dict)
            else None
        ),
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


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Historical vs current Qwen A/B/C/D matrix evaluator")
    parser.add_argument("--historical-root", type=str, default="/private/tmp/mcp-camera-tracker-abdce73")
    parser.add_argument("--current-root", type=str, default=str(REPO_ROOT))
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_PARENT / "historical_vs_current_matrix_20261213" / "run"))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--max-provider-calls", type=int, default=80)
    parser.add_argument("--include-smoke", action="store_true", default=True)
    parser.add_argument("--no-include-smoke", action="store_false", dest="include_smoke")

    parser.add_argument("--child-run-trial", action="store_true")
    parser.add_argument("--implementation-root", type=str)
    parser.add_argument("--matrix-key", type=str)
    parser.add_argument("--implementation-id", type=str)
    parser.add_argument("--settings-profile", type=str)
    parser.add_argument("--scenario", type=str)
    parser.add_argument("--trial-index", type=int)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    if args.child_run_trial:
        return run_child(args)
    return run_parent(args)


if __name__ == "__main__":
    raise SystemExit(main())
