from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import main
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.orchestration.coordinator import AgentCoordinator
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.dashboard import tracking_loop
from camera_tracker.agents.orchestration.runtime.tracking_decision_ipc import TrackingDecisionIpcTransport
from camera_tracker.agents.tracking.agent_tracking import AsyncVisualTrackingRuntime, LLMVisualTrackingAgent


DEADLINES_SECONDS = [1.0, 3.0, 5.0, 8.0, 10.0]
LATENCY_FIXTURES_SECONDS = [0.8, 1.2, 2.9, 3.1, 4.9, 5.1, 7.9, 8.1, 9.9, 10.1]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "experiments"


@dataclass(frozen=True)
class ProvisionalAcceptanceCriteria:
    min_valid_completion_rate_gain_vs_1s: float = 0.10
    max_stale_rejection_rate: float = 0.15
    max_follow_up_terminalization_rate: float = 0.30
    max_busy_ratio_increase_vs_1s: float = 0.20
    max_synthetic_camera_loop_mean_ms_increase_vs_1s: float = 8.0
    max_invalid_rate_submitted: float = 0.45


@dataclass(frozen=True)
class ProviderCase:
    name: str
    latency_seconds: float
    payload_kind: str
    non_cooperative_on_cancel: bool = False
    post_cancel_background_seconds: float = 0.2


@dataclass(frozen=True)
class TriggerEvent:
    trigger_id: str
    scenario: str
    at_offset_seconds: float
    event_reasons: tuple[str, ...]
    allow_one_retry: bool = False
    retry_delay_seconds: float = 0.75
    is_priority: bool = False


def _ts() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return float(values[0])
    ordered = sorted(values)
    rank = max(0.0, min(1.0, percentile / 100.0)) * (len(ordered) - 1)
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return float(ordered[lower])
    ratio = rank - lower
    return float(ordered[lower] + (ordered[upper] - ordered[lower]) * ratio)


def _mean(values: list[float]) -> float | None:
    return float(statistics.mean(values)) if values else None


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _build_detection(index: int, now: float) -> DetectionCandidate:
    detection_id = f"det-{index}"
    return DetectionCandidate(
        detection_id=detection_id,
        timestamp=now,
        yolo_track_id=f"track-{index}",
        label="person",
        detection_confidence=0.92,
        pixel_bbox=BoundingBox(x1=10.0, y1=20.0, x2=70.0, y2=120.0),
        pixel_center_x=40.0,
        pixel_center_y=120.0,
        relative_depth=0.4,
        ground_x=1.0 + index,
        ground_z=2.0,
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        motion_history=[],
    )


class SyntheticCompletions:
    def __init__(self, cases: list[ProviderCase]) -> None:
        if not cases:
            raise ValueError("cases must not be empty")
        self._cases = list(cases)
        self._cursor = 0
        self.call_count = 0
        self.timeout_cancel_count = 0
        self.background_completion_count = 0
        self.active_calls = 0
        self.max_active_calls = 0
        self.case_history: list[dict[str, Any]] = []

    async def create(self, **kwargs):
        case = self._cases[self._cursor % len(self._cases)]
        self._cursor += 1
        self.call_count += 1
        self.active_calls += 1
        self.max_active_calls = max(self.max_active_calls, self.active_calls)
        started = time.time()
        try:
            try:
                await asyncio.sleep(case.latency_seconds)
            except asyncio.CancelledError:
                self.timeout_cancel_count += 1
                if case.non_cooperative_on_cancel:
                    asyncio.create_task(self._finish_background_work(case))
                raise

            payload_text = self._build_payload_text(case)

            class _Message:
                content = payload_text

            class _Choice:
                message = _Message()
                finish_reason = "stop"

            usage = {
                "prompt_tokens": 1200,
                "completion_tokens": 220,
                "total_tokens": 1420,
            }
            self.case_history.append(
                {
                    "name": case.name,
                    "payload_kind": case.payload_kind,
                    "latency_seconds": case.latency_seconds,
                    "cancelled": False,
                    "duration_seconds": time.time() - started,
                }
            )
            return SimpleNamespace(choices=[_Choice()], usage=usage)
        finally:
            self.active_calls = max(0, self.active_calls - 1)

    async def _finish_background_work(self, case: ProviderCase) -> None:
        await asyncio.sleep(max(0.0, float(case.post_cancel_background_seconds)))
        self.background_completion_count += 1

    @staticmethod
    def _build_payload_text(case: ProviderCase) -> str:
        if case.payload_kind == "valid":
            return json.dumps(
                {
                    "proposals": [
                        {
                            "detection_id": "det-0",
                            "proposed_track_id": "track-0",
                            "association_confidence": 0.85,
                            "occlusion_likelihood": 0.2,
                            "id_switch_risk": 0.1,
                            "depth_conflict_flag": False,
                            "position_conflict_flag": False,
                            "uncertainties": [],
                            "supporting_evidence": ["motion_consistency"],
                            "detection_reference": None,
                            "proposed_app_identity_id": None,
                            "rejected_app_identity_ids": [],
                            "identity_evidence_refs": [],
                            "identity_snapshot_generation": None,
                            "identity_snapshot_version": None,
                            "identity_resolution_status": None,
                        }
                    ],
                    "uncertainty_flags": [],
                    "supporting_evidence": ["motion_consistency"],
                    "decision": {
                        "action": "propose_identity_association",
                        "investigation_id": "inv-synth",
                        "correlation_id": "corr-synth",
                        "reason": "synth_valid",
                        "uncertainty": [],
                        "evidence_references": {
                            "frame_reference": "frame://synthetic",
                            "detection_reference": "detection://synthetic",
                            "tracking_message_id": "trkmsg://synthetic",
                        },
                        "provenance": {
                            "source": "synthetic",
                            "strategy": "deterministic",
                            "confidence_note": "test_only",
                        },
                        "snapshot_constraints": {
                            "min_source_generation": None,
                            "min_source_version": None,
                        },
                        "tool_requests": None,
                    },
                }
            )

        if case.payload_kind == "schema_invalid":
            return json.dumps(
                {
                    "proposals": [{"proposed_track_id": "missing_detection_id"}],
                    "uncertainty_flags": [],
                    "supporting_evidence": [],
                }
            )

        if case.payload_kind == "invalid_json":
            return "{ not valid json"

        return json.dumps({"proposals": [], "uncertainty_flags": ["unknown_kind"], "supporting_evidence": []})


class SyntheticClient:
    def __init__(self, completions: SyntheticCompletions) -> None:
        self.chat = SimpleNamespace(completions=completions)

    async def aclose(self) -> None:
        return None


class MockSession:
    def __init__(self, tool_sleep_seconds: float = 0.05) -> None:
        self._tool_sleep_seconds = max(0.0, float(tool_sleep_seconds))
        self.call_count = 0

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        self.call_count += 1
        await asyncio.sleep(self._tool_sleep_seconds)
        if tool_name == "get_identity_snapshot":
            payload = {
                "available": True,
                "state": "fresh",
                "stale_snapshot": False,
                "compatibility": {"compatible": True},
                "source_generation": 1,
                "source_version": 1,
            }
        else:
            payload = {
                "available": True,
                "messages": [{"message_id": "m-synth"}],
            }
        return SimpleNamespace(content=[SimpleNamespace(json=payload)])


def _build_provider_case_sequence() -> list[ProviderCase]:
    base = []
    for latency in LATENCY_FIXTURES_SECONDS:
        name = f"latency_{latency:.1f}"
        if abs(latency - 2.9) < 1e-6:
            base.append(ProviderCase(name=name, latency_seconds=latency, payload_kind="invalid_json"))
        elif abs(latency - 4.9) < 1e-6:
            base.append(ProviderCase(name=name, latency_seconds=latency, payload_kind="schema_invalid"))
        elif abs(latency - 10.1) < 1e-6:
            base.append(
                ProviderCase(
                    name=name,
                    latency_seconds=latency,
                    payload_kind="valid",
                    non_cooperative_on_cancel=True,
                    post_cancel_background_seconds=0.6,
                )
            )
        else:
            base.append(ProviderCase(name=name, latency_seconds=latency, payload_kind="valid"))

    qwen_like = [
        ProviderCase(name="qwen_like_1", latency_seconds=4.2, payload_kind="valid"),
        ProviderCase(name="qwen_like_2", latency_seconds=4.4, payload_kind="valid"),
        ProviderCase(name="qwen_like_3", latency_seconds=3.9, payload_kind="valid"),
        ProviderCase(name="qwen_like_4", latency_seconds=4.8, payload_kind="valid"),
    ]
    return [*base, *qwen_like]


def _build_trigger_events() -> list[TriggerEvent]:
    events: list[TriggerEvent] = []
    offset = 0.0

    events.append(
        TriggerEvent(
            trigger_id="isolated-1",
            scenario="isolated_investigation",
            at_offset_seconds=offset,
            event_reasons=("new_tracking_candidate",),
        )
    )
    offset += 0.4

    for index in range(8):
        events.append(
            TriggerEvent(
                trigger_id=f"moderate-{index+1}",
                scenario="repeated_moderate",
                at_offset_seconds=offset,
                event_reasons=("periodic_visual_continuity_check",),
                allow_one_retry=True,
                retry_delay_seconds=0.8,
            )
        )
        offset += 0.7

    for index in range(12):
        events.append(
            TriggerEvent(
                trigger_id=f"burst-{index+1}",
                scenario="burst_triggers",
                at_offset_seconds=offset,
                event_reasons=("periodic_visual_continuity_check",),
                allow_one_retry=True,
                retry_delay_seconds=0.9,
            )
        )
        offset += 0.05

    events.append(
        TriggerEvent(
            trigger_id="priority-anchor",
            scenario="priority_during_active",
            at_offset_seconds=offset,
            event_reasons=("periodic_visual_continuity_check",),
        )
    )
    events.append(
        TriggerEvent(
            trigger_id="priority-1",
            scenario="priority_during_active",
            at_offset_seconds=offset + 0.10,
            event_reasons=("possible_id_switch",),
            allow_one_retry=True,
            retry_delay_seconds=0.5,
            is_priority=True,
        )
    )
    events.append(
        TriggerEvent(
            trigger_id="priority-2",
            scenario="priority_during_active",
            at_offset_seconds=offset + 0.20,
            event_reasons=("potential_reassociation_candidate",),
            allow_one_retry=True,
            retry_delay_seconds=0.5,
            is_priority=True,
        )
    )
    offset += 0.9

    for index in range(4):
        events.append(
            TriggerEvent(
                trigger_id=f"followup-{index+1}",
                scenario="follow_up_investigations",
                at_offset_seconds=offset,
                event_reasons=("tracking_decision_follow_up",),
                allow_one_retry=True,
                retry_delay_seconds=0.6,
                is_priority=True,
            )
        )
        offset += 0.25

    return events


async def _poll_observation(runtime: AsyncVisualTrackingRuntime, timeout_seconds: float = 0.0):
    if timeout_seconds <= 0:
        return runtime.poll_latest_observation()

    deadline = time.time() + timeout_seconds
    while time.time() <= deadline:
        observation = runtime.poll_latest_observation()
        if observation is not None:
            return observation
        await asyncio.sleep(0.01)
    return None


def _classify_observation(observation: Any) -> dict[str, Any]:
    uncertainties = list(getattr(observation, "uncertainties", []) or [])
    updates = getattr(observation, "updates", None)
    available = bool(isinstance(updates, list))
    is_timeout = "vlm_timeout" in uncertainties
    schema_complete = "schema_complete_response" in uncertainties
    invalid_markers = {
        "vlm_invalid_json_response",
        "schema_incomplete_response",
        "schema_invalid_response",
        "vlm_output_truncated",
    }
    invalid = any(item in invalid_markers for item in uncertainties)
    has_provider_error = any(isinstance(item, str) and item.startswith("vlm_") for item in uncertainties)
    valid_functional = available and (not is_timeout) and (not invalid) and (not has_provider_error)
    return {
        "available": available,
        "timeout": is_timeout,
        "schema_complete": schema_complete,
        "invalid": invalid,
        "valid_functional": valid_functional,
    }


async def _run_runtime_deadline_case(
    *,
    deadline_seconds: float,
    cases: list[ProviderCase],
) -> dict[str, Any]:
    completions = SyntheticCompletions(cases)
    client = SyntheticClient(completions)
    agent = LLMVisualTrackingAgent(model="qwen-3.8-27b", client=client)
    runtime = AsyncVisualTrackingRuntime(
        coordinator=AgentCoordinator(),
        agent=agent,
        min_invoke_interval_seconds=0.5,
    )

    events = _build_trigger_events()
    events = sorted(events, key=lambda item: item.at_offset_seconds)
    pending_event_by_id: dict[str, dict[str, Any]] = {}
    submitted_queue: list[dict[str, Any]] = []
    completed_rows: list[dict[str, Any]] = []
    deferred_event_ids: set[str] = set()
    retry_queue: list[tuple[float, TriggerEvent, int]] = []
    priority_arrival: dict[str, float] = {}
    priority_submit_latency_seconds: list[float] = []
    poll_count = 0

    eligible = 0
    submitted = 0
    skipped_busy = 0
    skipped_throttle = 0

    busy_samples = 0
    busy_true_samples = 0
    synthetic_camera_loop_iterations = 0
    synthetic_camera_iteration_ms: list[float] = []
    synthetic_dashboard_polls = 0

    stop_sampling = False

    async def sample_runtime_state() -> None:
        nonlocal busy_samples, busy_true_samples
        while not stop_sampling:
            busy = runtime.is_busy()
            busy_samples += 1
            if busy:
                busy_true_samples += 1
            await asyncio.sleep(0.02)

    async def sample_synthetic_camera_loop() -> None:
        nonlocal synthetic_camera_loop_iterations
        while not stop_sampling:
            started = time.perf_counter()
            await asyncio.sleep(0.02)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            synthetic_camera_loop_iterations += 1
            synthetic_camera_iteration_ms.append(elapsed_ms)

    async def sample_dashboard_update_tick() -> None:
        nonlocal synthetic_dashboard_polls
        while not stop_sampling:
            synthetic_dashboard_polls += 1
            await asyncio.sleep(0.05)

    async def drain_observations() -> None:
        nonlocal poll_count
        while True:
            observation = await _poll_observation(runtime, timeout_seconds=0.0)
            poll_count += 1
            if observation is None:
                return
            if not submitted_queue:
                continue
            row = submitted_queue.pop(0)
            classified = _classify_observation(observation)
            applied_at = time.time()
            result_age = max(0.0, applied_at - float(getattr(observation, "timestamp", applied_at)))
            completed_rows.append(
                {
                    **row,
                    "classified": classified,
                    "uncertainties": list(getattr(observation, "uncertainties", []) or []),
                    "observation_latency_ms": _coerce_float(getattr(observation, "proposal_latency_ms", None)),
                    "result_age_seconds": result_age,
                    "applied_at": applied_at,
                }
            )

    async def attempt_submit(event: TriggerEvent, attempt_index: int) -> None:
        nonlocal eligible, submitted, skipped_busy, skipped_throttle
        now = time.time()
        eligible += 1
        if event.is_priority and event.trigger_id not in priority_arrival:
            priority_arrival[event.trigger_id] = now

        detection = _build_detection(index=len(submitted_queue) + len(completed_rows) + 1, now=now)
        busy_before = runtime.is_busy()
        did_submit = runtime.submit_if_needed(
            now=now,
            frame_reference="data:image/jpeg;base64,synth",
            detections=[detection],
            event_reasons=list(event.event_reasons),
            request_timeout_seconds=float(deadline_seconds),
        )
        if did_submit:
            submitted += 1
            submitted_record = {
                "trigger_id": event.trigger_id,
                "scenario": event.scenario,
                "submit_time": now,
                "attempt_index": attempt_index,
                "event_reasons": list(event.event_reasons),
                "is_priority": event.is_priority,
            }
            submitted_queue.append(submitted_record)
            pending_event_by_id[event.trigger_id] = submitted_record
            if event.is_priority and event.trigger_id in priority_arrival:
                priority_submit_latency_seconds.append(now - priority_arrival[event.trigger_id])
            return

        if busy_before:
            skipped_busy += 1
        else:
            skipped_throttle += 1

        if event.allow_one_retry and attempt_index == 0:
            deferred_event_ids.add(event.trigger_id)
            retry_queue.append((time.time() + max(0.01, event.retry_delay_seconds), event, attempt_index + 1))

    sampler_tasks = [
        asyncio.create_task(sample_runtime_state()),
        asyncio.create_task(sample_synthetic_camera_loop()),
        asyncio.create_task(sample_dashboard_update_tick()),
    ]

    started = time.time()
    try:
        event_index = 0
        while event_index < len(events) or retry_queue:
            await drain_observations()

            elapsed = time.time() - started
            while event_index < len(events) and events[event_index].at_offset_seconds <= elapsed:
                await attempt_submit(events[event_index], attempt_index=0)
                event_index += 1

            ready_retries = [item for item in retry_queue if item[0] <= time.time()]
            retry_queue = [item for item in retry_queue if item[0] > time.time()]
            for _, retry_event, retry_attempt in ready_retries:
                await attempt_submit(retry_event, attempt_index=retry_attempt)

            await asyncio.sleep(0.01)

        grace_deadline = time.time() + max(2.0, float(deadline_seconds) + 1.0)
        while (runtime.is_busy() or submitted_queue) and time.time() < grace_deadline:
            await drain_observations()
            await asyncio.sleep(0.01)

        await drain_observations()
    finally:
        stop_sampling = True
        for task in sampler_tasks:
            task.cancel()
        for task in sampler_tasks:
            try:
                await task
            except BaseException:
                pass
        runtime.shutdown()

    valid_completed = 0
    invalid_responses = 0
    provider_timeouts = 0
    stale_result_rejections = 0
    latencies_ms: list[float] = []
    result_ages_seconds: list[float] = []

    for row in completed_rows:
        classified = row["classified"]
        if classified["valid_functional"]:
            valid_completed += 1
        if classified["invalid"]:
            invalid_responses += 1
        if classified["timeout"]:
            provider_timeouts += 1
        if isinstance(row.get("observation_latency_ms"), (int, float)):
            latencies_ms.append(float(row["observation_latency_ms"]))
        if isinstance(row.get("result_age_seconds"), (int, float)):
            result_ages_seconds.append(float(row["result_age_seconds"]))
        if classified["timeout"] and row.get("is_priority"):
            stale_result_rejections += 1

    valid_rate_submitted = (valid_completed / submitted) if submitted else 0.0
    valid_rate_eligible = (valid_completed / eligible) if eligible else 0.0
    stale_result_rejection_rate = (provider_timeouts / submitted) if submitted else 0.0

    return {
        "deadline_seconds": deadline_seconds,
        "grace_period_seconds": max(5.0, float(deadline_seconds) * 2.0),
        "eligible_triggers": eligible,
        "submitted_investigations": submitted,
        "valid_completed_investigations": valid_completed,
        "invalid_responses": invalid_responses,
        "provider_timeouts": provider_timeouts,
        "skipped_busy": skipped_busy,
        "skipped_throttle": skipped_throttle,
        "deferred_or_rediscovered": len(deferred_event_ids),
        "priority_submission_latency_mean_seconds": _mean(priority_submit_latency_seconds),
        "priority_submission_latency_p95_seconds": _percentile(priority_submit_latency_seconds, 95),
        "investigation_throughput_per_second": (submitted / max(0.001, time.time() - started)),
        "runtime_busy_ratio": (busy_true_samples / busy_samples) if busy_samples else 0.0,
        "investigation_latency_mean_ms": _mean(latencies_ms),
        "investigation_latency_p95_ms": _percentile(latencies_ms, 95),
        "result_age_at_application_mean_seconds": _mean(result_ages_seconds),
        "result_age_at_application_p95_seconds": _percentile(result_ages_seconds, 95),
        "stale_result_rejection_rate": stale_result_rejection_rate,
        "follow_up_terminalization_rate": None,
        "synthetic_camera_loop_iteration_frequency_hz": (
            synthetic_camera_loop_iterations / max(0.001, time.time() - started)
        ),
        "synthetic_camera_loop_iteration_mean_ms": _mean(synthetic_camera_iteration_ms),
        "synthetic_camera_loop_iteration_p95_ms": _percentile(synthetic_camera_iteration_ms, 95),
        "dashboard_update_frequency_hz": (synthetic_dashboard_polls / max(0.001, time.time() - started)),
        "ipc_discovery_latency_mean_seconds": None,
        "ipc_execution_latency_mean_seconds": None,
        "ipc_discovery_latency_p95_seconds": None,
        "ipc_execution_latency_p95_seconds": None,
        "cpu_user_seconds": None,
        "memory_rss_bytes": None,
        "valid_completion_rate_submitted": valid_rate_submitted,
        "valid_completion_rate_eligible": valid_rate_eligible,
        "cancelled_call_count": completions.timeout_cancel_count,
        "non_cooperative_background_completion_count": completions.background_completion_count,
        "provider_case_history": list(completions.case_history),
        "completed_rows_count": len(completed_rows),
        "poll_count": poll_count,
    }


def _follow_up_timeout_probe(deadline_seconds: float) -> dict[str, Any]:
    state = SharedDashboardState()
    grace = max(5.0, float(deadline_seconds) * 2.0)
    base_now = 1000.0
    horizon_seconds = 6.0

    terminalized = 0
    stale_rejected = 0
    total = 6
    for index in range(total):
        investigation_id = f"inv-followup-{index+1}"
        state.tracking_decision_investigations[investigation_id] = {
            "investigation_id": investigation_id,
            "request_id": f"req-{index+1}",
            "tool_name": "get_track_evidence_history",
            "correlation_id": f"corr-{index+1}",
            "result_status": "ok" if index % 2 == 0 else None,
            "result_payload": {"available": True} if index % 2 == 0 else None,
            "terminal": False,
            "follow_up_completed": False,
            "updated_at": base_now,
            "initial_decision": {
                "action": "request_additional_tracking_evidence",
                "investigation_id": investigation_id,
                "tool_requests": [
                    {
                        "request_id": f"req-{index+1}",
                        "tool_name": "get_track_evidence_history",
                        "arguments": {"track_id": "track-1"},
                    }
                ],
            },
            "evidence_references": {
                "frame_reference": "frame://synthetic",
                "detection_reference": "detection://synthetic",
                "tracking_message_id": "trkmsg://synthetic",
            },
            "result_key": f"rk-{index+1}",
        }

    original_grace = tracking_loop.FOLLOW_UP_TIMEOUT_GRACE_SECONDS
    tracking_loop.FOLLOW_UP_TIMEOUT_GRACE_SECONDS = grace
    try:
        tracking_loop._enforce_investigation_follow_up_timeout_locked(
            state,
            now=base_now + horizon_seconds,
        )
    finally:
        tracking_loop.FOLLOW_UP_TIMEOUT_GRACE_SECONDS = original_grace

    for item in state.tracking_decision_investigations.values():
        if bool(item.get("terminal", False)):
            terminalized += 1
        decision = item.get("final_decision")
        reason = decision.get("reason") if isinstance(decision, dict) else None
        if reason in {"mcp_result_timeout", "follow_up_timeout"}:
            stale_rejected += 1

    pending_after_horizon = total - terminalized

    return {
        "total_follow_ups": total,
        "terminalized": terminalized,
        "follow_up_terminalization_rate": (terminalized / total) if total else 0.0,
        "stale_timeout_terminalizations": stale_rejected,
        "stale_timeout_rate": (stale_rejected / total) if total else 0.0,
        "pending_after_horizon": pending_after_horizon,
        "pending_after_horizon_rate": (pending_after_horizon / total) if total else 0.0,
        "horizon_seconds": horizon_seconds,
        "grace_period_seconds": grace,
    }


async def _run_ipc_probe(
    *,
    deadline_seconds: float,
    run_dir: Path,
    request_count: int = 20,
) -> dict[str, Any]:
    ipc_dir = run_dir / f"ipc_deadline_{int(deadline_seconds)}"
    ipc_dir.mkdir(parents=True, exist_ok=True)

    ttl = 45.0
    max_requests_per_cycle = main._resolve_tracking_decision_ipc_max_requests_per_cycle(32)
    tool_timeout_seconds = main._resolve_tracking_decision_ipc_tool_timeout_seconds(1.5)
    interval_seconds = main._resolve_tracking_decision_ipc_interval_seconds(0.50)

    transport_dashboard = TrackingDecisionIpcTransport(
        requests_path=ipc_dir / "tracking_decision_tool_requests.jsonl",
        results_path=ipc_dir / "tracking_decision_tool_results.jsonl",
        request_index_path=ipc_dir / "latest_tracking_decision_request_index.json",
        result_index_path=ipc_dir / "latest_tracking_decision_result_index.json",
        request_ttl_seconds=ttl,
        max_dashboard_results_per_poll=8,
        writer_role="dashboard",
    )
    transport_orch = TrackingDecisionIpcTransport(
        requests_path=ipc_dir / "tracking_decision_tool_requests.jsonl",
        results_path=ipc_dir / "tracking_decision_tool_results.jsonl",
        request_index_path=ipc_dir / "latest_tracking_decision_request_index.json",
        result_index_path=ipc_dir / "latest_tracking_decision_result_index.json",
        request_ttl_seconds=ttl,
        max_dashboard_results_per_poll=8,
        writer_role="orchestration",
    )

    request_created_at_by_id: dict[str, float] = {}
    for index in range(request_count):
        request_id = f"ipc-req-{index+1}"
        created_at = time.time()
        request_created_at_by_id[request_id] = created_at
        transport_dashboard.dashboard_submit_decision_request(
            decision={
                "action": "request_additional_tracking_evidence",
                "investigation_id": f"ipc-inv-{index+1}",
                "correlation_id": f"ipc-corr-{index+1}",
                "tool_requests": [
                    {
                        "request_id": request_id,
                        "tool_name": "get_track_evidence_history",
                        "arguments": {"track_id": "track-1"},
                    }
                ],
            },
            llm_correlation_id=f"ipc-llm-{index+1}",
            now_timestamp=created_at,
        )

    session = MockSession(tool_sleep_seconds=0.04)
    cycle_count = 0
    while True:
        cycle_count += 1
        summary = await main._run_tracking_decision_ipc_mcp_cycle(
            session=session,
            transport=transport_orch,
            max_requests_per_cycle=max_requests_per_cycle,
            tool_timeout_seconds=tool_timeout_seconds,
        )
        pending_count = int(summary.get("pending_count", 0))
        if pending_count <= 0:
            break
        await asyncio.sleep(interval_seconds)

    poll = transport_dashboard.dashboard_poll_results(now_timestamp=time.time())
    rows = poll.get("results") if isinstance(poll, dict) else []
    if not isinstance(rows, list):
        rows = []

    discovery_latencies: list[float] = []
    exec_latencies: list[float] = []
    for item in rows:
        if not isinstance(item, dict):
            continue
        request_id = item.get("request_id") if isinstance(item.get("request_id"), str) else None
        created_at = request_created_at_by_id.get(request_id) if request_id is not None else None
        payload = item.get("result_payload") if isinstance(item.get("result_payload"), dict) else {}
        started_at = _coerce_float(payload.get("started_at"))
        finished_at = _coerce_float(payload.get("finished_at"))
        if created_at is not None and started_at is not None and started_at >= created_at:
            discovery_latencies.append(started_at - created_at)
        if started_at is not None and finished_at is not None and finished_at >= started_at:
            exec_latencies.append(finished_at - started_at)

    return {
        "request_ttl_seconds": ttl,
        "max_requests_per_cycle": max_requests_per_cycle,
        "tool_timeout_seconds": tool_timeout_seconds,
        "decision_ipc_interval_seconds": interval_seconds,
        "completed_results": len(rows),
        "cycle_count": cycle_count,
        "discovery_latency_mean_seconds": _mean(discovery_latencies),
        "discovery_latency_p95_seconds": _percentile(discovery_latencies, 95),
        "execution_latency_mean_seconds": _mean(exec_latencies),
        "execution_latency_p95_seconds": _percentile(exec_latencies, 95),
    }


def _feature_flag_snapshot() -> dict[str, Any]:
    return {
        "production_defaults": {
            "tracking_model_default": "qwen-3.8-27b",
            "tracking_agent_request_timeout_seconds_default": 1.0,
            "tracking_decision_ipc_enabled_default": False,
            "tracking_skill_enabled_default": False,
            "tracking_response_contract_skill_enabled_default": False,
            "identity_registry_enabled_default": False,
            "tracking_model_depth_enabled_default": False,
            "decision_ipc_interval_seconds_default": 0.50,
            "decision_ipc_max_requests_per_cycle_default": 32,
            "decision_ipc_tool_timeout_seconds_default": 1.5,
            "decision_ipc_request_ttl_seconds_default": 45.0,
        },
        "harness_effective": {
            "tracking_model": "qwen-3.8-27b",
            "provider_call_budget_enabled": False,
            "tracking_skill_enabled": False,
            "tracking_response_contract_skill_enabled": False,
            "decision_ipc_enabled_for_ipc_probe": True,
            "decision_ipc_interval_seconds": main._resolve_tracking_decision_ipc_interval_seconds(0.50),
            "decision_ipc_max_requests_per_cycle": main._resolve_tracking_decision_ipc_max_requests_per_cycle(32),
            "decision_ipc_tool_timeout_seconds": main._resolve_tracking_decision_ipc_tool_timeout_seconds(1.5),
            "decision_ipc_request_ttl_seconds": 45.0,
            "single_in_flight_tracking_runtime": True,
        },
    }


def _select_recommended_deadline(
    rows: list[dict[str, Any]],
    criteria: ProvisionalAcceptanceCriteria,
) -> tuple[float | None, list[dict[str, Any]]]:
    baseline = next((row for row in rows if abs(float(row["deadline_seconds"]) - 1.0) < 1e-6), None)
    if baseline is None:
        return None, []

    baseline_valid_rate = float(baseline.get("valid_completion_rate_eligible", 0.0))
    baseline_busy_ratio = float(baseline.get("runtime_busy_ratio", 0.0))
    baseline_cam_mean = float(baseline.get("synthetic_camera_loop_iteration_mean_ms", 0.0) or 0.0)

    evaluations: list[dict[str, Any]] = []
    for row in rows:
        valid_gain = float(row.get("valid_completion_rate_eligible", 0.0)) - baseline_valid_rate
        busy_increase = float(row.get("runtime_busy_ratio", 0.0)) - baseline_busy_ratio
        cam_increase = float(row.get("synthetic_camera_loop_iteration_mean_ms", 0.0) or 0.0) - baseline_cam_mean
        follow_up_terminalization_rate = float(row.get("follow_up_terminalization_rate", 0.0) or 0.0)
        stale_rate = float(row.get("stale_result_rejection_rate", 0.0) or 0.0)
        invalid_rate_submitted = 0.0
        submitted = int(row.get("submitted_investigations", 0) or 0)
        if submitted > 0:
            invalid_rate_submitted = float(row.get("invalid_responses", 0) or 0) / float(submitted)

        passes = {
            "valid_gain": valid_gain >= criteria.min_valid_completion_rate_gain_vs_1s,
            "stale": stale_rate <= criteria.max_stale_rejection_rate,
            "follow_up_terminalization": follow_up_terminalization_rate <= criteria.max_follow_up_terminalization_rate,
            "busy": busy_increase <= criteria.max_busy_ratio_increase_vs_1s,
            "camera": cam_increase <= criteria.max_synthetic_camera_loop_mean_ms_increase_vs_1s,
            "invalid": invalid_rate_submitted <= criteria.max_invalid_rate_submitted,
        }

        evaluations.append(
            {
                "deadline_seconds": row["deadline_seconds"],
                "valid_rate_gain_vs_1s": valid_gain,
                "busy_ratio_increase_vs_1s": busy_increase,
                "synthetic_camera_loop_mean_ms_increase_vs_1s": cam_increase,
                "invalid_rate_submitted": invalid_rate_submitted,
                "pass_map": passes,
                "passes_all": all(passes.values()),
            }
        )

    eligible = [item for item in evaluations if item["passes_all"]]
    if not eligible:
        return None, evaluations

    selected = sorted(
        eligible,
        key=lambda item: (
            -float(item["valid_rate_gain_vs_1s"]),
            float(item["busy_ratio_increase_vs_1s"]),
            float(item["synthetic_camera_loop_mean_ms_increase_vs_1s"]),
            float(item["deadline_seconds"]),
        ),
    )[0]
    return float(selected["deadline_seconds"]), evaluations


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Mocked Integrated Tracking Runtime Deadline Sweep")
    lines.append("")
    lines.append(f"- Generated at: `{report['generated_at']}`")
    lines.append(f"- Run directory: `{report['run_dir']}`")
    lines.append("- External provider calls: `none (mocked only)`")
    lines.append("- Production model changed: `no (Qwen retained)`")
    lines.append("")

    lines.append("## Acceptance Criteria (Provisional)")
    for key, value in report["acceptance_criteria"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines.append("")

    lines.append("## Per-Deadline Summary")
    lines.append("| deadline_s | grace_s | eligible | submitted | valid_completed | valid_rate_eligible | valid_rate_submitted | invalid | timeouts | busy_skips | throttle_skips | busy_ratio | p95_latency_ms | p95_result_age_s | follow_up_terminalization_rate | follow_up_pending_rate | ipc_discovery_mean_s | ipc_exec_mean_s |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in report["deadline_results"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("deadline_seconds")),
                    str(row.get("grace_period_seconds")),
                    str(row.get("eligible_triggers")),
                    str(row.get("submitted_investigations")),
                    str(row.get("valid_completed_investigations")),
                    str(round(float(row.get("valid_completion_rate_eligible", 0.0)), 4)),
                    str(round(float(row.get("valid_completion_rate_submitted", 0.0)), 4)),
                    str(row.get("invalid_responses")),
                    str(row.get("provider_timeouts")),
                    str(row.get("skipped_busy")),
                    str(row.get("skipped_throttle")),
                    str(round(float(row.get("runtime_busy_ratio", 0.0)), 4)),
                    str(row.get("investigation_latency_p95_ms")),
                    str(row.get("result_age_at_application_p95_seconds")),
                    str(row.get("follow_up_terminalization_rate")),
                    str(row.get("follow_up_pending_after_horizon_rate")),
                    str(row.get("ipc_discovery_latency_mean_seconds")),
                    str(row.get("ipc_execution_latency_mean_seconds")),
                ]
            )
            + " |"
        )
    lines.append("")

    lines.append("## Recommendation")
    lines.append(f"- Selected deadline: `{report.get('recommended_deadline_seconds')}`")
    lines.append(f"- Recommendation rationale: `{report.get('recommendation_rationale')}`")
    lines.append("")

    lines.append("## Limitations")
    for item in report.get("limitations", []):
        lines.append(f"- {item}")

    return "\n".join(lines) + "\n"


async def run_sweep() -> dict[str, Any]:
    os.environ["PROVIDER_CALL_BUDGET_ENABLED"] = "0"
    os.environ["TRACKING_SKILL_ENABLED"] = "0"
    os.environ["TRACKING_RESPONSE_CONTRACT_SKILL_ENABLED"] = "0"

    run_dir = RUNS_ROOT / f"tracking_runtime_deadline_sweep_mocked_{_ts()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    criteria = ProvisionalAcceptanceCriteria()
    provider_cases = _build_provider_case_sequence()
    feature_flags = _feature_flag_snapshot()

    deadline_results: list[dict[str, Any]] = []
    for deadline in DEADLINES_SECONDS:
        runtime_metrics = await _run_runtime_deadline_case(
            deadline_seconds=deadline,
            cases=provider_cases,
        )
        follow_up_metrics = _follow_up_timeout_probe(deadline)
        ipc_metrics = await _run_ipc_probe(
            deadline_seconds=deadline,
            run_dir=run_dir,
            request_count=20,
        )

        merged = {
            **runtime_metrics,
            "follow_up_terminalization_rate": follow_up_metrics["follow_up_terminalization_rate"],
            "follow_up_terminalizations": follow_up_metrics["terminalized"],
            "follow_up_total": follow_up_metrics["total_follow_ups"],
            "follow_up_pending_after_horizon_rate": follow_up_metrics["pending_after_horizon_rate"],
            "follow_up_timeout_horizon_seconds": follow_up_metrics["horizon_seconds"],
            "stale_timeout_terminalization_rate": follow_up_metrics["stale_timeout_rate"],
            "ipc_discovery_latency_mean_seconds": ipc_metrics["discovery_latency_mean_seconds"],
            "ipc_execution_latency_mean_seconds": ipc_metrics["execution_latency_mean_seconds"],
            "ipc_discovery_latency_p95_seconds": ipc_metrics["discovery_latency_p95_seconds"],
            "ipc_execution_latency_p95_seconds": ipc_metrics["execution_latency_p95_seconds"],
            "ipc_probe": ipc_metrics,
        }
        deadline_results.append(merged)

    recommended_deadline, evaluations = _select_recommended_deadline(deadline_results, criteria)
    if recommended_deadline is None:
        recommendation_rationale = "No candidate met all provisional acceptance criteria; retain 1s baseline until real-provider integrated validation."
    else:
        recommendation_rationale = "Candidate satisfies provisional acceptance criteria and maximizes eligible-trigger valid completion gain against 1s baseline."

    report = {
        "generated_at": time.time(),
        "run_dir": str(run_dir),
        "scope": {
            "deadlines_seconds": DEADLINES_SECONDS,
            "latency_fixtures_seconds": LATENCY_FIXTURES_SECONDS,
            "notes": {
                "no_external_provider_calls": True,
                "single_in_flight_preserved": True,
                "ipc_settings_preserved": True,
                "tool_timeout_preserved": True,
                "request_ttl_preserved": True,
            },
        },
        "feature_flags": feature_flags,
        "acceptance_criteria": asdict(criteria),
        "deadline_results": deadline_results,
        "selection_evaluations": evaluations,
        "recommended_deadline_seconds": recommended_deadline,
        "recommendation_rationale": recommendation_rationale,
        "limitations": [
            "Synthetic provider behavior does not verify provider-side cancellation semantics.",
            "Synthetic camera-loop frequency is scheduler proxy and not webcam FPS.",
            "CPU/memory metrics are not captured in this bounded run.",
            "Stale/superseded rejection signals rely on local follow-up timeout mechanics in mocked state.",
        ],
        "proposed_real_provider_validation": {
            "gated_model": "qwen-3.8-27b remains production default",
            "candidate_deadline_for_limited_validation": recommended_deadline,
            "steps": [
                "Run a short canary with unchanged model and fixed IPC settings.",
                "Collect real timeout, stale, and follow-up terminalization rates over representative footage.",
                "Compare camera-loop responsiveness and IPC discovery latency versus 1s baseline.",
                "Promote only if canary meets or exceeds provisional thresholds and preserves safety guards.",
            ],
        },
    }

    report_json = run_dir / "report.json"
    report_md = run_dir / "report.md"
    run_readme = run_dir / "README.md"

    report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_md.write_text(_build_markdown_report(report), encoding="utf-8")
    run_readme.write_text(
        "\n".join(
            [
                "# Tracking Runtime Mocked Deadline Sweep Artifacts",
                "",
                f"- Report JSON: `{report_json.name}`",
                f"- Report Markdown: `{report_md.name}`",
                "- This run uses synthetic provider behavior only; no external provider calls were made.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "status": "ok",
        "run_dir": str(run_dir),
        "report_json": str(report_json),
        "report_md": str(report_md),
        "recommended_deadline_seconds": recommended_deadline,
    }


def main_entry() -> int:
    result = asyncio.run(run_sweep())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_entry())
