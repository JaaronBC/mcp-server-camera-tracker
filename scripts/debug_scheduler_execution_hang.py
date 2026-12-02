from __future__ import annotations

import asyncio
import faulthandler
import json
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.agents.orchestration.coordinator import AgentCoordinator
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.dashboard import tracking_loop
from camera_tracker.agents.orchestration.runtime.tracking_decision_ipc import TrackingDecisionIpcTransport
from camera_tracker.agents.tracking.agent_tracking import AsyncVisualTrackingRuntime, LLMVisualTrackingAgent


@dataclass
class ReproScenario:
    scheduler_enabled: bool
    concurrency: int
    investigations: int
    follow_up_mode: bool
    provider_latency_seconds: float
    request_timeout_seconds: float
    max_runtime_seconds: float


class ProgressLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._start = time.monotonic()

    def log(self, marker: str, **fields: Any) -> None:
        payload = {
            "t_monotonic": time.monotonic() - self._start,
            "thread": threading.get_ident(),
            "marker": marker,
            **fields,
        }
        line = json.dumps(payload, sort_keys=True)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()


class SimpleMockCompletions:
    def __init__(self, *, latency_seconds: float, follow_up_mode: bool, logger: ProgressLogger) -> None:
        self.latency_seconds = float(latency_seconds)
        self.follow_up_mode = bool(follow_up_mode)
        self.logger = logger
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        payload = self._extract_structured_payload(kwargs)
        self.logger.log("provider.create.begin", call=self.calls)
        await asyncio.sleep(max(0.0, self.latency_seconds))

        detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        first = detections[0] if detections and isinstance(detections[0], dict) else {}
        detection_id = str(first.get("detection_id") or "det-0")
        track_id = str(first.get("yolo_track_id") or "track-0")
        investigation_id = f"inv-{track_id}"

        if self.follow_up_mode:
            content = json.dumps(
                {
                    "proposals": [],
                    "uncertainty_flags": ["needs_more_evidence"],
                    "supporting_evidence": ["debug_follow_up"],
                    "decision": {
                        "action": "request_additional_tracking_evidence",
                        "investigation_id": investigation_id,
                        "reason": "debug_follow_up",
                        "tool_requests": [
                            {
                                "request_id": f"req-{track_id}",
                                "tool_name": "get_track_evidence_history",
                                "arguments": {"track_id": track_id, "max_messages": 3},
                            }
                        ],
                    },
                }
            )
        else:
            content = json.dumps(
                {
                    "proposals": [
                        {
                            "detection_id": detection_id,
                            "proposed_track_id": track_id,
                            "association_confidence": 0.91,
                            "occlusion_likelihood": 0.1,
                            "id_switch_risk": 0.05,
                            "depth_conflict_flag": False,
                            "position_conflict_flag": False,
                            "uncertainties": [],
                            "supporting_evidence": ["debug_direct_terminal"],
                        }
                    ],
                    "uncertainty_flags": ["schema_complete_response"],
                    "supporting_evidence": ["debug_direct_terminal"],
                    "decision": {
                        "action": "propose_identity_association",
                        "investigation_id": investigation_id,
                        "reason": "debug_direct_terminal",
                    },
                }
            )

        class _Message:
            pass

        class _Choice:
            pass

        msg = _Message()
        msg.content = content
        choice = _Choice()
        choice.message = msg
        choice.finish_reason = "stop"

        self.logger.log("provider.create.end", call=self.calls)
        return SimpleNamespace(choices=[choice], usage={"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50})

    @staticmethod
    def _extract_structured_payload(kwargs: dict[str, Any]) -> dict[str, Any]:
        try:
            messages = kwargs.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                return {}
            user_message = messages[1]
            if not isinstance(user_message, dict):
                return {}
            content = user_message.get("content")
            if not isinstance(content, list) or not content:
                return {}
            first = content[0]
            if not isinstance(first, dict):
                return {}
            text = first.get("text")
            if not isinstance(text, str):
                return {}
            marker = "Structured input:\n"
            idx = text.rfind(marker)
            if idx < 0:
                return {}
            parsed = json.loads(text[idx + len(marker):])
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}


class MockToolSession:
    async def call_tool(self, tool_name: str, arguments: dict) -> Any:
        await asyncio.sleep(0.03)
        payload = {
            "available": True,
            "state": "recorded_observation",
            "track_id": arguments.get("track_id", "track-1"),
            "messages": [{"message_id": f"msg-{arguments.get('track_id', 'track-1')}"}],
            "started_at": time.time(),
            "finished_at": time.time(),
        }
        return SimpleNamespace(content=[SimpleNamespace(json=payload)])


def _build_transports(root: Path) -> tuple[TrackingDecisionIpcTransport, TrackingDecisionIpcTransport]:
    requests = root / "tracking_decision_tool_requests.jsonl"
    results = root / "tracking_decision_tool_results.jsonl"
    req_idx = root / "latest_tracking_decision_request_index.json"
    res_idx = root / "latest_tracking_decision_result_index.json"
    dashboard = TrackingDecisionIpcTransport(
        requests_path=requests,
        results_path=results,
        request_index_path=req_idx,
        result_index_path=res_idx,
        request_ttl_seconds=45.0,
        max_dashboard_results_per_poll=32,
        writer_role="dashboard",
    )
    orchestration = TrackingDecisionIpcTransport(
        requests_path=requests,
        results_path=results,
        request_index_path=req_idx,
        result_index_path=res_idx,
        request_ttl_seconds=45.0,
        max_dashboard_results_per_poll=32,
        writer_role="orchestration",
    )
    return dashboard, orchestration


def _make_detection(track_id: str, now: float, seq: int) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id=f"det-{track_id}-{seq}",
        timestamp=now,
        yolo_track_id=track_id,
        label="person",
        detection_confidence=0.93,
        pixel_bbox=BoundingBox(x1=10.0, y1=20.0, x2=70.0, y2=120.0),
        pixel_center_x=40.0,
        pixel_center_y=120.0,
        relative_depth=0.35,
        ground_x=1.0,
        ground_z=2.0,
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        motion_history=[],
    )


async def run_repro(scenario: ReproScenario, root: Path) -> dict[str, Any]:
    marker_path = root / "progress_markers.jsonl"
    stacks_path = root / "thread_stacks.txt"
    logger = ProgressLogger(marker_path)

    with stacks_path.open("w", encoding="utf-8") as stack_file:
        faulthandler.enable(file=stack_file)
        faulthandler.dump_traceback_later(4.0, repeat=True, file=stack_file)

        dashboard_transport, orchestration_transport = _build_transports(root)
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = scenario.scheduler_enabled
        state.tracking_scheduler_max_concurrent_investigations = scenario.concurrency
        state.tracking_scheduler_queue_capacity = 128
        state.tracking_scheduler_queue_ttl_seconds = 3.0
        state.tracking_scheduler_max_nonterminal_investigations = 128
        state.tracking_scheduler_max_follow_up_pending = 128
        state.tracking_decision_ipc_enabled = True
        state.tracking_decision_ipc_transport = dashboard_transport
        state.latest_tracking_identity_snapshot_source_version = 1

        completions = SimpleMockCompletions(
            latency_seconds=scenario.provider_latency_seconds,
            follow_up_mode=scenario.follow_up_mode,
            logger=logger,
        )
        agent = LLMVisualTrackingAgent(model="qwen-3.8-27b", client=SimpleNamespace(chat=SimpleNamespace(completions=completions)))
        runtime = AsyncVisualTrackingRuntime(
            coordinator=AgentCoordinator(),
            agent=agent,
            min_invoke_interval_seconds=0.0,
            max_active_requests=max(1, int(scenario.concurrency if scenario.scheduler_enabled else 1)),
        )
        frame = np.zeros((24, 24, 3), dtype=np.uint8)
        tracks: dict[str, Any] = {}
        tool_session = MockToolSession()

        original_enqueue = tracking_loop._scheduler_enqueue_or_coalesce_locked
        original_dispatch = tracking_loop._scheduler_dispatch_locked
        original_terminal = tracking_loop._transition_investigation_terminal_locked

        def _enqueue_wrapped(*args, **kwargs):
            logger.log("scheduler.enqueue.begin")
            result = original_enqueue(*args, **kwargs)
            logger.log("scheduler.enqueue.end")
            return result

        def _dispatch_wrapped(*args, **kwargs):
            logger.log("scheduler.dispatch.begin")
            result = original_dispatch(*args, **kwargs)
            logger.log("scheduler.dispatch.end", dispatched=int(result))
            return result

        def _terminal_wrapped(*args, **kwargs):
            logger.log("investigation.terminal.begin")
            result = original_terminal(*args, **kwargs)
            logger.log("investigation.terminal.end", transitioned=bool(result))
            return result

        tracking_loop._scheduler_enqueue_or_coalesce_locked = _enqueue_wrapped
        tracking_loop._scheduler_dispatch_locked = _dispatch_wrapped
        tracking_loop._transition_investigation_terminal_locked = _terminal_wrapped

        started = time.monotonic()
        dispatched_once = False
        seq = 0
        try:
            while True:
                now = time.time()
                elapsed = time.monotonic() - started

                if not dispatched_once:
                    detections = [_make_detection(f"track-{idx+1}", now, seq) for idx in range(scenario.investigations)]
                    seq += 1
                    logger.log("cycle.apply.begin", phase="initial", detections=len(detections))
                    tracking_loop._consume_tracking_decision_results_if_enabled(
                        state=state,
                        tracking_runtime=runtime,
                        frame=frame,
                        tracking_candidates=detections,
                        now=now,
                    )
                    tracking_loop._apply_tracking_agent_runtime_cycle(
                        state=state,
                        tracking_runtime=runtime,
                        now=now,
                        frame=frame,
                        tracks=tracks,
                        tracking_candidates=detections,
                        selected_event_reasons=["new_tracking_candidate"],
                    )
                    logger.log("cycle.apply.end", phase="initial")
                    dispatched_once = True
                else:
                    logger.log("cycle.apply.begin", phase="poll", detections=0)
                    await main._run_tracking_decision_ipc_mcp_cycle(
                        session=tool_session,
                        transport=orchestration_transport,
                        max_requests_per_cycle=32,
                        tool_timeout_seconds=1.5,
                    )
                    tracking_loop._consume_tracking_decision_results_if_enabled(
                        state=state,
                        tracking_runtime=runtime,
                        frame=frame,
                        tracking_candidates=[],
                        now=now,
                    )
                    tracking_loop._apply_tracking_agent_runtime_cycle(
                        state=state,
                        tracking_runtime=runtime,
                        now=now,
                        frame=frame,
                        tracks=tracks,
                        tracking_candidates=[],
                        selected_event_reasons=[],
                    )
                    logger.log("cycle.apply.end", phase="poll")

                with state.lock:
                    queue_len = len(state.tracking_scheduler_queue)
                    active_len = len(state.tracking_scheduler_active)
                    nonterminal = sum(
                        1
                        for item in state.tracking_decision_investigations.values()
                        if isinstance(item, dict) and not bool(item.get("terminal", False))
                    )
                busy = runtime.is_busy()
                active_workers = runtime.active_request_count()
                logger.log(
                    "cycle.status",
                    elapsed=elapsed,
                    queue_len=queue_len,
                    active_len=active_len,
                    nonterminal=nonterminal,
                    busy=busy,
                    active_workers=active_workers,
                )

                if elapsed > scenario.max_runtime_seconds:
                    logger.log("cycle.timeout", elapsed=elapsed)
                    return {
                        "status": "timeout",
                        "elapsed_seconds": elapsed,
                        "queue_len": queue_len,
                        "active_len": active_len,
                        "nonterminal": nonterminal,
                        "active_workers": active_workers,
                        "calls": completions.calls,
                        "markers": str(marker_path),
                        "stacks": str(stacks_path),
                    }

                if dispatched_once and not busy and queue_len == 0 and active_len == 0 and nonterminal == 0:
                    logger.log("cycle.completed", elapsed=elapsed)
                    return {
                        "status": "completed",
                        "elapsed_seconds": elapsed,
                        "calls": completions.calls,
                        "markers": str(marker_path),
                        "stacks": str(stacks_path),
                    }

                await asyncio.sleep(0.01)
        finally:
            logger.log("runtime.shutdown.begin")
            try:
                runtime.shutdown()
            finally:
                logger.log("runtime.shutdown.end")
                tracking_loop._scheduler_enqueue_or_coalesce_locked = original_enqueue
                tracking_loop._scheduler_dispatch_locked = original_dispatch
                tracking_loop._transition_investigation_terminal_locked = original_terminal
                faulthandler.cancel_dump_traceback_later()


async def run_incremental_matrix(root: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for investigations in (1, 2, 3, 4):
        for scheduler_enabled, label in ((False, "disabled"), (True, "enabled")):
            scenario = ReproScenario(
                scheduler_enabled=scheduler_enabled,
                concurrency=1,
                investigations=investigations,
                follow_up_mode=False,
                provider_latency_seconds=0.1,
                request_timeout_seconds=5.0,
                max_runtime_seconds=8.0,
            )
            scenario_dir = root / f"{label}_inv{investigations}"
            scenario_dir.mkdir(parents=True, exist_ok=True)
            result = await run_repro(scenario, scenario_dir)
            result.update(
                {
                    "scheduler_enabled": scheduler_enabled,
                    "investigations": investigations,
                }
            )
            results.append(result)
            if scheduler_enabled and result.get("status") != "completed":
                return {
                    "status": "reproduced",
                    "results": results,
                    "failed_case": result,
                    "root": str(root),
                }
    return {
        "status": "no_failure_up_to_4",
        "results": results,
        "root": str(root),
    }


def main_entry() -> int:
    root = Path(tempfile.mkdtemp(prefix="scheduler_hang_debug_"))
    summary = asyncio.run(run_incremental_matrix(root))
    out = root / "summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary": str(out), "status": summary.get("status")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main_entry())
