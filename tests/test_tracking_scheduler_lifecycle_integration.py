from __future__ import annotations

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from camera_tracker.core.contracts import TrackingAgentObservation
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.dashboard import tracking_loop
from camera_tracker.dashboard.tracking_loop import (
    TRACKING_INVESTIGATION_STATE_INCONCLUSIVE,
    TRACKING_INVESTIGATION_STATE_REJECTED,
    _apply_tracking_agent_runtime_cycle,
    _consume_tracking_decision_results_if_enabled,
    _scheduler_dispatch_locked,
    _scheduler_enqueue_or_coalesce_locked,
)


class _RuntimeHarness:
    def __init__(self) -> None:
        self.active = 0
        self._observations: deque[TrackingAgentObservation] = deque()

    def active_request_count(self) -> int:
        return int(self.active)

    def poll_latest_observation(self):
        if not self._observations:
            return None
        if self.active > 0:
            self.active -= 1
        return self._observations.popleft()

    def push_observation(self, observation: TrackingAgentObservation) -> None:
        self._observations.append(observation)


class _TransportHarness:
    def __init__(self) -> None:
        self.submissions: list[dict] = []
        self._results: list[dict] = []

    def dashboard_submit_decision_request(self, **kwargs):
        self.submissions.append(dict(kwargs))
        return {
            "accepted": True,
            "duplicate": False,
            "rejected": False,
            "reason": None,
        }

    def dashboard_poll_results(self, now_timestamp: float | None = None) -> dict:
        rows = [dict(item) for item in self._results]
        self._results = []
        return {
            "available": bool(rows),
            "result_count": len(rows),
            "results": rows,
        }

    def set_results(self, rows: list[dict]) -> None:
        self._results = [dict(item) for item in rows]


def _candidate(track_id: str):
    return SimpleNamespace(yolo_track_id=track_id)


def _initial_decision(*, investigation_id: str, request_id: str) -> dict:
    return {
        "action": "request_additional_tracking_evidence",
        "investigation_id": investigation_id,
        "correlation_id": f"corr-{investigation_id}",
        "tool_requests": [
            {
                "request_id": request_id,
                "tool_name": "get_track_evidence_history",
                "arguments": {"track_id": "track-1"},
            }
        ],
        "evidence_references": {
            "frame_reference": "evidence://frame/f-1",
            "detection_reference": "evidence://detection/d-1",
            "tracking_message_id": "trkmsg-1",
        },
    }


def _observation(
    *,
    runtime_investigation_id: str,
    evidence_snapshot_version: str,
    decision: dict | None,
    follow_up_meta: dict | None = None,
) -> TrackingAgentObservation:
    uncertainties = [
        f"runtime_investigation_id:{runtime_investigation_id}",
        f"evidence_snapshot_version:{evidence_snapshot_version}",
    ]
    if isinstance(follow_up_meta, dict):
        investigation_id = follow_up_meta.get("investigation_id")
        request_id = follow_up_meta.get("request_id")
        result_key = follow_up_meta.get("result_key")
        result_status = follow_up_meta.get("result_status")
        if isinstance(investigation_id, str):
            uncertainties.append(f"followup_investigation_id:{investigation_id}")
        if isinstance(request_id, str):
            uncertainties.append(f"followup_request_id:{request_id}")
        if isinstance(result_key, str):
            uncertainties.append(f"followup_result_key:{result_key}")
        if isinstance(result_status, str):
            uncertainties.append(f"followup_result_status:{result_status}")

    return TrackingAgentObservation(
        timestamp=1001.0,
        source_agent="visual_tracking",
        vlm_model="qwen-3.8-27b",
        proposal_latency_ms=12.0,
        frame_reference=None,
        updates=[],
        uncertainties=uncertainties,
        observation_id=f"obs-{runtime_investigation_id}",
        llm_correlation_id=f"corr-{runtime_investigation_id}",
        decision=(dict(decision) if isinstance(decision, dict) else None),
    )


class TestTrackingSchedulerLifecycleIntegration(unittest.TestCase):
    def test_scheduler_enabled_allows_independent_submission_while_waiting_for_evidence(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_max_concurrent_investigations = 2
        state.tracking_decision_ipc_enabled = True
        state.latest_tracking_identity_snapshot_source_version = 7
        state.tracking_decision_ipc_transport = _TransportHarness()

        runtime = _RuntimeHarness()
        submissions: list[dict] = []

        def _submit(**kwargs):
            runtime.active += 1
            submissions.append(
                {
                    "follow_up_context": kwargs.get("follow_up_context"),
                    "submission_metadata": kwargs.get("submission_metadata"),
                    "event_reasons": list(kwargs.get("event_reasons") or []),
                }
            )
            return True

        with patch.object(tracking_loop, "submit_tracking_runtime_candidates", side_effect=_submit):
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=1000.0,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-a")],
                selected_event_reasons=["periodic_visual_continuity_check"],
            )

            first_runtime_id = str(submissions[0]["submission_metadata"]["runtime_investigation_id"])
            runtime.push_observation(
                _observation(
                    runtime_investigation_id=first_runtime_id,
                    evidence_snapshot_version="7",
                    decision=_initial_decision(investigation_id="inv-a", request_id="req-a"),
                )
            )
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=1000.1,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[],
                selected_event_reasons=[],
            )

            investigation = state.tracking_decision_investigations.get("inv-a")
            self.assertIsInstance(investigation, dict)
            assert isinstance(investigation, dict)
            self.assertFalse(investigation.get("terminal", True))
            self.assertFalse(investigation.get("follow_up_submitted", True))

            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=1000.2,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-c")],
                selected_event_reasons=["new_tracking_candidate"],
            )

        self.assertGreaterEqual(len(submissions), 2)
        self.assertIsNone(submissions[-1]["follow_up_context"])

    def test_pending_follow_up_limit_enforced_with_terminal_rejection(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_max_follow_up_pending = 1

        state.tracking_decision_investigations["inv-target"] = {
            "investigation_id": "inv-target",
            "request_id": "req-target",
            "tool_name": "get_track_evidence_history",
            "correlation_id": "corr-target",
            "terminal": False,
            "follow_up_submitted": False,
            "follow_up_completed": False,
            "result_status": "ok",
            "result_payload": {"available": True},
            "initial_decision": _initial_decision(investigation_id="inv-target", request_id="req-target"),
            "evidence_references": {},
            "updated_at": 1000.0,
        }
        state.tracking_decision_investigations["inv-blocker"] = {
            "investigation_id": "inv-blocker",
            "terminal": False,
            "follow_up_submitted": False,
            "follow_up_submit_pending": True,
            "follow_up_completed": False,
            "result_status": "ok",
            "updated_at": 1000.0,
        }

        runtime = _RuntimeHarness()
        with patch.object(tracking_loop, "submit_tracking_runtime_candidates", return_value=False):
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=1001.0,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-x")],
                selected_event_reasons=["periodic_visual_continuity_check"],
            )

        target = state.tracking_decision_investigations["inv-target"]
        self.assertTrue(target.get("terminal", False))
        self.assertEqual(target.get("terminal_disposition"), TRACKING_INVESTIGATION_STATE_REJECTED)

    def test_scheduler_enabled_pending_follow_up_dispatches_once_and_marks_submitted(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_max_concurrent_investigations = 2
        state.tracking_scheduler_max_follow_up_pending = 8
        state.latest_tracking_identity_snapshot_source_version = 12

        state.tracking_decision_investigations["inv-target"] = {
            "investigation_id": "inv-target",
            "request_id": "req-target",
            "tool_name": "get_track_evidence_history",
            "correlation_id": "corr-target",
            "terminal": False,
            "follow_up_submitted": False,
            "follow_up_submit_pending": False,
            "follow_up_completed": False,
            "result_status": "ok",
            "result_key": "rk-target",
            "result_payload": {"available": True, "messages": [{"message_id": "m-target"}]},
            "initial_decision": _initial_decision(investigation_id="inv-target", request_id="req-target"),
            "evidence_references": {
                "frame_reference": "evidence://frame/f-1",
                "detection_reference": "evidence://detection/d-1",
                "tracking_message_id": "trkmsg-1",
            },
            "updated_at": 1000.0,
        }

        runtime = _RuntimeHarness()
        submissions: list[dict] = []

        def _submit(**kwargs):
            runtime.active += 1
            submissions.append(dict(kwargs))
            return True

        with patch.object(tracking_loop, "submit_tracking_runtime_candidates", side_effect=_submit):
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=1001.0,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-x")],
                selected_event_reasons=["periodic_visual_continuity_check"],
            )

        follow_up_submissions = [
            item
            for item in submissions
            if isinstance(item.get("follow_up_context"), dict)
            and item["follow_up_context"].get("investigation_id") == "inv-target"
        ]
        self.assertEqual(len(follow_up_submissions), 1)

        target = state.tracking_decision_investigations["inv-target"]
        self.assertTrue(target.get("follow_up_submitted", False))
        self.assertFalse(target.get("follow_up_submit_pending", True))
        self.assertIn("rk-target", state.tracking_decision_followup_result_keys)

    def test_scheduler_queue_expiration_and_late_completion_rejection(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_queue_ttl_seconds = 0.1
        state.tracking_scheduler_queue = [
            {
                "runtime_investigation_id": "runtime_sched_old",
                "created_at": 1.0,
                "frame": None,
                "detections": [],
                "event_reasons": ["periodic_visual_continuity_check"],
                "track_ids": ["t-old"],
                "association_candidate_ids": ["t-old"],
                "investigation_group_key": "t-old",
            }
        ]

        runtime = _RuntimeHarness()
        with patch.object(tracking_loop, "submit_tracking_runtime_candidates", return_value=True):
            with state.lock:
                dispatched = _scheduler_dispatch_locked(
                    state,
                    tracking_runtime=runtime,
                    now=2.0,
                )
        self.assertEqual(dispatched, 0)
        self.assertEqual(state.tracking_scheduler_accounting["expired"], 1)

        late_observation = _observation(
            runtime_investigation_id="runtime_sched_unknown",
            evidence_snapshot_version="1",
            decision=None,
        )
        with state.lock:
            tracking_loop._scheduler_mark_observation_completed_locked(
                state,
                observation=late_observation,
                now=3.0,
            )
        self.assertEqual(state.tracking_scheduler_accounting["rejected_late"], 1)

    def test_related_track_batching_and_unrelated_separation(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True

        with state.lock:
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=10.0,
                frame=SimpleNamespace(shape=(8, 8, 3)),
                tracking_candidates=[_candidate("track-1")],
                event_reasons=["event-a"],
                evidence_snapshot_version=5,
            )
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=10.1,
                frame=SimpleNamespace(shape=(8, 8, 3)),
                tracking_candidates=[_candidate("track-1"), _candidate("track-2")],
                event_reasons=["event-b"],
                evidence_snapshot_version=5,
            )

        self.assertEqual(len(state.tracking_scheduler_queue), 1)
        merged_entry = state.tracking_scheduler_queue[0]
        self.assertEqual(set(merged_entry.get("track_ids", [])), {"track-1", "track-2"})

        runtime = _RuntimeHarness()
        submit_calls: list[dict] = []

        def _submit(**kwargs):
            runtime.active += 1
            submit_calls.append(dict(kwargs))
            return True

        with patch.object(tracking_loop, "submit_tracking_runtime_candidates", side_effect=_submit):
            with state.lock:
                dispatched = _scheduler_dispatch_locked(
                    state,
                    tracking_runtime=runtime,
                    now=10.2,
                )
        self.assertEqual(dispatched, 1)
        self.assertEqual(len(submit_calls), 1)

        first_metadata = submit_calls[0].get("submission_metadata")
        self.assertIsInstance(first_metadata, dict)
        assert isinstance(first_metadata, dict)
        self.assertIsNotNone(first_metadata.get("runtime_investigation_id"))

        with state.lock:
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=10.3,
                frame=SimpleNamespace(shape=(8, 8, 3)),
                tracking_candidates=[_candidate("track-x")],
                event_reasons=["event-c"],
                evidence_snapshot_version=5,
            )
            _scheduler_enqueue_or_coalesce_locked(
                state,
                now=10.4,
                frame=SimpleNamespace(shape=(8, 8, 3)),
                tracking_candidates=[_candidate("track-y")],
                event_reasons=["event-d"],
                evidence_snapshot_version=5,
            )

        self.assertEqual(len(state.tracking_scheduler_queue), 2)
        group_keys = {item.get("investigation_group_key") for item in state.tracking_scheduler_queue}
        self.assertEqual(len(group_keys), 2)

    def test_integrated_two_slot_observation_handoff_flow(self) -> None:
        state = SharedDashboardState()
        state.tracking_scheduler_enabled = True
        state.tracking_scheduler_max_concurrent_investigations = 2
        state.tracking_decision_ipc_enabled = True
        state.latest_tracking_identity_snapshot_source_version = 9
        transport = _TransportHarness()
        state.tracking_decision_ipc_transport = transport

        runtime = _RuntimeHarness()
        submissions: list[dict] = []

        def _submit(**kwargs):
            runtime.active += 1
            submissions.append(
                {
                    "event_reasons": list(kwargs.get("event_reasons") or []),
                    "follow_up_context": kwargs.get("follow_up_context"),
                    "submission_metadata": kwargs.get("submission_metadata"),
                }
            )
            return True

        with patch.object(tracking_loop, "submit_tracking_runtime_candidates", side_effect=_submit):
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.0,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-a")],
                selected_event_reasons=["new_tracking_candidate"],
            )
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.05,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-b")],
                selected_event_reasons=["new_tracking_candidate"],
            )

            self.assertEqual(runtime.active, 2)

            runtime_id_a = str(submissions[0]["submission_metadata"]["runtime_investigation_id"])
            runtime.push_observation(
                _observation(
                    runtime_investigation_id=runtime_id_a,
                    evidence_snapshot_version="9",
                    decision=_initial_decision(investigation_id="inv-a", request_id="req-a"),
                )
            )
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.1,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[],
                selected_event_reasons=[],
            )

            self.assertEqual(runtime.active, 1)
            inv_a = state.tracking_decision_investigations.get("inv-a")
            self.assertIsInstance(inv_a, dict)
            assert isinstance(inv_a, dict)
            self.assertFalse(inv_a.get("terminal", True))

            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.2,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[_candidate("track-c")],
                selected_event_reasons=["new_tracking_candidate"],
            )
            self.assertEqual(runtime.active, 2)

            transport.set_results(
                [
                    {
                        "delivery_kind": "mcp_result",
                        "investigation_id": "inv-a",
                        "request_id": "req-a",
                        "tool_name": "get_track_evidence_history",
                        "status": "ok",
                        "idempotency_key": "rk-a",
                        "result_payload": {
                            "available": True,
                            "messages": [{"track_id": "track-a", "message_id": "m-a"}],
                            "source_version": "9",
                        },
                    }
                ]
            )
            _consume_tracking_decision_results_if_enabled(
                state=state,
                tracking_runtime=runtime,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracking_candidates=[_candidate("track-c")],
                now=2000.25,
            )

            runtime_id_b = str(submissions[1]["submission_metadata"]["runtime_investigation_id"])
            runtime.push_observation(
                _observation(
                    runtime_investigation_id=runtime_id_b,
                    evidence_snapshot_version="9",
                    decision={
                        "action": "inconclusive",
                        "investigation_id": "inv-b",
                        "reason": "completed_b",
                    },
                )
            )
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.3,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[],
                selected_event_reasons=[],
            )

            follow_up_submissions = [
                item
                for item in submissions
                if isinstance(item.get("follow_up_context"), dict)
                and item["follow_up_context"].get("investigation_id") == "inv-a"
            ]
            self.assertTrue(follow_up_submissions)

            follow_up_runtime_id = str(follow_up_submissions[-1]["submission_metadata"]["runtime_investigation_id"])
            runtime.push_observation(
                _observation(
                    runtime_investigation_id=follow_up_runtime_id,
                    evidence_snapshot_version="9",
                    decision={
                        "action": "inconclusive",
                        "investigation_id": "inv-a",
                        "reason": "final_follow_up",
                    },
                    follow_up_meta={
                        "investigation_id": "inv-a",
                        "request_id": "req-a",
                        "result_key": "rk-a",
                        "result_status": "ok",
                    },
                )
            )
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.4,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[],
                selected_event_reasons=[],
            )

            final_inv_a = state.tracking_decision_investigations.get("inv-a")
            self.assertIsInstance(final_inv_a, dict)
            assert isinstance(final_inv_a, dict)
            self.assertTrue(final_inv_a.get("terminal", False))
            self.assertEqual(final_inv_a.get("terminal_disposition"), TRACKING_INVESTIGATION_STATE_INCONCLUSIVE)

            terminal_before_duplicate = dict(final_inv_a)
            runtime.push_observation(
                _observation(
                    runtime_investigation_id=follow_up_runtime_id,
                    evidence_snapshot_version="9",
                    decision={
                        "action": "inconclusive",
                        "investigation_id": "inv-a",
                        "reason": "duplicate_follow_up",
                    },
                    follow_up_meta={
                        "investigation_id": "inv-a",
                        "request_id": "req-a",
                        "result_key": "rk-a",
                        "result_status": "ok",
                    },
                )
            )
            _apply_tracking_agent_runtime_cycle(
                state=state,
                tracking_runtime=runtime,
                now=2000.5,
                frame=SimpleNamespace(shape=(16, 16, 3)),
                tracks={},
                tracking_candidates=[],
                selected_event_reasons=[],
            )

        final_inv_a_after_duplicate = state.tracking_decision_investigations.get("inv-a")
        self.assertEqual(final_inv_a_after_duplicate.get("terminal"), terminal_before_duplicate.get("terminal"))
        self.assertEqual(
            final_inv_a_after_duplicate.get("terminal_disposition"),
            terminal_before_duplicate.get("terminal_disposition"),
        )


if __name__ == "__main__":
    unittest.main()
