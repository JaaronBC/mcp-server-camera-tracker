from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main
from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from camera_tracker.dashboard.state import SharedDashboardState
from camera_tracker.dashboard.identity_reassociation_consumer import IdentityReassociationIntentConsumer
from camera_tracker.dashboard import tracking_loop as dashboard_tracking_loop
from camera_tracker.dashboard.tracking_loop import _build_prediction_detection_advisories
from camera_tracker.agents.observation.tools import track_evidence_history as observation_track_evidence_history_tools
from camera_tracker.agents.orchestration.runtime import flow as runtime_flow
from camera_tracker.agents.orchestration.runtime.identity_reassociation_intents import IdentityReassociationIntentPublisher
from camera_tracker.agents.orchestration.runtime.tracking_decision_ipc import TrackingDecisionIpcTransport
from camera_tracker.core.runtime.identity_registry import PersistentIdentityRegistry


def _decision(
    *,
    investigation_id: str,
    request_id: str,
    tool_name: str = "get_track_evidence_history",
    iteration_index: int = 1,
    arguments: dict | None = None,
) -> dict:
    if arguments is None:
        if tool_name == "get_identity_snapshot":
            arguments = {"app_identity_id": "app-1"}
        else:
            arguments = {"track_id": "track-1"}
    return {
        "action": (
            "request_identity_snapshot"
            if tool_name == "get_identity_snapshot"
            else "request_additional_tracking_evidence"
        ),
        "investigation_id": investigation_id,
        "iteration_index": iteration_index,
        "tool_requests": [
            {
                "request_id": request_id,
                "tool_name": tool_name,
                "arguments": arguments,
            }
        ],
    }


def _transport(root: Path, *, role: str) -> TrackingDecisionIpcTransport:
    return TrackingDecisionIpcTransport(
        requests_path=root / "tracking_decision_tool_requests.jsonl",
        results_path=root / "tracking_decision_tool_results.jsonl",
        request_index_path=root / "latest_tracking_decision_request_index.json",
        result_index_path=root / "latest_tracking_decision_result_index.json",
        writer_role=role,
    )


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _build_minimal_track_evidence_store(root: Path) -> Path:
    evidence_root = root / "tracking_evidence"
    refs_dir = evidence_root / "refs"
    frames_dir = evidence_root / "frames"
    envelopes_dir = evidence_root / "envelopes"
    frames_dir.mkdir(parents=True, exist_ok=True)

    frame_id = "frame-abc"
    frame_reference = f"evidence://frame/{frame_id}"
    frame_path = frames_dir / f"{frame_id}.jpg"
    frame_path.write_bytes(b"fake-jpeg-bytes")

    _write_json(
        refs_dir / f"{frame_id}.json",
        {
            "kind": "frame",
            "id": frame_id,
            "reference": frame_reference,
            "timestamp": 1000.0,
            "created_at": 1000.0,
            "expires_at": 9999999999.0,
            "status": "available",
            "frame_path": str(frame_path),
            "width": 32,
            "height": 24,
            "process_nonce": "proc-ipc-1",
        },
    )

    det_ref_id = "detref-abc"
    detection_reference = f"evidence://detection/{det_ref_id}"
    _write_json(
        refs_dir / f"{det_ref_id}.json",
        {
            "kind": "detection",
            "id": det_ref_id,
            "reference": detection_reference,
            "timestamp": 1000.0,
            "created_at": 1000.0,
            "expires_at": 9999999999.0,
            "track_id": "track-1",
            "detection_id": "det-1",
            "frame_reference": frame_reference,
            "pixel_bbox": {"x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0},
            "process_nonce": "proc-ipc-1",
            "tracking_detection_reference": "fdet-1000500-0-det-1-track-1",
        },
    )

    _write_json(
        envelopes_dir / "msg-1.json",
        {
            "message_id": "msg-1",
            "stored_at": 1001.0,
            "validation": {
                "valid": True,
                "errors": [],
                "warnings": [],
                "message_id": "msg-1",
                "track_id": "track-1",
            },
            "envelope": {
                "schema_version": "1.0",
                "message_id": "msg-1",
                "track_id": "track-1",
                "timestamp": 1000.0,
                "frame_id": "frame-1",
                "detection_id": "det-1",
                "pixel_bbox": {"x1": 10.0, "y1": 20.0, "x2": 30.0, "y2": 40.0},
                "pixel_center": {"x": 20.0, "y": 40.0},
                "relative_depth": 0.3,
                "ground_position": {"x": 1.0, "z": 2.0, "unit": "meters"},
                "tracking_confidence": None,
                "quality_flags": ["position_kind:calibrated_ground_plane"],
                "track_history": [
                    {
                        "observation_id": "obs-1",
                        "track_id": "track-1",
                        "timestamp": 1000.0,
                        "source": "tracking_frame",
                        "pixel_x": 20.0,
                        "pixel_y": 40.0,
                        "ground_point": {"x": 1.0, "z": 2.0, "unit": "meters"},
                        "confidence": 0.8,
                        "quality_flags": ["position_kind:calibrated_ground_plane"],
                    }
                ],
                "tracking_claims": {
                    "claimed_resolved_track_id": "track-1",
                    "association_status": "accepted",
                    "possible_id_switch": False,
                    "visibility_status": "unknown",
                    "claim_reasons": ["vlm_association_accepted"],
                    "identity_claim": {"app_identity_id": "identity-1"},
                },
                "frame_reference": frame_reference,
                "source_evidence_refs": [frame_reference, detection_reference],
                "uncertainty": [],
            },
        },
    )

    return evidence_root


def _candidate(*, detection_id: str, yolo_track_id: str, timestamp: float, ground_x: float, ground_z: float) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id=detection_id,
        timestamp=timestamp,
        yolo_track_id=yolo_track_id,
        label="person",
        detection_confidence=0.92,
        pixel_bbox=BoundingBox(x1=10.0, y1=15.0, x2=60.0, y2=110.0),
        pixel_center_x=100.0,
        pixel_center_y=80.0,
        relative_depth=0.3,
        ground_x=ground_x,
        ground_z=ground_z,
        ground_coordinate_unit="meters",
        position_kind="calibrated_ground_plane",
        motion_history=[],
    )


def _seed_temporarily_lost_identity() -> tuple[PersistentIdentityRegistry, str]:
    registry = PersistentIdentityRegistry()
    registry.process_detections(
        now=1000.0,
        detections=[
            _candidate(
                detection_id="seed",
                yolo_track_id="track-src",
                timestamp=1000.0,
                ground_x=2.0,
                ground_z=3.0,
            )
        ],
    )
    app_identity_id = registry.get_identity_for_yolo_track("track-src")
    assert isinstance(app_identity_id, str)
    registry.process_detections(now=1000.1, detections=[])
    return registry, app_identity_id


def _verification_result_for_reassociation(
    *,
    request_id: str,
    investigation_id: str,
    track_id: str,
    evidence_message_id: str,
    observation_id: str,
    verification_timestamp: float,
    evidence_detection_reference: str,
    frame_reference: str,
    proposed_app_identity_id: str,
    identity_snapshot_generation: int,
    identity_snapshot_version: int,
    verification_status: str,
    identity_consistency: str,
) -> dict:
    return {
        "request_id": request_id,
        "source": "reasoning_cycle",
        "track_id": track_id,
        "evidence_message_id": evidence_message_id,
        "status": "completed",
        "validation_outcome": "accepted",
        "current_applicability": "current",
        "stale_for_current_decisions": False,
        "coordinator_valid": True,
        "investigation_id": investigation_id,
        "details": {
            "investigation_id": investigation_id,
            "verification_observation_id": observation_id,
            "verification_referenced_message_id": evidence_message_id,
            "verification_timestamp": verification_timestamp,
            "verification_status": verification_status,
            "identity_consistency": identity_consistency,
            "visual_content_inspected": True,
            "source_evidence_refs": [frame_reference],
            "identity_claim_id": f"idclaim-{request_id}",
            "identity_claim_status": "usable",
            "referenced_detection_reference": evidence_detection_reference,
            "referenced_proposed_app_identity_id": proposed_app_identity_id,
            "referenced_identity_snapshot_generation": identity_snapshot_generation,
            "referenced_identity_snapshot_version": identity_snapshot_version,
            "identity_claim_evidence_refs": [
                f"identity_snapshot:gen:{identity_snapshot_generation}:ver:{identity_snapshot_version}"
            ],
            "identity_claim_provenance": {
                "source_agent": "visual_tracking",
                "source_contract": "VisualAssociationUpdate",
                "mutation_authorized": False,
            },
        },
    }


class _TrackEvidenceToolSession:
    def __init__(self, *, evidence_root: Path, advisory_store_path: Path) -> None:
        self._evidence_root = evidence_root
        self._advisory_store_path = advisory_store_path

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        if tool_name != "get_track_evidence_history":
            raise RuntimeError("unsupported_tool")

        with (
            patch.object(observation_track_evidence_history_tools, "EVIDENCE_ROOT_DIR", self._evidence_root),
            patch.object(observation_track_evidence_history_tools, "ADVISORY_STORE_PATH", self._advisory_store_path),
        ):
            payload = observation_track_evidence_history_tools.get_track_evidence_history(**arguments)
        return SimpleNamespace(content=[SimpleNamespace(json=payload)])


def _dashboard_submit_worker(root_path: str) -> None:
    root = Path(root_path)
    transport = _transport(root, role="dashboard")
    transport.dashboard_submit_decision_request(
        decision=_decision(investigation_id="inv-proc-1", request_id="req-proc-1"),
        now_timestamp=1000.0,
    )


def _orchestration_fixture_worker(root_path: str) -> None:
    root = Path(root_path)
    transport = _transport(root, role="orchestration")
    transport.run_fixture_orchestration_cycle(now_timestamp=1000.1, max_requests=4)


class _FakeSession:
    def __init__(self, *, payload: dict | None = None, sleep_seconds: float = 0.0) -> None:
        self._payload = payload if payload is not None else {"available": True}
        self._sleep_seconds = max(0.0, float(sleep_seconds))
        self.call_count = 0
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        self.call_count += 1
        self.calls.append((tool_name, dict(arguments)))
        if self._sleep_seconds > 0:
            await asyncio.sleep(self._sleep_seconds)
        item = SimpleNamespace(json=dict(self._payload))
        return SimpleNamespace(content=[item])


class _FakeDictContentSession:
    def __init__(self, *, payload: dict | None = None) -> None:
        self._payload = payload if payload is not None else {"available": True}
        self.call_count = 0

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        self.call_count += 1
        return SimpleNamespace(content=[{"json": dict(self._payload)}])


class _FakeNestedEnvelopeSession:
    def __init__(self, *, envelope_key: str = "payload", payload: dict | None = None) -> None:
        self._envelope_key = envelope_key
        self._payload = payload if payload is not None else {"available": True, "state": "recorded_observation"}
        self.call_count = 0

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        self.call_count += 1
        return SimpleNamespace(content=[{"json": {self._envelope_key: dict(self._payload)}}])


class _FakeInvalidJsonTextSession:
    def __init__(self) -> None:
        self.call_count = 0

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        self.call_count += 1
        return SimpleNamespace(content=[{"text": "{not-valid-json"}])


class _FakeMalformedContentSession:
    def __init__(self) -> None:
        self.call_count = 0

    async def call_tool(self, tool_name: str, arguments: dict) -> SimpleNamespace:
        self.call_count += 1
        return SimpleNamespace(content=[{"json": ["not", "an", "object"]}])


class TestTrackingDecisionIpcProcessIntegration(unittest.TestCase):
    def test_two_process_fixture_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            context = mp.get_context("spawn")

            dashboard_process = context.Process(target=_dashboard_submit_worker, args=(str(root),))
            dashboard_process.start()
            dashboard_process.join(timeout=10)
            self.assertEqual(dashboard_process.exitcode, 0)

            orchestration_process = context.Process(target=_orchestration_fixture_worker, args=(str(root),))
            orchestration_process.start()
            orchestration_process.join(timeout=10)
            self.assertEqual(orchestration_process.exitcode, 0)

            dashboard_transport = _transport(root, role="dashboard")
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=1000.2)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["request_id"], "req-proc-1")
            self.assertEqual(polled["results"][0]["status"], "ok")


class TestTrackingDecisionIpcWriterOwnership(unittest.TestCase):
    def test_dashboard_role_cannot_publish_orchestration_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            transport = _transport(Path(temp_dir), role="dashboard")
            response = transport.orchestration_publish_fixture_result(
                request_event={
                    "request_id": "req-x",
                    "investigation_id": "inv-x",
                    "tool_name": "get_track_evidence_history",
                    "iteration_index": 1,
                }
            )
            self.assertTrue(response["rejected"])
            self.assertEqual(response["reason"], "writer_role_violation")

    def test_orchestration_role_cannot_submit_dashboard_requests(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            transport = _transport(Path(temp_dir), role="orchestration")
            response = transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-x", request_id="req-x"),
                now_timestamp=1000.0,
            )
            self.assertTrue(response["rejected"])
            self.assertEqual(response["reason"], "writer_role_violation")


class TestTrackingDecisionIpcBoundedMcpExecution(unittest.IsolatedAsyncioTestCase):
    async def _run_observation_assessment_follow_up_handoff(
        self,
        *,
        investigation_id: str,
        request_id: str,
        assessment_payload: dict,
    ) -> tuple[dict, PersistentIdentityRegistry, str]:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = _build_minimal_track_evidence_store(root)
            advisory_store_path = root / "latest_tracking_prediction_detection_advisories.json"

            registry, app_identity_id = _seed_temporarily_lost_identity()
            snapshot = registry.snapshot()
            state = SharedDashboardState()
            state.tracking_identity_registry_enabled = True
            state.tracking_identity_registry = registry
            state.calibration_status = "loaded"
            state.latest_tracking_prediction_evidence_by_identity = {
                app_identity_id: {
                    "app_identity_id": app_identity_id,
                    "source_yolo_track_id": "track-src",
                    "estimate_id": "est-1",
                    "source_generated_at": 1000.2,
                    "source_identity_registry_generation": int(snapshot["generation"]),
                    "source_identity_registry_version": int(snapshot["version"]),
                    "source_estimated_at": 1000.2,
                    "source_verification_timestamp": 1000.2,
                    "predicted_for_timestamp": 1000.4,
                    "expires_at": 1001.2,
                    "coordinate_system": "calibrated_ground_plane",
                    "ground_coordinate_mode": "calibrated_metric",
                    "coordinate_unit": "meters",
                    "estimated_pixel_position": {"x": 100.0, "y": 80.0},
                    "estimated_ground_position": {"x": 2.0, "z": 3.0, "unit": "meters"},
                    "uncertainty": ["brief_occlusion"],
                    "classification": "occlusion_candidate",
                    "source_tracking_message_ids": ["msg-1"],
                    "source_verification_observation_id": "obs-1",
                    "source_verification_message_id": "verify-1",
                    "validation": {"valid": True},
                    "source_feedback_expires_at": 1001.2,
                    "promoted_at": 1000.2,
                }
            }

            with patch(
                "camera_tracker.dashboard.tracking_loop.LATEST_TRACKING_PREDICTION_DETECTION_ADVISORIES_PATH",
                advisory_store_path,
            ):
                _build_prediction_detection_advisories(
                    state=state,
                    now=1000.4,
                    tracking_candidates=[
                        _candidate(
                            detection_id="reappear",
                            yolo_track_id="track-1",
                            timestamp=1000.4,
                            ground_x=2.1,
                            ground_z=3.1,
                        )
                    ],
                )

            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _TrackEvidenceToolSession(
                evidence_root=evidence_root,
                advisory_store_path=advisory_store_path,
            )
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(
                    investigation_id=investigation_id,
                    request_id=request_id,
                    arguments={
                        "track_id": "track-1",
                        "now_timestamp": 1000.5,
                    },
                ),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            initial_polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.15)
            self.assertEqual(initial_polled["result_count"], 1)

            lookup = dashboard_transport.lookup_results_for_request(
                investigation_id=investigation_id,
                request_id=request_id,
                tool_name="get_track_evidence_history",
                now_timestamp=now + 0.2,
            )
            self.assertEqual(lookup["result_count"], 1)
            lookup_payload = lookup["results"][0]["result_payload"]

            publish_assessment = dashboard_transport.dashboard_register_observation_follow_up_assessment(
                investigation_id=investigation_id,
                request_id=request_id,
                tool_name="get_track_evidence_history",
                idempotency_key=f"{investigation_id}:{request_id}:get_track_evidence_history",
                track_id="track-1",
                assessment=assessment_payload,
                now_timestamp=now + 0.3,
            )
            self.assertTrue(publish_assessment["published"])

            tracking_state = SharedDashboardState()
            tracking_state.tracking_decision_ipc_enabled = True
            tracking_state.tracking_decision_ipc_transport = _transport(root, role="dashboard")
            tracking_state.tracking_decision_investigations[investigation_id] = {
                "investigation_id": investigation_id,
                "request_id": request_id,
                "tool_name": "get_track_evidence_history",
                "correlation_id": f"corr-{investigation_id}",
                "initial_decision": {
                    "action": "request_additional_tracking_evidence",
                    "investigation_id": investigation_id,
                },
                "evidence_references": {
                    "tracking_message_id": "msg-1",
                    "frame_reference": "evidence://frame/frame-abc",
                },
                "tool_calls": 1,
                "iterations": 1,
                "terminal": False,
                "follow_up_submitted": False,
                "follow_up_completed": False,
                "result_status": "ok",
                "result_payload": dict(lookup_payload),
                "result_key": f"{investigation_id}:{request_id}:get_track_evidence_history",
                "updated_at": now + 0.35,
            }

            captured_follow_up_contexts: list[dict] = []

            def _capture_submit(**kwargs):
                follow_up = kwargs.get("follow_up_context")
                if isinstance(follow_up, dict):
                    captured_follow_up_contexts.append(dict(follow_up))
                return True

            with patch.object(
                dashboard_tracking_loop,
                "submit_tracking_runtime_candidates",
                side_effect=_capture_submit,
            ):
                dashboard_tracking_loop._consume_tracking_decision_results_if_enabled(
                    state=tracking_state,
                    tracking_runtime=SimpleNamespace(),
                    frame=SimpleNamespace(shape=(10, 10, 3)),
                    tracking_candidates=[],
                    now=now + 0.4,
                )

            self.assertEqual(len(captured_follow_up_contexts), 1)
            return captured_follow_up_contexts[0], registry, app_identity_id

    async def test_enforces_one_mcp_call_per_investigation_per_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-1", request_id="req-1"),
                now_timestamp=now,
            )
            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-1", request_id="req-2"),
                now_timestamp=now + 0.01,
            )

            summary = await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 1)
            self.assertEqual(summary["pending_count"], 2)

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 1.0)
            self.assertEqual(polled["result_count"], 2)
            statuses = sorted(result["status"] for result in polled["results"])
            self.assertEqual(statuses, ["ok", "terminal"])

    async def test_rejects_invalid_tool_arguments_before_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(
                    investigation_id="inv-invalid",
                    request_id="req-invalid",
                    tool_name="get_track_evidence_history",
                    arguments={},
                ),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 0)
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "rejected")
            self.assertEqual(polled["results"][0]["error_code"], "invalid_tool_arguments")

    async def test_accepts_dict_style_mcp_content_items(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeDictContentSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-dict-content", request_id="req-dict-content"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 1)
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "ok")

    async def test_accepts_attribute_style_mcp_content_items(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-attr-content", request_id="req-attr-content"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 1)
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "ok")

    async def test_accepts_nested_payload_and_result_envelopes(self) -> None:
        for envelope_key in ("payload", "result"):
            with self.subTest(envelope_key=envelope_key):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    dashboard_transport = _transport(root, role="dashboard")
                    orchestration_transport = _transport(root, role="orchestration")
                    session = _FakeNestedEnvelopeSession(
                        envelope_key=envelope_key,
                        payload={"available": True, "state": "recorded_observation"},
                    )
                    now = time.time()

                    dashboard_transport.dashboard_submit_decision_request(
                        decision=_decision(
                            investigation_id=f"inv-nested-{envelope_key}",
                            request_id=f"req-nested-{envelope_key}",
                        ),
                        now_timestamp=now,
                    )

                    await main._run_tracking_decision_ipc_mcp_cycle(
                        session=session,
                        transport=orchestration_transport,
                        max_requests_per_cycle=8,
                        tool_timeout_seconds=0.5,
                    )

                    self.assertEqual(session.call_count, 1)
                    polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
                    self.assertEqual(polled["result_count"], 1)
                    self.assertEqual(polled["results"][0]["status"], "ok")

    async def test_invalid_json_text_response_is_rejected_as_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeInvalidJsonTextSession()
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-invalid-json", request_id="req-invalid-json"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 1)
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "rejected")
            self.assertEqual(polled["results"][0]["error_code"], "malformed_tool_response")

    async def test_malformed_non_object_payload_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeMalformedContentSession()
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-malformed-content", request_id="req-malformed-content"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 1)
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "rejected")
            self.assertEqual(polled["results"][0]["error_code"], "malformed_tool_response")

    async def test_missing_required_available_field_does_not_classify_as_ok(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeDictContentSession(payload={"state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-missing-available", request_id="req-missing-available"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 1)
            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "unavailable")
            self.assertEqual(polled["results"][0]["error_code"], "track_evidence_unavailable")

    async def test_timeout_is_persisted_without_blocking_future_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            slow_session = _FakeSession(payload={"available": True}, sleep_seconds=0.05)
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-timeout", request_id="req-timeout"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=slow_session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.001,
            )

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.2)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "timeout")

            second_submit = dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-timeout", request_id="req-timeout-2"),
                now_timestamp=now + 0.3,
            )
            self.assertTrue(second_submit["rejected"])
            self.assertEqual(second_submit["reason"], "tool_budget_exhausted")

            result_index = json.loads((root / "latest_tracking_decision_result_index.json").read_text(encoding="utf-8"))
            exhausted = result_index.get("tool_budget_exhausted_investigations")
            self.assertIsInstance(exhausted, list)
            self.assertEqual(len(exhausted), 1)
            self.assertEqual(exhausted[0].get("investigation_id"), "inv-timeout")

            terminal = result_index.get("terminal_investigations")
            self.assertIsInstance(terminal, list)
            self.assertEqual(len(terminal), 0)

    async def test_enforces_one_mcp_call_per_investigation_across_cycles_and_restart(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            first_submit = dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-once", request_id="req-1"),
                now_timestamp=now,
            )
            self.assertTrue(first_submit["accepted"])

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )
            self.assertEqual(session.call_count, 1)

            second_submit = dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-once", request_id="req-2"),
                now_timestamp=now + 0.1,
            )
            self.assertTrue(second_submit["rejected"])
            self.assertEqual(second_submit["reason"], "terminal_investigation")

            result_index = json.loads((root / "latest_tracking_decision_result_index.json").read_text(encoding="utf-8"))
            exhausted = result_index.get("tool_budget_exhausted_investigations")
            self.assertIsInstance(exhausted, list)
            self.assertEqual(len(exhausted), 0)

            terminal = result_index.get("terminal_investigations")
            self.assertIsInstance(terminal, list)
            self.assertEqual(len(terminal), 1)
            self.assertEqual(terminal[0].get("investigation_id"), "inv-once")

            terminal_reason = terminal[0].get("investigation_termination_reason")
            self.assertIn(terminal_reason, {"ok", None})

            restarted_orchestration_transport = _transport(root, role="orchestration")
            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=restarted_orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )
            self.assertEqual(session.call_count, 1)

    async def test_failed_request_validation_does_not_consume_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(
                    investigation_id="inv-invalid-budget",
                    request_id="req-invalid-budget",
                    arguments={},
                ),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 0)

            second_submit = dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(
                    investigation_id="inv-invalid-budget",
                    request_id="req-after-invalid",
                    arguments={"track_id": "track-1"},
                ),
                now_timestamp=now + 0.2,
            )
            self.assertTrue(second_submit["accepted"])

            result_index = json.loads((root / "latest_tracking_decision_result_index.json").read_text(encoding="utf-8"))
            exhausted = result_index.get("tool_budget_exhausted_investigations")
            self.assertIsInstance(exhausted, list)
            self.assertEqual(len(exhausted), 0)

            terminal = result_index.get("terminal_investigations")
            self.assertIsInstance(terminal, list)
            self.assertEqual(len(terminal), 0)

    async def test_non_ok_tool_result_marks_budget_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": False, "error": "track_evidence_unavailable"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-unavailable", request_id="req-unavailable-1"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.1)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "unavailable")

            second_submit = dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-unavailable", request_id="req-unavailable-2"),
                now_timestamp=now + 0.2,
            )
            self.assertTrue(second_submit["rejected"])
            self.assertEqual(second_submit["reason"], "tool_budget_exhausted")

            result_index = json.loads((root / "latest_tracking_decision_result_index.json").read_text(encoding="utf-8"))
            exhausted = result_index.get("tool_budget_exhausted_investigations")
            self.assertIsInstance(exhausted, list)
            self.assertEqual(len(exhausted), 1)
            self.assertEqual(exhausted[0].get("investigation_id"), "inv-unavailable")

            terminal = result_index.get("terminal_investigations")
            self.assertIsInstance(terminal, list)
            self.assertEqual(len(terminal), 0)

    async def test_terminal_state_blocks_dispatch_without_budget_exhaustion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-terminal", request_id="req-terminal-1"),
                now_timestamp=now,
            )

            orchestration_transport.mark_terminal_investigation(
                investigation_id="inv-terminal",
                state="closed",
                reason="pre_closed",
                now_timestamp=now + 0.01,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            self.assertEqual(session.call_count, 0)

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.2)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "terminal")

            second_submit = dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-terminal", request_id="req-terminal-2"),
                now_timestamp=now + 0.3,
            )
            self.assertTrue(second_submit["rejected"])
            self.assertEqual(second_submit["reason"], "terminal_investigation")

            result_index = json.loads((root / "latest_tracking_decision_result_index.json").read_text(encoding="utf-8"))
            exhausted = result_index.get("tool_budget_exhausted_investigations")
            self.assertIsInstance(exhausted, list)
            self.assertEqual(len(exhausted), 0)

    async def test_lookup_results_for_request_does_not_consume_dashboard_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(payload={"available": True, "state": "recorded_observation"})
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-lookup", request_id="req-lookup"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            lookup = dashboard_transport.lookup_results_for_request(
                investigation_id="inv-lookup",
                request_id="req-lookup",
                tool_name="get_track_evidence_history",
                now_timestamp=now + 0.1,
            )
            self.assertTrue(lookup["available"])
            self.assertEqual(lookup["result_count"], 1)
            self.assertIsInstance(lookup.get("latest"), dict)

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.2)
            self.assertEqual(polled["result_count"], 1)
            self.assertEqual(polled["results"][0]["status"], "ok")

    async def test_tool_response_payload_preserves_advisory_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _FakeSession(
                payload={
                    "available": True,
                    "state": "recorded_observation",
                    "prediction_detection_advisory_evidence": {
                        "available": True,
                        "state": "advisory_matched",
                        "advisory_count": 1,
                        "matched_count": 1,
                        "ambiguous_count": 0,
                        "advisories": [{"decision": "matched", "app_identity_id": "identity-1"}],
                        "provenance": {
                            "identity_verification_authorized": False,
                            "identity_mutation_authorized": False,
                        },
                    },
                    "mutation_authorized": False,
                }
            )
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(investigation_id="inv-advisory", request_id="req-advisory"),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.2)
            self.assertEqual(polled["result_count"], 1)
            result = polled["results"][0]
            self.assertEqual(result["status"], "ok")
            payload = result["result_payload"]
            advisory = payload["prediction_detection_advisory_evidence"]
            self.assertTrue(advisory["available"])
            self.assertEqual(advisory["advisory_count"], 1)
            self.assertFalse(advisory["provenance"]["identity_verification_authorized"])
            self.assertFalse(advisory["provenance"]["identity_mutation_authorized"])
            self.assertFalse(payload["mutation_authorized"])

    async def test_restart_stale_advisory_artifact_is_rejected_in_dispatch_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = _build_minimal_track_evidence_store(root)
            advisory_store_path = root / "latest_tracking_prediction_detection_advisories.json"
            _write_json(
                advisory_store_path,
                {
                    "schema_version": "1.0",
                    "updated_at": 1000.0,
                    "available": True,
                    "summary": {"available": True},
                    "advisories": [
                        {
                            "decision": "matched",
                            "classification": "prediction_detection_advisory",
                            "reason": None,
                            "app_identity_id": "identity-1",
                            "candidate_yolo_track_id": "track-1",
                            "source_yolo_track_id": "track-src",
                            "match_metric": "pixel_distance",
                            "match_distance": 10.0,
                            "match_threshold": 120.0,
                            "normalized_score": 0.08,
                            "predicted_for_timestamp": 1000.0,
                            "expires_at": 1000.5,
                            "advisory_created_at": 1000.0,
                        }
                    ],
                },
            )

            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _TrackEvidenceToolSession(
                evidence_root=evidence_root,
                advisory_store_path=advisory_store_path,
            )
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(
                    investigation_id="inv-restart-stale",
                    request_id="req-restart-stale",
                    arguments={
                        "track_id": "track-1",
                        "now_timestamp": 1002.0,
                    },
                ),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.2)
            self.assertEqual(polled["result_count"], 1)
            result = polled["results"][0]
            self.assertEqual(result["status"], "ok")
            payload = result["result_payload"]
            advisory = payload["prediction_detection_advisory_evidence"]
            self.assertFalse(advisory["available"])
            self.assertEqual(advisory["state"], "no_current_advisory")
            self.assertEqual(advisory["advisory_count"], 0)
            self.assertGreaterEqual(advisory["rejected_count"], 1)
            self.assertFalse(payload["mutation_authorized"])

    async def test_occlusion_reappearance_advisory_flows_through_ipc_and_stays_non_authoritative(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = _build_minimal_track_evidence_store(root)
            advisory_store_path = root / "latest_tracking_prediction_detection_advisories.json"

            registry, app_identity_id = _seed_temporarily_lost_identity()
            snapshot = registry.snapshot()
            state = SharedDashboardState()
            state.tracking_identity_registry_enabled = True
            state.tracking_identity_registry = registry
            state.calibration_status = "loaded"
            state.latest_tracking_prediction_evidence_by_identity = {
                app_identity_id: {
                    "app_identity_id": app_identity_id,
                    "source_yolo_track_id": "track-src",
                    "estimate_id": "est-1",
                    "source_generated_at": 1000.2,
                    "source_identity_registry_generation": int(snapshot["generation"]),
                    "source_identity_registry_version": int(snapshot["version"]),
                    "source_estimated_at": 1000.2,
                    "source_verification_timestamp": 1000.2,
                    "predicted_for_timestamp": 1000.4,
                    "expires_at": 1001.2,
                    "coordinate_system": "calibrated_ground_plane",
                    "ground_coordinate_mode": "calibrated_metric",
                    "coordinate_unit": "meters",
                    "estimated_pixel_position": {"x": 100.0, "y": 80.0},
                    "estimated_ground_position": {"x": 2.0, "z": 3.0, "unit": "meters"},
                    "uncertainty": ["brief_occlusion"],
                    "classification": "occlusion_candidate",
                    "source_tracking_message_ids": ["msg-1"],
                    "source_verification_observation_id": "obs-1",
                    "source_verification_message_id": "verify-1",
                    "validation": {"valid": True},
                    "source_feedback_expires_at": 1001.2,
                    "promoted_at": 1000.2,
                }
            }

            with patch(
                "camera_tracker.dashboard.tracking_loop.LATEST_TRACKING_PREDICTION_DETECTION_ADVISORIES_PATH",
                advisory_store_path,
            ):
                _build_prediction_detection_advisories(
                    state=state,
                    now=1000.4,
                    tracking_candidates=[
                        _candidate(
                            detection_id="reappear",
                            yolo_track_id="track-1",
                            timestamp=1000.4,
                            ground_x=2.1,
                            ground_z=3.1,
                        )
                    ],
                )

            dashboard_transport = _transport(root, role="dashboard")
            orchestration_transport = _transport(root, role="orchestration")
            session = _TrackEvidenceToolSession(
                evidence_root=evidence_root,
                advisory_store_path=advisory_store_path,
            )
            now = time.time()

            dashboard_transport.dashboard_submit_decision_request(
                decision=_decision(
                    investigation_id="inv-occlusion-e2e",
                    request_id="req-occlusion-e2e",
                    arguments={
                        "track_id": "track-1",
                        "now_timestamp": 1000.5,
                    },
                ),
                now_timestamp=now,
            )

            await main._run_tracking_decision_ipc_mcp_cycle(
                session=session,
                transport=orchestration_transport,
                max_requests_per_cycle=8,
                tool_timeout_seconds=0.5,
            )

            polled = dashboard_transport.dashboard_poll_results(now_timestamp=now + 0.2)
            self.assertEqual(polled["result_count"], 1)
            result = polled["results"][0]
            self.assertEqual(result["status"], "ok")
            payload = result["result_payload"]
            advisory = payload["prediction_detection_advisory_evidence"]
            motion = payload["observation_motion_consistency_assessment"]

            self.assertTrue(advisory["available"])
            self.assertEqual(advisory["state"], "advisory_matched")
            self.assertEqual(advisory["advisory_count"], 1)
            self.assertEqual(advisory["matched_count"], 1)
            self.assertEqual(advisory["ambiguous_count"], 0)
            self.assertEqual(advisory["advisories"][0]["decision"], "matched")
            self.assertEqual(advisory["advisories"][0]["classification"], "prediction_detection_advisory")
            self.assertEqual(advisory["advisories"][0]["app_identity_id"], app_identity_id)
            self.assertEqual(advisory["advisories"][0]["candidate_yolo_track_id"], "track-1")

            self.assertFalse(motion["available"])
            self.assertEqual(motion["motion_consistency"], "insufficient_evidence")
            self.assertEqual(motion["state"], "insufficient_history")
            self.assertIn("obs-1", motion["supporting_observation_ids"])
            self.assertIn("insufficient_history", motion["uncertainty"])
            self.assertFalse(motion["provenance"]["identity_verification_authorized"])
            self.assertFalse(motion["provenance"]["identity_mutation_authorized"])

            self.assertFalse(payload["mutation_authorized"])
            self.assertFalse(advisory["provenance"]["identity_verification_authorized"])
            self.assertFalse(advisory["provenance"]["identity_mutation_authorized"])

            lookup = dashboard_transport.lookup_results_for_request(
                investigation_id="inv-occlusion-e2e",
                request_id="req-occlusion-e2e",
                tool_name="get_track_evidence_history",
                now_timestamp=now + 0.25,
            )
            self.assertEqual(lookup["result_count"], 1)
            lookup_payload = lookup["results"][0]["result_payload"]
            self.assertEqual(lookup_payload.get("message_count"), 1)

            assessment_payload = {
                "available": True,
                "state": "observation_follow_up_completed",
                "track_id": "track-1",
                "summary": "candidate identity continuity supported but conflicting cues remain",
                "supporting_observation_ids": ["obs-1", "obs-occlusion-reappear"],
                "conflicting_evidence": ["occlusion_overlap_candidate"],
                "uncertainties": ["identity_ambiguity", "occlusion_overlap"],
                "needs_more_observations": True,
                "decision": {
                    "action": "inconclusive",
                    "reason": "conflicting_identity_evidence",
                },
                "provenance": {
                    "source": "observation_follow_up_llm",
                    "identity_verification_authorized": False,
                    "identity_mutation_authorized": False,
                },
            }
            publish_assessment = dashboard_transport.dashboard_register_observation_follow_up_assessment(
                investigation_id="inv-occlusion-e2e",
                request_id="req-occlusion-e2e",
                tool_name="get_track_evidence_history",
                idempotency_key="inv-occlusion-e2e:req-occlusion-e2e:get_track_evidence_history",
                track_id="track-1",
                assessment=assessment_payload,
                now_timestamp=now + 0.3,
            )
            self.assertTrue(publish_assessment["published"])

            tracking_state = SharedDashboardState()
            tracking_state.tracking_decision_ipc_enabled = True
            tracking_state.tracking_decision_ipc_transport = _transport(root, role="dashboard")
            tracking_state.tracking_decision_investigations["inv-occlusion-e2e"] = {
                "investigation_id": "inv-occlusion-e2e",
                "request_id": "req-occlusion-e2e",
                "tool_name": "get_track_evidence_history",
                "correlation_id": "corr-occlusion-e2e",
                "initial_decision": {
                    "action": "request_additional_tracking_evidence",
                    "investigation_id": "inv-occlusion-e2e",
                },
                "evidence_references": {
                    "tracking_message_id": "msg-1",
                    "frame_reference": "evidence://frame/frame-abc",
                },
                "tool_calls": 1,
                "iterations": 1,
                "terminal": False,
                "follow_up_submitted": False,
                "follow_up_completed": False,
                "result_status": "ok",
                "result_payload": dict(lookup_payload),
                "result_key": "inv-occlusion-e2e:req-occlusion-e2e:get_track_evidence_history",
                "updated_at": now + 0.35,
            }

            captured_follow_up_contexts: list[dict[str, Any]] = []

            def _capture_submit(**kwargs):
                follow_up = kwargs.get("follow_up_context")
                if isinstance(follow_up, dict):
                    captured_follow_up_contexts.append(dict(follow_up))
                return True

            with patch.object(
                dashboard_tracking_loop,
                "submit_tracking_runtime_candidates",
                side_effect=_capture_submit,
            ):
                dashboard_tracking_loop._consume_tracking_decision_results_if_enabled(
                    state=tracking_state,
                    tracking_runtime=SimpleNamespace(),
                    frame=SimpleNamespace(shape=(10, 10, 3)),
                    tracking_candidates=[],
                    now=now + 0.4,
                )

            self.assertEqual(len(captured_follow_up_contexts), 1)
            follow_up_context = captured_follow_up_contexts[0]
            self.assertEqual(follow_up_context.get("investigation_id"), "inv-occlusion-e2e")
            self.assertEqual(follow_up_context.get("request_id"), "req-occlusion-e2e")
            self.assertEqual(
                follow_up_context.get("idempotency_key"),
                "inv-occlusion-e2e:req-occlusion-e2e:get_track_evidence_history:observation_follow_up_assessment",
            )
            self.assertEqual(follow_up_context.get("correlation_id"), "corr-occlusion-e2e")

            follow_up_mcp_result = follow_up_context.get("mcp_result")
            self.assertIsInstance(follow_up_mcp_result, dict)
            assert isinstance(follow_up_mcp_result, dict)

            messages = follow_up_mcp_result.get("messages")
            self.assertIsInstance(messages, list)
            assert isinstance(messages, list)
            self.assertGreaterEqual(len(messages), 1)
            first_message = messages[0]
            self.assertIsInstance(first_message, dict)
            assert isinstance(first_message, dict)
            self.assertIn("model_depth", first_message)

            follow_up_advisory = follow_up_mcp_result.get("prediction_detection_advisory_evidence")
            self.assertIsInstance(follow_up_advisory, dict)
            assert isinstance(follow_up_advisory, dict)
            self.assertTrue(follow_up_advisory.get("available"))
            self.assertFalse(follow_up_advisory["provenance"]["identity_verification_authorized"])
            self.assertFalse(follow_up_advisory["provenance"]["identity_mutation_authorized"])

            follow_up_assessment = follow_up_mcp_result.get("observation_llm_follow_up_assessment")
            self.assertIsInstance(follow_up_assessment, dict)
            assert isinstance(follow_up_assessment, dict)
            self.assertEqual(follow_up_assessment.get("decision", {}).get("action"), "inconclusive")
            self.assertIn("obs-occlusion-reappear", follow_up_assessment.get("supporting_observation_ids", []))
            self.assertIn("occlusion_overlap_candidate", follow_up_assessment.get("conflicting_evidence", []))
            self.assertIn("identity_ambiguity", follow_up_assessment.get("uncertainties", []))

            follow_up_assessment_provenance = follow_up_mcp_result.get(
                "observation_llm_follow_up_assessment_provenance",
                {},
            )
            self.assertFalse(follow_up_assessment_provenance.get("identity_verification_authorized", True))
            self.assertFalse(follow_up_assessment_provenance.get("identity_mutation_authorized", True))
            self.assertFalse(follow_up_mcp_result.get("mutation_authorized", True))

            self.assertIsNone(registry.get_identity_for_yolo_track("track-1"))
            identity_record = registry.get_record(app_identity_id)
            self.assertIsNotNone(identity_record)
            assert identity_record is not None
            self.assertEqual(identity_record.status, "temporarily_lost")

    async def test_observation_supported_assessment_is_forwarded_for_tracking_follow_up_without_identity_mutation(self) -> None:
        follow_up_context, registry, app_identity_id = await self._run_observation_assessment_follow_up_handoff(
            investigation_id="inv-assessment-supported",
            request_id="req-assessment-supported",
            assessment_payload={
                "available": True,
                "state": "observation_follow_up_completed",
                "track_id": "track-1",
                "summary": "continuity supported and identity association is likely",
                "supporting_observation_ids": ["obs-1", "obs-supported"],
                "conflicting_evidence": [],
                "uncertainties": ["brief_occlusion"],
                "needs_more_observations": False,
                "decision": {
                    "action": "propose_identity_association",
                    "reason": "observation_supports_continuity",
                },
                "provenance": {
                    "source": "observation_follow_up_llm",
                    "identity_verification_authorized": False,
                    "identity_mutation_authorized": False,
                },
            },
        )

        self.assertEqual(follow_up_context.get("investigation_id"), "inv-assessment-supported")
        self.assertEqual(follow_up_context.get("request_id"), "req-assessment-supported")
        self.assertEqual(
            follow_up_context.get("idempotency_key"),
            "inv-assessment-supported:req-assessment-supported:get_track_evidence_history:observation_follow_up_assessment",
        )

        mcp_result = follow_up_context.get("mcp_result")
        self.assertIsInstance(mcp_result, dict)
        assert isinstance(mcp_result, dict)
        assessment = mcp_result.get("observation_llm_follow_up_assessment")
        self.assertIsInstance(assessment, dict)
        assert isinstance(assessment, dict)
        self.assertEqual(assessment.get("decision", {}).get("action"), "propose_identity_association")
        self.assertEqual(assessment.get("needs_more_observations"), False)
        self.assertFalse(mcp_result.get("mutation_authorized", True))

        self.assertIsNone(registry.get_identity_for_yolo_track("track-1"))
        identity_record = registry.get_record(app_identity_id)
        self.assertIsNotNone(identity_record)
        assert identity_record is not None
        self.assertEqual(identity_record.status, "temporarily_lost")

    async def test_observation_conflicting_assessment_is_forwarded_as_inconclusive_with_non_authoritative_provenance(self) -> None:
        follow_up_context, registry, app_identity_id = await self._run_observation_assessment_follow_up_handoff(
            investigation_id="inv-assessment-conflicting",
            request_id="req-assessment-conflicting",
            assessment_payload={
                "available": True,
                "state": "observation_follow_up_completed",
                "track_id": "track-1",
                "summary": "identity continuity is ambiguous due to conflicting cues",
                "supporting_observation_ids": ["obs-1", "obs-conflicting"],
                "conflicting_evidence": ["motion_direction_mismatch"],
                "uncertainties": ["identity_ambiguity", "occlusion_overlap"],
                "needs_more_observations": True,
                "decision": {
                    "action": "inconclusive",
                    "reason": "conflicting_identity_evidence",
                },
                "provenance": {
                    "source": "observation_follow_up_llm",
                    "identity_verification_authorized": False,
                    "identity_mutation_authorized": False,
                },
            },
        )

        mcp_result = follow_up_context.get("mcp_result")
        self.assertIsInstance(mcp_result, dict)
        assert isinstance(mcp_result, dict)
        assessment = mcp_result.get("observation_llm_follow_up_assessment")
        self.assertIsInstance(assessment, dict)
        assert isinstance(assessment, dict)
        self.assertEqual(assessment.get("decision", {}).get("action"), "inconclusive")
        self.assertIn("motion_direction_mismatch", assessment.get("conflicting_evidence", []))
        self.assertTrue(assessment.get("needs_more_observations"))
        self.assertFalse(mcp_result.get("mutation_authorized", True))

        self.assertIsNone(registry.get_identity_for_yolo_track("track-1"))
        identity_record = registry.get_record(app_identity_id)
        self.assertIsNotNone(identity_record)
        assert identity_record is not None
        self.assertEqual(identity_record.status, "temporarily_lost")

    async def test_observation_insufficient_assessment_is_forwarded_with_additional_evidence_request_signal(self) -> None:
        follow_up_context, registry, app_identity_id = await self._run_observation_assessment_follow_up_handoff(
            investigation_id="inv-assessment-insufficient",
            request_id="req-assessment-insufficient",
            assessment_payload={
                "available": True,
                "state": "observation_follow_up_completed",
                "track_id": "track-1",
                "summary": "not enough observation evidence yet",
                "supporting_observation_ids": ["obs-1"],
                "conflicting_evidence": [],
                "uncertainties": ["insufficient_history", "low_visibility"],
                "needs_more_observations": True,
                "decision": {
                    "action": "request_additional_tracking_evidence",
                    "reason": "insufficient_observation_evidence",
                },
                "provenance": {
                    "source": "observation_follow_up_llm",
                    "identity_verification_authorized": False,
                    "identity_mutation_authorized": False,
                },
            },
        )

        mcp_result = follow_up_context.get("mcp_result")
        self.assertIsInstance(mcp_result, dict)
        assert isinstance(mcp_result, dict)
        assessment = mcp_result.get("observation_llm_follow_up_assessment")
        self.assertIsInstance(assessment, dict)
        assert isinstance(assessment, dict)
        self.assertEqual(assessment.get("decision", {}).get("action"), "request_additional_tracking_evidence")
        self.assertEqual(assessment.get("decision", {}).get("reason"), "insufficient_observation_evidence")
        self.assertIn("insufficient_history", assessment.get("uncertainties", []))
        self.assertTrue(assessment.get("needs_more_observations"))
        self.assertFalse(mcp_result.get("mutation_authorized", True))

        self.assertIsNone(registry.get_identity_for_yolo_track("track-1"))
        identity_record = registry.get_record(app_identity_id)
        self.assertIsNotNone(identity_record)
        assert identity_record is not None
        self.assertEqual(identity_record.status, "temporarily_lost")

    async def test_follow_up_assessment_drives_guarded_reassociation_apply_and_reject_paths(self) -> None:
        follow_up_context, registry, source_identity_id = await self._run_observation_assessment_follow_up_handoff(
            investigation_id="inv-assessment-reassociation",
            request_id="req-assessment-reassociation",
            assessment_payload={
                "available": True,
                "state": "observation_follow_up_completed",
                "track_id": "track-1",
                "summary": "continuity supported and association is likely",
                "supporting_observation_ids": ["obs-1", "obs-reassoc"],
                "conflicting_evidence": [],
                "uncertainties": ["brief_occlusion"],
                "needs_more_observations": False,
                "decision": {
                    "action": "propose_identity_association",
                    "reason": "observation_supports_continuity",
                },
                "provenance": {
                    "source": "observation_follow_up_llm",
                    "identity_verification_authorized": False,
                    "identity_mutation_authorized": False,
                },
            },
        )

        mcp_result = follow_up_context.get("mcp_result")
        self.assertIsInstance(mcp_result, dict)
        assert isinstance(mcp_result, dict)
        follow_up_assessment = mcp_result.get("observation_llm_follow_up_assessment")
        self.assertIsInstance(follow_up_assessment, dict)
        assert isinstance(follow_up_assessment, dict)
        self.assertEqual(follow_up_assessment.get("decision", {}).get("action"), "propose_identity_association")
        self.assertFalse(mcp_result.get("mutation_authorized", True))

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            evidence_root = _build_minimal_track_evidence_store(root)
            intents_path = root / "tracking_identity_reassociation_intents.json"
            ack_path = root / "tracking_identity_reassociation_ack_ledger.json"

            registry.process_detections(
                now=1000.45,
                detections=[
                    _candidate(
                        detection_id="det-track-1-provisional",
                        yolo_track_id="track-1",
                        timestamp=1000.45,
                        ground_x=2.1,
                        ground_z=3.1,
                    )
                ],
            )
            provisional_owner_id = registry.get_identity_for_yolo_track("track-1")
            self.assertIsNotNone(provisional_owner_id)
            assert provisional_owner_id is not None
            self.assertNotEqual(provisional_owner_id, source_identity_id)

            snapshot = registry.snapshot()
            first_result = _verification_result_for_reassociation(
                request_id="req-reassoc-apply",
                investigation_id="inv-assessment-reassociation",
                track_id="track-1",
                evidence_message_id="msg-1",
                observation_id="obs-verify-apply",
                verification_timestamp=1000.5,
                evidence_detection_reference="evidence://detection/detref-abc",
                frame_reference="evidence://frame/frame-abc",
                proposed_app_identity_id=source_identity_id,
                identity_snapshot_generation=int(snapshot["generation"]),
                identity_snapshot_version=int(snapshot["version"]),
                verification_status="supported",
                identity_consistency="consistent",
            )

            publisher = IdentityReassociationIntentPublisher(
                artifact_path=intents_path,
                ack_ledger_path=ack_path,
                evidence_root_dir=evidence_root,
            )
            publish_apply_summary = publisher.publish_from_results([first_result], now_timestamp=1000.55)
            self.assertEqual(publish_apply_summary["accepted"], 1)

            consumer = IdentityReassociationIntentConsumer(
                intents_path=intents_path,
                ack_ledger_path=ack_path,
                evidence_root_dir=evidence_root,
                enabled=True,
            )
            current_candidate = _candidate(
                detection_id="det-track-1-live",
                yolo_track_id="track-1",
                timestamp=1000.6,
                ground_x=2.1,
                ground_z=3.1,
            )
            current_candidate.detection_reference = "fdet-1000500-0-det-1-track-1"

            consume_apply_summary = consumer.poll_and_apply(
                registry=registry,
                tracking_candidates=[current_candidate],
                now_timestamp=1000.6,
            )
            self.assertFalse(consume_apply_summary.get("skipped", False), consume_apply_summary)
            self.assertEqual(consume_apply_summary["processed"], 1)
            self.assertEqual(consume_apply_summary["applied"], 1)
            self.assertEqual(consume_apply_summary["rejected"], 0)
            self.assertEqual(registry.get_identity_for_yolo_track("track-1"), source_identity_id)

            snapshot_reject = registry.snapshot()
            second_result = _verification_result_for_reassociation(
                request_id="req-reassoc-reject",
                investigation_id="inv-assessment-reassociation-reject",
                track_id="track-1",
                evidence_message_id="msg-1",
                observation_id="obs-verify-reject",
                verification_timestamp=1000.78,
                evidence_detection_reference="evidence://detection/detref-abc",
                frame_reference="evidence://frame/frame-abc",
                proposed_app_identity_id=source_identity_id,
                identity_snapshot_generation=int(snapshot_reject["generation"]),
                identity_snapshot_version=int(snapshot_reject["version"]),
                verification_status="supported",
                identity_consistency="inconsistent",
            )

            publish_reject_summary = publisher.publish_from_results([second_result], now_timestamp=1000.79)
            self.assertEqual(publish_reject_summary["accepted"], 0)
            self.assertEqual(publish_reject_summary["rejected"], 1)

            current_candidate.detection_reference = "fdet-1000500-0-det-1-track-1"
            consume_reject_summary = consumer.poll_and_apply(
                registry=registry,
                tracking_candidates=[current_candidate],
                now_timestamp=1000.9,
            )
            self.assertFalse(consume_reject_summary.get("skipped", False), consume_reject_summary)
            self.assertEqual(consume_reject_summary["processed"], 0)
            self.assertEqual(consume_reject_summary["applied"], 0)
            self.assertEqual(consume_reject_summary["rejected"], 0)

            self.assertEqual(registry.get_identity_for_yolo_track("track-1"), source_identity_id)


class TestDecisionIpcNonBlockingLoop(unittest.IsolatedAsyncioTestCase):
    async def test_monitor_movement_runs_ipc_scheduler_independent_of_tracking_interval(self) -> None:
        tracking_calls = 0
        decision_calls = 0

        async def run_tracking_cycle(_session, _address) -> None:
            nonlocal tracking_calls
            tracking_calls += 1
            await asyncio.sleep(0.35)
            raise KeyboardInterrupt()

        async def run_agent_ops_pipeline_fn(*_args, **_kwargs) -> dict:
            return {
                "agent_ops_enabled": False,
                "agent_ops_summary_enabled": False,
                "depth_summary_enabled": False,
                "completed_cycle_increment": 0,
            }

        async def decision_cycle() -> dict[str, int]:
            nonlocal decision_calls
            decision_calls += 1
            await asyncio.sleep(0.01)
            return {"published_count": 0}

        with self.assertRaises(KeyboardInterrupt):
            await runtime_flow.monitor_movement(
                session=SimpleNamespace(),
                tracking_address=("127.0.0.1", 5005),
                analysis_interval_seconds=0.5,
                enable_agent_ops_heartbeat=False,
                agent_ops_interval_seconds=999.0,
                agent_ops_max_tracks=2,
                agent_ops_summary_every_cycles=10,
                agent_ops_summary_window_size=10,
                handoff_degraded_warn_rate=0.1,
                handoff_degraded_critical_rate=0.3,
                depth_coverage_summary_enabled=False,
                depth_coverage_summary_every_cycles=10,
                depth_coverage_sample_limit=10,
                run_tracking_cycle_fn=run_tracking_cycle,
                run_agent_ops_pipeline_fn=run_agent_ops_pipeline_fn,
                emit=lambda _message: None,
                decision_ipc_fixture_cycle_fn=decision_cycle,
                decision_ipc_interval_seconds=0.05,
            )

        self.assertEqual(tracking_calls, 1)
        self.assertGreaterEqual(decision_calls, 3)

    async def test_monitor_movement_starts_decision_cycle_before_slow_tracking_call(self) -> None:
        tracking_calls = 0
        decision_started = asyncio.Event()

        async def run_tracking_cycle(_session, _address) -> None:
            nonlocal tracking_calls
            tracking_calls += 1
            await asyncio.sleep(0.05)
            raise KeyboardInterrupt()

        async def run_agent_ops_pipeline_fn(*_args, **_kwargs) -> dict:
            return {
                "agent_ops_enabled": False,
                "agent_ops_summary_enabled": False,
                "depth_summary_enabled": False,
                "completed_cycle_increment": 0,
            }

        async def decision_cycle() -> dict[str, int]:
            decision_started.set()
            await asyncio.sleep(0.01)
            return {"published_count": 0}

        with self.assertRaises(KeyboardInterrupt):
            await runtime_flow.monitor_movement(
                session=SimpleNamespace(),
                tracking_address=("127.0.0.1", 5005),
                analysis_interval_seconds=0.0,
                enable_agent_ops_heartbeat=False,
                agent_ops_interval_seconds=999.0,
                agent_ops_max_tracks=2,
                agent_ops_summary_every_cycles=10,
                agent_ops_summary_window_size=10,
                handoff_degraded_warn_rate=0.1,
                handoff_degraded_critical_rate=0.3,
                depth_coverage_summary_enabled=False,
                depth_coverage_summary_every_cycles=10,
                depth_coverage_sample_limit=10,
                run_tracking_cycle_fn=run_tracking_cycle,
                run_agent_ops_pipeline_fn=run_agent_ops_pipeline_fn,
                emit=lambda _message: None,
                decision_ipc_fixture_cycle_fn=decision_cycle,
            )

        self.assertEqual(tracking_calls, 1)
        self.assertTrue(decision_started.is_set())

    async def test_monitor_movement_cancels_running_decision_cycle_on_shutdown(self) -> None:
        cancellation_observed = asyncio.Event()

        async def run_tracking_cycle(_session, _address) -> None:
            await asyncio.sleep(0)
            raise KeyboardInterrupt()

        async def run_agent_ops_pipeline_fn(*_args, **_kwargs) -> dict:
            return {
                "agent_ops_enabled": False,
                "agent_ops_summary_enabled": False,
                "depth_summary_enabled": False,
                "completed_cycle_increment": 0,
            }

        async def blocking_decision_cycle() -> dict[str, int]:
            try:
                await asyncio.sleep(60.0)
            except asyncio.CancelledError:
                cancellation_observed.set()
                raise
            return {"published_count": 0}

        with self.assertRaises(KeyboardInterrupt):
            await runtime_flow.monitor_movement(
                session=SimpleNamespace(),
                tracking_address=("127.0.0.1", 5005),
                analysis_interval_seconds=0.0,
                enable_agent_ops_heartbeat=False,
                agent_ops_interval_seconds=999.0,
                agent_ops_max_tracks=2,
                agent_ops_summary_every_cycles=10,
                agent_ops_summary_window_size=10,
                handoff_degraded_warn_rate=0.1,
                handoff_degraded_critical_rate=0.3,
                depth_coverage_summary_enabled=False,
                depth_coverage_summary_every_cycles=10,
                depth_coverage_sample_limit=10,
                run_tracking_cycle_fn=run_tracking_cycle,
                run_agent_ops_pipeline_fn=run_agent_ops_pipeline_fn,
                emit=lambda _message: None,
                decision_ipc_fixture_cycle_fn=blocking_decision_cycle,
            )

        self.assertTrue(cancellation_observed.is_set())

    async def test_monitor_movement_does_not_block_on_slow_decision_cycle(self) -> None:
        tracking_calls = 0

        async def run_tracking_cycle(_session, _address) -> None:
            nonlocal tracking_calls
            tracking_calls += 1
            if tracking_calls >= 3:
                raise KeyboardInterrupt()

        async def run_agent_ops_pipeline_fn(*_args, **_kwargs) -> dict:
            return {
                "agent_ops_enabled": False,
                "agent_ops_summary_enabled": False,
                "depth_summary_enabled": False,
                "completed_cycle_increment": 0,
            }

        async def slow_decision_cycle() -> dict[str, int]:
            await asyncio.sleep(0.2)
            return {"published_count": 0}

        started_at = time.perf_counter()
        with self.assertRaises(KeyboardInterrupt):
            await runtime_flow.monitor_movement(
                session=SimpleNamespace(),
                tracking_address=("127.0.0.1", 5005),
                analysis_interval_seconds=0.0,
                enable_agent_ops_heartbeat=False,
                agent_ops_interval_seconds=999.0,
                agent_ops_max_tracks=2,
                agent_ops_summary_every_cycles=10,
                agent_ops_summary_window_size=10,
                handoff_degraded_warn_rate=0.1,
                handoff_degraded_critical_rate=0.3,
                depth_coverage_summary_enabled=False,
                depth_coverage_summary_every_cycles=10,
                depth_coverage_sample_limit=10,
                run_tracking_cycle_fn=run_tracking_cycle,
                run_agent_ops_pipeline_fn=run_agent_ops_pipeline_fn,
                emit=lambda _message: None,
                decision_ipc_fixture_cycle_fn=slow_decision_cycle,
            )
        elapsed = time.perf_counter() - started_at

        self.assertGreaterEqual(tracking_calls, 3)
        self.assertLess(elapsed, 0.2)


class TestDecisionIpcDisabledBehavior(unittest.TestCase):
    def test_submit_request_is_skipped_when_ipc_disabled(self) -> None:
        state = SharedDashboardState()
        state.tracking_decision_ipc_enabled = False
        state.tracking_decision_ipc_transport = None

        observation = SimpleNamespace(
            decision=_decision(investigation_id="inv-disabled-1", request_id="req-disabled-1"),
            llm_correlation_id="corr-disabled-1",
            uncertainties=[],
        )

        dashboard_tracking_loop._submit_tracking_decision_request_if_enabled(
            state=state,
            tracking_agent_observation=observation,
            now=time.time(),
        )

        self.assertEqual(state.tracking_decision_investigations, {})
        self.assertIsNone(state.latest_tracking_decision_ipc_summary)


if __name__ == "__main__":
    unittest.main()
