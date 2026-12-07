from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from camera_tracker.agents.orchestration.coordinator import AgentCoordinator
from camera_tracker.agents.tracking.estimate_proposals import TrackingEstimateProposalEngine
from camera_tracker.core.contracts import (
    GroundPoint,
    TrackingClaims,
    TrackingEvidenceEnvelope,
    TrackingObservationRecord,
)
from camera_tracker.dashboard.config import (
    TRACKING_MODEL_DEPTH_DEVICE,
    TRACKING_MODEL_DEPTH_ENABLED,
    TRACKING_MODEL_DEPTH_MODEL_PATH,
)


@dataclass(slots=True)
class LinearPixelFixture:
    fixture_id: str
    description: str
    t1: float
    t2: float
    x1: float
    y1: float
    x2: float
    y2: float
    now: float
    horizon_seconds: float


@dataclass(slots=True)
class AcceleratedPixelFixture:
    fixture_id: str
    description: str
    t1: float
    t2: float
    x0: float
    y0: float
    vx0: float
    vy0: float
    ax: float
    ay: float
    now: float
    horizon_seconds: float


@dataclass(slots=True)
class LinearGroundFixture:
    fixture_id: str
    description: str
    unit: str
    t1: float
    t2: float
    x1: float
    z1: float
    x2: float
    z2: float
    now: float
    horizon_seconds: float


def _iso_utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _history_record(
    *,
    observation_id: str,
    track_id: str,
    timestamp: float,
    pixel_x: float,
    pixel_y: float,
    ground_x: float | None = None,
    ground_z: float | None = None,
    ground_unit: str | None = None,
    calibrated: bool = False,
) -> TrackingObservationRecord:
    ground_point = None
    if ground_x is not None and ground_z is not None and isinstance(ground_unit, str):
        ground_point = GroundPoint(x=ground_x, z=ground_z, unit=ground_unit)

    quality_flags = ["calibrated_ground_plane"] if calibrated else ["relative_ground_estimate"]
    return TrackingObservationRecord(
        observation_id=observation_id,
        track_id=track_id,
        timestamp=timestamp,
        source="tracking_frame",
        pixel_x=pixel_x,
        pixel_y=pixel_y,
        ground_point=ground_point,
        confidence=0.95,
        quality_flags=quality_flags,
    )


def _write_envelope_record(root_dir: Path, envelope: TrackingEvidenceEnvelope) -> None:
    envelopes_dir = root_dir / "envelopes"
    envelopes_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "message_id": envelope.message_id,
        "stored_at": envelope.timestamp,
        "validation": {"valid": True, "errors": [], "warnings": []},
        "envelope": envelope.to_dict(),
    }
    (envelopes_dir / f"{envelope.message_id}.json").write_text(json.dumps(payload), encoding="utf-8")


def _feedback_record(
    *,
    track_id: str,
    message_id: str,
    verification_timestamp: float,
    uncertainty: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "feedback_id": f"obsfeedback-{message_id}",
        "verification_request_id": f"req-{message_id}",
        "track_id": track_id,
        "evidence_message_id": message_id,
        "verification_observation_id": f"verify-{message_id}",
        "verification_message_id": message_id,
        "verification_timestamp": verification_timestamp,
        "source": "reasoning_cycle",
        "current_applicability": "current",
        "historical_observation": False,
        "stale_for_current_decisions": False,
        "coordinator_valid": True,
        "validation_outcome": "accepted",
        "submitted_at": verification_timestamp - 0.2,
        "started_at": verification_timestamp - 0.1,
        "finished_at": verification_timestamp,
        "published_at": verification_timestamp,
        "expires_at": verification_timestamp + 10.0,
        "provenance": {"publisher": "verification_queue", "source": "reasoning_cycle"},
        "details": {
            "verification_status": "supported",
            "identity_consistency": "consistent",
            "visibility_status": "occluded",
            "possible_id_switch": False,
            "confidence": 0.95,
            "visual_content_inspected": True,
            "source_evidence_refs": ["evidence://frame/frame-1"],
            "supporting_evidence_refs": ["evidence://frame/frame-1"],
            "contradicting_evidence_refs": [],
            "uncertainty": ["brief_occlusion"] if uncertainty is None else uncertainty,
            "limitations": ["single_view"],
        },
    }


def _linear_truth_at(
    *,
    t: float,
    t1: float,
    t2: float,
    p1: float,
    p2: float,
) -> float:
    dt = t2 - t1
    if dt <= 0.0:
        raise ValueError("Invalid fixture timestamps: t2 must be greater than t1.")
    velocity = (p2 - p1) / dt
    return p2 + velocity * (t - t2)


def _accelerated_truth_at(
    *,
    t: float,
    x0: float,
    v0: float,
    a: float,
) -> float:
    return x0 + (v0 * t) + (0.5 * a * t * t)


def _build_pixel_envelope(
    *,
    message_id: str,
    track_id: str,
    t1: float,
    t2: float,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> TrackingEvidenceEnvelope:
    history = [
        _history_record(
            observation_id=f"obs-{message_id}-1",
            track_id=track_id,
            timestamp=t1,
            pixel_x=x1,
            pixel_y=y1,
        ),
        _history_record(
            observation_id=f"obs-{message_id}-2",
            track_id=track_id,
            timestamp=t2,
            pixel_x=x2,
            pixel_y=y2,
        ),
    ]
    return TrackingEvidenceEnvelope(
        schema_version="1.0",
        message_id=message_id,
        track_id=track_id,
        timestamp=t2,
        tracking_claims=TrackingClaims(
            claimed_resolved_track_id=track_id,
            association_status="accepted",
            possible_id_switch=False,
            visibility_status="visible",
            claim_reasons=["synthetic"],
        ),
        uncertainty=[],
        frame_id="frame-1",
        detection_id="det-1",
        pixel_center=None,
        ground_position=None,
        quality_flags=["position_kind:relative_ground_estimate"],
        track_history=history,
        frame_reference="evidence://frame/frame-1",
        source_evidence_refs=["evidence://frame/frame-1"],
    )


def _build_ground_envelope(
    *,
    message_id: str,
    track_id: str,
    unit: str,
    t1: float,
    t2: float,
    x1: float,
    z1: float,
    x2: float,
    z2: float,
) -> TrackingEvidenceEnvelope:
    history = [
        _history_record(
            observation_id=f"obs-{message_id}-1",
            track_id=track_id,
            timestamp=t1,
            pixel_x=100.0,
            pixel_y=100.0,
            ground_x=x1,
            ground_z=z1,
            ground_unit=unit,
            calibrated=True,
        ),
        _history_record(
            observation_id=f"obs-{message_id}-2",
            track_id=track_id,
            timestamp=t2,
            pixel_x=110.0,
            pixel_y=105.0,
            ground_x=x2,
            ground_z=z2,
            ground_unit=unit,
            calibrated=True,
        ),
    ]
    return TrackingEvidenceEnvelope(
        schema_version="1.0",
        message_id=message_id,
        track_id=track_id,
        timestamp=t2,
        tracking_claims=TrackingClaims(
            claimed_resolved_track_id=track_id,
            association_status="accepted",
            possible_id_switch=False,
            visibility_status="visible",
            claim_reasons=["synthetic"],
        ),
        uncertainty=[],
        frame_id="frame-1",
        detection_id="det-1",
        pixel_center=None,
        ground_position=GroundPoint(x=x2, z=z2, unit=unit),
        quality_flags=["position_kind:calibrated_ground_plane"],
        track_history=history,
        frame_reference="evidence://frame/frame-1",
        source_evidence_refs=["evidence://frame/frame-1"],
    )


def _run_engine_once(
    *,
    root_dir: Path,
    envelope: TrackingEvidenceEnvelope,
    now_timestamp: float,
    horizon_seconds: float,
) -> dict[str, Any]:
    _write_envelope_record(root_dir, envelope)
    engine = TrackingEstimateProposalEngine(
        coordinator=AgentCoordinator(),
        evidence_root_dir=root_dir,
        prediction_horizon_seconds=horizon_seconds,
        max_effective_horizon_seconds=2.0,
        max_verification_age_seconds=10.0,
        max_evidence_age_seconds=10.0,
    )
    feedback = _feedback_record(
        track_id=envelope.track_id,
        message_id=envelope.message_id,
        verification_timestamp=envelope.timestamp + 0.2,
    )
    return engine.generate(
        accepted_feedback_records=[feedback],
        current_tracks={envelope.track_id: object()},
        now_timestamp=now_timestamp,
    )


def _evaluate_linear_pixel_fixture(root_dir: Path, fixture: LinearPixelFixture) -> dict[str, Any]:
    envelope = _build_pixel_envelope(
        message_id=f"msg-{fixture.fixture_id}",
        track_id=f"track-{fixture.fixture_id}",
        t1=fixture.t1,
        t2=fixture.t2,
        x1=fixture.x1,
        y1=fixture.y1,
        x2=fixture.x2,
        y2=fixture.y2,
    )
    result = _run_engine_once(
        root_dir=root_dir,
        envelope=envelope,
        now_timestamp=fixture.now,
        horizon_seconds=fixture.horizon_seconds,
    )
    accepted = result.get("accepted", [])
    if not accepted:
        return {
            "fixture_id": fixture.fixture_id,
            "description": fixture.description,
            "status": "rejected",
            "rejection": result.get("rejected", []),
        }

    proposal = accepted[0]["proposal"]
    predicted_for = float(proposal["predicted_for_timestamp"])
    expected_x = _linear_truth_at(
        t=predicted_for,
        t1=fixture.t1,
        t2=fixture.t2,
        p1=fixture.x1,
        p2=fixture.x2,
    )
    expected_y = _linear_truth_at(
        t=predicted_for,
        t1=fixture.t1,
        t2=fixture.t2,
        p1=fixture.y1,
        p2=fixture.y2,
    )
    pred = proposal.get("estimated_pixel_center") or {}
    predicted_x = float(pred.get("x"))
    predicted_y = float(pred.get("y"))

    err_x = predicted_x - expected_x
    err_y = predicted_y - expected_y
    err_l2 = math.hypot(err_x, err_y)

    return {
        "fixture_id": fixture.fixture_id,
        "description": fixture.description,
        "status": "accepted",
        "mode": "linear_pixel",
        "predicted_for_timestamp": predicted_for,
        "expected": {"x": expected_x, "y": expected_y},
        "predicted": {"x": predicted_x, "y": predicted_y},
        "errors": {
            "x": err_x,
            "y": err_y,
            "l2": err_l2,
            "abs_x": abs(err_x),
            "abs_y": abs(err_y),
        },
        "proposal": {
            "coordinate_system": proposal.get("coordinate_system"),
            "ground_coordinate_mode": proposal.get("ground_coordinate_mode"),
            "prediction_horizon_seconds": proposal.get("prediction_horizon_seconds"),
            "uncertainty": proposal.get("uncertainty", []),
            "estimation_method": proposal.get("estimation_method"),
            "provenance": proposal.get("provenance", {}),
        },
    }


def _evaluate_accelerated_pixel_fixture(root_dir: Path, fixture: AcceleratedPixelFixture) -> dict[str, Any]:
    x1 = _accelerated_truth_at(t=fixture.t1, x0=fixture.x0, v0=fixture.vx0, a=fixture.ax)
    y1 = _accelerated_truth_at(t=fixture.t1, x0=fixture.y0, v0=fixture.vy0, a=fixture.ay)
    x2 = _accelerated_truth_at(t=fixture.t2, x0=fixture.x0, v0=fixture.vx0, a=fixture.ax)
    y2 = _accelerated_truth_at(t=fixture.t2, x0=fixture.y0, v0=fixture.vy0, a=fixture.ay)

    envelope = _build_pixel_envelope(
        message_id=f"msg-{fixture.fixture_id}",
        track_id=f"track-{fixture.fixture_id}",
        t1=fixture.t1,
        t2=fixture.t2,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )
    result = _run_engine_once(
        root_dir=root_dir,
        envelope=envelope,
        now_timestamp=fixture.now,
        horizon_seconds=fixture.horizon_seconds,
    )

    accepted = result.get("accepted", [])
    if not accepted:
        return {
            "fixture_id": fixture.fixture_id,
            "description": fixture.description,
            "status": "rejected",
            "rejection": result.get("rejected", []),
        }

    proposal = accepted[0]["proposal"]
    predicted_for = float(proposal["predicted_for_timestamp"])
    expected_x = _accelerated_truth_at(t=predicted_for, x0=fixture.x0, v0=fixture.vx0, a=fixture.ax)
    expected_y = _accelerated_truth_at(t=predicted_for, x0=fixture.y0, v0=fixture.vy0, a=fixture.ay)

    pred = proposal.get("estimated_pixel_center") or {}
    predicted_x = float(pred.get("x"))
    predicted_y = float(pred.get("y"))

    err_x = predicted_x - expected_x
    err_y = predicted_y - expected_y
    err_l2 = math.hypot(err_x, err_y)

    effective_horizon = predicted_for - fixture.t2
    dt = fixture.t2 - fixture.t1
    theoretical_bias_x = -0.5 * fixture.ax * effective_horizon * (dt + effective_horizon)
    theoretical_bias_y = -0.5 * fixture.ay * effective_horizon * (dt + effective_horizon)

    return {
        "fixture_id": fixture.fixture_id,
        "description": fixture.description,
        "status": "accepted",
        "mode": "accelerated_pixel",
        "predicted_for_timestamp": predicted_for,
        "effective_horizon_seconds": effective_horizon,
        "expected": {"x": expected_x, "y": expected_y},
        "predicted": {"x": predicted_x, "y": predicted_y},
        "errors": {
            "x": err_x,
            "y": err_y,
            "l2": err_l2,
            "abs_x": abs(err_x),
            "abs_y": abs(err_y),
        },
        "theoretical_constant_velocity_bias": {
            "x": theoretical_bias_x,
            "y": theoretical_bias_y,
        },
        "proposal": {
            "coordinate_system": proposal.get("coordinate_system"),
            "ground_coordinate_mode": proposal.get("ground_coordinate_mode"),
            "prediction_horizon_seconds": proposal.get("prediction_horizon_seconds"),
            "uncertainty": proposal.get("uncertainty", []),
            "estimation_method": proposal.get("estimation_method"),
            "provenance": proposal.get("provenance", {}),
        },
    }


def _evaluate_linear_ground_fixture(root_dir: Path, fixture: LinearGroundFixture) -> dict[str, Any]:
    envelope = _build_ground_envelope(
        message_id=f"msg-{fixture.fixture_id}",
        track_id=f"track-{fixture.fixture_id}",
        unit=fixture.unit,
        t1=fixture.t1,
        t2=fixture.t2,
        x1=fixture.x1,
        z1=fixture.z1,
        x2=fixture.x2,
        z2=fixture.z2,
    )
    result = _run_engine_once(
        root_dir=root_dir,
        envelope=envelope,
        now_timestamp=fixture.now,
        horizon_seconds=fixture.horizon_seconds,
    )

    accepted = result.get("accepted", [])
    if not accepted:
        return {
            "fixture_id": fixture.fixture_id,
            "description": fixture.description,
            "status": "rejected",
            "rejection": result.get("rejected", []),
        }

    proposal = accepted[0]["proposal"]
    predicted_for = float(proposal["predicted_for_timestamp"])
    expected_x = _linear_truth_at(
        t=predicted_for,
        t1=fixture.t1,
        t2=fixture.t2,
        p1=fixture.x1,
        p2=fixture.x2,
    )
    expected_z = _linear_truth_at(
        t=predicted_for,
        t1=fixture.t1,
        t2=fixture.t2,
        p1=fixture.z1,
        p2=fixture.z2,
    )

    predicted_ground = proposal.get("estimated_ground_position") or {}
    predicted_x = float(predicted_ground.get("x"))
    predicted_z = float(predicted_ground.get("z"))
    predicted_unit = str(predicted_ground.get("unit"))

    err_x = predicted_x - expected_x
    err_z = predicted_z - expected_z
    err_l2 = math.hypot(err_x, err_z)

    return {
        "fixture_id": fixture.fixture_id,
        "description": fixture.description,
        "status": "accepted",
        "mode": "linear_ground",
        "predicted_for_timestamp": predicted_for,
        "expected": {"x": expected_x, "z": expected_z, "unit": fixture.unit},
        "predicted": {"x": predicted_x, "z": predicted_z, "unit": predicted_unit},
        "errors": {
            "x": err_x,
            "z": err_z,
            "l2": err_l2,
            "abs_x": abs(err_x),
            "abs_z": abs(err_z),
        },
        "proposal": {
            "coordinate_system": proposal.get("coordinate_system"),
            "ground_coordinate_mode": proposal.get("ground_coordinate_mode"),
            "prediction_horizon_seconds": proposal.get("prediction_horizon_seconds"),
            "uncertainty": proposal.get("uncertainty", []),
            "estimation_method": proposal.get("estimation_method"),
            "provenance": proposal.get("provenance", {}),
        },
        "unit_consistency": predicted_unit == fixture.unit,
    }


def _evaluate_contract_checks() -> list[dict[str, Any]]:
    coordinator = AgentCoordinator()

    history = [
        _history_record(
            observation_id="obs-contract-1",
            track_id="track-contract",
            timestamp=1000.0,
            pixel_x=100.0,
            pixel_y=200.0,
            ground_x=1.0,
            ground_z=2.0,
            ground_unit="meters",
            calibrated=True,
        )
    ]
    evidence = TrackingEvidenceEnvelope(
        schema_version="1.0",
        message_id="msg-contract-1",
        track_id="track-contract",
        timestamp=1000.2,
        tracking_claims=TrackingClaims(
            claimed_resolved_track_id="track-contract",
            association_status="accepted",
            possible_id_switch=False,
            visibility_status="visible",
            claim_reasons=["synthetic"],
        ),
        source_evidence_refs=["evidence://frame/frame-1"],
        ground_position=GroundPoint(x=1.2, z=2.1, unit="meters"),
        track_history=history,
        uncertainty=[],
        frame_id="frame-1",
        detection_id="det-1",
    )

    verification = {
        "schema_version": "1.0",
        "observation_id": "verify-contract-1",
        "referenced_track_id": "track-contract",
        "referenced_message_id": "msg-contract-1",
        "timestamp": 1000.3,
        "source_evidence_refs": ["evidence://frame/frame-1"],
        "verification_status": "supported",
        "visibility_status": "visible",
        "identity_consistency": "consistent",
        "possible_id_switch": False,
        "supporting_evidence_refs": ["evidence://frame/frame-1"],
        "contradicting_evidence_refs": [],
        "confidence": 0.9,
        "uncertainty": [],
        "limitations": [],
        "visual_content_inspected": True,
    }

    from camera_tracker.core.contracts import TrackingEstimateProposalEnvelope, VisualVerificationEnvelope, PixelPosition

    base = TrackingEstimateProposalEnvelope(
        schema_version="1.0",
        estimate_id="est-contract-1",
        track_id="track-contract",
        source_tracking_message_ids=["msg-contract-1"],
        source_verification_observation_id="verify-contract-1",
        source_verification_message_id="msg-contract-1",
        coordinate_system="calibrated_ground_plane",
        ground_coordinate_mode="calibrated_metric",
        estimated_at=1001.0,
        prediction_horizon_seconds=0.5,
        predicted_for_timestamp=1001.5,
        expires_at=1002.0,
        uncertainty=["predicted_position"],
        provenance={"source": "synthetic_eval", "prediction_type": "constant_velocity_extrapolation"},
        estimated_pixel_center=PixelPosition(x=300.0, y=220.0),
        estimated_ground_position=GroundPoint(x=2.0, z=2.8, unit="meters"),
        estimation_method="constant_velocity_extrapolation",
    )

    verification_envelope = VisualVerificationEnvelope.from_dict(verification)

    checks: list[dict[str, Any]] = []

    valid_result = coordinator.validate_tracking_estimate_proposal(
        base,
        evidence_by_message_id={"msg-contract-1": evidence},
        verification_by_observation_id={"verify-contract-1": verification_envelope},
        now_timestamp=1001.1,
    )
    checks.append(
        {
            "check": "baseline_valid_contract",
            "expected_valid": True,
            "actual_valid": valid_result.valid,
            "errors": list(valid_result.errors),
        }
    )

    bad_timestamp = TrackingEstimateProposalEnvelope.from_dict(base.to_dict())
    bad_timestamp.predicted_for_timestamp = bad_timestamp.predicted_for_timestamp + 0.2
    timestamp_result = coordinator.validate_tracking_estimate_proposal(
        bad_timestamp,
        evidence_by_message_id={"msg-contract-1": evidence},
        verification_by_observation_id={"verify-contract-1": verification_envelope},
        now_timestamp=1001.1,
    )
    checks.append(
        {
            "check": "timestamp_consistency_rejection",
            "expected_error": "predicted_for_timestamp_mismatch",
            "actual_valid": timestamp_result.valid,
            "errors": list(timestamp_result.errors),
        }
    )

    bad_units = TrackingEstimateProposalEnvelope.from_dict(base.to_dict())
    bad_units.coordinate_system = "relative_image_plane"
    bad_units.ground_coordinate_mode = "calibrated_metric"
    units_result = coordinator.validate_tracking_estimate_proposal(
        bad_units,
        evidence_by_message_id={"msg-contract-1": evidence},
        verification_by_observation_id={"verify-contract-1": verification_envelope},
        now_timestamp=1001.1,
    )
    checks.append(
        {
            "check": "metric_units_coordinate_contract",
            "expected_error": "metric_position_without_calibrated_coordinate_system",
            "actual_valid": units_result.valid,
            "errors": list(units_result.errors),
        }
    )

    no_uncertainty = TrackingEstimateProposalEnvelope.from_dict(base.to_dict())
    no_uncertainty.uncertainty = []
    uncertainty_result = coordinator.validate_tracking_estimate_proposal(
        no_uncertainty,
        evidence_by_message_id={"msg-contract-1": evidence},
        verification_by_observation_id={"verify-contract-1": verification_envelope},
        now_timestamp=1001.1,
    )
    checks.append(
        {
            "check": "uncertainty_required",
            "expected_error": "missing_uncertainty",
            "actual_valid": uncertainty_result.valid,
            "errors": list(uncertainty_result.errors),
        }
    )

    return checks


def _evaluate_engine_rejection_cases(root_dir: Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    insufficient = TrackingEvidenceEnvelope(
        schema_version="1.0",
        message_id="msg-insufficient-history",
        track_id="track-insufficient-history",
        timestamp=2000.0,
        tracking_claims=TrackingClaims(
            claimed_resolved_track_id="track-insufficient-history",
            association_status="accepted",
            possible_id_switch=False,
            visibility_status="visible",
            claim_reasons=["synthetic"],
        ),
        uncertainty=[],
        frame_id="frame-1",
        detection_id="det-1",
        quality_flags=["position_kind:relative_ground_estimate"],
        track_history=[
            _history_record(
                observation_id="obs-insufficient-1",
                track_id="track-insufficient-history",
                timestamp=1999.8,
                pixel_x=80.0,
                pixel_y=120.0,
            )
        ],
        source_evidence_refs=["evidence://frame/frame-1"],
    )

    _write_envelope_record(root_dir, insufficient)
    engine = TrackingEstimateProposalEngine(
        coordinator=AgentCoordinator(),
        evidence_root_dir=root_dir,
        prediction_horizon_seconds=0.5,
        max_effective_horizon_seconds=2.0,
        max_verification_age_seconds=10.0,
        max_evidence_age_seconds=10.0,
    )
    result_insufficient = engine.generate(
        accepted_feedback_records=[
            _feedback_record(
                track_id="track-insufficient-history",
                message_id="msg-insufficient-history",
                verification_timestamp=2000.2,
            )
        ],
        current_tracks={"track-insufficient-history": object()},
        now_timestamp=2000.3,
    )
    cases.append(
        {
            "case": "insufficient_history",
            "accepted_count": result_insufficient.get("accepted_count"),
            "rejected": result_insufficient.get("rejected", []),
        }
    )

    invalid_coords = TrackingEvidenceEnvelope(
        schema_version="1.0",
        message_id="msg-invalid-coords",
        track_id="track-invalid-coords",
        timestamp=2100.0,
        tracking_claims=TrackingClaims(
            claimed_resolved_track_id="track-invalid-coords",
            association_status="accepted",
            possible_id_switch=False,
            visibility_status="visible",
            claim_reasons=["synthetic"],
        ),
        uncertainty=[],
        frame_id="frame-1",
        detection_id="det-1",
        quality_flags=["position_kind:relative_ground_estimate"],
        track_history=[
            _history_record(
                observation_id="obs-invalid-1",
                track_id="track-invalid-coords",
                timestamp=2099.5,
                pixel_x=float("nan"),
                pixel_y=90.0,
            ),
            _history_record(
                observation_id="obs-invalid-2",
                track_id="track-invalid-coords",
                timestamp=2100.0,
                pixel_x=20.0,
                pixel_y=95.0,
            ),
        ],
        source_evidence_refs=["evidence://frame/frame-1"],
    )
    _write_envelope_record(root_dir, invalid_coords)
    result_invalid = engine.generate(
        accepted_feedback_records=[
            _feedback_record(
                track_id="track-invalid-coords",
                message_id="msg-invalid-coords",
                verification_timestamp=2100.2,
            )
        ],
        current_tracks={"track-invalid-coords": object()},
        now_timestamp=2100.3,
    )
    cases.append(
        {
            "case": "invalid_coordinate_input",
            "accepted_count": result_invalid.get("accepted_count"),
            "rejected": result_invalid.get("rejected", []),
        }
    )

    return cases


def _infer_error_unit(fixture_result: dict[str, Any]) -> str | None:
    expected = fixture_result.get("expected")
    if isinstance(expected, dict):
        candidate = expected.get("unit")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    predicted = fixture_result.get("predicted")
    if isinstance(predicted, dict):
        candidate = predicted.get("unit")
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()

    mode = fixture_result.get("mode")
    if isinstance(mode, str) and mode.endswith("_pixel"):
        return "pixels"

    return None


def _build_unit_separated_aggregate_error(fixture_results: list[dict[str, Any]]) -> dict[str, Any]:
    accepted_with_errors = [
        item
        for item in fixture_results
        if item.get("status") == "accepted" and isinstance(item.get("errors"), dict)
    ]

    error_values_by_unit: dict[str, list[float]] = {}
    for item in accepted_with_errors:
        errors = item.get("errors")
        if not isinstance(errors, dict):
            continue
        l2_value = errors.get("l2")
        if not isinstance(l2_value, (int, float)):
            continue
        unit = _infer_error_unit(item)
        if unit is None:
            continue
        error_values_by_unit.setdefault(unit, []).append(float(l2_value))

    by_unit: dict[str, dict[str, float | int | str]] = {}
    classified_count = 0
    for unit in sorted(error_values_by_unit.keys()):
        values = error_values_by_unit[unit]
        if not values:
            continue
        classified_count += len(values)
        by_unit[unit] = {
            "unit": unit,
            "accepted_fixture_count": len(values),
            "max_l2_error": max(values),
            "mean_l2_error": (sum(values) / len(values)),
        }

    return {
        "total_accepted_fixture_count": len(accepted_with_errors),
        "unit_classified_accepted_fixture_count": classified_count,
        "unit_unclassified_accepted_fixture_count": (len(accepted_with_errors) - classified_count),
        "by_unit": by_unit,
        "cross_unit_aggregate": {
            "status": "omitted",
            "reason": "incompatible_units_not_aggregated",
        },
    }


def _build_report_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Controlled Prediction Accuracy Evaluation")
    lines.append("")
    lines.append(f"- Generated at: `{payload['generated_at']}`")
    lines.append(f"- Artifact root: `{payload['artifact_root']}`")
    lines.append("")
    lines.append("## Synthetic Fixtures and Numerical Results")
    lines.append("")

    for item in payload.get("fixture_results", []):
        lines.append(f"### `{item.get('fixture_id')}` — {item.get('description')}")
        if item.get("status") != "accepted":
            lines.append(f"- Status: `{item.get('status')}`")
            lines.append(f"- Rejection: `{item.get('rejection')}`")
            lines.append("")
            continue

        lines.append(f"- Mode: `{item.get('mode')}`")
        lines.append(f"- Predicted for timestamp: `{item.get('predicted_for_timestamp')}`")
        lines.append(f"- Expected: `{item.get('expected')}`")
        lines.append(f"- Predicted: `{item.get('predicted')}`")
        lines.append(f"- Errors: `{item.get('errors')}`")
        lines.append(f"- Proposal method: `{item.get('proposal', {}).get('estimation_method')}`")
        lines.append(f"- Proposal uncertainty: `{item.get('proposal', {}).get('uncertainty')}`")
        if "theoretical_constant_velocity_bias" in item:
            lines.append(
                f"- Theoretical constant-velocity bias: `{item.get('theoretical_constant_velocity_bias')}`"
            )
        lines.append("")

    aggregate_error = payload.get("aggregate_error") if isinstance(payload.get("aggregate_error"), dict) else {}
    lines.append("## Aggregate Error (Unit-Separated)")
    lines.append("")
    lines.append(
        f"- Total accepted fixtures with numeric error vectors: `{aggregate_error.get('total_accepted_fixture_count', 0)}`"
    )
    lines.append(
        f"- Unit-classified accepted fixtures: `{aggregate_error.get('unit_classified_accepted_fixture_count', 0)}`"
    )
    lines.append(
        f"- Unclassified accepted fixtures: `{aggregate_error.get('unit_unclassified_accepted_fixture_count', 0)}`"
    )
    cross_unit = aggregate_error.get("cross_unit_aggregate")
    if isinstance(cross_unit, dict):
        lines.append(
            f"- Cross-unit aggregate: status=`{cross_unit.get('status')}`, reason=`{cross_unit.get('reason')}`"
        )

    by_unit = aggregate_error.get("by_unit")
    if isinstance(by_unit, dict) and by_unit:
        for unit in sorted(by_unit.keys()):
            unit_metrics = by_unit.get(unit)
            if not isinstance(unit_metrics, dict):
                continue
            lines.append(
                "- Unit "
                f"`{unit}`: accepted_fixture_count=`{unit_metrics.get('accepted_fixture_count')}`, "
                f"max_l2_error=`{unit_metrics.get('max_l2_error')}`, "
                f"mean_l2_error=`{unit_metrics.get('mean_l2_error')}`"
            )
    else:
        lines.append("- No unit-classified accepted fixtures were available for aggregate reporting.")
    lines.append("")

    lines.append("## Contract Correctness Checks")
    lines.append("")
    for check in payload.get("contract_checks", []):
        lines.append(f"- `{check.get('check')}`: valid=`{check.get('actual_valid')}`, errors=`{check.get('errors')}`")
    lines.append("")

    lines.append("## Engine Rejection Checks")
    lines.append("")
    for case in payload.get("engine_rejection_checks", []):
        lines.append(
            f"- `{case.get('case')}`: accepted_count=`{case.get('accepted_count')}`, rejected=`{case.get('rejected')}`"
        )
    lines.append("")

    lines.append("## Existing Constant-Velocity Limitations")
    lines.append("")
    for limitation in payload.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")

    depth = payload.get("depth_integration_status", {})
    lines.append("## Depth Integration Status (Inspection Only)")
    lines.append("")
    lines.append(f"- Main app depth runtime enabled flag (current env): `{depth.get('enabled_flag_current_env')}`")
    lines.append(f"- Main app depth runtime default enabled: `{depth.get('enabled_default')}`")
    lines.append(f"- Main app depth model path default: `{depth.get('model_path_default')}`")
    lines.append(f"- Main app depth device setting (current env): `{depth.get('device_current_env')}`")
    lines.append(f"- Inspection conclusion: `{depth.get('inspection_conclusion')}`")
    lines.append("")

    lines.append("## Remaining Research Requirements")
    lines.append("")
    for item in payload.get("remaining_research_requirements", []):
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## Focused Test Results Reused")
    lines.append("")
    for item in payload.get("reused_test_results", []):
        lines.append(f"- `{item}`")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    artifact_root = (
        Path("data")
        / "captures"
        / "experiments"
        / f"prediction_accuracy_eval_{timestamp}"
    )
    artifact_root.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)

        fixtures: list[dict[str, Any]] = []

        fixtures.append(
            _evaluate_linear_pixel_fixture(
                temp_root,
                LinearPixelFixture(
                    fixture_id="pixel_linear_short_horizon",
                    description="Constant-velocity linear pixel motion at 0.5s horizon should be exact.",
                    t1=1000.0,
                    t2=1001.0,
                    x1=10.0,
                    y1=5.0,
                    x2=20.0,
                    y2=15.0,
                    now=1001.2,
                    horizon_seconds=0.5,
                ),
            )
        )

        fixtures.append(
            _evaluate_linear_pixel_fixture(
                temp_root,
                LinearPixelFixture(
                    fixture_id="pixel_linear_delayed_feedback",
                    description="Linear pixel motion with delayed verification still predicts using current now+horizon target.",
                    t1=2000.0,
                    t2=2001.0,
                    x1=0.0,
                    y1=0.0,
                    x2=10.0,
                    y2=5.0,
                    now=2001.5,
                    horizon_seconds=0.5,
                ),
            )
        )

        fixtures.append(
            _evaluate_linear_ground_fixture(
                temp_root,
                LinearGroundFixture(
                    fixture_id="ground_linear_metric",
                    description="Calibrated metric ground motion should preserve units and predict linear continuation.",
                    unit="meters",
                    t1=3000.0,
                    t2=3001.0,
                    x1=1.0,
                    z1=2.0,
                    x2=2.0,
                    z2=3.0,
                    now=3001.2,
                    horizon_seconds=0.5,
                ),
            )
        )

        fixtures.append(
            _evaluate_accelerated_pixel_fixture(
                temp_root,
                AcceleratedPixelFixture(
                    fixture_id="pixel_accelerating_bias",
                    description="Accelerating motion exposes expected constant-velocity bias (non-zero error).",
                    t1=0.0,
                    t2=1.0,
                    x0=0.0,
                    y0=0.0,
                    vx0=8.0,
                    vy0=2.0,
                    ax=4.0,
                    ay=-2.0,
                    now=1.2,
                    horizon_seconds=0.5,
                ),
            )
        )

        contract_checks = _evaluate_contract_checks()
        engine_rejection_checks = _evaluate_engine_rejection_cases(temp_root)

    aggregate_error = _build_unit_separated_aggregate_error(fixtures)

    depth_status = {
        "enabled_flag_current_env": bool(TRACKING_MODEL_DEPTH_ENABLED),
        "enabled_default": False,
        "model_path_default": "models/depth/yolo26s-depth.pt",
        "model_path_current_env": str(TRACKING_MODEL_DEPTH_MODEL_PATH),
        "device_current_env": TRACKING_MODEL_DEPTH_DEVICE,
        "inspection_conclusion": (
            "YOLO26n-depth standalone probe path is completed, but main app runtime remains configuration-gated "
            "and defaults to disabled with yolo26s-depth unless environment overrides are supplied."
        ),
    }

    payload: dict[str, Any] = {
        "generated_at": _iso_utc_now(),
        "artifact_root": str(artifact_root.resolve()),
        "evaluation_scope": {
            "description": "Controlled synthetic evaluation of existing deterministic constant-velocity prediction engine.",
            "production_changes": "none",
            "prediction_horizon_extension": "none",
        },
        "fixture_results": fixtures,
        "aggregate_error": aggregate_error,
        "contract_checks": contract_checks,
        "engine_rejection_checks": engine_rejection_checks,
        "limitations": [
            "Prediction uses two-point constant-velocity extrapolation; no acceleration term is modeled.",
            "Supported horizon is operationally short (default 0.5s); larger effective horizons are rejected by guards.",
            "Ground prediction depends on calibrated metric inputs with matching units.",
            "Proposals are contingent on trusted verification/evidence and uncertainty must be present.",
            "No multi-agent interaction, scene dynamics, or intent modeling is included in this deterministic stage.",
        ],
        "depth_integration_status": depth_status,
        "remaining_research_requirements": [
            "Evaluate robustness under measurement noise, quantization, and dropped-frame cadence using synthetic perturbations.",
            "Measure error distribution versus effective horizon buckets within allowed bounds.",
            "Benchmark against controlled non-linear motion families (turning, stop-go) to characterize model bias.",
            "Define acceptance thresholds by use-case risk level before any operational rollout changes.",
        ],
        "reused_test_results": [
            "tests/test_tracking_estimate_proposals.py",
            "tests/test_tracking_estimate_validation.py",
            "tests/test_tracking_prediction_evidence_runtime.py",
            "tests/test_tracking_prediction_detection_advisories.py",
            "tests/test_observation_autonomy_cycle.py -k 'predict_bounded or bounded_prediction_from_deterministic_history'",
        ],
    }

    json_path = artifact_root / "prediction_accuracy_eval.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    markdown_path = artifact_root / "prediction_accuracy_eval.md"
    markdown_path.write_text(_build_report_markdown(payload), encoding="utf-8")

    print(json.dumps({
        "status": "ok",
        "artifact_root": str(artifact_root.resolve()),
        "json_report": str(json_path.resolve()),
        "markdown_report": str(markdown_path.resolve()),
        "total_accepted_fixture_count": payload["aggregate_error"]["total_accepted_fixture_count"],
        "unit_classified_accepted_fixture_count": payload["aggregate_error"]["unit_classified_accepted_fixture_count"],
        "aggregate_error_by_unit": payload["aggregate_error"]["by_unit"],
    }, indent=2))


if __name__ == "__main__":
    main()
