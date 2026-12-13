from __future__ import annotations

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from scripts.gpt41nano_structured_decision_forensics import adapt_nano_compact_decision_payload


def _detection(track_id: str, detection_reference: str, app_identity_id: str | None = None) -> DetectionCandidate:
    return DetectionCandidate(
        detection_id=f"det-{track_id}",
        timestamp=0.0,
        yolo_track_id=track_id,
        label="person",
        detection_confidence=0.9,
        pixel_bbox=BoundingBox(x1=0.0, y1=0.0, x2=1.0, y2=1.0),
        pixel_center_x=0.5,
        pixel_center_y=0.5,
        relative_depth=0.2,
        ground_x=0.0,
        ground_z=0.0,
        ground_coordinate_unit="meters",
        position_kind="calibrated_ground_plane",
        motion_history=[],
        detection_reference=detection_reference,
        app_identity_id=app_identity_id,
    )


def test_adapter_maps_explicit_selector_value_to_detection_reference() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "target_selector": "fdet-clear-1-track-100",
        "reason": "Need snapshot",
    }
    detections = [_detection("track-100", "fdet-clear-1-track-100")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert adapted.get("detection_reference") == "fdet-clear-1-track-100"
    assert "target_selector" not in adapted


def test_adapter_maps_symbolic_detection_reference_only_when_unambiguous() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "target_selector": "detection_reference",
        "reason": "Need snapshot",
    }
    detections = [_detection("track-100", "fdet-clear-1-track-100")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert adapted.get("detection_reference") == "fdet-clear-1-track-100"


def test_adapter_does_not_fabricate_when_selector_is_ambiguous() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "target_selector": "detection_reference",
        "reason": "Need snapshot",
    }
    detections = [
        _detection("track-100", "fdet-a-track-100"),
        _detection("track-101", "fdet-b-track-101"),
    ]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert "detection_reference" not in adapted


def test_adapter_removes_parameters_selector_alias_to_avoid_unknown_argument_injection() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "parameters": {"selector": "fdet-clear-1-track-100"},
        "reason": "Need snapshot",
    }
    detections = [_detection("track-100", "fdet-clear-1-track-100")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert adapted.get("detection_reference") == "fdet-clear-1-track-100"
    assert "parameters" not in adapted


def test_adapter_maps_track_selector_to_track_id_for_evidence_history() -> None:
    payload = {
        "action": "request_additional_tracking_evidence",
        "target_selector": "track-601",
        "reason": "Need more evidence",
    }
    detections = [_detection("track-601", "fdet-follow-1-track-601")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert adapted.get("track_id") == "track-601"
    assert "target_selector" not in adapted


def test_adapter_does_not_change_model_selected_action() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "target_selector": "detection_reference",
        "reason": "Need snapshot",
    }
    detections = [_detection("track-100", "fdet-clear-1-track-100")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert adapted.get("action") == "request_identity_snapshot"


def test_adapter_does_not_replace_explicit_unknown_identifier() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "detection_reference": "unknown-detection-reference",
        "reason": "Need snapshot",
    }
    detections = [_detection("track-100", "fdet-clear-1-track-100")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert adapted.get("detection_reference") == "unknown-detection-reference"


def test_adapter_does_not_invent_evidence_references() -> None:
    payload = {
        "action": "request_identity_snapshot",
        "target_selector": "detection_reference",
        "reason": "Need snapshot",
    }
    detections = [_detection("track-100", "fdet-clear-1-track-100")]

    adapted = adapt_nano_compact_decision_payload(
        payload,
        detections=detections,
        follow_up_context=None,
    )

    assert "evidence_references" not in adapted
