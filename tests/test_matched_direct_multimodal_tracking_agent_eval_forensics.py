from __future__ import annotations

import json
from pathlib import Path

from camera_tracker.core.contracts import BoundingBox, DetectionCandidate
from scripts.matched_direct_multimodal_tracking_agent_eval import (
    OUTCOME_INVALID,
    OUTCOME_NOT_APPLICABLE,
    OUTCOME_NOT_EVALUABLE,
    OUTCOME_VALID,
    _evidence_request_correctness,
    _evaluate_decision_pipeline,
    _follow_up_decision_correctness,
    _recompute_archived_row,
    _semantic_assessment,
    _visual_understanding_metric,
)
from scripts.gpt41nano_feasibility_eval import _build_scenarios


def _detection() -> DetectionCandidate:
    return DetectionCandidate(
        detection_id="d1",
        timestamp=1.0,
        yolo_track_id="track-1",
        label="person",
        detection_confidence=0.9,
        pixel_bbox=BoundingBox(x1=0.0, y1=0.0, x2=100.0, y2=100.0),
        pixel_center_x=50.0,
        pixel_center_y=50.0,
        relative_depth=None,
        ground_x=None,
        ground_z=None,
        ground_coordinate_unit="relative_units",
        position_kind="relative_ground_estimate",
        motion_history=[],
        detection_reference="detref-1",
        app_identity_id=None,
    )


def test_extracts_action_from_nested_decision_payload() -> None:
    extracted = json.dumps(
        {
            "proposals": [],
            "uncertainty_flags": [],
            "supporting_evidence": ["detref-1"],
            "decision": {
                "action": "inconclusive",
                "reason": "occluded",
            },
        }
    )
    result = _evaluate_decision_pipeline(
        extracted_text=extracted,
        request_correlation_id="a-1",
        follow_up_context=None,
        detections=[_detection()],
        provider_completion=True,
    )
    assert result["canonical_contract_valid"] is True
    assert result["decision_action"] == "inconclusive"
    assert result["decision_action_field_path"] == "decision.action"


def test_extracts_action_from_compact_response_payload() -> None:
    extracted = json.dumps(
        {
            "action": "request_additional_tracking_evidence",
            "proposals": [],
            "uncertainty_flags": ["need_history"],
            "supporting_evidence": ["detref-1"],
            "track_id": "track-1",
        }
    )
    result = _evaluate_decision_pipeline(
        extracted_text=extracted,
        request_correlation_id="a-2",
        follow_up_context=None,
        detections=[_detection()],
        provider_completion=True,
    )
    assert result["canonical_contract_valid"] is True
    assert result["decision_action"] == "request_additional_tracking_evidence"


def test_semantic_scoring_correct_and_incorrect_cases() -> None:
    correct = _semantic_assessment("request_additional_tracking_evidence", ("request_additional_tracking_evidence",), False)
    assert correct["semantic_correct"] is True
    assert correct["status"] == OUTCOME_VALID

    incorrect = _semantic_assessment("propose_identity_association", ("inconclusive",), False)
    assert incorrect["semantic_correct"] is False
    assert incorrect["status"] == OUTCOME_INVALID
    assert incorrect["incorrect_identity_association"] is True


def test_missing_decision_is_marked_invalid_not_success() -> None:
    extracted = json.dumps(
        {
            "proposals": [],
            "uncertainty_flags": ["occluded"],
            "supporting_evidence": ["detref-1"],
            "decision": None,
        }
    )
    result = _evaluate_decision_pipeline(
        extracted_text=extracted,
        request_correlation_id="a-3",
        follow_up_context=None,
        detections=[_detection()],
        provider_completion=True,
    )
    assert result["canonical_contract_valid"] is False
    assert "decision_missing" in result["canonical_validation_errors"]
    assert result["decision_action"] is None


def test_invalid_json_is_reported() -> None:
    result = _evaluate_decision_pipeline(
        extracted_text="{not-json",
        request_correlation_id="a-4",
        follow_up_context=None,
        detections=[_detection()],
        provider_completion=True,
    )
    assert result["json_parsing_valid"] is False
    assert result["canonical_contract_valid"] is False


def test_missing_tool_arguments_fails_canonical_validation() -> None:
    extracted = json.dumps(
        {
            "proposals": [],
            "uncertainty_flags": ["need_snapshot"],
            "supporting_evidence": ["detref-1"],
            "decision": {
                "action": "request_identity_snapshot",
                "investigation_id": "inv-1",
                "tool_requests": [
                    {
                        "request_id": "req-1",
                        "tool_name": "get_identity_snapshot",
                        "arguments": {},
                    }
                ],
            },
        }
    )
    result = _evaluate_decision_pipeline(
        extracted_text=extracted,
        request_correlation_id="a-5",
        follow_up_context=None,
        detections=[_detection()],
        provider_completion=True,
    )
    assert result["canonical_contract_valid"] is False
    assert "decision_identity_snapshot_selector_required" in result["canonical_validation_errors"]


def test_evidence_reference_validation_detects_unknown_reference() -> None:
    follow_up_context = {
        "investigation_id": "inv-1",
        "request_id": "req-1",
        "evidence_references": {
            "detection_reference": "detref-1",
            "tracking_message_id": "msg-1",
            "frame_reference": "frame-1",
        },
    }
    extracted = json.dumps(
        {
            "proposals": [],
            "uncertainty_flags": [],
            "supporting_evidence": ["detref-1"],
            "decision": {
                "action": "inconclusive",
                "reason": "uncertain",
                "evidence_references": {
                    "detection_reference": "detref-mismatch",
                },
            },
        }
    )
    result = _evaluate_decision_pipeline(
        extracted_text=extracted,
        request_correlation_id="a-6",
        follow_up_context=follow_up_context,
        detections=[_detection()],
        provider_completion=True,
    )
    assert result["canonical_contract_valid"] is False
    assert "decision_evidence_reference_unknown" in result["canonical_validation_errors"]


def test_not_applicable_and_not_evaluable_metric_classifications() -> None:
    na_value, na_status = _evidence_request_correctness("inconclusive", ("inconclusive",))
    assert na_value is None
    assert na_status == OUTCOME_NOT_APPLICABLE

    ne_value, ne_status = _evidence_request_correctness(None, ("inconclusive",))
    assert ne_value is None
    assert ne_status == OUTCOME_NOT_EVALUABLE

    follow_na_value, follow_na_status = _follow_up_decision_correctness("inconclusive", "clear_detection", ("inconclusive",))
    assert follow_na_value is None
    assert follow_na_status == OUTCOME_NOT_APPLICABLE


def test_truncated_response_visual_metric_not_evaluable() -> None:
    visual, status = _visual_understanding_metric(
        extracted_text="{\"a\":1}",
        provider_completion=True,
        timeout=False,
        truncation=True,
        json_parsing_valid=True,
        decision_action="inconclusive",
    )
    assert visual is None
    assert status == OUTCOME_NOT_EVALUABLE


def test_fallback_not_counted_as_success_when_decision_missing() -> None:
    scenarios = _build_scenarios()
    row = {
        "attempt_id": "attempt_x",
        "attempt_index": 1,
        "model": "gemini-3.5-flash-lite",
        "scenario_id": "clear_detection",
        "trial_index": 1,
        "provider_completion": True,
        "timeout": False,
        "truncation": False,
        "extracted_response": json.dumps(
            {
                "proposals": [],
                "uncertainty_flags": ["occluded"],
                "supporting_evidence": ["detref-1"],
                "decision": None,
            }
        ),
        "raw_response": {},
        "latency_ms": 1234.0,
        "input_tokens": 10,
        "output_tokens": 10,
        "reasoning_tokens": None,
        "estimated_cost_usd": 0.001,
    }
    corrected = _recompute_archived_row(row, scenarios["clear_detection"])
    assert corrected["canonical_contract_valid"] is False
    assert corrected["decision_action"] is None
    assert corrected["semantic_correct"] is None
    assert corrected["fallback"] is True


def test_archived_gemini_rows_with_null_decision_are_traceable() -> None:
    attempt_rows_path = Path(
        "/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/"
        "docs/experiments/matched_direct_multimodal_tracking_agent_eval_20261213_082839/raw/attempt_rows.json"
    )
    rows = json.loads(attempt_rows_path.read_text(encoding="utf-8"))
    canonical_true_gemini = [
        row for row in rows if row.get("model") == "gemini-3.5-flash-lite" and row.get("canonical_contract_valid") is True
    ]
    assert len(canonical_true_gemini) == 9
    assert all(isinstance(row.get("extracted_response"), str) for row in canonical_true_gemini)
