from __future__ import annotations

import pytest

from scripts.tracking_prediction_accuracy_eval import (
    _build_report_markdown,
    _build_unit_separated_aggregate_error,
)


def test_aggregate_error_is_unit_separated_without_cross_unit_l2_mix() -> None:
    fixture_results = [
        {
            "fixture_id": "pixel-a",
            "description": "pixel fixture a",
            "status": "accepted",
            "mode": "linear_pixel",
            "errors": {"l2": 1.0},
            "expected": {"x": 1.0, "y": 1.0},
            "predicted": {"x": 2.0, "y": 2.0},
        },
        {
            "fixture_id": "pixel-b",
            "description": "pixel fixture b",
            "status": "accepted",
            "mode": "accelerated_pixel",
            "errors": {"l2": 3.0},
            "expected": {"x": 2.0, "y": 2.0},
            "predicted": {"x": 3.0, "y": 3.0},
        },
        {
            "fixture_id": "metric-a",
            "description": "metric fixture a",
            "status": "accepted",
            "mode": "linear_ground",
            "errors": {"l2": 0.5},
            "expected": {"x": 2.0, "z": 3.0, "unit": "meters"},
            "predicted": {"x": 2.2, "z": 3.1, "unit": "meters"},
        },
        {
            "fixture_id": "rejected",
            "description": "rejected fixture",
            "status": "rejected",
            "mode": "linear_pixel",
        },
    ]

    aggregate = _build_unit_separated_aggregate_error(fixture_results)

    assert aggregate["total_accepted_fixture_count"] == 3
    assert aggregate["unit_classified_accepted_fixture_count"] == 3
    assert aggregate["unit_unclassified_accepted_fixture_count"] == 0

    by_unit = aggregate["by_unit"]
    assert set(by_unit.keys()) == {"meters", "pixels"}

    assert by_unit["pixels"]["accepted_fixture_count"] == 2
    assert by_unit["pixels"]["max_l2_error"] == pytest.approx(3.0)
    assert by_unit["pixels"]["mean_l2_error"] == pytest.approx(2.0)

    assert by_unit["meters"]["accepted_fixture_count"] == 1
    assert by_unit["meters"]["max_l2_error"] == pytest.approx(0.5)
    assert by_unit["meters"]["mean_l2_error"] == pytest.approx(0.5)

    assert aggregate["cross_unit_aggregate"]["status"] == "omitted"
    assert aggregate["cross_unit_aggregate"]["reason"] == "incompatible_units_not_aggregated"

    assert "max_l2_error" not in aggregate
    assert "mean_l2_error" not in aggregate


def test_markdown_report_renders_unit_separated_aggregate_metrics() -> None:
    fixture_results = [
        {
            "fixture_id": "pixel-a",
            "description": "pixel fixture a",
            "status": "accepted",
            "mode": "linear_pixel",
            "predicted_for_timestamp": 1.0,
            "errors": {"l2": 1.0},
            "expected": {"x": 1.0, "y": 1.0},
            "predicted": {"x": 2.0, "y": 2.0},
            "proposal": {"estimation_method": "constant_velocity_extrapolation", "uncertainty": []},
        },
        {
            "fixture_id": "metric-a",
            "description": "metric fixture a",
            "status": "accepted",
            "mode": "linear_ground",
            "predicted_for_timestamp": 1.0,
            "errors": {"l2": 0.5},
            "expected": {"x": 2.0, "z": 3.0, "unit": "meters"},
            "predicted": {"x": 2.2, "z": 3.1, "unit": "meters"},
            "proposal": {"estimation_method": "constant_velocity_extrapolation", "uncertainty": []},
        },
    ]
    aggregate = _build_unit_separated_aggregate_error(fixture_results)

    payload = {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "artifact_root": "/tmp/eval",
        "fixture_results": fixture_results,
        "aggregate_error": aggregate,
        "contract_checks": [],
        "engine_rejection_checks": [],
        "limitations": [],
        "depth_integration_status": {},
        "remaining_research_requirements": [],
        "reused_test_results": [],
    }

    markdown = _build_report_markdown(payload)

    assert "## Aggregate Error (Unit-Separated)" in markdown
    assert "Cross-unit aggregate: status=`omitted`" in markdown
    assert "Unit `pixels`" in markdown
    assert "Unit `meters`" in markdown
