from __future__ import annotations

from scripts import depth_prediction_occlusion_offline_eval as offline_eval


def test_prediction_baseline_reports_unit_separated_error() -> None:
    report = offline_eval.evaluate_prediction_baseline()
    aggregate = report["aggregate_error"]

    assert aggregate["cross_unit_aggregate"]["status"] == "omitted"
    by_unit = aggregate["by_unit"]
    assert "pixels" in by_unit
    assert "meters" in by_unit
    assert by_unit["pixels"]["accepted_fixture_count"] >= 1
    assert by_unit["meters"]["accepted_fixture_count"] >= 1


def test_horizontal_projection_captures_incompatible_units_and_mode() -> None:
    report = offline_eval.evaluate_horizontal_projection_scenarios()
    rejected = report["rejected_entries"]
    mode_rejected = report["incompatible_mode_rejections"]

    assert any(item.get("reason") == "incompatible_coordinate_unit" for item in rejected)
    assert any(item.get("reason") == "incompatible_coordinate_mode" for item in mode_rejected)

    for comparison in report["comparisons"]:
        assert comparison["projected_horizontal_error"] <= comparison["raw_radial_error"]


def test_depth_runtime_scenarios_cover_unavailable_and_invalid_paths() -> None:
    report = offline_eval.evaluate_depth_runtime_scenarios(device_preference="cpu")
    scenarios = {item["scenario_id"]: item for item in report["scenarios"]}

    assert scenarios["valid_depth"]["status"] == "available"
    assert scenarios["valid_depth"]["abs_error"] == 0.0
    assert scenarios["invalid_finite_ratio"]["actual_reason"] == "model_depth_invalid_finite_ratio"
    assert scenarios["invalid_positive_ratio"]["actual_reason"] == "model_depth_invalid_positive_ratio"
    assert scenarios["missing_observation_depth"]["actual_reason"] == "model_depth_unavailable_for_frame"


def test_visualization_consistency_preserves_estimate_vs_confirmed_separation() -> None:
    report = offline_eval.evaluate_visualization_consistency()

    assert report["overlay_count"] >= 1
    assert report["separation_verified"] is True
    assert report["confirmed_tracks_mutated"] is False
    assert report["evidence_mutated"] is False


def test_offline_evaluation_payload_includes_required_scenario_coverage() -> None:
    payload = offline_eval.run_offline_evaluation()
    scenarios = set(payload["scenario_coverage"])

    assert "constant_horizontal_motion" in scenarios
    assert "changing_elevation" in scenarios
    assert "stationary_objects" in scenarios
    assert "simulated_missing_observations" in scenarios
    assert "invalid_or_unavailable_depth" in scenarios
    assert "incompatible_coordinate_units" in scenarios

    assert payload["isolation"]["live_counter_uas_tracking_modified"] is False
    assert payload["isolation"]["external_llm_calls_required"] is False