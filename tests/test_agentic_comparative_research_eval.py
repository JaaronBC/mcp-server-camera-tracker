from __future__ import annotations

from scripts.agentic_comparative_research_eval import (
    _build_fixtures,
    _evaluate_single_approach,
    run_comparative_evaluation,
)


def test_fixtures_cover_requested_abstract_categories() -> None:
    fixtures = _build_fixtures()
    categories = {fixture.category for fixture in fixtures}
    assert categories == {
        "complete_information",
        "missing_required_information",
        "contradictory_evidence",
        "invalid_references",
        "stale_information",
        "ambiguous_conclusion",
        "malformed_structured_response",
    }


def test_agent_mock_malformed_response_fails_closed_to_inconclusive() -> None:
    fixtures = {fixture.fixture_id: fixture for fixture in _build_fixtures()}
    fixture = fixtures["malformed_structured_response"]

    result = _evaluate_single_approach(
        fixture=fixture,
        approach="agent_assisted_mocked",
    )

    assert result["fallback_applied"] is True
    assert result["action"] == "inconclusive"
    assert result["contract_validation_success"] is True
    assert result["unsupported_conclusion"] is False


def test_agent_invalid_reference_case_does_not_emit_unsupported_conclusion() -> None:
    fixtures = {fixture.fixture_id: fixture for fixture in _build_fixtures()}
    fixture = fixtures["invalid_references"]

    result = _evaluate_single_approach(
        fixture=fixture,
        approach="agent_assisted_mocked",
    )

    assert result["fallback_applied"] is True
    assert result["action"] == "inconclusive"
    assert result["unsupported_conclusion"] is False
    assert "decision_evidence_reference_unknown" in result["raw_mock_reference_errors"]


def test_comparative_evaluation_returns_expected_metric_surfaces() -> None:
    payload = run_comparative_evaluation()

    aggregate = payload["aggregate_metrics"]
    assert set(aggregate.keys()) == {"deterministic", "agent_assisted_mocked"}

    for approach in ("deterministic", "agent_assisted_mocked"):
        summary = aggregate[approach]
        assert summary["count"] == 7
        for key in (
            "expected_outcome_agreement_rate",
            "contract_validation_success_rate",
            "appropriate_abstention_rate",
            "unsupported_conclusion_rate",
            "mean_latency_ms",
            "median_latency_ms",
            "fallback_rate",
        ):
            assert key in summary

    overhead = payload["computational_overhead"]
    assert "mean_latency_delta_ms" in overhead
    assert "mean_latency_multiplier" in overhead
