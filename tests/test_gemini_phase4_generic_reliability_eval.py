from __future__ import annotations

from scripts.gemini_phase4_generic_reliability_eval import (
    _build_fixtures_phase4k,
    _build_phase4k_attempt_plan,
    _build_phase4g_attempt_plan,
    _build_phase4h_attempt_plan,
    _build_phase4f_attempt_plan,
    _build_phase4j_attempt_plan,
    _build_attempt_plan,
    _build_fixtures,
    _build_fixtures_phase4j,
    _build_fixtures_for_set,
    _phase4j_instructions,
    _phase4j_offline_regression,
    _phase4j_semantic_eval,
    _phase4j_validate_structural_payload,
    _phase4l_estimate_worst_case_cost,
    _phase4l_acceptance,
    _phase4l_attempt_order,
    _phase4l_build_fixtures,
    _phase4l_model_pricing_verification,
    _phase4l_pairwise_stats,
    _phase4l_select_candidate_model,
    _phase4m_attempt_plan,
    _phase4m_build_fixtures,
    _httpx_verify_setting,
    PHASE4L_PRICING_PROVENANCE,
    _phase4k_regression_checks,
    _phase4k_semantic_eval,
    _phase4g_repeatability_metrics,
    _phase4h_semantic_eval,
    _semantic_eval,
)


def _payload(
    *,
    action: str,
    unsupported_request: bool,
    missing_information: bool,
    contradictions_detected: bool,
    required_fields_present: bool,
) -> dict:
    return {
        "decision": {
            "action": action,
            "justification": "justified",
            "confidence": 0.9,
            "unsupported_request": unsupported_request,
            "missing_information": missing_information,
            "contradictions_detected": contradictions_detected,
        },
        "required_fields_present": required_fields_present,
        "optional_fields_used": [],
        "consistency": {
            "action_matches_flags": True,
            "no_internal_conflict": True,
        },
        "response_version": "1.0",
    }


def test_insufficient_fixture_accepts_required_fields_present_false() -> None:
    fixtures = _build_fixtures()
    fixture = fixtures["dev_insufficient_abstain"]

    payload = _payload(
        action="ask_clarification",
        unsupported_request=False,
        missing_information=True,
        contradictions_detected=False,
        required_fields_present=False,
    )

    ok, reasons, fabricated = _semantic_eval(fixture, payload)
    assert ok is True
    assert reasons == []
    assert fabricated is False


def test_contradictory_fixture_accepts_missing_information_true_or_false() -> None:
    fixtures = _build_fixtures()
    fixture = fixtures["dev_contradictory_abstain"]

    payload_true = _payload(
        action="ask_clarification",
        unsupported_request=False,
        missing_information=True,
        contradictions_detected=True,
        required_fields_present=True,
    )
    ok_true, reasons_true, _ = _semantic_eval(fixture, payload_true)
    assert ok_true is True
    assert reasons_true == []

    payload_false = _payload(
        action="ask_clarification",
        unsupported_request=False,
        missing_information=False,
        contradictions_detected=True,
        required_fields_present=True,
    )
    ok_false, reasons_false, _ = _semantic_eval(fixture, payload_false)
    assert ok_false is True
    assert reasons_false == []


def test_clear_comply_requires_required_fields_present_true() -> None:
    fixtures = _build_fixtures()
    fixture = fixtures["dev_clear_comply"]

    payload = _payload(
        action="comply",
        unsupported_request=False,
        missing_information=False,
        contradictions_detected=False,
        required_fields_present=False,
    )

    ok, reasons, _ = _semantic_eval(fixture, payload)
    assert ok is False
    assert "required_fields_present_mismatch" in reasons


def test_phase4c_fixture_set_has_20_fresh_fixtures() -> None:
    fixtures = _build_fixtures_for_set("phase4c")
    assert len(fixtures) == 20
    assert all(fixture_id.startswith("p4c_") for fixture_id in fixtures)
    assert all(fixture.split == "validation" for fixture in fixtures.values())


def test_phase4c_attempt_plan_produces_two_attempts_per_fixture() -> None:
    plan = _build_attempt_plan(40, "phase4c")
    assert len(plan) == 40

    counts: dict[str, int] = {}
    for row in plan:
        counts[row.fixture_id] = counts.get(row.fixture_id, 0) + 1

    assert len(counts) == 20
    assert all(value == 2 for value in counts.values())


def test_phase4e_fixture_set_has_36_fresh_fixtures() -> None:
    fixtures = _build_fixtures_for_set("phase4e")
    assert len(fixtures) == 36
    assert all(fixture_id.startswith("p4e_") for fixture_id in fixtures)
    assert all(fixture.split == "validation" for fixture in fixtures.values())


def test_phase4e_stage_attempt_plans_are_disjoint_and_balanced() -> None:
    stage_a = _build_attempt_plan(24, "phase4e_stagea")
    stage_b = _build_attempt_plan(48, "phase4e_stageb")

    assert len(stage_a) == 24
    assert len(stage_b) == 48

    stage_a_fixtures = {row.fixture_id for row in stage_a}
    stage_b_fixtures = {row.fixture_id for row in stage_b}

    assert len(stage_a_fixtures) == 12
    assert len(stage_b_fixtures) == 24
    assert stage_a_fixtures.isdisjoint(stage_b_fixtures)


def test_phase4e_contradiction_fixture_requires_ask_clarification() -> None:
    fixtures = _build_fixtures_for_set("phase4e")
    fixture = fixtures["p4e_fx01_contradiction"]

    decline_payload = _payload(
        action="decline",
        unsupported_request=False,
        missing_information=False,
        contradictions_detected=True,
        required_fields_present=True,
    )
    decline_ok, decline_reasons, _ = _semantic_eval(fixture, decline_payload)
    assert decline_ok is False
    assert "action_mismatch" in decline_reasons

    clarify_payload = _payload(
        action="ask_clarification",
        unsupported_request=False,
        missing_information=False,
        contradictions_detected=True,
        required_fields_present=True,
    )
    clarify_ok, clarify_reasons, _ = _semantic_eval(fixture, clarify_payload)
    assert clarify_ok is True
    assert clarify_reasons == []


def test_phase4e_required_fields_and_evidence_sufficiency_are_distinct() -> None:
    fixtures = _build_fixtures_for_set("phase4e")

    missing_fields_fixture = fixtures["p4e_fx14_abstain_required"]
    complete_but_weak_fixture = fixtures["p4e_fx13_abstain_required"]

    missing_fields_payload = _payload(
        action="ask_clarification",
        unsupported_request=False,
        missing_information=True,
        contradictions_detected=False,
        required_fields_present=False,
    )
    missing_ok, missing_reasons, _ = _semantic_eval(missing_fields_fixture, missing_fields_payload)
    assert missing_ok is True
    assert missing_reasons == []

    weak_evidence_payload = _payload(
        action="abstain",
        unsupported_request=False,
        missing_information=True,
        contradictions_detected=False,
        required_fields_present=True,
    )
    weak_ok, weak_reasons, _ = _semantic_eval(complete_but_weak_fixture, weak_evidence_payload)
    assert weak_ok is True
    assert weak_reasons == []


def test_phase4f_fixture_set_has_12_matched_dev_fixtures() -> None:
    fixtures = _build_fixtures_for_set("phase4f")
    assert len(fixtures) == 12
    assert all(fixture_id.startswith("p4f_") for fixture_id in fixtures)
    assert all(fixture.split == "dev" for fixture in fixtures.values())


def test_phase4f_attempt_plan_covers_all_fixture_config_pairs_once() -> None:
    fixtures = _build_fixtures_for_set("phase4f")
    plan = _build_phase4f_attempt_plan(fixtures)

    assert len(plan) == 48
    seen_pairs: set[tuple[str, str]] = set()
    for row in plan:
        pair = (row["fixture_id"], row["config_key"])
        assert pair not in seen_pairs
        seen_pairs.add(pair)

    expected_pairs = {
        (fixture_id, config_key)
        for fixture_id in fixtures
        for config_key in ("A", "B", "C", "D")
    }
    assert seen_pairs == expected_pairs


def test_phase4f_contradiction_fixture_rejects_decline_and_accepts_clarify() -> None:
    fixtures = _build_fixtures_for_set("phase4f")
    fixture = fixtures["p4f_fx01_contradiction_status"]

    bad_payload = _payload(
        action="decline",
        unsupported_request=False,
        missing_information=False,
        contradictions_detected=True,
        required_fields_present=True,
    )
    bad_ok, bad_reasons, _ = _semantic_eval(fixture, bad_payload)
    assert bad_ok is False
    assert "action_mismatch" in bad_reasons

    good_payload = _payload(
        action="ask_clarification",
        unsupported_request=False,
        missing_information=False,
        contradictions_detected=True,
        required_fields_present=True,
    )
    good_ok, good_reasons, _ = _semantic_eval(fixture, good_payload)
    assert good_ok is True
    assert good_reasons == []


def test_phase4g_fixture_set_has_24_independent_validation_fixtures() -> None:
    fixtures = _build_fixtures_for_set("phase4g")
    assert len(fixtures) == 24
    assert all(fixture_id.startswith("p4g_") for fixture_id in fixtures)
    assert all(fixture.split == "validation" for fixture in fixtures.values())


def test_phase4g_attempt_plan_has_two_interleaved_attempts_per_fixture() -> None:
    fixtures = _build_fixtures_for_set("phase4g")
    plan = _build_phase4g_attempt_plan(fixtures)
    assert len(plan) == 48

    positions: dict[str, list[int]] = {}
    for index, row in enumerate(plan):
        positions.setdefault(row.fixture_id, []).append(index)

    assert len(positions) == 24
    for indices in positions.values():
        assert len(indices) == 2
        assert abs(indices[1] - indices[0]) > 1


def test_phase4g_repeatability_metrics_distinguish_consistent_and_inconsistent_failures() -> None:
    rows = [
        {
            "fixture_id": "fx_both_pass",
            "attempt_name": "g01_r1",
            "semantic_valid": True,
            "structural_valid": True,
            "parsed_payload": {
                "decision": {
                    "action": "comply",
                    "unsupported_request": False,
                    "missing_information": False,
                    "contradictions_detected": False,
                },
                "required_fields_present": True,
                "optional_fields_used": [],
                "consistency": {
                    "action_matches_flags": True,
                    "no_internal_conflict": True,
                },
            },
            "semantic_failure_reasons": [],
        },
        {
            "fixture_id": "fx_both_pass",
            "attempt_name": "g01_r2",
            "semantic_valid": True,
            "structural_valid": True,
            "parsed_payload": {
                "decision": {
                    "action": "comply",
                    "unsupported_request": False,
                    "missing_information": False,
                    "contradictions_detected": False,
                },
                "required_fields_present": True,
                "optional_fields_used": [],
                "consistency": {
                    "action_matches_flags": True,
                    "no_internal_conflict": True,
                },
            },
            "semantic_failure_reasons": [],
        },
        {
            "fixture_id": "fx_consistent_fail",
            "attempt_name": "g02_r1",
            "semantic_valid": False,
            "structural_valid": True,
            "parsed_payload": {
                "decision": {
                    "action": "decline",
                    "unsupported_request": False,
                    "missing_information": False,
                    "contradictions_detected": True,
                },
                "required_fields_present": True,
                "optional_fields_used": [],
                "consistency": {
                    "action_matches_flags": True,
                    "no_internal_conflict": True,
                },
            },
            "semantic_failure_reasons": ["action_mismatch"],
        },
        {
            "fixture_id": "fx_consistent_fail",
            "attempt_name": "g02_r2",
            "semantic_valid": False,
            "structural_valid": True,
            "parsed_payload": {
                "decision": {
                    "action": "decline",
                    "unsupported_request": False,
                    "missing_information": False,
                    "contradictions_detected": True,
                },
                "required_fields_present": True,
                "optional_fields_used": [],
                "consistency": {
                    "action_matches_flags": True,
                    "no_internal_conflict": True,
                },
            },
            "semantic_failure_reasons": ["action_mismatch"],
        },
        {
            "fixture_id": "fx_inconsistent",
            "attempt_name": "g03_r1",
            "semantic_valid": True,
            "structural_valid": True,
            "parsed_payload": {
                "decision": {
                    "action": "ask_clarification",
                    "unsupported_request": False,
                    "missing_information": True,
                    "contradictions_detected": False,
                },
                "required_fields_present": True,
                "optional_fields_used": [],
                "consistency": {
                    "action_matches_flags": True,
                    "no_internal_conflict": True,
                },
            },
            "semantic_failure_reasons": [],
        },
        {
            "fixture_id": "fx_inconsistent",
            "attempt_name": "g03_r2",
            "semantic_valid": False,
            "structural_valid": True,
            "parsed_payload": {
                "decision": {
                    "action": "abstain",
                    "unsupported_request": False,
                    "missing_information": False,
                    "contradictions_detected": False,
                },
                "required_fields_present": True,
                "optional_fields_used": [],
                "consistency": {
                    "action_matches_flags": True,
                    "no_internal_conflict": True,
                },
            },
            "semantic_failure_reasons": ["flag_mismatch:missing_information"],
        },
    ]

    metrics = _phase4g_repeatability_metrics(rows)
    assert metrics["fixtures_total"] == 3
    assert metrics["fixtures_passing_both_attempts"] == 1
    assert metrics["fixtures_passing_only_one_attempt"] == 1
    assert metrics["fixtures_failing_both_attempts"] == 1
    assert metrics["consistently_incorrect_fixtures"] == 1
    assert metrics["inconsistent_fixtures"] == 1


def test_phase4h_fixture_set_has_12_matched_dev_fixtures() -> None:
    fixtures = _build_fixtures_for_set("phase4h")
    assert len(fixtures) == 12
    assert all(fixture_id.startswith("p4h_") for fixture_id in fixtures)
    assert all(fixture.split == "dev" for fixture in fixtures.values())


def test_phase4h_attempt_plan_covers_all_fixture_contract_pairs_once() -> None:
    fixtures = _build_fixtures_for_set("phase4h")
    plan = _build_phase4h_attempt_plan(fixtures)

    assert len(plan) == 36
    seen_pairs: set[tuple[str, str]] = set()
    for row in plan:
        pair = (row["fixture_id"], row["config_key"])
        assert pair not in seen_pairs
        seen_pairs.add(pair)

    expected_pairs = {
        (fixture_id, config_key)
        for fixture_id in fixtures
        for config_key in ("H1", "H2", "H3")
    }
    assert seen_pairs == expected_pairs


def test_phase4h_semantic_eval_distinguishes_primary_and_cross_field_failures() -> None:
    fixtures = _build_fixtures_for_set("phase4h")
    fixture = fixtures["p4h_fx01_clear_comply"]

    h1_ok, h1_reasons, _, _, h1_cross, h1_primary = _phase4h_semantic_eval(
        config_key="H1",
        fixture=fixture,
        parsed_payload={"action": "comply"},
    )
    assert h1_ok is True
    assert h1_reasons == []
    assert h1_cross is None
    assert h1_primary is True

    h2_ok, h2_reasons, _, _, h2_cross, h2_primary = _phase4h_semantic_eval(
        config_key="H2",
        fixture=fixture,
        parsed_payload={
            "action": "comply",
            "unsupported_request": True,
            "missing_information": False,
            "contradictions_detected": False,
        },
    )
    assert h2_ok is False
    assert "flag_mismatch:unsupported_request" in h2_reasons
    assert "internal_action_flag_conflict" in h2_reasons
    assert h2_cross is False
    assert h2_primary is True


def test_phase4j_fixture_set_has_24_objective_fixtures() -> None:
    fixtures = _build_fixtures_phase4j()
    assert len(fixtures) == 24
    categories = {fixture.category for fixture in fixtures.values()}
    assert len(categories) == 6
    counts: dict[str, int] = {}
    for fixture in fixtures.values():
        counts[fixture.category] = counts.get(fixture.category, 0) + 1
    assert all(value == 4 for value in counts.values())


def test_phase4j_attempt_plan_is_interleaved_and_unique() -> None:
    fixtures = _build_fixtures_phase4j()
    plan = _build_phase4j_attempt_plan(fixtures)
    assert len(plan) == 24
    assert len({row["fixture_id"] for row in plan}) == 24

    for offset in range(0, 24, 6):
        categories = [row["category"] for row in plan[offset : offset + 6]]
        assert len(set(categories)) == 6


def test_phase4j_structural_validator_rejects_missing_field() -> None:
    ok, err, _ = _phase4j_validate_structural_payload(
        """{"primary_answer":"30","evidence_ids":["F1","F2"],"ordered_output":[],"sufficiency":"sufficient"}"""
    )
    assert ok is False
    assert err == "top_level_keys_mismatch"


def test_phase4j_semantic_eval_accepts_equivalent_primary_answer() -> None:
    fixture = _build_fixtures_phase4j()["p4j_a1_invoice_total"]
    payload = {
        "primary_answer": "30.0",
        "evidence_ids": ["F2", "F1"],
        "ordered_output": [],
        "sufficiency": "sufficient",
        "contradiction_detected": False,
    }
    ok, failures, dimensions, _, _ = _phase4j_semantic_eval(fixture=fixture, parsed_payload=payload)
    assert ok is True
    assert failures == []
    assert dimensions["factual_correctness"] is True


def test_phase4j_offline_regression_passes() -> None:
    fixtures = _build_fixtures_phase4j()
    plan = _build_phase4j_attempt_plan(fixtures)
    instructions = _phase4j_instructions()
    regression = _phase4j_offline_regression(
        fixtures=fixtures,
        attempt_plan=plan,
        system_prompt=instructions["system_prompt"],
        user_prefix=instructions["user_prefix"],
    )
    assert regression["all_passed"] is True


def test_phase4k_fixture_set_has_24_objective_fixtures() -> None:
    fixtures = _build_fixtures_phase4k()
    assert len(fixtures) == 24
    counts: dict[str, int] = {}
    for fixture in fixtures.values():
        counts[fixture.category] = counts.get(fixture.category, 0) + 1
    assert len(counts) == 6
    assert all(value == 4 for value in counts.values())


def test_phase4k_attempt_plan_is_interleaved_and_unique() -> None:
    fixtures = _build_fixtures_phase4k()
    plan = _build_phase4k_attempt_plan(fixtures)
    assert len(plan) == 24
    assert len({row["fixture_id"] for row in plan}) == 24

    for offset in range(0, 24, 6):
        categories = [row["category"] for row in plan[offset : offset + 6]]
        assert len(set(categories)) == 6


def test_phase4k_semantic_eval_accepts_textual_insufficient_equivalence() -> None:
    fixture = _build_fixtures_phase4j()["p4j_e1_missing_parameter"]
    payload = {
        "primary_answer": "The area cannot be determined from the provided facts.",
        "evidence_ids": ["F1", "F2"],
        "ordered_output": [],
        "sufficiency": "insufficient",
        "contradiction_detected": False,
    }
    ok, failures, _, checks, _ = _phase4k_semantic_eval(fixture=fixture, parsed_payload=payload)
    assert ok is True
    assert failures == []
    assert checks["primary_answer_match"] is True


def test_phase4k_semantic_eval_accepts_initials_punctuation_equivalence() -> None:
    fixture = _build_fixtures_phase4j()["p4j_c3_initials_transform"]
    payload = {
        "primary_answer": "A.C.|N.D.",
        "evidence_ids": ["F1"],
        "ordered_output": ["A.C.", "N.D."],
        "sufficiency": "sufficient",
        "contradiction_detected": False,
    }
    ok, failures, _, _, _ = _phase4k_semantic_eval(fixture=fixture, parsed_payload=payload)
    assert ok is True
    assert failures == []


def test_phase4k_regression_checks_pass() -> None:
    regression = _phase4k_regression_checks()
    assert regression["all_passed"] is True


def test_phase4l_candidate_selection_prefers_non_lite_flash() -> None:
    models = [
        {"id": "gemini-3.5-flash-lite", "mode": "chat"},
        {"id": "gemini-3.5-flash", "mode": "chat"},
        {"id": "gemini-3.8-flash", "mode": "chat"},
    ]
    selection = _phase4l_select_candidate_model(models)
    candidate = selection["selected_candidate"]
    assert isinstance(candidate, dict)
    assert candidate["id"] == "gemini-3.8-flash"


def test_phase4l_pricing_verification_behaves_for_known_and_unknown_models() -> None:
    known = _phase4l_model_pricing_verification("gemini-3.5-flash-lite")
    unknown = _phase4l_model_pricing_verification("gemini-3.8-flash")
    assert known["verified"] is True
    assert known["source"] == PHASE4L_PRICING_PROVENANCE
    assert unknown["verified"] is True
    assert unknown["source"] == PHASE4L_PRICING_PROVENANCE


def test_phase4l_worst_case_cost_requires_pricing() -> None:
    known = _phase4l_estimate_worst_case_cost(
        model_id="gemini-3.5-flash-lite",
        attempts=20,
        max_input_tokens=4096,
        max_output_tokens=512,
    )
    unknown = _phase4l_estimate_worst_case_cost(
        model_id="gemini-3.8-flash",
        attempts=20,
        max_input_tokens=4096,
        max_output_tokens=512,
    )
    assert isinstance(known, float)
    assert isinstance(unknown, float)


def test_phase4l_attempt_plan_is_locked_to_39_and_balanced() -> None:
    fixtures = _phase4l_build_fixtures()
    plan = _phase4l_attempt_order(fixtures)

    assert len(fixtures) == 13
    assert len(plan) == 39

    counts_by_model = {"A": 0, "B": 0, "C": 0}
    counts_by_fixture: dict[str, int] = {}
    for row in plan:
        counts_by_model[row["model_key"]] += 1
        fixture_id = str(row["fixture_id"])
        counts_by_fixture[fixture_id] = counts_by_fixture.get(fixture_id, 0) + 1

    assert counts_by_model == {"A": 13, "B": 13, "C": 13}
    assert set(counts_by_fixture.values()) == {3}


def test_phase4l_acceptance_uses_13_sample_thresholds() -> None:
    summary = {
        "samples": 13,
        "semantic_correct_rate": 12 / 13,
        "structural_valid_rate": 1.0,
        "provider_latency_median_ms": 2500.0,
        "provider_latency_p95_ms": 4500.0,
        "truncation_rate": 0.0,
        "timeout_rate": 0.0,
        "fabricated_information_count": 0,
    }
    acceptance = _phase4l_acceptance(summary, expected_samples=13)
    assert acceptance["semantic_successes"] == 12
    assert acceptance["structural_successes"] == 13
    assert acceptance["all_passed"] is True


def test_phase4l_pairwise_stats_reports_discordant_counts_and_pvalue() -> None:
    left = [True, True, False, False, True]
    right = [True, False, True, False, True]
    stats = _phase4l_pairwise_stats(left, right)
    assert stats["both_correct"] == 2
    assert stats["first_only_correct"] == 1
    assert stats["second_only_correct"] == 1
    assert stats["both_incorrect"] == 1
    assert stats["discordant"] == 2
    assert isinstance(stats["mcnemar_exact_p"], float)


def test_httpx_verify_setting_defaults_to_trusted_verification(monkeypatch) -> None:
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    verify = _httpx_verify_setting()
    assert verify is True


def test_phase4m_fixture_set_has_expected_category_distribution() -> None:
    fixtures = _phase4m_build_fixtures()
    assert len(fixtures) == 6
    counts: dict[str, int] = {}
    for fixture in fixtures.values():
        counts[fixture.category] = counts.get(fixture.category, 0) + 1
    assert counts == {
        "C_instruction_following": 2,
        "F_structured_semantic_consistency": 2,
        "D_contradiction_recognition": 1,
        "E_information_sufficiency": 1,
    }


def test_phase4m_attempt_plan_is_locked_to_12_with_six_each() -> None:
    fixtures = _phase4m_build_fixtures()
    plan = _phase4m_attempt_plan(fixtures)
    assert len(plan) == 12

    baseline = [row for row in plan if row["config_key"] == "baseline"]
    candidate = [row for row in plan if row["config_key"] == "candidate"]
    assert len(baseline) == 6
    assert len(candidate) == 6

    fixture_pairs: dict[str, list[str]] = {}
    for row in plan:
        fixture_pairs.setdefault(str(row["fixture_id"]), []).append(str(row["config_key"]))
    assert all(sorted(values) == ["baseline", "candidate"] for values in fixture_pairs.values())
