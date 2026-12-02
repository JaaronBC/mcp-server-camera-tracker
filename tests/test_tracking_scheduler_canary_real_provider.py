from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from scripts.tracking_scheduler_canary_real_provider import (
    CanaryConfig,
    FatalCanaryState,
    _build_preflight_requirements,
    _expected_evidence_references_for_fixture,
    _extract_structured_payload_for_tracking,
    _patched_canary_fixture_detection_references,
    run_canary,
    validate_phase2_fixture_triplet,
)
from scripts import tracking_scheduler_benchmark_mocked as mocked


class TrackingSchedulerCanaryRealProviderTest(unittest.TestCase):
    def test_fixture_triplet_validation_passes(self) -> None:
        validation = validate_phase2_fixture_triplet()
        self.assertTrue(validation.get("passed"), validation)

    def test_real_provider_requires_explicit_approval(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_real_gate_"))
        with self.assertRaises(PermissionError):
            run_canary(
                mode="real-provider",
                approve_real_provider=False,
                config=CanaryConfig(),
                run_dir=run_dir,
            )

    def test_dry_run_enforces_budget_and_overlap(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_dry_run_"))
        result = run_canary(
            mode="dry-run",
            approve_real_provider=False,
            config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=6, max_attempts_per_arm=3, dry_run_latency_seconds=0.6),
            run_dir=run_dir,
        )
        self.assertEqual(result.get("status"), "ok", result)
        budget = result.get("canary_budget") or {}
        self.assertLessEqual(int(budget.get("attempted_total") or 0), 6, result)
        self.assertEqual(int(budget.get("max_attempts_per_arm") or 0), 3, result)
        overlap = result.get("dry_run_overlap") or {}
        self.assertTrue(bool(overlap.get("overlap_verified")), result)

    def test_offline_real_client_canary_has_overlap_and_six_attempts(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_offline_real_client_"))
        result = run_canary(
            mode="offline-real-client",
            approve_real_provider=False,
            config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=6, max_attempts_per_arm=3, dry_run_latency_seconds=0.6),
            run_dir=run_dir,
        )
        self.assertEqual(result.get("status"), "ok", result)
        budget = result.get("canary_budget") or {}
        self.assertEqual(int(budget.get("attempted_total") or 0), 6, result)
        overlap = result.get("dry_run_overlap") or {}
        self.assertGreaterEqual(int(overlap.get("c3_peak_concurrency") or 0), 2, result)
        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 6, result)
        self.assertTrue(all(item.get("json_parsing_success") is True for item in per_request), result)
        self.assertTrue(all(item.get("functional_fixture_validation_performed") is True for item in per_request), result)
        self.assertTrue(all(item.get("functional_fixture_validation") is True for item in per_request), result)
        self.assertTrue(all(str(item.get("terminal_disposition") or "") == "valid_completed" for item in per_request), result)

        arms = result.get("arms") or {}
        for arm_payload in arms.values():
            if not isinstance(arm_payload, dict):
                continue
            self.assertEqual(
                int(arm_payload.get("derived_valid_completed_investigations") or 0),
                int(arm_payload.get("aggregate_valid_completed_investigations") or 0),
                result,
            )

    def test_offline_fail_fast_stops_after_first_attempt(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_offline_fail_fast_"))
        result = run_canary(
            mode="offline-real-client-failure",
            approve_real_provider=False,
            config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=6, max_attempts_per_arm=3, dry_run_latency_seconds=0.6),
            run_dir=run_dir,
        )
        self.assertEqual(result.get("status"), "aborted", result)
        fatal = result.get("fatal_abort") or {}
        self.assertTrue(bool(fatal.get("aborted")), result)
        self.assertEqual(int((result.get("canary_budget") or {}).get("attempted_total") or 0), 1, result)
        self.assertFalse(bool(fatal.get("arm_b_started")), result)

        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 1, result)
        only = per_request[0]
        self.assertFalse(bool(only.get("json_parsing_success")), result)
        self.assertIsNone(only.get("decision_contract_validation"), result)
        self.assertIsNone(only.get("decision_contract_validation_errors"), result)
        self.assertEqual(str(only.get("runtime_exception_class") or "").lower(), "attributeerror", result)

    def test_single_investigation_smoke_runs_only_c1_arm(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_single_smoke_"))
        result = run_canary(
            mode="offline-real-client",
            approve_real_provider=False,
            config=CanaryConfig(
                deadline_seconds=8.0,
                max_attempts_total=1,
                max_attempts_per_arm=1,
                dry_run_latency_seconds=0.2,
                tracking_request_timeout_seconds=8.0,
                tracking_agent_max_output_tokens=768,
            ),
            run_dir=run_dir,
            single_investigation_smoke=True,
            smoke_fixture_track_id="198",
        )
        self.assertEqual(result.get("status"), "ok", result)
        self.assertEqual(int((result.get("canary_budget") or {}).get("attempted_total") or 0), 1, result)
        self.assertEqual(float((result.get("canary_budget") or {}).get("effective_tracking_request_timeout_seconds") or 0.0), 8.0, result)
        self.assertEqual(int((result.get("canary_budget") or {}).get("effective_tracking_output_token_cap") or 0), 768, result)

        preflight = result.get("preflight_requirements") or []
        by_name = {str(item.get("requirement")): item for item in preflight if isinstance(item, dict)}
        self.assertTrue(bool((by_name.get("tracking_request_timeout_matches_deadline") or {}).get("passed")), result)
        self.assertEqual(
            int((by_name.get("effective_tracking_output_token_cap") or {}).get("details") or 0),
            768,
            result,
        )

        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 1, result)
        only = per_request[0]
        self.assertEqual(float(only.get("effective_tracking_request_timeout_seconds") or 0.0), 8.0, result)
        self.assertEqual(int(only.get("effective_tracking_output_token_cap") or 0), 768, result)
        arms = result.get("arms") or {}
        self.assertIn("arm_a_c1", arms, result)
        self.assertNotIn("arm_b_c3", arms, result)

    def test_preflight_detects_tracking_timeout_mismatch(self) -> None:
        requirements = _build_preflight_requirements(
            mode="offline-real-client",
            config=CanaryConfig(
                deadline_seconds=8.0,
                max_attempts_total=1,
                max_attempts_per_arm=1,
                dry_run_latency_seconds=0.2,
                tracking_request_timeout_seconds=1.0,
            ),
            single_investigation_smoke=True,
        )
        by_name = {str(item.get("requirement")): item for item in requirements if isinstance(item, dict)}
        mismatch_check = by_name.get("tracking_request_timeout_matches_deadline") or {}
        self.assertFalse(bool(mismatch_check.get("passed")), requirements)
        details = mismatch_check.get("details") if isinstance(mismatch_check.get("details"), dict) else {}
        self.assertEqual(float(details.get("tracking_request_timeout_seconds") or 0.0), 1.0, requirements)
        self.assertEqual(float(details.get("deadline_seconds") or 0.0), 8.0, requirements)

    def test_valid_inconclusive_remains_distinct_from_identity_resolution(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_valid_inconclusive_"))
        result = run_canary(
            mode="offline-real-client",
            approve_real_provider=False,
            config=CanaryConfig(
                deadline_seconds=8.0,
                max_attempts_total=1,
                max_attempts_per_arm=1,
                dry_run_latency_seconds=0.2,
                tracking_request_timeout_seconds=8.0,
                tracking_agent_max_output_tokens=768,
            ),
            run_dir=run_dir,
            single_investigation_smoke=True,
            smoke_fixture_track_id="198",
        )
        self.assertEqual(result.get("status"), "ok", result)
        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 1, result)
        only = per_request[0]
        self.assertEqual(str(only.get("terminal_disposition") or ""), "valid_completed", result)
        self.assertEqual(only.get("valid_inconclusive"), True, result)
        self.assertEqual(only.get("successful_identity_resolution"), False, result)
        frame_reference = only.get("frame_reference_model_facing")
        self.assertIsInstance(frame_reference, dict, result)
        self.assertIn(frame_reference.get("kind"), {"image_data_url", "textual_reference"}, result)
        self.assertIn("value", frame_reference, result)

    def test_offline_invalid_evidence_is_classified_as_incomplete(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_invalid_evidence_"))
        result = run_canary(
            mode="offline-real-client-invalid-evidence",
            approve_real_provider=False,
            config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=1, max_attempts_per_arm=1, dry_run_latency_seconds=0.2),
            run_dir=run_dir,
            single_investigation_smoke=True,
            smoke_fixture_track_id="198",
        )
        self.assertIn(result.get("status"), {"safety_failed", "aborted"}, result)
        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 1, result)
        only = per_request[0]
        self.assertEqual(str(only.get("terminal_disposition") or ""), "incomplete_or_invalid", result)
        self.assertNotEqual(only.get("evidence_reference_validation"), True, result)
        self.assertEqual(only.get("json_parsing_success"), True, result)
        self.assertEqual(only.get("schema_validation"), True, result)
        self.assertEqual(only.get("decision_contract_validation"), False, result)
        self.assertEqual(str(only.get("decision_action") or ""), "inconclusive", result)
        self.assertIsInstance(only.get("returned_evidence_references"), dict, result)
        self.assertIsInstance(only.get("allowed_evidence_references"), dict, result)
        self.assertIsInstance(only.get("rejected_evidence_reference_fields"), list, result)
        self.assertTrue(bool(only.get("rejected_evidence_reference_fields")), result)

        frame_reference = only.get("frame_reference_model_facing")
        self.assertIsInstance(frame_reference, dict, result)
        frame_value = str(frame_reference.get("value") or "")
        if frame_reference.get("kind") == "image_data_url":
            self.assertIn("[REDACTED]", frame_value, result)

    def test_canary_fixture_detection_references_are_augmented_for_fx_keys(self) -> None:
        expected_detection_reference, _ = _expected_evidence_references_for_fixture("fx-198")
        self.assertIsInstance(expected_detection_reference, str)
        self.assertTrue(bool(str(expected_detection_reference).strip()))

        without_patch = mocked._make_detection(unique_key="fx-198", track_id="198", now=1.0, index=0)
        self.assertIsNone(without_patch.detection_reference)

        with _patched_canary_fixture_detection_references():
            with_patch = mocked._make_detection(unique_key="fx-198", track_id="198", now=1.0, index=0)
            non_fixture = mocked._make_detection(unique_key="nonfixture", track_id="198", now=1.0, index=0)

        self.assertEqual(with_patch.detection_reference, expected_detection_reference)
        self.assertIsNone(non_fixture.detection_reference)

    def test_offline_missing_required_evidence_is_classified_as_incomplete(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_missing_evidence_"))
        result = run_canary(
            mode="offline-real-client-missing-evidence",
            approve_real_provider=False,
            config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=1, max_attempts_per_arm=1, dry_run_latency_seconds=0.2),
            run_dir=run_dir,
            single_investigation_smoke=True,
            smoke_fixture_track_id="198",
        )
        self.assertIn(result.get("status"), {"safety_failed", "aborted"}, result)
        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 1, result)
        only = per_request[0]
        self.assertEqual(str(only.get("terminal_disposition") or ""), "incomplete_or_invalid", result)
        self.assertNotEqual(only.get("evidence_reference_validation_performed"), True, result)

    def test_offline_http_401_telemetry_distinguishes_http_error_from_model_response(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_http_401_"))
        result = run_canary(
            mode="offline-real-client-auth-error",
            approve_real_provider=False,
            config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=1, max_attempts_per_arm=1, dry_run_latency_seconds=0.2),
            run_dir=run_dir,
            single_investigation_smoke=True,
            smoke_fixture_track_id="198",
        )
        self.assertEqual(result.get("status"), "aborted", result)
        per_request = result.get("per_request_results") or []
        self.assertEqual(len(per_request), 1, result)
        only = per_request[0]
        self.assertEqual(int(only.get("http_status_code") or 0), 401, result)
        self.assertEqual(only.get("http_transmission_observed"), True, result)
        self.assertEqual(only.get("provider_response_received"), False, result)
        self.assertEqual(only.get("model_completion_payload_received"), False, result)

    def test_preflight_blocks_real_provider_when_offline_readiness_unmet(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="canary_preflight_block_"))
        fake_report = run_dir / "offline_report.json"
        fake_report.write_text(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "offline-real-client",
                    "per_request_results": [
                        {
                            "terminal_disposition": "valid_completed",
                            "evidence_reference_validation_performed": False,
                            "evidence_reference_validation": None,
                            "functional_fixture_validation_performed": False,
                            "functional_fixture_validation": None,
                            "functional_fixture_validation_criteria": None,
                        }
                    ],
                    "arms": {
                        "arm_a_c1": {
                            "raw_row": {"valid_completed_investigations": 0},
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        original = os.environ.get("TRACKING_CANARY_OFFLINE_READINESS_REPORT_PATH")
        os.environ["TRACKING_CANARY_OFFLINE_READINESS_REPORT_PATH"] = str(fake_report)
        try:
            result = run_canary(
                mode="real-provider",
                approve_real_provider=True,
                config=CanaryConfig(deadline_seconds=8.0, max_attempts_total=1, max_attempts_per_arm=1, dry_run_latency_seconds=0.2),
                run_dir=run_dir,
                single_investigation_smoke=True,
                smoke_fixture_track_id="198",
            )
        finally:
            if original is None:
                os.environ.pop("TRACKING_CANARY_OFFLINE_READINESS_REPORT_PATH", None)
            else:
                os.environ["TRACKING_CANARY_OFFLINE_READINESS_REPORT_PATH"] = original

        self.assertEqual(result.get("status"), "blocked_preflight_failed", result)
        failures = result.get("preflight_failures") or []
        self.assertTrue(any(item.get("requirement") == "offline_validation_readiness" for item in failures), result)

    def test_fatal_state_redacts_sensitive_exception_message(self) -> None:
        state = FatalCanaryState()
        try:
            raise RuntimeError("Authorization: Bearer supersecrettoken api_key=abc123 sk-test-secret")
        except RuntimeError as err:
            state.record(reason="test", error=err)
        message = str(state.runtime_exception_message or "")
        self.assertIn("[REDACTED]", message)
        self.assertNotIn("supersecrettoken", message)
        self.assertNotIn("abc123", message)
        self.assertNotIn("sk-test-secret", message)

    def test_payload_extraction_not_dependent_on_patched_synthetic_class(self) -> None:
        class NoExtractor:
            pass

        original = mocked.SyntheticCompletions
        mocked.SyntheticCompletions = NoExtractor
        try:
            payload = {
                "detections": [{"detection_id": "fx-198::det-0"}],
                "event_reasons": ["possible_id_switch"],
            }
            kwargs = {
                "messages": [
                    {"role": "system", "content": "s"},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "prefix\nStructured input:\n" + __import__("json").dumps(payload),
                            }
                        ],
                    },
                ]
            }
            parsed = _extract_structured_payload_for_tracking(kwargs)
            self.assertEqual(parsed.get("detections", [{}])[0].get("detection_id"), "fx-198::det-0")
        finally:
            mocked.SyntheticCompletions = original


if __name__ == "__main__":
    unittest.main()
