from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import tracking_scheduler_canary_real_provider as canary


class TrackingSchedulerCanaryGuardrailsTests(unittest.TestCase):
    def test_preflight_preserves_offline_readiness_safeguard(self) -> None:
        with patch.object(
            canary,
            "_offline_validation_readiness_check",
            return_value={"passed": False, "details": {"reason": "offline_readiness_report_missing"}},
        ):
            requirements = canary._build_preflight_requirements(
                mode="real-provider",
                config=canary.CanaryConfig(
                    deadline_seconds=8.0,
                    max_attempts_total=1,
                    max_attempts_per_arm=1,
                    dry_run_latency_seconds=0.2,
                ),
                single_investigation_smoke=True,
            )

        by_name = {str(item.get("requirement")): item for item in requirements if isinstance(item, dict)}
        readiness = by_name.get("offline_validation_readiness") or {}
        self.assertFalse(bool(readiness.get("passed")), requirements)

    def test_fixture_validation_missing_artifact_is_controlled_and_descriptive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canary-fixture-missing-") as temp_dir:
            captures_dir = Path(temp_dir)
            with patch.object(canary, "CAPTURES_DIR", captures_dir):
                validation = canary.validate_phase2_fixture_triplet()

        self.assertFalse(bool(validation.get("passed")), validation)
        checks = validation.get("checks") if isinstance(validation.get("checks"), list) else []
        self.assertTrue(bool(checks), validation)
        first = checks[0]
        details = first.get("details") if isinstance(first.get("details"), dict) else {}
        self.assertEqual(details.get("reason"), "required_fixture_artifact_missing", validation)
        self.assertEqual(details.get("dependency_type"), "generated_capture_artifact", validation)
        self.assertTrue(bool(details.get("likely_obsolete_generated_file_dependency")), validation)

    def test_fixture_validation_malformed_artifact_is_controlled_and_descriptive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canary-fixture-malformed-") as temp_dir:
            captures_dir = Path(temp_dir)
            refs_dir = captures_dir / "tracking_evidence" / "refs"
            refs_dir.mkdir(parents=True, exist_ok=True)
            malformed_frame = refs_dir / f"{canary.FIXTURE_FRAME_TOKEN}.json"
            malformed_frame.write_text("{", encoding="utf-8")

            with patch.object(canary, "CAPTURES_DIR", captures_dir):
                validation = canary.validate_phase2_fixture_triplet()

        self.assertFalse(bool(validation.get("passed")), validation)
        checks = validation.get("checks") if isinstance(validation.get("checks"), list) else []
        self.assertTrue(bool(checks), validation)
        first = checks[0]
        self.assertEqual(first.get("check"), "frame_artifact_readable_and_valid_json", validation)
        details = first.get("details") if isinstance(first.get("details"), dict) else {}
        self.assertEqual(details.get("reason"), "required_fixture_artifact_malformed_or_unreadable", validation)
        self.assertIn("JSONDecodeError", str(details.get("error") or ""), validation)

    def test_blocked_fixture_execution_does_not_consume_provider_budget_or_modify_global_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="canary-blocked-budget-") as temp_dir:
            temp_root = Path(temp_dir)
            run_dir = temp_root / "run"
            global_budget_path = temp_root / "provider_call_budget_state.json"
            global_budget_payload = {
                "schema_version": "1.0",
                "updated_at": 0.0,
                "limits": {"total_usd_limit": 5.0},
                "totals": {
                    "attempted": 0,
                    "per_role_attempted": {
                        "tracking_vlm": 0,
                        "observation_text": 0,
                        "reasoning_text": 0,
                        "observation_visual": 0,
                    },
                    "spent_usd_total": 5.0,
                    "reserved_usd_total": 0.0,
                    "per_role_spent_usd": {
                        "tracking_vlm": 5.0,
                        "observation_text": 0.0,
                        "reasoning_text": 0.0,
                        "observation_visual": 0.0,
                    },
                    "per_role_reserved_usd": {
                        "tracking_vlm": 0.0,
                        "observation_text": 0.0,
                        "reasoning_text": 0.0,
                        "observation_visual": 0.0,
                    },
                },
            }
            global_budget_path.write_text(json.dumps(global_budget_payload), encoding="utf-8")

            with (
                patch.object(canary, "GLOBAL_BUDGET_STATE_PATH", global_budget_path),
                patch.object(
                    canary,
                    "validate_phase2_fixture_triplet",
                    return_value={
                        "passed": False,
                        "checks": [
                            {
                                "check": "frame_artifact_exists",
                                "passed": False,
                                "details": {"reason": "required_fixture_artifact_missing"},
                            }
                        ],
                    },
                ),
            ):
                result = canary.run_canary(
                    mode="dry-run",
                    approve_real_provider=False,
                    config=canary.CanaryConfig(
                        deadline_seconds=8.0,
                        max_attempts_total=1,
                        max_attempts_per_arm=1,
                        dry_run_latency_seconds=0.2,
                    ),
                    run_dir=run_dir,
                    single_investigation_smoke=True,
                    smoke_fixture_track_id="198",
                )

            self.assertEqual(result.get("status"), "blocked_fixture_validation_failed", result)
            self.assertFalse((run_dir / "provider_call_budget_state.json").exists(), result)

            preserved_payload = json.loads(global_budget_path.read_text(encoding="utf-8"))
            self.assertEqual(preserved_payload, global_budget_payload)


if __name__ == "__main__":
    unittest.main()
