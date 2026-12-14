from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts import gemini_flash_lite_tracking_observation_compat_eval as compat_eval


class GeminiFlashLiteTrackingObservationCompatEvalTests(unittest.TestCase):
    def test_estimate_cost_from_usage_for_gemini_flash_lite(self) -> None:
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
        }
        cost = compat_eval._estimate_cost_from_usage("gemini-3.5-flash-lite", usage)
        self.assertAlmostEqual(cost, 0.00155, places=8)

    def test_spend_ledger_reservation_blocks_category_overage(self) -> None:
        ledger = compat_eval.SpendLedger()
        allowed = ledger.reserve("tracking", 3.9)
        self.assertTrue(allowed.allowed)

        ledger.record("tracking", 3.9)
        blocked = ledger.reserve("tracking", 0.2)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "tracking_budget_ceiling_would_be_exceeded")

    def test_spend_ledger_reservation_blocks_total_overage(self) -> None:
        ledger = compat_eval.SpendLedger(
            tracking_spend_usd=4.0,
            observation_spend_usd=4.0,
            collaboration_spend_usd=5.0,
            contingency_spend_usd=1.99,
        )
        blocked = ledger.reserve("contingency", 0.02)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "total_budget_ceiling_would_be_exceeded")

    def test_spend_ledger_reservation_respects_effective_total_ceiling(self) -> None:
        ledger = compat_eval.SpendLedger(tracking_spend_usd=0.49)
        blocked = ledger.reserve("tracking", 0.02, total_ceiling_usd=0.50)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "total_budget_ceiling_would_be_exceeded")

    def test_live_mode_requires_approval_flag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemini-compat-eval-") as temp_dir:
            report = compat_eval.run_dual_agent_compatibility_eval(
                live=True,
                approve_paid_calls=False,
                fixture_path=compat_eval.DEFAULT_FIXTURE_PATH,
                output_dir=Path(temp_dir),
            )

        self.assertEqual(report.get("status"), "error")
        self.assertIn("requires_approve_paid_calls", str(report.get("error")))

    def test_mocked_mode_produces_budget_and_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemini-compat-eval-") as temp_dir:
            report = compat_eval.run_dual_agent_compatibility_eval(
                live=False,
                approve_paid_calls=False,
                fixture_path=compat_eval.DEFAULT_FIXTURE_PATH,
                output_dir=Path(temp_dir),
            )

            self.assertTrue(Path(str(report.get("report_path"))).is_file())

        self.assertIn(report.get("status"), {"ok", "partial"})
        self.assertEqual(report.get("mode"), "mocked_preflight")
        totals = report.get("totals", {})
        self.assertEqual(float(totals.get("estimated_spend_usd_total", 0.0)), 0.0)
        self.assertGreaterEqual(int(totals.get("provider_attempts_total", 0)), 0)

    def test_initial_live_cap_usd_must_be_positive(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gemini-compat-eval-") as temp_dir:
            report = compat_eval.run_dual_agent_compatibility_eval(
                live=True,
                approve_paid_calls=True,
                fixture_path=compat_eval.DEFAULT_FIXTURE_PATH,
                output_dir=Path(temp_dir),
                initial_live_cap_usd=0.0,
            )

        self.assertEqual(report.get("status"), "error")
        self.assertIn("initial_live_cap_usd_must_be_positive", str(report.get("error")))

    def test_tracking_missing_decision_is_not_auto_fabrication(self) -> None:
        scenario = compat_eval._tracking_scenarios()[0]
        contract = compat_eval._evaluate_tracking_contract(
            scenario=scenario,
            tracking_result={
                "decision": None,
                "error": "vlm_invalid_decision_contract",
            },
        )

        self.assertFalse(bool(contract.get("decision_present")))
        self.assertFalse(bool(contract.get("fabrication_detected")))

    def test_accounting_derives_observation_decision_validity_from_summary(self) -> None:
        observation_results = [
            {
                "latency_ms": 10.0,
                "meta": {"error_code": None},
                "contract": {
                    "payload_valid": True,
                    "supporting_ids_all_known": True,
                    "summary": {
                        "observation_decision_present": True,
                    },
                },
            },
            {
                "latency_ms": 10.0,
                "meta": {"error_code": None},
                "contract": {
                    "payload_valid": True,
                    "supporting_ids_all_known": True,
                    "summary": {
                        "observation_decision_present": True,
                        "observation_decision_validation_error": "decision_tool_request_required",
                    },
                },
            },
        ]
        accounting = compat_eval._build_evaluation_accounting(
            tracking_results=[],
            observation_results=observation_results,
            provider_attempt_events=[],
        )

        observation_accounting = accounting.get("observation", {})
        self.assertEqual(int(observation_accounting.get("semantic_contract_valid_count", 0)), 1)


if __name__ == "__main__":
    unittest.main()
