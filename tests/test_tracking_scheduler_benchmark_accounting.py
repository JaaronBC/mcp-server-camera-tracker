from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tools.tracking_scheduler_benchmark_mocked import (
    AcceptanceCriteria,
    ProviderFixture,
    RunSpec,
    SchedulerConfig,
    WorkloadEvent,
    _aggregate_rows,
    _evaluate_acceptance,
    _pick_shortlist,
    _run_single_spec,
    _run_single_spec_bounded,
)


class TrackingSchedulerBenchmarkAccountingTest(unittest.TestCase):
    def test_aggregate_excludes_incomplete_rows(self) -> None:
        rows = [
            {
                "run_status": "measured_complete",
                "config": "scheduler_disabled_c1",
                "deadline_seconds": 5.0,
                "valid_completion_rate": 0.2,
                "valid_investigation_throughput": 1.0,
                "queue_wait_mean_seconds": 0.1,
                "result_age_at_application_p95_seconds": 0.2,
                "provider_request_count": 4,
                "coalesced_repeated_triggers": 1,
                "follow_up_completion_rate": 1.0,
            },
            {
                "run_status": "timed_out_incomplete",
                "config": "scheduler_disabled_c1",
                "deadline_seconds": 5.0,
                "valid_completion_rate": 0.0,
                "valid_investigation_throughput": 0.0,
                "queue_wait_mean_seconds": None,
                "result_age_at_application_p95_seconds": None,
                "provider_request_count": None,
                "coalesced_repeated_triggers": None,
                "follow_up_completion_rate": None,
            },
        ]
        aggregated = _aggregate_rows(rows)
        self.assertEqual(len(aggregated), 1)
        self.assertEqual(aggregated[0]["repeats"], 1)
        self.assertEqual(aggregated[0]["valid_completion_rate_mean"], 0.2)

    def test_acceptance_marks_incomplete_not_evaluated(self) -> None:
        criteria = AcceptanceCriteria()
        baseline = {
            "run_status": "measured_complete",
            "valid_completion_rate": 0.2,
            "valid_investigation_throughput": 1.0,
            "synthetic_camera_loop_mean_ms": 10.0,
        }
        candidate_rows = [
            {
                "config": "scheduler_enabled_c1",
                "deadline_seconds": 5.0,
                "repeat_index": 1,
                "run_status": "timed_out_incomplete",
            }
        ]
        out = _evaluate_acceptance(criteria=criteria, baseline_row=baseline, candidate_rows=candidate_rows)
        self.assertEqual(len(out), 1)
        self.assertFalse(out[0]["evaluated"])
        self.assertIsNone(out[0]["passes"]["valid_completion_rate"])

    def test_shortlist_excludes_incomplete_rows(self) -> None:
        rows = [
            {
                "run_status": "timed_out_incomplete",
                "config": "scheduler_enabled_c1",
                "scheduler_enabled": True,
                "max_concurrency": 1,
                "valid_completion_rate": 0.9,
                "valid_investigation_throughput": 2.0,
                "queue_wait_mean_seconds": 0.1,
            },
            {
                "run_status": "measured_complete",
                "config": "scheduler_enabled_c2",
                "scheduler_enabled": True,
                "max_concurrency": 2,
                "valid_completion_rate": 0.3,
                "valid_investigation_throughput": 1.2,
                "queue_wait_mean_seconds": 0.2,
            },
        ]
        shortlist = _pick_shortlist(rows, count=2)
        self.assertEqual(len(shortlist), 1)
        self.assertEqual(shortlist[0].label, "scheduler_enabled_c2")

    def test_queue_wait_measurement_collected_without_deadlock(self) -> None:
        async def _run() -> dict:
            run_dir = Path(tempfile.mkdtemp(prefix="queue_wait_coverage_"))
            events = [
                WorkloadEvent(
                    offset_seconds=0.0,
                    unique_key="single",
                    scenario="single",
                    track_ids=("t1",),
                    event_reasons=("new_tracking_candidate",),
                )
            ]
            fixture_map = {
                "single": ProviderFixture(
                    initial_kind="terminal_propose",
                    follow_up_kind="terminal_propose",
                    llm_latency_seconds=0.05,
                )
            }
            row = await _run_single_spec(
                run_dir=run_dir,
                spec=RunSpec(
                    config=SchedulerConfig(label="scheduler_enabled_c1", scheduler_enabled=True, max_concurrency=1),
                    deadline_seconds=5.0,
                    repeat_index=1,
                    execution_id="queue_wait_cov",
                    phase="unit",
                ),
                events=events,
                fixture_map=fixture_map,
            )
            return row

        row = asyncio.run(_run())
        self.assertEqual(row.get("run_status"), "measured_complete")
        self.assertGreaterEqual(int(row.get("queue_wait_measurement_eligible_count") or 0), 1)
        self.assertGreaterEqual(float(row.get("queue_wait_measurement_coverage") or 0.0), 0.0)

    def test_timeout_fallback_classification(self) -> None:
        run_dir = Path(tempfile.mkdtemp(prefix="timeout_fallback_"))
        events = [
            WorkloadEvent(
                offset_seconds=0.0,
                unique_key="single",
                scenario="single",
                track_ids=("t1",),
                event_reasons=("new_tracking_candidate",),
            )
        ]
        fixture_map = {
            "single": ProviderFixture(
                initial_kind="terminal_propose",
                follow_up_kind="terminal_propose",
                llm_latency_seconds=0.05,
            )
        }
        row = _run_single_spec_bounded(
            run_dir=run_dir,
            spec=RunSpec(
                config=SchedulerConfig(label="scheduler_enabled_c1", scheduler_enabled=True, max_concurrency=1),
                deadline_seconds=5.0,
                repeat_index=1,
                execution_id="timeout_fallback",
                phase="unit",
            ),
            events=events,
            fixture_map=fixture_map,
            timeout_seconds=0.001,
        )
        self.assertEqual(row.get("run_status"), "timed_out_incomplete")
        self.assertTrue(bool(row.get("subprocess_timed_out", False)))
        self.assertIsNone(row.get("valid_completion_rate"))


if __name__ == "__main__":
    unittest.main()
