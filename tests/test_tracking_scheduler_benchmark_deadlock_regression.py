from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import tempfile
import unittest
from pathlib import Path

from scripts.tracking_scheduler_benchmark_mocked import (
    RunSpec,
    SchedulerConfig,
    _build_fixture_map,
    _build_workload_events,
    _run_single_spec,
)


def _child(run_dir: str, out_path: str) -> None:
    async def _run() -> dict:
        row = await _run_single_spec(
            run_dir=Path(run_dir),
            spec=RunSpec(
                config=SchedulerConfig(
                    label="deadlock_regression_enabled_c1",
                    scheduler_enabled=True,
                    max_concurrency=1,
                ),
                deadline_seconds=5.0,
                repeat_index=1,
                execution_id="deadlock_regression",
                phase="regression",
            ),
            events=_build_workload_events(),
            fixture_map=_build_fixture_map(),
        )
        return row

    try:
        row = asyncio.run(_run())
        payload = {"status": "ok", "row": row}
    except Exception as exc:
        payload = {"status": "error", "error": repr(exc)}

    Path(out_path).write_text(json.dumps(payload), encoding="utf-8")


class TrackingSchedulerBenchmarkDeadlockRegressionTest(unittest.TestCase):
    def test_scheduler_enabled_single_spec_completes(self) -> None:
        root = Path(tempfile.mkdtemp(prefix="deadlock_regression_"))
        out_path = root / "result.json"

        ctx = mp.get_context("spawn")
        process = ctx.Process(target=_child, args=(str(root), str(out_path)))
        process.start()
        process.join(30.0)

        if process.is_alive():
            process.terminate()
            process.join(3.0)
            self.fail("scheduler-enabled single spec deadlocked (process exceeded 30s)")

        self.assertTrue(out_path.exists(), "missing subprocess result payload")
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(payload.get("status"), "ok", payload)
        row = payload.get("row") or {}
        self.assertFalse(bool(row.get("timed_out", False)), row)
        self.assertGreater(float(row.get("provider_request_count", 0)), 0.0, row)


if __name__ == "__main__":
    unittest.main()
