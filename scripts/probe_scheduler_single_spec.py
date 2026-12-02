from __future__ import annotations

import asyncio
import faulthandler
import json
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.tracking_scheduler_benchmark_mocked import (
    SchedulerConfig,
    RunSpec,
    _build_fixture_map,
    _build_workload_events,
    _run_single_spec,
)


def _child(run_dir: str, out_path: str, stack_path: str) -> None:
    stack_file = Path(stack_path).open("w", encoding="utf-8")
    faulthandler.enable(file=stack_file)
    faulthandler.dump_traceback_later(5.0, repeat=True, file=stack_file)

    async def _run() -> dict:
        spec = RunSpec(
            config=SchedulerConfig(
                label="probe_scheduler_enabled_c1",
                scheduler_enabled=True,
                max_concurrency=1,
            ),
            deadline_seconds=5.0,
            repeat_index=1,
            execution_id="probe_single_spec",
            phase="probe",
        )
        start = time.time()
        row = await _run_single_spec(
            run_dir=Path(run_dir),
            spec=spec,
            events=_build_workload_events(),
            fixture_map=_build_fixture_map(),
        )
        elapsed = time.time() - start
        return {"status": "ok", "elapsed_seconds": elapsed, "row": row}

    try:
        payload = asyncio.run(_run())
    except Exception as exc:
        payload = {"status": "error", "error": repr(exc)}
    finally:
        faulthandler.cancel_dump_traceback_later()
        stack_file.flush()
        stack_file.close()

    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="scheduler_single_spec_probe_"))
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = root / "result.json"
    stack_path = root / "stacks.txt"

    ctx = mp.get_context("fork")
    process = ctx.Process(target=_child, args=(str(run_dir), str(out_path), str(stack_path)))

    start = time.time()
    process.start()
    process.join(120.0)

    if process.is_alive():
        process.terminate()
        process.join(3.0)
        status = {
            "status": "timed_out",
            "elapsed_seconds": time.time() - start,
            "root": str(root),
            "run_dir": str(run_dir),
            "result_path": str(out_path),
            "stack_path": str(stack_path),
        }
        print(json.dumps(status, indent=2))
        return 2

    if not out_path.exists():
        status = {
            "status": "missing_result",
            "elapsed_seconds": time.time() - start,
            "root": str(root),
            "run_dir": str(run_dir),
            "result_path": str(out_path),
            "stack_path": str(stack_path),
        }
        print(json.dumps(status, indent=2))
        return 3

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    status = {
        "status": "finished",
        "child_status": payload.get("status"),
        "elapsed_seconds": time.time() - start,
        "root": str(root),
        "run_dir": str(run_dir),
        "result_path": str(out_path),
        "stack_path": str(stack_path),
    }
    print(json.dumps(status, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
