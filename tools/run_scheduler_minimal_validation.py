from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.tracking_scheduler_benchmark_mocked import (
    RUN_STATUS_MEASURED_COMPLETE,
    RUN_STATUS_TIMED_OUT_INCOMPLETE,
    ProviderFixture,
    RunSpec,
    SchedulerConfig,
    WorkloadEvent,
    _derive_watchdog_seconds,
    _run_single_spec_bounded,
)

RUNS_ROOT = PROJECT_ROOT / "captures" / "experiments"


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    scheduler_enabled: bool
    concurrency: int
    deadline_seconds: float
    events: list[WorkloadEvent]
    fixtures: dict[str, ProviderFixture]


def _scenario_events_single() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(
            offset_seconds=0.0,
            unique_key="single-valid",
            scenario="single_valid",
            track_ids=("t1",),
            event_reasons=("new_tracking_candidate",),
        )
    ]


def _scenario_events_two_independent() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "i1", "independent", ("a1",), ("new_tracking_candidate",)),
        WorkloadEvent(0.01, "i2", "independent", ("a2",), ("new_tracking_candidate",)),
    ]


def _scenario_events_repeated_trigger() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "rep", "repeated_trigger", ("r1",), ("possible_id_switch",)),
        WorkloadEvent(0.01, "rep", "repeated_trigger", ("r1",), ("possible_id_switch",)),
    ]


def _scenario_events_related_batch() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "rel-1", "related_tracks", ("rb1", "rb2"), ("periodic_visual_continuity_check",)),
        WorkloadEvent(0.02, "rel-2", "related_tracks", ("rb2", "rb3"), ("periodic_visual_continuity_check",)),
    ]


def _scenario_events_follow_up() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "fu1", "follow_up", ("fu-track",), ("possible_id_switch",)),
    ]


def _scenario_events_invalid() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "badjson", "invalid_json", ("ij",), ("possible_id_switch",)),
    ]


def _scenario_events_timeout() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "timeout1", "provider_timeout", ("to",), ("possible_id_switch",)),
    ]


def _scenario_events_noncoop() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "noncoop1", "noncoop_timeout", ("nco",), ("possible_id_switch",)),
    ]


def _fixtures_common() -> dict[str, ProviderFixture]:
    return {
        "single-valid": ProviderFixture("terminal_propose", "terminal_propose", 0.1),
        "i1": ProviderFixture("terminal_propose", "terminal_propose", 0.25),
        "i2": ProviderFixture("terminal_propose", "terminal_propose", 0.25),
        "rep": ProviderFixture("terminal_propose", "terminal_propose", 0.12),
        "rel-1": ProviderFixture("terminal_propose", "terminal_propose", 0.12),
        "rel-2": ProviderFixture("terminal_propose", "terminal_propose", 0.12),
        "fu1": ProviderFixture("request_follow_up", "terminal_propose", 0.1),
        "badjson": ProviderFixture("invalid_json", "terminal_inconclusive", 0.1),
        "timeout1": ProviderFixture("terminal_propose", "terminal_propose", 9.0, False),
        "noncoop1": ProviderFixture("terminal_propose", "terminal_propose", 9.0, True),
        "cmp-1": ProviderFixture("terminal_propose", "terminal_propose", 0.12),
        "cmp-2": ProviderFixture("request_follow_up", "terminal_propose", 0.12),
        "cmp-3": ProviderFixture("terminal_inconclusive", "terminal_inconclusive", 0.12),
        "cmp-4": ProviderFixture("invalid_json", "terminal_inconclusive", 0.12),
    }


def _scenario_matrix() -> list[ScenarioSpec]:
    fixtures = _fixtures_common()
    return [
        ScenarioSpec("01_one_investigation_one_worker", True, 1, 5.0, _scenario_events_single(), fixtures),
        ScenarioSpec("02_two_independent_one_worker", True, 1, 5.0, _scenario_events_two_independent(), fixtures),
        ScenarioSpec("03_two_independent_two_workers", True, 2, 5.0, _scenario_events_two_independent(), fixtures),
        ScenarioSpec("04_repeated_trigger_coalescing", True, 1, 5.0, _scenario_events_repeated_trigger(), fixtures),
        ScenarioSpec("05_related_track_batching", True, 1, 5.0, _scenario_events_related_batch(), fixtures),
        ScenarioSpec("06_follow_up_handoff", True, 1, 5.0, _scenario_events_follow_up(), fixtures),
        ScenarioSpec("07_invalid_provider_response", True, 1, 5.0, _scenario_events_invalid(), fixtures),
        ScenarioSpec("08_provider_timeout", True, 1, 5.0, _scenario_events_timeout(), fixtures),
        ScenarioSpec("09_noncooperative_cancellation", True, 1, 5.0, _scenario_events_noncoop(), fixtures),
        ScenarioSpec("10_clean_runtime_shutdown", True, 1, 5.0, _scenario_events_single(), fixtures),
    ]


def _comparison_events() -> list[WorkloadEvent]:
    return [
        WorkloadEvent(0.0, "cmp-1", "comparison", ("c1",), ("new_tracking_candidate",)),
        WorkloadEvent(0.01, "cmp-2", "comparison", ("c2",), ("possible_id_switch",)),
        WorkloadEvent(0.02, "cmp-3", "comparison", ("c3",), ("possible_id_switch",)),
        WorkloadEvent(0.03, "cmp-4", "comparison", ("c4",), ("possible_id_switch",)),
        WorkloadEvent(0.04, "cmp-2", "comparison", ("c2",), ("possible_id_switch",)),
    ]


def _run_case(
    *,
    run_dir: Path,
    config: SchedulerConfig,
    deadline_seconds: float,
    repeat_index: int,
    execution_id: str,
    phase: str,
    events: list[WorkloadEvent],
    fixtures: dict[str, ProviderFixture],
) -> dict[str, Any]:
    timeout_seconds = _derive_watchdog_seconds(events=events, deadline_seconds=deadline_seconds)
    return _run_single_spec_bounded(
        run_dir=run_dir,
        spec=RunSpec(
            config=config,
            deadline_seconds=deadline_seconds,
            repeat_index=repeat_index,
            execution_id=execution_id,
            phase=phase,
        ),
        events=events,
        fixture_map=fixtures,
        timeout_seconds=timeout_seconds,
    )


def main() -> int:
    run_dir = RUNS_ROOT / f"tracking_scheduler_minimal_validation_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    scenario_results: list[dict[str, Any]] = []
    fixtures = _fixtures_common()

    for idx, scenario in enumerate(_scenario_matrix(), start=1):
        row = _run_case(
            run_dir=run_dir,
            config=SchedulerConfig(
                label=f"scenario_{idx:02d}",
                scheduler_enabled=scenario.scheduler_enabled,
                max_concurrency=scenario.concurrency,
            ),
            deadline_seconds=scenario.deadline_seconds,
            repeat_index=1,
            execution_id=f"scenario_{idx:02d}",
            phase="scenario",
            events=scenario.events,
            fixtures=scenario.fixtures,
        )
        row["scenario_name"] = scenario.name
        scenario_results.append(row)
        if row.get("run_status") != RUN_STATUS_MEASURED_COMPLETE:
            break

    comparison_rows: list[dict[str, Any]] = []
    comparison_configs = [
        SchedulerConfig("scheduler_disabled_c1", False, 1),
        SchedulerConfig("scheduler_enabled_c1", True, 1),
        SchedulerConfig("scheduler_enabled_c2", True, 2),
    ]
    comparison_events = _comparison_events()
    for idx, config in enumerate(comparison_configs, start=1):
        row = _run_case(
            run_dir=run_dir,
            config=config,
            deadline_seconds=5.0,
            repeat_index=1,
            execution_id=f"comparison_{idx:02d}",
            phase="comparison",
            events=comparison_events,
            fixtures=fixtures,
        )
        comparison_rows.append(row)

    overlap_row = next((row for row in scenario_results if row.get("scenario_name") == "03_two_independent_two_workers"), None)
    overlap_observed = False
    if isinstance(overlap_row, dict) and isinstance(overlap_row.get("actual_peak_concurrent_provider_requests"), int):
        overlap_observed = int(overlap_row["actual_peak_concurrent_provider_requests"]) >= 2

    out = {
        "run_dir": str(run_dir),
        "scenario_results": scenario_results,
        "comparison_results": comparison_rows,
        "two_worker_overlap_observed": overlap_observed,
    }
    report_path = run_dir / "minimal_validation_report.json"
    report_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"status": "ok", "report": str(report_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
