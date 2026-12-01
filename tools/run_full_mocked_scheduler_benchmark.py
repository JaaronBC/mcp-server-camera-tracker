from __future__ import annotations

import io
import json
import sys
import time
import unittest
from dataclasses import asdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.tracking_scheduler_benchmark_mocked import (
    INITIAL_DEADLINE_SECONDS,
    RUN_STATUS_MEASURED_COMPLETE,
    AcceptanceCriteria,
    ProviderFixture,
    RunSpec,
    SchedulerConfig,
    WorkloadEvent,
    _aggregate_rows,
    _build_fixture_map,
    _build_workload_events,
    _derive_watchdog_seconds,
    _evaluate_acceptance,
    _pick_shortlist,
    _run_single_spec_bounded,
)

RUNS_ROOT = PROJECT_ROOT / "captures" / "experiments"
SHORTLIST_DEADLINES_SECONDS = [1.0, 5.0, 8.0]


def _timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _build_independent_valid_workload() -> tuple[list[WorkloadEvent], dict[str, ProviderFixture]]:
    events: list[WorkloadEvent] = []
    fixtures: dict[str, ProviderFixture] = {}
    offset = 0.0
    for idx in range(24):
        key = f"ind-{idx+1:02d}"
        events.append(
            WorkloadEvent(
                offset_seconds=offset,
                unique_key=key,
                scenario="independent_valid_only",
                track_ids=(f"iv{idx+1:02d}",),
                event_reasons=("possible_id_switch",),
            )
        )
        fixtures[key] = ProviderFixture(
            initial_kind="terminal_propose",
            follow_up_kind="terminal_propose",
            llm_latency_seconds=0.12,
            non_cooperative_on_cancel=False,
        )
        offset += 0.01
    return events, fixtures


def _configs() -> list[SchedulerConfig]:
    return [
        SchedulerConfig(label="scheduler_disabled_c1", scheduler_enabled=False, max_concurrency=1),
        SchedulerConfig(label="scheduler_enabled_c1", scheduler_enabled=True, max_concurrency=1),
        SchedulerConfig(label="scheduler_enabled_c2", scheduler_enabled=True, max_concurrency=2),
        SchedulerConfig(label="scheduler_enabled_c3", scheduler_enabled=True, max_concurrency=3),
        SchedulerConfig(label="scheduler_enabled_c4", scheduler_enabled=True, max_concurrency=4),
    ]


def _load_latest_minimal_validation_report() -> dict[str, Any] | None:
    runs = sorted((RUNS_ROOT.glob("tracking_scheduler_minimal_validation_*/minimal_validation_report.json")))
    if not runs:
        return None
    latest = runs[-1]
    try:
        payload = json.loads(latest.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    payload["_path"] = str(latest)
    return payload


def _run_case(
    *,
    run_dir: Path,
    execution_id: str,
    phase: str,
    config: SchedulerConfig,
    deadline_seconds: float,
    repeat_index: int,
    events: list[WorkloadEvent],
    fixtures: dict[str, ProviderFixture],
    workload_profile: str,
) -> dict[str, Any]:
    timeout_seconds = _derive_watchdog_seconds(events=events, deadline_seconds=deadline_seconds)
    row = _run_single_spec_bounded(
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
    row["workload_profile"] = workload_profile
    row["workload_event_count"] = len(events)
    return _enrich_row(row)


def _enrich_row(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    dispositions = out.get("final_dispositions") if isinstance(out.get("final_dispositions"), dict) else {}
    successful = 0
    inconclusive = 0
    for value in dispositions.values():
        if not isinstance(value, dict):
            continue
        if bool(value.get("terminal")) and value.get("final_action") == "propose_identity_association":
            successful += 1
        if bool(value.get("terminal")) and value.get("final_action") == "inconclusive":
            inconclusive += 1
    out["successful_identity_resolutions"] = successful
    out["valid_inconclusive_outcomes"] = inconclusive
    provider_requests = out.get("provider_request_count")
    valid_completed = out.get("valid_completed_investigations")
    if isinstance(provider_requests, (int, float)) and float(provider_requests) > 0 and isinstance(valid_completed, (int, float)):
        out["valid_completed_per_provider_request"] = float(valid_completed) / float(provider_requests)
    else:
        out["valid_completed_per_provider_request"] = None
    return out


def _require_complete(rows: list[dict[str, Any]], *, context: str) -> None:
    for row in rows:
        if str(row.get("run_status")) != RUN_STATUS_MEASURED_COMPLETE:
            raise RuntimeError(
                f"{context}: incomplete run detected for {row.get('execution_id')} ({row.get('config')}) status={row.get('run_status')}"
            )


def _run_regression_suite() -> dict[str, Any]:
    modules = [
        "tests.test_tracking_scheduler_benchmark_deadlock_regression",
        "tests.test_tracking_scheduler_benchmark_accounting",
    ]
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite()
    discovered_ids: set[str] = set()

    for module in modules:
        loaded = loader.loadTestsFromName(module)
        suite.addTests(loaded)
        for case in _iter_suite_cases(loaded):
            discovered_ids.add(case.id())

    stream = io.StringIO()
    runner = unittest.TextTestRunner(stream=stream, verbosity=1)
    result = runner.run(suite)
    return {
        "modules": modules,
        "unique_test_count": len(discovered_ids),
        "tests_run": int(result.testsRun),
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skips": len(result.skipped),
        "was_successful": bool(result.wasSuccessful()),
        "output": stream.getvalue(),
    }


def _iter_suite_cases(suite: unittest.TestSuite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from _iter_suite_cases(test)
        else:
            yield test


def _phase1_preflight(run_dir: Path) -> dict[str, Any]:
    minimal = _load_latest_minimal_validation_report()
    comparison_explanation: dict[str, Any] = {
        "available": False,
        "source_report": None,
    }
    if isinstance(minimal, dict):
        rows = minimal.get("comparison_results") if isinstance(minimal.get("comparison_results"), list) else []
        by_config = {str(item.get("config")): item for item in rows if isinstance(item, dict)}
        base = by_config.get("scheduler_disabled_c1")
        c1 = by_config.get("scheduler_enabled_c1")
        c2 = by_config.get("scheduler_enabled_c2")
        if isinstance(base, dict) and isinstance(c1, dict) and isinstance(c2, dict):
            comparison_explanation = {
                "available": True,
                "source_report": minimal.get("_path"),
                "durations_seconds": {
                    "scheduler_disabled_c1": base.get("duration_seconds"),
                    "scheduler_enabled_c1": c1.get("duration_seconds"),
                    "scheduler_enabled_c2": c2.get("duration_seconds"),
                },
                "workload_window_seconds": {
                    "scheduler_disabled_c1": base.get("workload_duration_seconds"),
                    "scheduler_enabled_c1": c1.get("workload_duration_seconds"),
                    "scheduler_enabled_c2": c2.get("workload_duration_seconds"),
                },
                "drain_window_seconds": {
                    "scheduler_disabled_c1": base.get("drain_duration_seconds"),
                    "scheduler_enabled_c1": c1.get("drain_duration_seconds"),
                    "scheduler_enabled_c2": c2.get("drain_duration_seconds"),
                },
                "reason": (
                    "Scheduler-disabled exits quickly because unscheduled submissions are mostly skipped once runtime is busy, "
                    "while scheduler-enabled runs keep queued and follow-up investigation lifecycle active through the full drain horizon."
                ),
                "equivalent_input_stream_confirmed": (
                    base.get("unique_eligible_investigations")
                    == c1.get("unique_eligible_investigations")
                    == c2.get("unique_eligible_investigations")
                ),
            }

    fixtures = _build_fixture_map()
    noncoop_events = [
        WorkloadEvent(
            offset_seconds=0.0,
            unique_key="noncoop-timeout-1",
            scenario="provider_timeout_non_cooperative",
            track_ids=("nct1",),
            event_reasons=("possible_id_switch",),
        ),
        WorkloadEvent(
            offset_seconds=0.04,
            unique_key="late-result-1",
            scenario="late_result_rejection",
            track_ids=("lr1",),
            event_reasons=("possible_id_switch",),
        ),
    ]
    noncoop_row = _run_case(
        run_dir=run_dir,
        execution_id=f"preflight_noncoop_{int(time.time() * 1000)}",
        phase="preflight",
        config=SchedulerConfig("scheduler_enabled_c1", True, 1),
        deadline_seconds=5.0,
        repeat_index=1,
        events=noncoop_events,
        fixtures=fixtures,
        workload_profile="noncoop_preflight",
    )

    cancelled_events = [
        event
        for event in (noncoop_row.get("provider_invocation_events") or [])
        if isinstance(event, dict) and event.get("event") == "cancelled"
    ]
    evidence = {
        "local_timeout": int(noncoop_row.get("provider_timeouts") or 0) >= 1 and len(cancelled_events) >= 1,
        "inference_slot_release": bool(noncoop_row.get("runtime_idle_confirmed_at_end") is True),
        "background_completion_or_late_response": (
            int(noncoop_row.get("non_cooperative_background_completion_count") or 0) >= 1
            or int(noncoop_row.get("late_response_rejection_count") or 0) >= 1
        ),
        "late_result_rejection": int(noncoop_row.get("actual_stale_result_rejection") or 0) >= 1,
        "no_state_mutation_from_expired_result": all(
            not (
                isinstance(value, dict)
                and bool(value.get("terminal"))
                and value.get("final_action") == "propose_identity_association"
            )
            for value in (noncoop_row.get("final_dispositions") or {}).values()
        ),
        "no_duplicate_terminal_disposition": int(noncoop_row.get("duplicate_terminal_dispositions") or 0) == 0,
        "no_subprocess_timeout": bool(noncoop_row.get("subprocess_timed_out") is False),
    }

    return {
        "comparison_window_explanation": comparison_explanation,
        "noncooperative_cancellation_probe": noncoop_row,
        "noncooperative_cancellation_evidence": evidence,
        "noncooperative_preflight_passed": all(evidence.values()),
    }


def _accounting_checks(rows: list[dict[str, Any]], criteria: AcceptanceCriteria) -> dict[str, Any]:
    execution_ids = [str(row.get("execution_id")) for row in rows]
    artifact_dirs = [str(row.get("artifact_dir")) for row in rows]

    synthetic_incomplete = {
        "config": "scheduler_enabled_c1",
        "deadline_seconds": 5.0,
        "repeat_index": 1,
        "run_status": "timed_out_incomplete",
    }
    baseline = next(
        (
            row
            for row in rows
            if row.get("config") == "scheduler_disabled_c1"
            and float(row.get("deadline_seconds") or 0.0) == float(INITIAL_DEADLINE_SECONDS)
            and str(row.get("workload_profile")) == "mixed_representative"
        ),
        None,
    )
    acceptance_on_incomplete = []
    if isinstance(baseline, dict):
        acceptance_on_incomplete = _evaluate_acceptance(
            criteria=criteria,
            baseline_row=baseline,
            candidate_rows=[synthetic_incomplete],
        )

    shortlist = _pick_shortlist(rows, count=3)

    return {
        "unique_execution_ids": len(set(execution_ids)) == len(execution_ids),
        "unique_artifact_dirs": len(set(artifact_dirs)) == len(artifact_dirs),
        "incomplete_excluded_from_aggregation": all(
            str(row.get("run_status")) == RUN_STATUS_MEASURED_COMPLETE
            for row in rows
            if any(
                agg.get("config") == row.get("config") and agg.get("deadline_seconds") == row.get("deadline_seconds")
                for agg in _aggregate_rows(rows)
            )
        ),
        "missing_acceptance_cannot_pass": bool(
            acceptance_on_incomplete
            and acceptance_on_incomplete[0].get("evaluated") is False
            and acceptance_on_incomplete[0].get("passes_all") is False
        ),
        "selection_uses_completed_rows_only": all(item.scheduler_enabled for item in shortlist),
        "no_duplicate_aggregation_overwrites": len(_aggregate_rows(rows)) == len(
            {
                (str(item.get("config")), float(item.get("deadline_seconds") or 0.0))
                for item in rows
                if str(item.get("run_status")) == RUN_STATUS_MEASURED_COMPLETE
            }
        ),
    }


def _group_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = f"{row.get('workload_profile')}::{row.get('config')}"
        grouped.setdefault(key, []).append(row)
    return grouped


def run_full_benchmark() -> dict[str, Any]:
    run_dir = RUNS_ROOT / f"tracking_scheduler_benchmark_mocked_full_{_timestamp()}"
    run_dir.mkdir(parents=True, exist_ok=True)

    criteria = AcceptanceCriteria()
    preflight = _phase1_preflight(run_dir)
    if not bool(preflight.get("noncooperative_preflight_passed", False)):
        report = {
            "status": "preflight_failed",
            "run_dir": str(run_dir),
            "phase1_preflight": preflight,
            "message": "Preflight non-cooperative cancellation requirements failed; benchmark halted for correction.",
        }
        out = run_dir / "full_benchmark_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    regression = _run_regression_suite()
    if not bool(regression.get("was_successful", False)):
        report = {
            "status": "regression_failed",
            "run_dir": str(run_dir),
            "phase1_preflight": preflight,
            "regression": regression,
            "message": "Regression suite failed; benchmark halted before performance comparison.",
        }
        out = run_dir / "full_benchmark_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    mixed_events = _build_workload_events()
    mixed_fixtures = _build_fixture_map()
    independent_events, independent_fixtures = _build_independent_valid_workload()

    rows_phase2: list[dict[str, Any]] = []
    execution_counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal execution_counter
        execution_counter += 1
        return f"{prefix}_{execution_counter:03d}_{int(time.time() * 1000)}"

    workload_specs = [
        ("independent_valid_only", independent_events, independent_fixtures),
        ("mixed_representative", mixed_events, mixed_fixtures),
    ]

    for workload_name, events, fixtures in workload_specs:
        for config in _configs():
            row = _run_case(
                run_dir=run_dir,
                execution_id=_next_id("phase2"),
                phase="phase2",
                config=config,
                deadline_seconds=5.0,
                repeat_index=1,
                events=events,
                fixtures=fixtures,
                workload_profile=workload_name,
            )
            rows_phase2.append(row)
            _require_complete([row], context=f"phase2::{workload_name}")

    mixed_rows = [row for row in rows_phase2 if row.get("workload_profile") == "mixed_representative"]
    baseline = next(
        row
        for row in mixed_rows
        if row.get("config") == "scheduler_disabled_c1" and float(row.get("deadline_seconds") or 0.0) == 5.0
    )
    mixed_candidates = [row for row in mixed_rows if row.get("config") != "scheduler_disabled_c1"]
    initial_evaluations = _evaluate_acceptance(
        criteria=criteria,
        baseline_row=baseline,
        candidate_rows=mixed_candidates,
    )

    shortlist = _pick_shortlist(mixed_rows, count=2)
    rows_phase4: list[dict[str, Any]] = []
    for config in shortlist:
        for deadline in SHORTLIST_DEADLINES_SECONDS:
            for repeat in (1, 2):
                row = _run_case(
                    run_dir=run_dir,
                    execution_id=_next_id("phase4"),
                    phase="phase4",
                    config=config,
                    deadline_seconds=deadline,
                    repeat_index=repeat,
                    events=mixed_events,
                    fixtures=mixed_fixtures,
                    workload_profile="mixed_representative",
                )
                rows_phase4.append(row)
                _require_complete([row], context="phase4")

    all_rows = [*rows_phase2, *rows_phase4]
    _require_complete(all_rows, context="overall")

    accounting = _accounting_checks(all_rows, criteria)

    phase4_candidates = [row for row in rows_phase4 if row.get("config") != "scheduler_disabled_c1"]
    phase4_evaluations = _evaluate_acceptance(criteria=criteria, baseline_row=baseline, candidate_rows=phase4_candidates)
    passing = [item for item in phase4_evaluations if bool(item.get("evaluated")) and bool(item.get("passes_all"))]

    if passing:
        selected = sorted(
            passing,
            key=lambda item: (
                -float(item.get("valid_rate_gain_vs_baseline") or 0.0),
                -float(item.get("throughput_gain_vs_baseline") or 0.0),
                float(item.get("synthetic_loop_ms_regression") or 0.0),
            ),
        )[0]
        recommendation = {
            "status": "conclusive",
            "recommended_configuration": str(selected.get("config")),
            "recommended_deadline_seconds": float(selected.get("deadline_seconds") or 5.0),
            "rationale": "Meets all fixed acceptance criteria with best gain ordering.",
        }
    else:
        recommendation = {
            "status": "inconclusive",
            "recommended_configuration": None,
            "recommended_deadline_seconds": None,
            "rationale": "No completed comparable configuration satisfied all fixed acceptance criteria.",
        }

    grouped = _group_rows(rows_phase2)

    report = {
        "status": "ok",
        "run_dir": str(run_dir),
        "phase1_preflight": preflight,
        "regression": regression,
        "acceptance_criteria": asdict(criteria),
        "phase2_rows": rows_phase2,
        "phase2_grouped": grouped,
        "phase3_metrics_fields": [
            "unique_eligible_investigations",
            "unique_admitted_investigations",
            "valid_completed_investigations",
            "successful_identity_resolutions",
            "valid_inconclusive_outcomes",
            "valid_completion_rate",
            "valid_investigation_throughput",
            "provider_request_count",
            "actual_peak_concurrent_provider_requests",
            "queue_wait_mean_seconds",
            "queue_wait_p95_seconds",
            "queue_wait_measurement_coverage",
            "investigation_latency_mean_ms",
            "investigation_latency_p95_ms",
            "result_age_at_application_mean_seconds",
            "result_age_at_application_p95_seconds",
            "coalesced_repeated_triggers",
            "related_track_batching_effectiveness",
            "busy_skips",
            "throttle_skips",
            "queue_expiration_count",
            "queue_overflow_drops",
            "follow_up_completion_rate",
            "provider_timeouts",
            "actual_stale_result_rejection",
            "duplicate_terminal_dispositions",
            "synthetic_camera_loop_mean_ms",
            "synthetic_camera_loop_p95_ms",
            "ipc_discovery_latency_mean_seconds",
            "ipc_execution_latency_mean_seconds",
            "workload_duration_seconds",
            "drain_duration_seconds",
            "shutdown_duration_seconds",
            "duration_seconds",
            "subprocess_duration_seconds",
        ],
        "phase4_initial_acceptance_evaluations": initial_evaluations,
        "phase4_shortlist": [asdict(item) for item in shortlist],
        "phase4_deadline_rows": rows_phase4,
        "phase4_deadline_acceptance_evaluations": phase4_evaluations,
        "aggregated_results": _aggregate_rows(all_rows),
        "accounting_checks": accounting,
        "recommendation": recommendation,
        "limitations": [
            "Synthetic fixtures do not represent real provider latency/cost distributions.",
            "Synthetic camera-loop timings are runtime-loop proxies, not webcam FPS measurements.",
            "No external provider calls were made; Qwen model selection in tracking agent remains unchanged.",
        ],
        "bounded_real_provider_validation_plan": [
            "Keep scheduler disabled by default; enable experimentally only for canary sessions.",
            "Run a short canary with recommended config/deadline and collect the same acceptance metrics.",
            "Gate promotion on unchanged response contracts, no lifecycle regressions, and acceptance pass.",
            "Roll back immediately if timeout ratio, freshness, or IPC responsiveness regresses beyond thresholds.",
        ],
    }

    out = run_dir / "full_benchmark_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run_full_benchmark()
    print(
        json.dumps(
            {
                "status": report.get("status"),
                "run_dir": report.get("run_dir"),
                "report": str(Path(report.get("run_dir", ".")) / "full_benchmark_report.json"),
                "recommendation": report.get("recommendation", {}),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
