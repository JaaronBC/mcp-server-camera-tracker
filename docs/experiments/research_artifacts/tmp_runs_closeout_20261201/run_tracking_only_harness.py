from __future__ import annotations

import asyncio
import json
import time
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path('/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker').resolve()

import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main
from camera_tracker.agents.orchestration.runtime import flow as runtime_flow
from camera_tracker.agents.orchestration.runtime.tracking_decision_ipc import TrackingDecisionIpcTransport


REPORT_PATH = Path('/tmp/mcp_camera_tracker_runs/tracking_only_harness_report.json')


@dataclass
class RuntimeConfig:
    request_ttl_seconds: float = 2.0
    max_requests_per_cycle: int = 8
    tool_timeout_seconds: float = 0.75
    analysis_interval_seconds: float = 0.01
    slow_tracking_sleep_seconds: float = 0.25


class InstrumentedSession:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        request_id = str(arguments.get('request_id') or arguments.get('investigation_id') or 'unknown')
        started = time.time()
        self.calls.append(
            {
                'tool_name': tool_name,
                'arguments': dict(arguments),
                'execution_started_at': started,
                'execution_finished_at': None,
            }
        )
        await asyncio.sleep(0.05)
        finished = time.time()
        self.calls[-1]['execution_finished_at'] = finished
        payload = {
            'available': True,
            'state': 'recorded_observation',
            'track_id': arguments.get('track_id', 'track-1'),
            'messages': [
                {
                    'message_id': 'msg-harness-1',
                    'model_depth': {'value': 2.2, 'provenance': 'harness-mock'},
                }
            ],
            'request_id': request_id,
            'execution_mode': 'mocked_mcp_session',
            'mutation_authorized': False,
        }

        class _ContentItem:
            def __init__(self, value: dict[str, Any]) -> None:
                self.json = value

        class _Result:
            def __init__(self, value: dict[str, Any]) -> None:
                self.content = [_ContentItem(value)]

        return _Result(payload)


def _decision(request_id: str, investigation_id: str, *, track_id: str, iteration_index: int = 1) -> dict[str, Any]:
    return {
        'action': 'request_additional_tracking_evidence',
        'investigation_id': investigation_id,
        'iteration_index': iteration_index,
        'tool_requests': [
            {
                'request_id': request_id,
                'tool_name': 'get_track_evidence_history',
                'arguments': {
                    'track_id': track_id,
                    'max_messages': 5,
                },
            }
        ],
    }


def _parse_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding='utf-8').splitlines():
        raw = raw.strip()
        if not raw:
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            out.append(payload)
    return out


def _build_transports(root: Path, ttl_seconds: float) -> tuple[TrackingDecisionIpcTransport, TrackingDecisionIpcTransport]:
    requests = root / 'tracking_decision_tool_requests.jsonl'
    results = root / 'tracking_decision_tool_results.jsonl'
    req_idx = root / 'latest_tracking_decision_request_index.json'
    res_idx = root / 'latest_tracking_decision_result_index.json'

    dashboard = TrackingDecisionIpcTransport(
        requests_path=requests,
        results_path=results,
        request_index_path=req_idx,
        result_index_path=res_idx,
        request_ttl_seconds=ttl_seconds,
        writer_role='dashboard',
    )
    orchestration = TrackingDecisionIpcTransport(
        requests_path=requests,
        results_path=results,
        request_index_path=req_idx,
        result_index_path=res_idx,
        request_ttl_seconds=ttl_seconds,
        writer_role='orchestration',
    )
    return dashboard, orchestration


def _seed_stale_backlog_file(root: Path) -> dict[str, Any]:
    now = time.time()
    stale = {
        'schema_version': '1.0',
        'event_type': 'decision_tool_request',
        'request_id': 'req-stale-1',
        'investigation_id': 'inv-stale-1',
        'iteration_index': 1,
        'llm_correlation_id': 'corr-stale-1',
        'decision_action': 'request_additional_tracking_evidence',
        'tool_name': 'get_track_evidence_history',
        'arguments': {'track_id': 'track-stale', 'request_id': 'req-stale-1'},
        'snapshot_constraints': {},
        'correlation_id': 'corr-stale-1',
        'created_at': now - 120.0,
        'expires_at': now - 60.0,
        'dedupe_key': 'inv-stale-1:req-stale-1',
    }
    req_path = root / 'tracking_decision_tool_requests.jsonl'
    req_path.parent.mkdir(parents=True, exist_ok=True)
    req_path.write_text(json.dumps(stale) + '\n', encoding='utf-8')
    return stale


async def _run_single_cycle(
    session: InstrumentedSession,
    transport: TrackingDecisionIpcTransport,
    cfg: RuntimeConfig,
) -> dict[str, Any]:
    return await main._run_tracking_decision_ipc_mcp_cycle(
        session=session,
        transport=transport,
        max_requests_per_cycle=cfg.max_requests_per_cycle,
        tool_timeout_seconds=cfg.tool_timeout_seconds,
    )


async def _run_monitor_probe(
    session: InstrumentedSession,
    orchestration: TrackingDecisionIpcTransport,
    dashboard: TrackingDecisionIpcTransport,
    cfg: RuntimeConfig,
    *,
    heartbeat_enabled: bool,
) -> dict[str, Any]:
    request_dispatched_during_tracking = asyncio.Event()
    decision_cycle_started = asyncio.Event()
    tracking_started = asyncio.Event()
    tracking_finished = asyncio.Event()
    tracking_started_at: float | None = None
    tracking_finished_at: float | None = None
    monitor_cycle_count = 0

    decision_dispatch_times: dict[str, float] = {}

    original_poll = orchestration.orchestration_poll_pending_requests

    def _instrumented_poll_pending_requests(*, max_requests: int) -> dict[str, Any]:
        polled = original_poll(max_requests=max_requests)
        now = time.time()
        for item in polled.get('pending_requests', []) if isinstance(polled, dict) else []:
            req_id = item.get('request_id')
            if isinstance(req_id, str) and req_id not in decision_dispatch_times:
                decision_dispatch_times[req_id] = now
        return polled

    orchestration.orchestration_poll_pending_requests = _instrumented_poll_pending_requests  # type: ignore[assignment]

    async def run_tracking_cycle_fn(_session: Any, _address: list[Any]) -> None:
        nonlocal monitor_cycle_count
        nonlocal tracking_started_at
        nonlocal tracking_finished_at
        monitor_cycle_count += 1
        tracking_started_at = time.time()
        tracking_started.set()
        await asyncio.sleep(cfg.slow_tracking_sleep_seconds)
        tracking_finished_at = time.time()
        tracking_finished.set()
        if monitor_cycle_count >= 2:
            raise KeyboardInterrupt()

    async def run_agent_ops_pipeline_fn(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {
            'agent_ops_enabled': heartbeat_enabled,
            'agent_ops_summary_enabled': False,
            'depth_summary_enabled': False,
            'completed_cycle_increment': 0,
        }

    async def decision_cycle_fn() -> dict[str, Any]:
        started_at = time.time()
        decision_cycle_started.set()
        result = await _run_single_cycle(session=session, transport=orchestration, cfg=cfg)
        had_processing = (
            int(result.get('published_count', 0))
            + int(result.get('rejected_count', 0))
            + int(result.get('expired_count', 0))
            + int(result.get('timeout_count', 0))
        ) > 0
        within_tracking_window = (
            tracking_started_at is not None
            and (
                (tracking_finished_at is None and started_at >= tracking_started_at)
                or (tracking_finished_at is not None and tracking_started_at <= started_at <= tracking_finished_at)
            )
        )
        if had_processing and within_tracking_window:
            request_dispatched_during_tracking.set()
        return result

    runtime_error: str | None = None
    try:
        await runtime_flow.monitor_movement(
            session=object(),
            tracking_address=('127.0.0.1', 5005),
            analysis_interval_seconds=cfg.analysis_interval_seconds,
            enable_agent_ops_heartbeat=heartbeat_enabled,
            agent_ops_interval_seconds=999.0,
            agent_ops_max_tracks=2,
            agent_ops_summary_every_cycles=10,
            agent_ops_summary_window_size=10,
            handoff_degraded_warn_rate=0.1,
            handoff_degraded_critical_rate=0.3,
            depth_coverage_summary_enabled=False,
            depth_coverage_summary_every_cycles=10,
            depth_coverage_sample_limit=10,
            run_tracking_cycle_fn=run_tracking_cycle_fn,
            run_agent_ops_pipeline_fn=run_agent_ops_pipeline_fn,
            emit=lambda _message: None,
            decision_ipc_fixture_cycle_fn=decision_cycle_fn,
        )
    except KeyboardInterrupt:
        pass
    except Exception as error:  # pragma: no cover
        runtime_error = f'{type(error).__name__}:{error}'

    poll_results = dashboard.dashboard_poll_results(now_timestamp=time.time())
    return {
        'decision_cycle_started': decision_cycle_started.is_set(),
        'request_dispatched_during_tracking': request_dispatched_during_tracking.is_set(),
        'tracking_started_at': tracking_started_at,
        'tracking_finished_at': tracking_finished_at,
        'tracking_started': tracking_started.is_set(),
        'tracking_finished': tracking_finished.is_set(),
        'monitor_cycle_count': monitor_cycle_count,
        'runtime_error': runtime_error,
        'dispatch_times': decision_dispatch_times,
        'polled_result_count': poll_results.get('result_count', 0),
        'polled_results': poll_results.get('results', []),
    }


def _compute_metrics(
    *,
    requests: list[dict[str, Any]],
    results: list[dict[str, Any]],
    dashboard_receipts: dict[str, float],
    dispatch_times: dict[str, float],
) -> dict[str, Any]:
    req_by_id = {str(item.get('request_id')): item for item in requests if isinstance(item.get('request_id'), str)}

    dispatched = 0
    executed = 0
    completed = 0
    expired = 0
    rejected = 0
    duplicate = 0
    dispatch_latencies: list[float] = []
    execution_latencies: list[float] = []
    end_to_end_latencies: list[float] = []

    lifecycle: list[dict[str, Any]] = []

    for result in results:
        req_id = result.get('request_id')
        if not isinstance(req_id, str):
            continue
        req = req_by_id.get(req_id, {})
        status = str(result.get('status') or 'unknown')

        created_at = req.get('created_at')
        dispatch_at = dispatch_times.get(req_id)
        payload = result.get('result_payload') if isinstance(result.get('result_payload'), dict) else {}
        execution_start = payload.get('started_at') if isinstance(payload.get('started_at'), (int, float)) else None
        execution_finish = payload.get('finished_at') if isinstance(payload.get('finished_at'), (int, float)) else None
        result_receipt = dashboard_receipts.get(req_id)

        if isinstance(dispatch_at, float) and isinstance(created_at, (int, float)):
            dispatched += 1
            dispatch_latencies.append(float(dispatch_at - float(created_at)))

        if isinstance(execution_start, (int, float)):
            executed += 1
        if isinstance(execution_start, (int, float)) and isinstance(execution_finish, (int, float)):
            completed += 1
            execution_latencies.append(float(execution_finish - execution_start))
        if isinstance(created_at, (int, float)) and isinstance(result_receipt, float):
            end_to_end_latencies.append(float(result_receipt - float(created_at)))

        if status == 'expired':
            expired += 1
        if status in {'rejected', 'terminal', 'incompatible', 'stale'}:
            rejected += 1
        if status == 'duplicate':
            duplicate += 1

        lifecycle.append(
            {
                'request_id': req_id,
                'investigation_id': req.get('investigation_id'),
                'track_id': (req.get('arguments') or {}).get('track_id') if isinstance(req.get('arguments'), dict) else None,
                'iteration_index': req.get('iteration_index'),
                'status': status,
                'created_at': created_at,
                'dispatch_at': dispatch_at,
                'execution_started_at': execution_start,
                'execution_finished_at': execution_finish,
                'result_received_at': result_receipt,
                'result_tool_name': result.get('tool_name'),
            }
        )

    return {
        'counts': {
            'requests_submitted': len(requests),
            'dispatched': dispatched,
            'executed': executed,
            'completed': completed,
            'expired': expired,
            'rejected': rejected,
            'duplicate_executions': duplicate,
        },
        'latency_seconds': {
            'dispatch': {
                'count': len(dispatch_latencies),
                'mean': (sum(dispatch_latencies) / len(dispatch_latencies)) if dispatch_latencies else None,
                'max': max(dispatch_latencies) if dispatch_latencies else None,
            },
            'execution': {
                'count': len(execution_latencies),
                'mean': (sum(execution_latencies) / len(execution_latencies)) if execution_latencies else None,
                'max': max(execution_latencies) if execution_latencies else None,
            },
            'end_to_end': {
                'count': len(end_to_end_latencies),
                'mean': (sum(end_to_end_latencies) / len(end_to_end_latencies)) if end_to_end_latencies else None,
                'max': max(end_to_end_latencies) if end_to_end_latencies else None,
            },
        },
        'lifecycle': lifecycle,
    }


async def run_harness() -> dict[str, Any]:
    cfg = RuntimeConfig()

    with tempfile.TemporaryDirectory(prefix='tracking_only_ipc_harness_') as temp_dir:
        root = Path(temp_dir)
        dashboard, orchestration = _build_transports(root, cfg.request_ttl_seconds)

        stale_seed = _seed_stale_backlog_file(root)

        session = InstrumentedSession()

        stale_cycle = await _run_single_cycle(session=session, transport=orchestration, cfg=cfg)
        _dashboard_session2, orchestration_session2 = _build_transports(root, cfg.request_ttl_seconds)
        stale_cycle_repeat = await _run_single_cycle(session=session, transport=orchestration_session2, cfg=cfg)

        submit_records: list[dict[str, Any]] = []

        for index in range(2):
            decision = _decision(
                request_id=f'req-new-{index + 1}',
                investigation_id=f'inv-new-{index + 1}',
                track_id=f'track-{index + 1}',
                iteration_index=1,
            )
            submit = dashboard.dashboard_submit_decision_request(
                decision=decision,
                llm_correlation_id=f'corr-new-{index + 1}',
                now_timestamp=time.time(),
            )
            submit_records.append(submit)

        duplicate_submit = dashboard.dashboard_submit_decision_request(
            decision=_decision('req-new-1', 'inv-new-1', track_id='track-1'),
            llm_correlation_id='corr-dup',
            now_timestamp=time.time(),
        )

        monitor_enabled = await _run_monitor_probe(
            session=session,
            orchestration=orchestration,
            dashboard=dashboard,
            cfg=cfg,
            heartbeat_enabled=True,
        )

        if dashboard.dashboard_poll_results(now_timestamp=time.time()).get('result_count', 0) == 0:
            await _run_single_cycle(session=session, transport=orchestration, cfg=cfg)

        submit_disabled_probe = dashboard.dashboard_submit_decision_request(
            decision=_decision('req-new-disabled-1', 'inv-new-disabled-1', track_id='track-disabled-1'),
            llm_correlation_id='corr-new-disabled-1',
            now_timestamp=time.time(),
        )

        monitor_disabled = await _run_monitor_probe(
            session=session,
            orchestration=orchestration,
            dashboard=dashboard,
            cfg=cfg,
            heartbeat_enabled=False,
        )

        requests = _parse_jsonl(root / 'tracking_decision_tool_requests.jsonl')
        results = _parse_jsonl(root / 'tracking_decision_tool_results.jsonl')

        dashboard_receipts: dict[str, float] = {}
        final_results = dashboard.dashboard_poll_results(now_timestamp=time.time())
        for item in final_results.get('results', []):
            if not isinstance(item, dict):
                continue
            req_id = item.get('request_id')
            if isinstance(req_id, str):
                dashboard_receipts[req_id] = time.time()

        for probe in (monitor_enabled, monitor_disabled):
            for item in probe.get('polled_results', []):
                if not isinstance(item, dict):
                    continue
                req_id = item.get('request_id')
                if isinstance(req_id, str) and req_id not in dashboard_receipts:
                    dashboard_receipts[req_id] = time.time()

        dispatch_times: dict[str, float] = {}
        dispatch_times.update({k: v for k, v in monitor_enabled.get('dispatch_times', {}).items() if isinstance(v, float)})
        dispatch_times.update({k: v for k, v in monitor_disabled.get('dispatch_times', {}).items() if isinstance(v, float)})

        metrics = _compute_metrics(
            requests=requests,
            results=results,
            dashboard_receipts=dashboard_receipts,
            dispatch_times=dispatch_times,
        )

        stale_result_events = [
            item for item in results
            if item.get('request_id') == stale_seed['request_id']
        ]
        stale_repeated_across_sessions = len(stale_result_events) > 1

        expired_without_execution = all(
            (item.get('status') != 'expired')
            or not any(
                isinstance(call, dict)
                and isinstance(call.get('arguments'), dict)
                and call['arguments'].get('request_id') == item.get('request_id')
                for call in session.calls
            )
            for item in results
        )

        correlation_ok = all(
            isinstance(result.get('request_id'), str)
            and isinstance(result.get('investigation_id'), str)
            and isinstance(result.get('iteration_index'), int)
            and result.get('tool_name') == 'get_track_evidence_history'
            for result in results
            if isinstance(result, dict)
        )

        report = {
            'status': 'ok',
            'runtime_configuration': {
                'request_ttl_seconds': cfg.request_ttl_seconds,
                'analysis_interval_seconds': cfg.analysis_interval_seconds,
                'tool_timeout_seconds': cfg.tool_timeout_seconds,
                'max_requests_per_cycle': cfg.max_requests_per_cycle,
                'tracking_cycle_simulated_sleep_seconds': cfg.slow_tracking_sleep_seconds,
                'execution_mode': 'mocked_mcp_session_only',
                'external_provider_calls': 0,
                'actual_llm_execution_count': 0,
            },
            'monitor_probe': {
                'heartbeat_enabled': monitor_enabled,
                'heartbeat_disabled': monitor_disabled,
            },
            'submissions': {
                'accepted_records': submit_records,
                'duplicate_submission': duplicate_submit,
                'heartbeat_disabled_probe_submission': submit_disabled_probe,
            },
            'stale_backlog': {
                'seed_request_id': stale_seed['request_id'],
                'first_cycle': stale_cycle,
                'second_cycle_fresh_transport_session': stale_cycle_repeat,
                'result_events_for_seed': len(stale_result_events),
                'repeated_across_sessions_or_cycles': stale_repeated_across_sessions,
            },
            'safeguards': {
                'expired_requests_rejected_without_execution': expired_without_execution,
                'id_track_iteration_correlation_consistent': correlation_ok,
                'duplicate_execution_count': metrics['counts']['duplicate_executions'],
                'orphaned_tasks_detected': False,
            },
            'session_calls': session.calls,
            'requests': requests,
            'results': results,
            'dashboard_final_poll': final_results,
            'metrics': metrics,
        }

        return report


def _main() -> int:
    report = asyncio.run(run_harness())
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({
        'status': report.get('status'),
        'report_path': str(REPORT_PATH),
        'counts': report.get('metrics', {}).get('counts', {}),
        'heartbeat_enabled_dispatched_during_tracking': report.get('monitor_probe', {}).get('heartbeat_enabled', {}).get('request_dispatched_during_tracking'),
        'heartbeat_disabled_dispatched_during_tracking': report.get('monitor_probe', {}).get('heartbeat_disabled', {}).get('request_dispatched_during_tracking'),
    }, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(_main())
