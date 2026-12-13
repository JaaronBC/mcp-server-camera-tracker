import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
CAPTURES_DIR = REPO_ROOT / "data" / "captures"
VIDEO_PATH = REPO_ROOT / "data" / "samples" / "OcclusionTest.mp4"


def _build_env(exp_dir: Path, run_id: str) -> tuple[dict[str, str], dict[str, Path]]:
    ipc_dir = exp_dir / "ipc"
    verification_dir = exp_dir / "verification"
    provider_budget_dir = exp_dir / "provider_budget"
    ipc_dir.mkdir(parents=True, exist_ok=True)
    verification_dir.mkdir(parents=True, exist_ok=True)
    provider_budget_dir.mkdir(parents=True, exist_ok=True)

    requests_path = ipc_dir / "tracking_decision_tool_requests.jsonl"
    results_path = ipc_dir / "tracking_decision_tool_results.jsonl"
    request_index_path = ipc_dir / "latest_tracking_decision_request_index.json"
    result_index_path = ipc_dir / "latest_tracking_decision_result_index.json"

    env = os.environ.copy()
    env["PHASE16E_RUN_ID"] = run_id
    env["PHASE16E_AGENT_EVENTS_PATH"] = str(exp_dir / "agent_events.jsonl")

    env["PHASE2D_TRACKING_DECISION_IPC_ENABLED"] = "1"
    env["PHASE2D_TRACKING_DECISION_REQUEST_ENABLED"] = "1"
    env["OBSERVATION_TOOL_REQUESTS_ENABLED"] = "1"
    env["PHASE2D_TRACKING_DECISION_IPC_MAX_REQUESTS_PER_CYCLE"] = env.get(
        "PHASE2D_TRACKING_DECISION_IPC_MAX_REQUESTS_PER_CYCLE", "32"
    )
    env["PHASE2D_TRACKING_DECISION_IPC_TOOL_TIMEOUT_SECONDS"] = env.get(
        "PHASE2D_TRACKING_DECISION_IPC_TOOL_TIMEOUT_SECONDS", "1.5"
    )
    env["PHASE2D_TRACKING_DECISION_IPC_INTERVAL_SECONDS"] = env.get(
        "PHASE2D_TRACKING_DECISION_IPC_INTERVAL_SECONDS", "0.50"
    )

    env["PHASE2D_TRACKING_DECISION_TOOL_REQUESTS_PATH"] = str(requests_path)
    env["PHASE2D_TRACKING_DECISION_TOOL_RESULTS_PATH"] = str(results_path)
    env["PHASE2D_TRACKING_DECISION_REQUEST_INDEX_PATH"] = str(request_index_path)
    env["PHASE2D_TRACKING_DECISION_RESULT_INDEX_PATH"] = str(result_index_path)
    env["PHASE2D_TRACKING_DECISION_STARTUP_DIAGNOSTICS_PATH"] = str(
        ipc_dir / "tracking_decision_startup_diagnostics.json"
    )

    env["PHASE16E_VERIFICATION_RESULTS_PATH"] = str(verification_dir / "latest_verification_queue_results.json")
    env["PHASE16E_VERIFICATION_SUBMISSIONS_PATH"] = str(verification_dir / "latest_verification_queue_submissions.json")
    env["PHASE16E_OPERATOR_FEEDBACK_PATH"] = str(verification_dir / "operator_tracking_feedback.json")

    env["PROVIDER_CALL_BUDGET_LOG_PATH"] = str(provider_budget_dir / "provider_call_budget_events.jsonl")
    env["PROVIDER_CALL_BUDGET_STATE_PATH"] = str(provider_budget_dir / "provider_call_budget_state.json")
    env["PROVIDER_CALL_BUDGET_LOCK_PATH"] = str(provider_budget_dir / "provider_call_budget_state.lock")

    managed_paths = {
        "requests_path": requests_path,
        "results_path": results_path,
        "request_index_path": request_index_path,
        "result_index_path": result_index_path,
        "verification_results_path": Path(env["PHASE16E_VERIFICATION_RESULTS_PATH"]),
        "verification_submissions_path": Path(env["PHASE16E_VERIFICATION_SUBMISSIONS_PATH"]),
        "verification_feedback_path": Path(env["PHASE16E_OPERATOR_FEEDBACK_PATH"]),
        "startup_diagnostics_path": Path(env["PHASE2D_TRACKING_DECISION_STARTUP_DIAGNOSTICS_PATH"]),
        "provider_budget_log_path": Path(env["PROVIDER_CALL_BUDGET_LOG_PATH"]),
        "provider_budget_state_path": Path(env["PROVIDER_CALL_BUDGET_STATE_PATH"]),
    }

    return env, managed_paths


def _copy_artifacts(exp_dir: Path, extra_paths: list[Path]) -> tuple[list[str], list[str]]:
    snapshot_dir = exp_dir / "captures_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    paths_to_copy = [
        CAPTURES_DIR / "latest_tracking_frame.json",
        CAPTURES_DIR / "latest_radar_state.json",
        CAPTURES_DIR / "latest_verification_queue_results.json",
        CAPTURES_DIR / "latest_verification_queue_submissions.json",
        CAPTURES_DIR / "tracking_feedback_consumer_decisions.jsonl",
        CAPTURES_DIR / "operator_tracking_feedback.json",
        CAPTURES_DIR / "latest_tracking_estimate_diagnostics.json",
        CAPTURES_DIR / "latest_tracking_prediction_detection_advisories.json",
        CAPTURES_DIR / "latest_tracking_identity_snapshot.json",
    ]
    paths_to_copy.extend(extra_paths)

    copied: list[str] = []
    missing: list[str] = []
    for src in paths_to_copy:
        if src.is_file():
            dst = snapshot_dir / src.name
            shutil.copy2(src, dst)
            copied.append(str(dst))
        else:
            missing.append(str(src))

    return copied, missing


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text:
            continue
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            entries.append(payload)
    return entries


def _to_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _request_lifecycle_metrics(
    *,
    requests_path: Path,
    results_path: Path,
    run_start: float,
    run_end: float,
) -> dict[str, Any]:
    requests = _read_jsonl(requests_path)
    results = _read_jsonl(results_path)

    request_by_id: dict[str, dict[str, Any]] = {}
    for item in requests:
        request_id = item.get("request_id")
        if isinstance(request_id, str) and request_id.strip():
            request_by_id[request_id] = item

    result_by_id: dict[str, dict[str, Any]] = {}
    for item in results:
        request_id = item.get("request_id")
        if isinstance(request_id, str) and request_id.strip():
            result_by_id[request_id] = item

    correlated_ids = sorted(set(request_by_id).intersection(result_by_id))
    pending_ids = sorted(set(request_by_id) - set(result_by_id))
    unmatched_result_ids = sorted(set(result_by_id) - set(request_by_id))

    request_created_ats = [_to_float(item.get("created_at")) for item in request_by_id.values()]
    request_created_ats = [value for value in request_created_ats if isinstance(value, float)]
    result_finished_ats = [_to_float(item.get("finished_at")) for item in result_by_id.values()]
    result_finished_ats = [value for value in result_finished_ats if isinstance(value, float)]

    min_request_ts = min(request_created_ats) if request_created_ats else None
    max_request_ts = max(request_created_ats) if request_created_ats else None
    min_result_ts = min(result_finished_ats) if result_finished_ats else None
    max_result_ts = max(result_finished_ats) if result_finished_ats else None

    freshness_grace_s = 1.0
    requests_within_window = all(
        (run_start - freshness_grace_s) <= created_at <= (run_end + freshness_grace_s)
        for created_at in request_created_ats
    )
    results_within_window = all(
        (run_start - freshness_grace_s) <= finished_at <= (run_end + freshness_grace_s)
        for finished_at in result_finished_ats
    )

    terminal_statuses = {
        str(item.get("status"))
        for item in result_by_id.values()
        if isinstance(item.get("status"), str)
    }
    drained = len(pending_ids) == 0
    last_request_ts = max_request_ts
    last_result_ts = max_result_ts

    return {
        "requests_path": str(requests_path),
        "results_path": str(results_path),
        "request_count": len(request_by_id),
        "result_count": len(result_by_id),
        "correlated_count": len(correlated_ids),
        "pending_count": len(pending_ids),
        "unmatched_result_count": len(unmatched_result_ids),
        "correlation_rate": (len(correlated_ids) / len(request_by_id)) if request_by_id else None,
        "pending_request_ids": pending_ids,
        "unmatched_result_request_ids": unmatched_result_ids,
        "min_request_created_at": min_request_ts,
        "max_request_created_at": max_request_ts,
        "min_result_finished_at": min_result_ts,
        "max_result_finished_at": max_result_ts,
        "requests_within_run_window": requests_within_window,
        "results_within_run_window": results_within_window,
        "drained": drained,
        "drain_lag_from_last_request_s": (run_end - last_request_ts) if isinstance(last_request_ts, float) else None,
        "drain_lag_from_last_result_s": (run_end - last_result_ts) if isinstance(last_result_ts, float) else None,
        "terminal_result_statuses": sorted(terminal_statuses),
    }


def main() -> None:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = REPO_ROOT / "docs" / "experiments" / f"observation_prediction_activation_occlusiontest_{timestamp}"
    exp_dir.mkdir(parents=True, exist_ok=True)

    run_id = f"occlusion_pred_activation_{timestamp}"
    stdout_log = exp_dir / "runtime_stdout.log"
    run_meta_path = exp_dir / "run_meta.json"

    subprocess.run(
        "pkill -f '/Users/jaaroncabsaban/Documents/GitHub/mcp-server-camera-tracker/.venv/bin/python main.py' >/dev/null 2>&1 || true",
        shell=True,
        check=False,
    )

    env, managed_paths = _build_env(exp_dir, run_id)
    cmd = [
        str(REPO_ROOT / ".venv/bin/python"),
        "main.py",
        "--video-path",
        str(VIDEO_PATH),
        "--quiet-startup-banner",
    ]

    latest_frame_path = CAPTURES_DIR / "latest_tracking_frame.json"
    request_index_path = managed_paths["request_index_path"]
    result_index_path = managed_paths["result_index_path"]

    start_wall = time.time()
    with stdout_log.open("w", encoding="utf-8") as out:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
        )

    last_stdout_offset = 0
    frame_mtime = None
    request_index_mtime = None
    result_index_mtime = None
    last_frame_change = time.time()
    seen_frame_updates = False
    seen_request_index_updates = False
    seen_result_index_updates = False

    hard_timeout_s = 900.0
    drain_after_stall_s = 20.0
    stall_threshold_s = 8.0
    entered_drain = False
    drain_start = None
    termination_reason = None
    dashboard_stopped_detected = False

    try:
        while True:
            rc = proc.poll()
            now = time.time()

            if rc is not None:
                termination_reason = "process_exited"
                break

            if now - start_wall > hard_timeout_s:
                termination_reason = "hard_timeout"
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                break

            try:
                current_stdout_size = stdout_log.stat().st_size
            except OSError:
                current_stdout_size = 0
            if current_stdout_size > last_stdout_offset:
                with stdout_log.open("r", encoding="utf-8", errors="replace") as handle:
                    handle.seek(last_stdout_offset)
                    chunk = handle.read()
                last_stdout_offset = current_stdout_size
                if "Movement analysis stopped: dashboard not running." in chunk:
                    dashboard_stopped_detected = True
                    termination_reason = "dashboard_stopped_signal"
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
                    break

            try:
                new_frame_mtime = latest_frame_path.stat().st_mtime
            except OSError:
                new_frame_mtime = None

            if isinstance(new_frame_mtime, float):
                if frame_mtime is None or new_frame_mtime > (frame_mtime + 1e-6):
                    frame_mtime = new_frame_mtime
                    last_frame_change = now
                    seen_frame_updates = True
                    entered_drain = False
                    drain_start = None

            try:
                new_request_mtime = request_index_path.stat().st_mtime
            except OSError:
                new_request_mtime = None
            if isinstance(new_request_mtime, float):
                if request_index_mtime is None or new_request_mtime > (request_index_mtime + 1e-6):
                    request_index_mtime = new_request_mtime
                    seen_request_index_updates = True

            try:
                new_result_mtime = result_index_path.stat().st_mtime
            except OSError:
                new_result_mtime = None
            if isinstance(new_result_mtime, float):
                if result_index_mtime is None or new_result_mtime > (result_index_mtime + 1e-6):
                    result_index_mtime = new_result_mtime
                    seen_result_index_updates = True

            if seen_frame_updates and (now - last_frame_change) > stall_threshold_s and not entered_drain:
                entered_drain = True
                drain_start = now

            if entered_drain and drain_start is not None and (now - drain_start) >= drain_after_stall_s:
                termination_reason = "post_video_drain_timeout"
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                break

            time.sleep(0.25)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

    end_wall = time.time()
    lifecycle_metrics = _request_lifecycle_metrics(
        requests_path=managed_paths["requests_path"],
        results_path=managed_paths["results_path"],
        run_start=start_wall,
        run_end=end_wall,
    )

    copied, missing = _copy_artifacts(
        exp_dir,
        extra_paths=[
            managed_paths["requests_path"],
            managed_paths["results_path"],
            managed_paths["request_index_path"],
            managed_paths["result_index_path"],
            managed_paths["verification_results_path"],
            managed_paths["verification_submissions_path"],
            managed_paths["verification_feedback_path"],
            managed_paths["startup_diagnostics_path"],
            managed_paths["provider_budget_log_path"],
            managed_paths["provider_budget_state_path"],
        ],
    )

    meta = {
        "run_id": run_id,
        "experiment_dir": str(exp_dir),
        "command": cmd,
        "start_wall_time": start_wall,
        "end_wall_time": end_wall,
        "duration_seconds": end_wall - start_wall,
        "process_return_code": proc.returncode,
        "termination_reason": termination_reason,
        "seen_frame_updates": seen_frame_updates,
        "dashboard_stopped_detected": dashboard_stopped_detected,
        "tracking_decision_ipc_enabled_env": env.get("PHASE2D_TRACKING_DECISION_IPC_ENABLED"),
        "seen_request_index_updates": seen_request_index_updates,
        "seen_result_index_updates": seen_result_index_updates,
        "request_result_lifecycle": lifecycle_metrics,
        "run_scoped_paths": {key: str(path) for key, path in managed_paths.items()},
        "copied_files": copied,
        "missing_files": missing,
        "stdout_log": str(stdout_log),
    }
    run_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "complete",
                "experiment_dir": str(exp_dir),
                "run_id": run_id,
                "termination_reason": termination_reason,
                "dashboard_stopped_detected": dashboard_stopped_detected,
                "tracking_decision_ipc_enabled_env": env.get("PHASE2D_TRACKING_DECISION_IPC_ENABLED"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
