# Logging and Observability Architecture Audit

Date: 2026-12-01

## Current-State Evidence

- `captures/` footprint: ~234 MB.
- `captures/` file count: 14,063 files.
- JSONL files: 192.
- JSON files: 13,307.
- Largest artifacts observed:
  - `captures/radar_depth_coverage_history.jsonl` (~10 MB)
  - `captures/diagnostics/tracking_vlm_attempt_diagnostics.jsonl` (~5.8 MB)

## Observability Surfaces

- Snapshot JSON artifacts (latest state files): radar, tracking frame, decision indexes, identity snapshots.
- Append-only event streams (`*.jsonl`): decision requests/results, feedback events, latency and budget events.
- Diagnostics artifacts: depth probe outputs, VLM attempt diagnostics, benchmark reports.

## Risks

1. Retention inconsistency
   - Not all append streams have explicit automatic rotation/retention.

2. Read amplification
   - Some workflows read or scan large event files for recent slices, which scales poorly.

3. Atomicity variance
   - Snapshot writers/readers are not uniformly behind an atomic replace/read-tolerant helper.

4. Ownership spread
   - Logging behavior is distributed across dashboard, tracking, orchestration, and budget modules.

## Target Central Observability Architecture

Under `src/camera_tracker/telemetry/` and `src/camera_tracker/evidence/`:

- `telemetry/events.py`: append APIs with schema/version and bounded writer.
- `telemetry/metrics.py`: aggregate counters/timers with single flush contract.
- `telemetry/diagnostics.py`: gated debug artifact channels.
- `evidence/retention.py`: shared retention and archive policies.
- `evidence/store.py`: atomic snapshot writes and resilient readers.

## Minimum Policy Set

- Per-stream retention policy (time + bytes + file count).
- Per-stream schema version and producer identity (`run_id`, `component`).
- Atomic write guarantee for shared snapshots.
- Degraded-state counters for parse/read failures.
- One command/report for current disk usage, retention status, and cleanup errors.
