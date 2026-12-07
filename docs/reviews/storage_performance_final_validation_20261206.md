# Storage Performance Remediation — Final Validation (2026-12-06)

## Scope

- Validation limited to new storage implementation behavior under isolated synthetic workloads.
- No repeated standalone playback/depth/decoding/general component benchmark suites.
- No operational tracking/detection/inference/prediction/identity/occlusion/threat-path changes.

## What Was Validated

1. Cached frame-record counts stay consistent after admission, eviction, expiration, deletion, and restart.
2. Deferred cleanup preserves retention/privacy semantics (expired references inaccessible before/after deletion).
3. Cleanup tasks do not accumulate indefinitely.
4. Shutdown behavior remains bounded with pending cleanup and pending frame-write tasks.
5. Sustained synthetic workloads remain bounded for queue growth and on-disk frame record growth.
6. Storage registration latency and end-to-end completion latency are reported separately.
7. Before/after storage probes used equivalent workload conditions.

## New Focused Regression Tests Added

File: `tests/test_tracking_evidence_packaging.py`

- `test_known_frame_count_consistent_after_admission_eviction_expiration_and_restart`
- `test_deferred_cleanup_keeps_expired_references_inaccessible_before_deletion`
- `test_cleanup_tasks_do_not_accumulate_when_cleanup_pending`
- `test_shutdown_handles_pending_cleanup_task_bounded`
- `test_sustained_synthetic_workload_keeps_queue_and_disk_bounded`

Validation runs:

- `./.venv/bin/python -m pytest -q tests/test_tracking_evidence_packaging.py -k "known_frame_count_consistent_after_admission_eviction_expiration_and_restart or deferred_cleanup_keeps_expired_references_inaccessible_before_deletion or cleanup_tasks_do_not_accumulate_when_cleanup_pending or shutdown_handles_pending_cleanup_task_bounded or sustained_synthetic_workload_keeps_queue_and_disk_bounded"`
  - Result: `5 passed`
- `./.venv/bin/python -m pytest -q tests/test_tracking_evidence_packaging.py tests/test_recorded_video_playback_timestamps.py`
  - Result: `35 passed`

## Before/After Probe Equivalence

Equivalent workload conditions were used for before/after storage probes:

- `samples = 240`
- `frame_size = 64x64`
- `terminal_timeout_seconds = 0.75`
- isolated `TemporaryDirectory()` evidence root
- same synthetic frame registration/resolve flow

Artifacts:

- Before: `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_before.json`
- After: `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_after.json`

## New Storage Validation Results

### A) Registration latency (component-level)

Before → After (`240` samples):

- Avg: `5.144 ms` → `0.170 ms`
- Median: `4.392 ms` → `0.158 ms`
- P95: `8.774 ms` → `0.227 ms`
- P99: `26.960 ms` → `0.304 ms`
- Max: `34.133 ms` → `0.630 ms`

### B) End-to-end storage completion latency (registration -> resolvable terminal state)

Before → After (`240` samples):

- Avg: `1.828 ms` → `2.321 ms`
- Median: `1.410 ms` → `1.384 ms`
- P95: `1.456 ms` → `1.582 ms`
- P99: `2.718 ms` → `21.297 ms`
- Max: `97.503 ms` → `98.623 ms`

Outcomes (`240` samples):

- Before: success `240`, failure `0`, timeout `0`
- After: success `240`, failure `0`, timeout `0`

Interpretation:

- Registration-path latency improved materially.
- End-to-end completion remained bounded and reliable in matched `240`-sample runs, with heavier tail variance in post-change completion distribution.

### C) Sustained synthetic workload boundedness

Artifact:

- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_sustained_after.json`

Run (`5000` samples):

- Registration latency avg: `0.201 ms`
- Completion latency median: `1.406 ms`
- Completion latency p99/max: `399.987 ms` / `766.043 ms`
- Outcomes: success `4993`, failure `5`, timeout `2`

Additional boundedness diagnostics from isolated run:

- Max observed queue size: `2` (queue cap remains `32`)
- Max observed pending frames: `2`
- Final pending frames: `0`
- Final frame refs/payload files: `2919` / `2919` (bounded; no unbounded growth)

Resource snapshot for sustained run (`/usr/bin/time -l`):

- Peak resident memory: `~62.1 MB`
- Runtime: `~78.5 s`

## Confirmed Defects

- No new storage correctness defect was reproduced in focused regression tests after remediation changes.

## Remaining Limitations

- Under heavier sustained synthetic load (`5000` sample run), completion-tail latency can spike (high p99/max), and rare non-success terminal outcomes can still occur under the probe’s strict completion deadline.
- These results are component-level storage outcomes only and do **not** imply application-level FPS improvement by themselves.
