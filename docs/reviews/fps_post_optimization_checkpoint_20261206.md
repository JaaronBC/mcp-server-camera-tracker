# FPS Performance — Post-Optimization Checkpoint (2026-12-06)

## Scope and Guardrails

- Continued FPS-focused checkpoint only.
- Preserved existing storage optimizations in `src/camera_tracker/core/evidence/evidence_store.py`.
- No operational detection/tracking/inference scheduling changes.
- No external provider calls during this checkpoint work.
- No repeated broad benchmark suites.

## 1) Ordinary Playback Measurements (1931 sample)

Artifact:

- `data/captures/diagnostics/fps_post_opt_checkpoint_20261206_234211/ordinary_playback_probe_metrics.json`

Measured results (`2699` frames, source `29.970 fps`):

- Wall-clock playback duration: `90.0289 s`
- Presentation cadence (`presentation_delta`):
  - avg `33.356 ms`
  - median `33.366 ms`
  - p95 `37.040 ms`
  - p99 `38.169 ms`
  - max `71.609 ms`
- Frame-time variability (`presentation_lag`):
  - avg `4.190 ms`
  - p95 `5.051 ms`
  - p99 `5.091 ms`
  - max `46.102 ms`
- Visible stalls (`>100 ms`): `0`
- Presentation rate: `29.979 fps` (near source rate)

## 2) Generic Storage Diagnostics Review

Reviewed existing diagnostics:

- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_before.json`
- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_after.json`
- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_sustained_after.json`

Findings:

- Registration latency improvement remains intact (avg `5.144 ms` -> `0.170 ms` in matched `240`-sample runs).
- Sustained (`5000` sample) artifact still showed tail spikes and rare non-success outcomes (`4993` success, `5` failure, `2` timeout).
- Follow-up focused status drilldown reproduced rare `missing_reference` outcomes pre-fix under sustained polling (`4998` ok, `2` missing_reference):
  - `data/captures/diagnostics/fps_post_opt_checkpoint_20261206_234749/storage_sustained_status_drilldown.json`

## 3) Cleanup Boundedness + Playback Interference Check

Artifact:

- `data/captures/diagnostics/fps_post_opt_checkpoint_20261206_235553/playback_with_cleanup_interference_high_capacity_metrics.json`

Method summary:

- Ran ordinary playback probe while concurrently driving aggressive storage registration/cleanup churn.

Observed:

- Playback presentation rate remained stable at `29.979 fps`.
- Stalls `>100 ms`: `2` (still low, with no sustained cadence collapse).
- Background storage worker boundedness remained finite under churn:
  - max pending frames: `33`
  - max task queue depth: `32` (queue cap)

Interpretation:

- Background cleanup/write activity remained bounded and did not materially reduce ordinary presentation cadence.

## 4) Confirmed Defect Correction

Defect confirmed:

- Rare `missing_reference` outcomes under sustained synthetic storage polling were traced to non-atomic metadata JSON rewrites during concurrent resolver reads.

Fix applied:

- Updated `_json_write` in `src/camera_tracker/core/evidence/evidence_store.py` to atomic write-and-replace semantics.

Post-fix validation:

- Focused storage regressions:
  - `./.venv/bin/python -m pytest -q tests/test_tracking_evidence_packaging.py -k "cleanup_tasks_do_not_accumulate_when_cleanup_pending or sustained_synthetic_workload_keeps_queue_and_disk_bounded or requeue_path_does_not_create_duplicate_frame_records"`
  - Result: `3 passed`
- Sustained status classification after fix:
  - `data/captures/diagnostics/fps_post_opt_checkpoint_20261206_235344/storage_sustained_status_after_atomic_write.json`
  - `5000/5000` terminal `ok` (`0` missing_reference, `0` timeout)

## 5) Improvements vs Remaining Limitations

### Improvements (Measured)

- Ordinary playback cadence is now near source rate (`29.979 fps` presentation vs `29.970 fps` source).
- Compared with earlier GUI-only checkpoint artifact (`24.834 fps`), ordinary playback presentation improved by ~`+5.146 fps` (~`+20.7%`).
- Isolated storage registration latency gains remain preserved after optimization.
- Confirmed rare storage correctness defect (`missing_reference` race) corrected with atomic metadata writes.

### Remaining Limitations

- Under heavier sustained synthetic storage pressure (historical sustained artifact), completion-tail latency can still spike (high p99/max), even when bounded.
- This checkpoint validates ordinary playback path and generic storage behavior; it does not claim full operational-path FPS parity under full tracking/agent workloads.
- Occasional isolated long frame deltas can still occur (single-run max spikes), though not as persistent playback stalls.
