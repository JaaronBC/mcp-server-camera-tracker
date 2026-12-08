# FPS Performance — Close Storage Investigation (2026-12-07)

## Scope

- Storage remediation milestone treated as complete within tested scope.
- No additional standalone storage benchmark suite executed (including no new 5,000-op storage benchmark suite).
- No depth benchmark reruns.
- No architecture audit.
- No external provider calls.
- No operational detection/tracking/inference scheduling/identity/occlusion/threat-path changes.

## Existing Evidence Reviewed

- `docs/reviews/playback_storage_validation_delta_20261206.md`
- `docs/reviews/fps_playback_verification_checkpoint_20261206.md`
- `docs/reviews/fps_post_optimization_checkpoint_20261206.md`
- `data/captures/diagnostics/fps_post_opt_checkpoint_20261206_234211/ordinary_playback_probe_metrics.json`
- `data/captures/diagnostics/fps_post_opt_checkpoint_20261206_235553/playback_with_cleanup_interference_high_capacity_metrics.json`
- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_before.json`
- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_after.json`
- `data/captures/diagnostics/evidence_store_probe_20261206/storage_latency_metrics_sustained_after.json`

## Findings Against Next-Objective Questions

### 1) Does recorded-video presentation clock introduce unnecessary delays?

Code-path finding:

- In `src/camera_tracker/dashboard/tracking_loop.py`, `run_live_tracking_loop(...)` does **not** add source-FPS pacing sleeps for recorded video in the full app loop.
- Frame decode + processing are executed sequentially per frame; effective playback pace is therefore bounded by processing throughput, not by an explicit recorded-video sleep clock.

Measurement context:

- Isolated playback probe reaches near-source presentation cadence (`~29.98 fps`, zero stalls >100 ms).
- Manual full-application slow motion therefore remains primarily a throughput-path issue, not a pure playback-clock throttling issue.

### 2) Is ordinary GUI presentation blocked by synchronous application work?

Confirmed:

- `run_live_tracking_loop(...)` performs synchronous per-frame work before publication (detection, candidate processing, evidence packaging, runtime coordination, diagnostics publication).
- The GUI displays the latest produced annotated frame; if producer throughput drops, presentation appears slow-motion even with a healthy GUI loop.

### 3) Do generic filesystem operations outside remediated storage introduce delays?

Confirmed defect (fixed):

- `src/camera_tracker/dashboard/rendering.py::_load_latest_agent_event(...)` reloaded and reparsed the full `captures/agent_events.jsonl` whenever mtime changed.
- With current log size (`8,865,701` bytes, `5048` lines), this created avoidable synchronous dashboard I/O/parse cost.

Fix applied:

- Updated `_load_latest_agent_event(...)` to read and parse only a bounded tail window (`1 MiB`) instead of full-file reload.

Focused resource check:

- Full reload+parse simulation: `49.506 ms`
- Tail-bounded reload+parse: `6.564 ms`

Interpretation:

- This is a confirmed generic software bottleneck that can contribute to intermittent substantial UI slowdowns and was corrected.

### 4) Do measurements distinguish presentation cadence from processing throughput?

Confirmed:

- Existing corrected probe and checkpoint reporting separate:
  - **Presentation cadence** (`presentation_fps_wall_clock`, frame interval/stall stats)
  - **Processing throughput** (`processing_throughput_fps_active_processing`)
- This distinction is already present in reviewed artifacts and retained.

## Additional Validation Performed

- Focused tests after rendering-path fix:
  - `./.venv/bin/python -m pytest -q tests/test_dashboard_rendering.py tests/test_live_tracking_display.py`
  - Result: `38 passed`

## What Is Still Unknown (Within Current Scope)

- Exact per-stage contribution to slow-motion in the _combined_ full runtime path remains unpartitioned by stage-level timing in one synchronized artifact (e.g., per-frame breakdown across detection, evidence packaging, prediction/advisory publication, dashboard serialization).
- The impact of other synchronous per-frame file writes (outside storage internals) is plausible but not yet fully quantified in a single end-to-end stage timing trace.

## Current Conclusion

- Storage milestone remains closed within tested scope.
- Independent playback remains near `30 fps`, including under synthetic background cleanup interference.
- FPS issue in manual full application runs remains unresolved within this constrained investigation scope.
- A confirmed generic GUI/filesystem defect was corrected (bounded tail read for agent event log), but this alone does not close the end-to-end slow-motion limitation.
