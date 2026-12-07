# Playback Performance and Storage Reliability Remediation (2026-12-06)

- **Repository:** `mcp-server-camera-tracker`
- **Branch:** `ObservationOcclusion`
- **Scope:** ordinary recorded-video playback + synthetic storage reliability only
- **Out of scope honored:** no depth/decode/static-render re-benchmarking, no operational tracking/detection/inference/prediction/occlusion/identity/threat refactor

## Phase 1 — Current Playback Baseline

### Baseline run (full evidence path enabled)

Artifact:

- `data/captures/diagnostics/playback_baseline_20261206_211954/playback_baseline_metrics.json`

Measured (instrumented tracking-loop throughput via patched `_publish_tracking_outputs`, not direct GUI display FPS):

- Source FPS: `29.970`
- Source frames: `2699`
- Source duration: `90.057 s`
- Playback elapsed wall time: `554.917 s`
- Published-frame loop count: `2699`
- Instrumented loop throughput: `4.864 fps`
- Evidence-record cadence proxy (package-call cadence): `4.864 /s`

Frame-time variability / visible stalls:

- Interval avg `205.026 ms`, median `103.295 ms`, P95 `470.307 ms`, P99 `558.378 ms`, max `1498.761 ms`
- Stall counts: `>100 ms = 1480`, `>200 ms = 1053`

Interpretation:

- Playback is significantly slower than source cadence; stutter is present in ordinary recorded-video playback under default evidence packaging path.

### Post-fix playback run (same baseline harness)

Artifact:

- `data/captures/diagnostics/playback_afterfix_20261206_213208/playback_baseline_metrics.json`

Measured (same instrumented loop-throughput harness):

- Instrumented loop throughput: `4.869 fps` (from `4.864 fps`)
- Playback elapsed: `554.346 s` (from `554.917 s`)
- Interval P95: `477.084 ms` (from `470.307 ms`)
- Interval P99: `551.290 ms` (from `558.378 ms`)
- Interval max: `784.094 ms` (from `1498.761 ms`)
- Stalls `>100 ms`: `1444` (from `1480`)

Conclusion on prior lifecycle/timestamp fixes:

- Compared to previously observed `2.68 FPS`, measured baseline now remains above that (`~4.87 FPS`), but under the same current harness, evidence-path remediation alone does **not** resolve ordinary playback stutter.

### Isolation controls (post-fix)

Artifacts:

- `data/captures/diagnostics/playback_afterfix_noevidence_20261206_213442/playback_control_metrics.json`
- `data/captures/diagnostics/playback_afterfix_register_only_20261206_215209/playback_control_metrics.json`

Measured controls:

- **No evidence packaging:** instrumented loop throughput `20.963 fps`, playback elapsed `128.750 s`, stalls `>100 ms = 43`
- **Register-only evidence (no per-candidate packaging):** instrumented loop throughput `14.776 fps`, playback elapsed `182.665 s`, stalls `>100 ms = 234`
- **Full evidence packaging:** instrumented loop throughput `4.869 fps`, playback elapsed `554.346 s`, stalls `>100 ms = 1444`

Implication:

- Evidence packaging path remains a dominant playback bottleneck; per-candidate packaging overhead is substantially larger than frame registration alone.

## Phase 2 — Evidence Storage Reliability Investigation

## Investigated issue A: 60 `frame_unavailable` failures in 1200 ops

Reproduced status pattern under synthetic workload:

- Terminal metadata status on failures: `write_failed_lock_unavailable`
- Periodicity aligned with cleanup cadence (every ~20 operations)

Root cause:

- In `TrackingEvidenceStore._write_frame_payload`, frame write finalization attempted one lock acquire path and could terminalize pending frames as `write_failed_lock_unavailable` when contention occurred with cleanup/admission lock ownership.

Code fix implemented:

- File: `src/camera_tracker/core/evidence/evidence_store.py`
- Changes:
  - added bounded lock-acquire retries in frame-write finalization
  - added requeue-on-contention (`write_frame` task reinserted with retry counter) before terminal failure

Reliability before/after (same synthetic workload conditions):

- **Before** (`evidence_storage_closeout_20261206_210115`):
  - success `1140`, failure `60`, timeout `0`
  - failure statuses: `frame_unavailable=60`
- **After** (`evidence_storage_closeout_afterfix_20261206_212249`):
  - success `1199`, failure `1`, timeout `0`
  - failure statuses: `dropped_queue_full=1`

Assessment:

- The prior `frame_unavailable` failure class was a confirmed storage defect from transient lock contention, now remediated in synthetic validation.
- Remaining `dropped_queue_full` is bounded-queue pressure behavior, not the prior lock-contention defect.

## Investigated issue B: ~673 ms registration spike

Existing mixed-workload artifact verification:

- `register_frame_latency.max = 672.703 ms`
- `register_to_available.max = 672.997 ms`

Storage-only after-fix context:

- Registration max reduced from `303.401 ms` (before storage-only run) to `190.457 ms` (after-fix storage-only run)
- No `frame_unavailable` lock-contention failures remained

Interpretation:

- The verified ~673 ms spike remains historically valid for mixed workload.
- After lock-contention remediation, synthetic storage-only tails improved for registration maxima, suggesting contention-induced failure path removal, but mixed-loop long-tail causes are not fully eliminated by this fix alone.

## Data integrity / retention / privacy / shutdown guarantees

- Existing shutdown and terminalization semantics remained intact (focused regression suite still passes).
- No change was made to evidence schema, reference format, retention TTL policy, or privacy boundaries.

## Phase 3 — Focused Validation

Focused tests run:

- `tests/test_tracking_evidence_packaging.py`
- `tests/test_recorded_video_playback_timestamps.py`

Result:

- `28 passed`

Added regressions:

- `test_write_path_retries_transient_protection_lock_contention`
- `test_storage_only_workload_does_not_emit_write_failed_lock_unavailable`

## Before/After Summary (Directly Relevant Measurements)

Storage reliability:

- Failure rate: `5.000% -> 0.083%`
- `frame_unavailable` failures: `60 -> 0`

Storage latency:

- Registration max: `303.401 ms -> 190.457 ms` (storage-only benchmark)
- Successful completion P99: `59.919 ms -> 151.309 ms` (tail shifted due contention retries/requeue instead of terminal failure)

Instrumented tracking-loop behavior under full evidence path:

- Instrumented loop throughput: `4.864 fps -> 4.869 fps` (effectively unchanged)
- Stalls `>100 ms`: `1480 -> 1444` (minor improvement)

## Unresolved Performance Issues

- Ordinary recorded-video stutter persists under full evidence packaging path.
- Evidence packaging remains a dominant throughput limiter relative to no-evidence and register-only controls.
- Integrated-loop long-tail stall sources beyond lock-contention reliability defect remain open.

## Notes

- GPU utilization and integrated operator-visible FPS telemetry remain unmeasured beyond this harness-based displayed-frame cadence instrumentation.
- No external providers were invoked.
