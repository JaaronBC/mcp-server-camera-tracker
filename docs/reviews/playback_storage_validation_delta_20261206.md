# Playback + Storage Remediation Validation Delta (2026-12-06)

## Scope

- Limited validation only (no repeated component benchmark suite, no architecture audit).
- Focused on terminology correction, ordinary playback isolation, and storage retry/requeue correctness/safety.

## New Findings

### 1) Terminology correction applied

- The patched harness that replaces `_publish_tracking_outputs` is now labeled as **instrumented tracking-loop throughput**.
- Updated report file:
  - `docs/reviews/playback_storage_remediation_20261206.md`

### 2) Ordinary recorded-video behavior isolated from operational workloads

Artifact:

- `data/captures/diagnostics/playback_gui_only_20261206_220803/playback_gui_only_metrics.json`

Method:

- Playback-only GUI-equivalent loop (`VideoCapture` + frame resize + source-FPS pacing), with no tracking/perception/agent runtime.

Result:

- Source FPS: `29.970`
- Playback-only loop throughput: `24.834 fps`
- Elapsed: `108.683 s` for `2699` frames
- Stalls `>100 ms`: `2`

Interpretation:

- Ordinary playback loop behavior is substantially higher than instrumented tracking-loop throughput under full operational path, confirming non-GUI operational workload remains the dominant slowdown.

### 3) Storage retry/requeue changes validated with synthetic fixtures

Focused tests run:

- `./.venv/bin/python -m pytest -q tests/test_tracking_evidence_packaging.py tests/test_recorded_video_playback_timestamps.py`
- Result: `30 passed`

New focused regressions added and passing:

- `test_persistent_lock_contention_is_bounded_and_terminalized`
- `test_requeue_path_does_not_create_duplicate_frame_records`

Observed behavior under persistent lock contention:

- Requeue/retry path remains bounded and transitions to terminal status (`write_failed_lock_unavailable`) without leaving pending records.
- No duplicate metadata records were created for the same frame id.

### 4) Bounded retries under persistent contention confirmed

- Validation confirms terminalization occurs within bounded time under sustained contention.
- No indefinite requeue loop observed in focused tests.

### 5) Lifecycle and safeguard invariants remain intact

Confirmed via focused suite coverage (existing + new tests):

- Shutdown remains bounded and idempotent.
- Queue saturation still resolves to terminal statuses without stranded pending references.
- Retention and terminal evidence status behavior remains consistent.
- No privacy/evidence-integrity/retention policy changes were introduced.

## Unresolved Defects / Open Issues

- Full operational recorded-video path still shows low instrumented throughput when evidence packaging is fully enabled.
- Remaining bottleneck is downstream of ordinary GUI playback loop and requires future work in operational-path cost reduction (outside this validation scope).
